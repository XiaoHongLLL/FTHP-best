import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer.Constants as Constants
from transformer.Layers import Encoder, get_non_pad_mask
from flow_matching.path import ConditionalFlowMatcher
from flow_matching.loss import FlowMatchingLoss


# GMM 原型分类头 (结构化潜空间核心)
class GMMClassifierHead(nn.Module):
    """
    基于距离的分类头 (Distance-based Classifier).
    不使用 点积 (w*x+b)，而是计算 ||z - mu_k||^2。
    这迫使潜空间形成以 mu_k 为中心的聚类结构 (GMM)。
    """

    def __init__(self, d_model, num_types):
        super().__init__()
        self.d_model = d_model
        self.num_types = num_types

        # 可学习的聚类中心 (Prototypes)
        # 初始化为正态分布，代表每一类在潜空间的理想位置
        self.centers = nn.Parameter(torch.randn(num_types, d_model))

    def forward(self, z):
        # z: (B, L, D) - 历史上下文
        # centers: (K, D)

        B, L, D = z.shape
        z_flat = z.reshape(-1, D)

        # 计算欧氏距离矩阵 (B*L, K)
        # squared Euclidean distance
        dists = torch.cdist(z_flat, self.centers, p=2).pow(2)

        # Logits = -0.5 * dists (距离越小，概率越大)
        # 这等价于高斯分布的对数似然 (忽略常数项)
        logits = -0.5 * dists

        return logits.view(B, L, self.num_types)


# --- 2. AdaIN 残差块 (保持不变) ---
class AdaINBlock(nn.Module):
    def __init__(self, d_hid, d_cond):
        super().__init__()
        # 归一化层：先把数据“洗干净”，变成标准分布，方便处理
        self.norm = nn.GroupNorm(8, d_hid)
        # 线性层：普通的神经网络层，负责加工数据
        self.linear1 = nn.Linear(d_hid, d_hid)
        self.linear2 = nn.Linear(d_hid, d_hid)
        self.act = nn.GELU()# 激活函数
        # 参数生成器：专门把“条件 c”翻译成“调节参数”的转换器
        self.scale_shift_gen = nn.Sequential(
            nn.GELU(),
            nn.Linear(d_cond, 2 * d_hid)
        )

    def forward(self, x, c):
        residual = x
        # 对 x 进行归一化，让它均值为0，方差为1。
        h = self.norm(x)
        # 调整 c 的维度以便计算
        c_perm = c.permute(0, 2, 1)
        # 把条件 c 扔进生成器，计算出 scale (缩放) 和 shift (平移)
        scale_shift = self.scale_shift_gen(c_perm.transpose(1, 2)).transpose(1, 2)
        scale, shift = torch.chunk(scale_shift, 2, dim=1)
        # h * (1 + scale)：用 scale 放大或缩小信号的幅度（调整对比度）。
        # + shift：用 shift 偏移信号的中心（调整亮度）。
        # 通过这一步，历史信息 c 就“写入”了时间数据 h 中。
        h = h * (1 + scale) + shift
        h = h.permute(0, 2, 1)
        h = self.act(self.linear1(h))
        h = self.linear2(h)
        h = h.permute(0, 2, 1)
        return residual + h


# 向量场网络 (Vector Field) ---
class VectorField_Optimized(nn.Module):
    # 根据x,t,c输出速度向量
    def __init__(self, d_in, d_cond, d_hid, d_out, num_blocks=4):
        super().__init__()
        # 把简单的数字时间 t 变成信息向量
        self.t_embed_layer = nn.Sequential(
            nn.Linear(1, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_hid)
        )
        # Input: x (Time) + t_embed
        # 把“当前位置 x”和“感知到的时间 t”拼在一起
        self.initial_mapping = nn.Linear(d_in + d_hid, d_hid)
        self.blocks = nn.ModuleList([
            # 利用历史信息 c 来反复修正导航方向
            AdaINBlock(d_hid, d_cond) for _ in range(num_blocks)
        ])
        # 把推理结果翻译成最终的速度指令。
        self.final_output = nn.Linear(d_hid, d_out)

    def forward(self, x, t, c):
        # x: (B, L, 1), t: (B, L, 1), c: (B, L, D_cond)
        t_embed = self.t_embed_layer(t)
        x_input = torch.cat([x, t_embed], dim=-1)
        h = self.initial_mapping(x_input)
        h = h.permute(0, 2, 1)
        #信号 h 经过一层层的 AdaINBlock
        for block in self.blocks:
            h = block(h, c)
        h = h.permute(0, 2, 1)
        # 把高维的隐藏状态 h 压缩回物理世界的维度（1 维），输出最终的速度值。
        out = self.final_output(h)
        return out


# Flow Matching 模型
class FlowMatchingTHP(nn.Module):

    def __init__(self, num_types, config):
        super().__init__()
        self.config = config
        self.num_types = num_types
        self.normalize = config.normalize

        # 历史编码器
        self.encoder = Encoder(
            num_types=num_types,
            d_model=config.d_model,
            d_inner=config.d_inner_hid,
            n_layers=config.n_layers,
            n_head=config.n_head,
            d_k=config.d_k,
            d_v=config.d_v,
            dropout=config.dropout,
        )

        #GMM 分类头 作为类型预测器
        self.type_predictor = GMMClassifierHead(config.d_model, num_types)
        #用交叉熵损失函数作为模型在预测事件类型时的“评分标准”。
        self.type_loss_func = nn.CrossEntropyLoss(ignore_index=-1)

        # 类型-历史融合层
        # 将 历史信息 和 目标时间类型 融合
        self.type_fusion = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout)
        )

        # 时间生成流
        self.x_dim = 1
        self.v_field = VectorField_Optimized(
            d_in=self.x_dim,
            d_cond=config.d_model,  # 融合后的 context 维度
            d_hid=config.d_inner_hid,
            d_out=self.x_dim,
            num_blocks=4
        )
        #流模型
        self.flow_matcher = ConditionalFlowMatcher(sigma=config.fm_sigma)
        #损失函数
        self.fm_loss_func = FlowMatchingLoss()

        # Stats containers
        self.mean_log_data = 0.0
        self.var_log_data = 1.0
        self.mean_data = 1.0

    def forward(self, event_type, event_time, time_gap_norm):
        """
        训练：
        用真实的下一个事件类型来指导时间生成
        """
        non_pad_mask = get_non_pad_mask(event_type)

        # 模型先读完所有的历史，提取出每一时刻的记忆 c
        enc_output = self.encoder(event_type, event_time, non_pad_mask)
        c = enc_output[:, :-1, :]  # (B, L-1, D)

        # 根据记忆 c进行预测类型 (P(k|h))
        type_logits = self.type_predictor(c)

        # 为了训练预测时间更准，我们直接告诉它真实的下一个类型是什么。
        target_type_idx = event_type[:, 1:]# 拿到真实的下一个类型

        # 重用 Encoder 的 Embedding 层来获取 Type Embedding
        # 注意处理 Padding (0) 的情况，虽然 mask 会盖住，但 embedding 不能报错
        target_type_emb = self.encoder.event_type_emb(target_type_idx)

        # 融合：将“历史”和“目标类型”结合
        c_cond = self.type_fusion(torch.cat([c, target_type_emb], dim=-1))

        # 4. Flow Matching
        # x_1 = Target Time
        x_1 = time_gap_norm.unsqueeze(-1)  # (B, L-1, 1)
        x_0 = torch.randn_like(x_1)
        t = torch.rand(x_1.shape[0], x_1.shape[1], 1, device=x_1.device)
        # flow_matcher 随机选一个时间点 t，计算出那个时刻应该有的位置 x_t 和应该有的速度 u_t。
        x_t, u_t = self.flow_matcher.sample_conditional_path(x_0, x_1, t)
        # 注意：传入的是融合了类型信息的 c_cond
        #v_field 根据当前的状况 c_cond，去猜那个时刻的速度 v_pred。
        v_pred = self.v_field(x_t, t, c_cond)

        prediction = {
            'v_pred': v_pred,
            'u_t': u_t,
            'type_logits': type_logits
        }

        return enc_output, prediction
    # 计算损失
    def compute_loss_diagnostic(self, prediction, event_type):
        v_pred = prediction['v_pred']
        u_t = prediction['u_t']
        type_logits = prediction['type_logits']

        target_type = event_type[:, 1:]
        mask = (target_type != Constants.PAD)

        # 时间损失
        mask_fm = mask.unsqueeze(-1).float()
        fm_loss = self.fm_loss_func(v_pred, u_t, mask_fm)

        # 2. Type Loss
        target_labels = target_type - 1
        target_labels[~mask] = -1

        type_loss = self.type_loss_func(
            type_logits.reshape(-1, self.num_types),
            target_labels.reshape(-1)
        )

        # 3. (Optional) GMM Center Regularization
        # 可以加一个正则项，让不同类的 Center 尽量远离，防止坍塌
        # 但 CrossEntropy 通常已经隐含了这个要求

        total_loss = fm_loss + self.config.loss_lambda * type_loss

        return total_loss, fm_loss.item(), type_loss.item()
    #反归一化

    def denormalize_time(self, time_norm):
        if self.normalize == 'log':
            return torch.exp(time_norm * self.var_log_data + self.mean_log_data)
        elif self.normalize == 'normal':
            return time_norm * self.mean_data
        else:
            return time_norm
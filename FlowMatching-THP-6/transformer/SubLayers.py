import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
import transformer.Modules as Modules


class MultiHeadAttention(nn.Module):
    """ 多头注意力机制 """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()

        # 保存超参数：头数、Key维度、Value维度
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        # 定义线性投影层 (Linear Projections)
        # 用于把输入的 Q, K, V 投影到多头空间
        # 维度通常是 d_model -> n_head * d_k
        self.w_qs = nn.Linear(d_model, n_head * d_k)
        self.w_ks = nn.Linear(d_model, n_head * d_k)
        self.w_vs = nn.Linear(d_model, n_head * d_v)

        # 初始化权重 (Normal Initialization)
        # 使用正态分布初始化，有助于训练初期稳定
        nn.init.normal_(self.w_qs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))

        # 实例化具体的注意力计算模块 (来自 Modules.py)
        # temperature 是缩放因子 (sqrt(d_k))，防止点积结果过大
        self.attention = Modules.ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_dropout=dropout)

        # 层归一化 (Layer Normalization)
        self.layer_norm = nn.LayerNorm(d_model)  # 保持 LayerNorm 实例

        # 最后的输出线性层
        # 把多头的结果拼接后，再映射回 d_model 维度
        self.fc = nn.Linear(n_head * d_v, d_model)
        nn.init.xavier_normal_(self.fc.weight)  # Xavier 初始化

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head

        # 获取 Batch Size (sz_b) 和 序列长度 (len_q, len_k, len_v)
        sz_b, len_q, _ = q.size()
        sz_b, len_k, _ = k.size()
        sz_b, len_v, _ = v.size()

        # 1. 保存残差 (Residual)
        # 先把原始输入存起来，最后要加回去
        residual = q

        # --- 【Pre-LN 核心】 ---
        # 在进行注意力计算之前，先对输入进行归一化。
        # 这里的 q, k, v 通常是一样的(自注意力)，所以都进行了归一化。
        q_norm = self.layer_norm(q)
        k_norm = self.layer_norm(k)
        v_norm = self.layer_norm(v)
        # --- 【Pre-LN 结束】 ---

        # 2. 线性投影并分头 (Projection & Split Heads)
        # view: 重塑形状为 (Batch, Length, Head, Dim)
        q = self.w_qs(q_norm).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k_norm).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v_norm).view(sz_b, len_v, n_head, d_v)

        # 3. 调整维度以便并行计算
        # permute: 交换维度 -> (Batch, Head, Length, Dim)
        # contiguous().view(-1...): 把 (Batch, Head) 合并成一个大 Batch，方便后面做矩阵乘法
        # 最终形状: (Batch * Head, Length, Dim)
        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)

        # 处理 Mask: 把 mask 重复 n_head 次，以匹配上面的 "大 Batch"
        mask = mask.repeat(n_head, 1, 1) if mask is not None else None

        # 4. 计算注意力 (Scaled Dot-Product Attention)
        # output 是加权后的 Value，attn 是注意力权重矩阵
        output, attn = self.attention(q, k, v, mask=mask)

        # 5. 还原维度 (Concatenate Heads)
        # 先把 (Batch*Head) 拆开 -> (Head, Batch, Length, Dim)
        output = output.view(n_head, sz_b, len_q, d_v)
        # 交换维度回 -> (Batch, Length, Head, Dim)
        # 最后 view 把 Head 和 Dim 拼起来 -> (Batch, Length, Head * Dim)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)

        # 6. 输出投影与 Dropout
        output = self.dropout(self.fc(output))

        # 7. 残差连接 (Residual Connection)
        # 输出 = 原始输入(residual) + 注意力结果(output)
        # 注意：因为用了 Pre-LN，这里直接相加，不再做 Norm。
        output = output + residual

        return output, attn


class PositionwiseFeedForward(nn.Module):
    """ 逐位前馈网络 """

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        # 这里使用了 Conv1d (一维卷积) 且 kernel_size=1。
        # 数学上这等价于对每个位置应用同一个 Linear 层 (Dense Layer)。
        # w_1: 升维 (d_in -> d_hid)，通常 d_hid 是 d_in 的 4 倍。
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)  # position-wise
        # w_2: 降维 (d_hid -> d_in)，还原回原维度。
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)  # position-wise

        # 层归一化
        self.layer_norm = nn.LayerNorm(d_in)  # 保持 LayerNorm 实例
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
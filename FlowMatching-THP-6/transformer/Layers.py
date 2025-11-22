import math

import torch.nn as nn
import torch
from transformer.SubLayers import MultiHeadAttention, PositionwiseFeedForward

def get_attn_key_pad_mask(seq_k, seq_q):
    #生成一个矩阵，标记出哪些 Key 是填充的。
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(0)
    padding_mask = padding_mask.unsqueeze(1).expand(-1, len_q, -1)  # b x lq x lk
    return padding_mask

def get_non_pad_mask(seq):
    """ 生成一个“非填充掩码”. """
    return seq.ne(0).unsqueeze(-1)

def get_subsequent_mask(seq):
    """ 生成“未来掩码”. """
    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls
    return subsequent_mask

class EncoderLayer(nn.Module):
    """ Compose with two layers """

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        super(EncoderLayer, self).__init__()
        # 定义多头注意力层
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        # 定义前馈神经网络层
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, non_pad_mask=None, slf_attn_mask=None):
        # 1. 自注意力机制 (Self-Attention)
        # enc_input 既是 Q 也是 K 也是 V，所以传入三次
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask)

        # 2. 掩码过滤 (Masking)
        # 如果提供了非填充掩码，把填充位置的输出强制变 0
        if non_pad_mask is not None:
            enc_output *= non_pad_mask

        # 3. 前馈网络 (Feed Forward)
        enc_output = self.pos_ffn(enc_output)

        # 4. 再次掩码过滤
        if non_pad_mask is not None:
            enc_output *= non_pad_mask

        return enc_output, enc_slf_attn

class Encoder(nn.Module):

    def __init__(
            self,
            num_types, d_model, n_layers, n_head, d_k, d_v,
            d_inner, dropout=0.1):
        super().__init__()

        self.d_model = d_model

        # --- 核心 1: 时间位置编码预计算 ---
        # 创建一个位置向量，用于计算正弦/余弦位置编码的分母部分 (10000^(2i/d_model))
        # 注意：这里是预先算好参数，放到 GPU 上，后面 temporal_enc 直接用
        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)],
            device=torch.device('cuda'))

        # --- 核心 2: 事件类型嵌入层 ---
        # 把事件类型 ID (比如 1, 2, 3) 变成向量。
        # padding_idx=0 表示 ID 为 0 的嵌入向量永远是全 0。
        self.event_type_emb = nn.Embedding(num_types + 1, d_model, padding_idx=0)

        # --- 核心 3: 堆叠 EncoderLayer ---
        # 循环 n_layers 次，创建多层编码器列表
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])

        # --- 核心 4: 最终归一化 ---
        # Pre-LN 架构通常在最后加一层 LayerNorm
        self.layer_norm = nn.LayerNorm(d_model)


class Predictor(nn.Module):
    """ 简单预测头"""

    def __init__(self, d_model, num_types):
        super(Predictor, self).__init__()
        # 定义一个线性层：从 d_model 维度映射到 num_types (分类数量)
        self.linear = nn.Linear(d_model, num_types, bias=False)
        nn.init.xavier_normal_(self.linear.weight)  # 初始化权重

    def forward(self, data, non_pad_mask):
        out = self.linear(data)
        out = out * non_pad_mask  # 确保填充位输出为 0
        return out


class RNN_layers(nn.Module):
    """
    循环神经网络层
    """

    def __init__(self, d_model, d_rnn):
        super().__init__()
        # 定义 RNN (此处是一层 RNN，batch_first=True 表示输入格式为 Batch, Seq, Dim)
        self.rnn = nn.RNN(d_model, d_rnn, num_layers=1, batch_first=True)
        # 投影层：把 RNN 的输出维度变回 d_model
        self.projection = nn.Linear(d_rnn, d_model)

    def forward(self, data, non_pad_mask):
        # 1. 计算有效长度
        # 统计每个样本有多少个非填充元素
        lengths = non_pad_mask.squeeze(2).long().sum(1).cpu()

        # 2. 压包 (Pack Sequence)
        # PyTorch 处理变长序列的标准操作，为了高效运行 RNN 并忽略填充
        pack_enc_output = nn.utils.rnn.pack_padded_sequence(
            data, lengths, batch_first=True, enforce_sorted=False)

        # 3. 运行 RNN
        temp = self.rnn(pack_enc_output)[0]

        # 4. 解包 (Pad Sequence)
        # 把压包的结果还原回填充后的张量形状
        out = nn.utils.rnn.pad_packed_sequence(temp, batch_first=True)[0]

        # 5. 投影回原维度
        out = self.projection(out)
        return out
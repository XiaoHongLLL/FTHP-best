import math
import torch
import torch.nn as nn
import numpy as np
from transformer.Layers import get_non_pad_mask

# 评估函数
def evaluate_samples(t_sample, gt_t, type_sample, event_type, opt):
    """
    根据 SMURF-THP 论文计算指标: CS, CER, IL, CRPS, Accuracy

    t_sample: (B, L-1, N_samples) - Normalized
    gt_t: (B, L-1) - Normalized
    """

    # 反归一化，把模型预测的“数值”还原成真实的，以便计算有物理意义的误差。
    if opt.normalize == 'log':
        # 还原到 x / mean_data 尺度
        gt_t_reconstructed = torch.exp(gt_t * opt.var_log_data + opt.mean_log_data)
        t_sample_reconstructed = torch.exp(t_sample * opt.var_log_data + opt.mean_log_data)

        # 还原到原始 x 尺度
        gt_t = gt_t_reconstructed * opt.mean_data
        t_sample = t_sample_reconstructed * opt.mean_data

    elif opt.normalize == 'normal':
        # 如果只是简单地除以均值归一化，则直接乘回去
        gt_t = gt_t * opt.mean_data
        t_sample = t_sample * opt.mean_data

    # 准备 Mask
    non_pad_mask = get_non_pad_mask(event_type)  # (B, L, 1)
    valid_mask = non_pad_mask[:, 1:].squeeze(2)  # (B, L-1)

    # 计算论文指标

    # 定义 SMURF 论文使用的 准备评估分位数 列表 [0.5, 0.55, ..., 0.95]
    # 用于计算 Calibration Score (CS)
    target_quantiles = torch.arange(0.5, 0.96, 0.05, device=gt_t.device)  # [0.50, 0.55, ..., 0.95]

    # 计算样本的分位数: (n_quantiles, B, L-1)
    # t_sample: (B, L-1, N) -> quantile dim is -1
    t_pred_quantiles = torch.quantile(t_sample, target_quantiles, dim=-1)

    # A. 计算覆盖率 (Hits)
    # 论文定义区间为 [0, t_quantile] [cite: 226]
    # gt_t: (B, L-1) -> (1, B, L-1)
    # 检查真实值是否落在分位数预测值之内
    hits = (gt_t.unsqueeze(0) <= t_pred_quantiles) * valid_mask.unsqueeze(0)
    # hits shape: (n_quantiles, B, L-1)

    # 按 Batch 求和，后面在 main.py 里累加所有 batch 再除以总数
    batch_hit_counts = hits.sum(dim=(1, 2))  # (n_quantiles,)

    # 计算区间长度
    # SMURF 定义区间为 [0, t_median]，所以长度就是 t_median 本身
    # 0.5 对应 target_quantiles 的第 0 个索引
    t_median = t_pred_quantiles[0]  # (B, L-1)
    batch_il_sum = (t_median * valid_mask).sum().item()

    # 计算指标 C: CRPS (连续排名概率分数)
    num_samples = t_sample.size(-1)
    # E|X - y|
    # 计算所有样本 t_sample 与真实值 gt_t 的平均绝对误差
    term1 = torch.abs(t_sample - gt_t.unsqueeze(-1)).mean(dim=-1)
    # E|X - X'|
    # 计算样本内部的差异（多样性惩罚）
    t_sample_perm = t_sample[:, :, torch.randperm(num_samples)]
    term2 = torch.abs(t_sample - t_sample_perm).mean(dim=-1)
    # CRPS 公式: 期望误差 - 0.5 * 期望内部差异
    crps_map = term1 - 0.5 * term2
    # 累加有效位置的 CRPS
    batch_crps_sum = (crps_map * valid_mask).sum().item()

    # 计算类型预测准确率
    truth = event_type[:, 1:] - 1
    # 确保 type_sample 是 0-based
    batch_correct_type = (type_sample.eq(truth) * valid_mask).sum().item()

    # 统计总数
    batch_total_events = valid_mask.sum().item()

    return {
        'hit_counts': batch_hit_counts,  # Tensor (n_quantiles,)
        'il_sum': batch_il_sum,  # Float
        'crps_sum': batch_crps_sum,  # Float
        'correct_type': batch_correct_type,  # Float
        'total_events': batch_total_events  # Int
    }
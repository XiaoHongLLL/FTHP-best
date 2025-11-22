#!/bin/bash

# ==============================================
#      Flow Matching TPP - Advanced Version
#      (Type-Conditioned Flow + GMM Head)
# ==============================================

# 1. 【核心】切换到项目根目录
# 你的脚本在 scripts/so/，必须跳两级回到根目录才能找到 main.py
cd ../..
echo "工作目录已切换至: $(pwd)"

# 2. 基础配置
device=0                    # 指定显卡 ID
data=./data/data_so/fold1/  # 数据路径
normalize=log               # 进阶版强烈建议使用 log 归一化

# 3. 模型参数 (SOTA 配置)
d_model=64                  # 维度不需要太大，64足够处理 StackOverflow
d_inner_hid=128             # MLP 隐层维度
n_head=4
n_layers=4
d_k=16
d_v=16
dropout=0.1

# 4. 训练参数
batch_size=16               # 显存充足(11G)可以开到 32 加速
lr=1e-3                     # 如果出现 NaN，请改为 2e-4
epoch=100                   # 进阶版收敛稍微慢一点，建议多跑几轮
loss_lambda=1.0             # 平衡 GMM 分类损失和 Flow 生成损失

# 5. Flow Matching 参数
fm_sigma=0.1
solver_method=euler         # 训练/评估用 Euler 最快
solver_step_size=0.05       # 20步采样
n_samples=50                # 评估采样路径数

# 6. 评估与保存
eval_epoch=5                # 每5轮做一次生成评估
eval_quantile_step=0.1
# 保存路径 (区分于基线模型)
save_path=./checkpoints/so/model_advanced.pth

# --- 自动创建目录 ---
mkdir -p ./checkpoints/so/
mkdir -p ./results/so/

# --- 运行命令 ---
echo "开始训练进阶版模型..."
CUDA_VISIBLE_DEVICES=$device python main.py \
-data $data \
-normalize $normalize \
-d_model $d_model \
-d_inner_hid $d_inner_hid \
-n_head $n_head \
-n_layers $n_layers \
-d_k $d_k \
-d_v $d_v \
-dropout $dropout \
-batch_size $batch_size \
-epoch $epoch \
-lr $lr \
-loss_lambda $loss_lambda \
-fm_sigma $fm_sigma \
-solver_method $solver_method \
-solver_step_size $solver_step_size \
-n_samples $n_samples \
-eval_epoch $eval_epoch \
-eval_quantile_step $eval_quantile_step \
-save_path $save_path \
-seed 2024
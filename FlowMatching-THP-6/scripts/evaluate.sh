#!/bin/bash

# --- 1. 配置您的路径 ---
# (假设此脚本在 scripts/ 目录中)
cd "$(dirname "$0")/.."

# (必填) 设置您的数据集所在的文件夹路径
# (FTHP_so.sh 使用的是 fold1)
DATA_DIR="./data/data_so/fold1/" #

# (必填) 设置您要加载的预训练模型文件的路径
MODEL_PATH="./checkpoints/so/so_fthp_model_best_log_lambda_1.pth"

# --- 2. 配置模型超参数 ---
# (!!重要!!)
# 参数必须与 FTHP_so.sh 训练时一致
#
D_MODEL=512
N_HEAD=4
N_LAYERS=4
D_INNER_HID=1024
D_K=512
D_V=512
D_LATENT=16
NORMALIZE_METHOD="log"
LOSS_LAMBDA=1
BATCH=4


# --- 3. 运行评估脚本 ---

echo "========================================================"
echo "开始采样 (仅评估模式)..."
echo "加载模型: $MODEL_PATH"
echo "使用数据: $DATA_DIR"
echo "========================================================"

python main.py \
    -data $DATA_DIR \
    -just_eval \
    -load_path_name $MODEL_PATH \
    -normalize $NORMALIZE_METHOD \
    -loss_lambda $LOSS_LAMBDA \
    -batch $BATCH \
    -d_model $D_MODEL \
    -n_head $N_HEAD \
    -n_layers $N_LAYERS \
    -d_inner_hid $D_INNER_HID \
    -d_k $D_K \
    -d_v $D_V \
    -d_latent $D_LATENT \
    -dropout 0.1 \
    -d_rnn 64 \
    -fm_sigma 0.1 \
    -solver_method 'euler' \
    -solver_step_size 0.01 \
    -n_samples 100 \
    -seed 2023 \
    -optimizer 'adam' \
    -scheduler 'reduce' \
    -lr 1e-4 \
    -epoch 60 \
    -eval_epoch 61

echo "========================================================"
echo "评估完成."
echo "========================================================"
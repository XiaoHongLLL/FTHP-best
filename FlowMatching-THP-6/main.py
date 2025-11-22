import argparse
import numpy as np
import pickle
import time
import torch
import torch.optim as optim
from tqdm import tqdm
import os

import transformer.Constants as Constants
import Utils
from preprocess.Dataset import get_dataloader
from transformer.Layers import get_non_pad_mask
from transformer.Models import FlowMatchingTHP
from flow_matching.solver import ODESolver


def prepare_dataloader(opt):
    #负责读取原始数据文件，计算统计量，并打包成 DataLoader。
    def load_data(name, dict_name):
        with open(name, 'rb') as f:
            data = pickle.load(f, encoding='latin-1')
            num_types = data['dim_process'] # 获取事件类型的总数
            data = data[dict_name]          # 获取具体的数据列表
            return data, int(num_types)

    print('[Info] Loading data...')
    # 加载训练集、验证集、测试集
    train_data, num_types = load_data(opt.data + 'train.pkl', 'train')
    dev_data, _ = load_data(opt.data + 'dev.pkl', 'dev')
    test_data, _ = load_data(opt.data + 'test.pkl', 'test')

    # --- 计算统计量 (用于 Dataset.py 内部归一化) ---
    # 这一步很关键！虽然 Dataset 内部会做归一化，但主程序必须知道归一化的参数（均值、方差），
    # 以便后面把模型的预测结果还原回真实时间。
    time_flat = []
    for i in train_data:
        # 把所有大于0的时间间隔收集起来，展平
        time_flat += [elem['time_since_last_event'] for elem in i if elem['time_since_last_event'] > 0]
    time_flat = np.array(time_flat)

    opt.mean_data = time_flat.mean()  # 计算原始均值

    if opt.normalize == 'log':
        # 如果使用对数归一化：先除以均值，再取对数，再算对数后的均值和标准差
        time_flat_div = time_flat / opt.mean_data
        log_time = np.log(time_flat_div + 1e-9)
        opt.mean_log_data = log_time.mean()
        opt.var_log_data = log_time.std()
        print(f'[Info] Log Stats: Mean={opt.mean_log_data:.4f}, Std={opt.var_log_data:.4f}')

    # 获取 DataLoader
    # 这里调用 Dataset.py 里的 get_dataloader，把原始数据打包成 Batch
    opt.max_len = 0
    trainloader = get_dataloader(train_data, opt, shuffle=True, split='train')
    devloader = get_dataloader(dev_data, opt, shuffle=False, split='dev')
    testloader = get_dataloader(test_data, opt, shuffle=False, split='test')

    return trainloader, devloader, testloader, num_types


def train_epoch(model, training_data, optimizer, opt):
    # 训练一轮
    model.train() # 开启训练模式（启用 Dropout 等）
    # 初始化累加器，用于记录总损失
    total_loss = 0
    total_fm = 0
    total_type = 0
    total_events = 0

    # 遍历每一个 Batch (使用 tqdm 显示进度条)
    for batch in tqdm(training_data, mininterval=2, desc='  - (Training)   ', leave=False):
        # 将数据移动到 GPU 上
        # 注意：time_gap_norm 已经是归一化过的数据
        event_time, time_gap_norm, event_type = map(lambda x: x.to(opt.device), batch)

        optimizer.zero_grad() # 清空上一步的梯度

        # 1. 前向传播 (Forward)
        # 模型接收输入，输出预测结果 prediction
        enc_out, prediction = model(event_type, event_time, time_gap_norm)

        # 2. 计算损失 (Loss)
        # 调用模型的 compute_loss_diagnostic 函数，对比预测和真实值
        loss, fm_val, type_val = model.compute_loss_diagnostic(prediction, event_type)

        # 3. 反向传播 (Backward)
        loss.backward()

        # 【关键修正】：梯度裁剪
        # 防止 Flow Matching 训练时因为偶尔的极大误差导致梯度爆炸，模型崩溃
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 4. 更新参数
        optimizer.step()

        # 5. 统计数据
        # 计算这个 batch 有多少个有效事件 (排除 Padding)
        num_event = (event_type[:, 1:] != Constants.PAD).sum().item()
        total_loss += loss.item() * num_event
        total_fm += fm_val * num_event
        total_type += type_val * num_event
        total_events += num_event

    # 返回平均损失
    return total_loss / total_events, total_fm / total_events, total_type / total_events


def eval_epoch(model, validation_data, eval_generation, opt):
    #评估流程
    model.eval()

    # --- Part 1: Loss Calculation (保持不变) ---
    if not eval_generation:
        total_loss = 0
        total_correct = 0
        total_events = 0
        with torch.no_grad():
            for batch in validation_data:
                event_time, time_gap_norm, event_type = map(lambda x: x.to(opt.device), batch)
                _, prediction = model(event_type, event_time, time_gap_norm)
                loss, _, _ = model.compute_loss_diagnostic(prediction, event_type)
                pred_type = prediction['type_logits'].argmax(dim=-1)
                truth = event_type[:, 1:] - 1
                mask = (truth != -1)
                correct = (pred_type[mask] == truth[mask]).sum().item()
                num_event = mask.sum().item()
                total_loss += loss.item() * num_event
                total_correct += correct
                total_events += num_event
        return total_loss / total_events if total_events > 0 else 0, total_correct / total_events if total_events > 0 else 0

    # --- Part 2: SMURF Evaluation (修改这里) ---
    else:
        # ... (Solver 定义保持不变) ...
        class VelocityWrapper:
            def __init__(self, v_field, c_cond):
                self.v_field = v_field
                self.c_cond = c_cond

            def __call__(self, t, x):
                t_tensor = t * torch.ones_like(x)
                return self.v_field(x, t_tensor, self.c_cond)

        solver = ODESolver(None)

        # 累加器初始化
        # SMURF 使用 10 个分位数: 0.5, 0.55, ..., 0.95
        n_quantiles = 10
        total_hits = torch.zeros(n_quantiles, device=opt.device)

        total_il = 0
        total_crps = 0
        total_acc = 0
        total_events = 0

        with torch.no_grad():
            for batch in tqdm(validation_data, desc='  - (Sampling)   ', leave=False):
                event_time, time_gap_norm, event_type = map(lambda x: x.to(opt.device), batch)

                # ... (编码和采样过程保持不变，复制你之前的代码) ...
                # 1. Encode History
                non_pad_mask = get_non_pad_mask(event_type)
                enc_output = model.encoder(event_type, event_time, non_pad_mask)
                c = enc_output[:, :-1, :]

                B, L, D = c.shape
                N = opt.n_samples

                # 2. Predict Types
                type_logits = model.type_predictor(c)
                pred_types = type_logits.argmax(dim=-1)

                # 3. Prepare Flow Condition
                pred_types_input = pred_types + 1
                pred_type_emb = model.encoder.event_type_emb(pred_types_input)
                c_cond = model.type_fusion(torch.cat([c, pred_type_emb], dim=-1))

                # 4. Sample Times
                c_cond_expanded = c_cond.repeat_interleave(N, dim=0)
                x0 = torch.randn(B * N, L, 1, device=opt.device)

                wrapper = VelocityWrapper(model.v_field, c_cond_expanded)
                solver.velocity_model = wrapper

                x1_norm = solver.sample(
                    x0,
                    torch.tensor([0.0, 1.0]),
                    step_size=opt.solver_step_size,
                    method=opt.solver_method
                )

                t_sample_norm = x1_norm.view(B, N, L).squeeze(-1).permute(0, 2, 1)

                # --- 调用新的 Evaluate ---
                metrics = Utils.evaluate_samples(
                    t_sample_norm,
                    time_gap_norm,
                    pred_types,
                    event_type,
                    opt
                )

                # 累加指标
                if metrics['total_events'] > 0:
                    total_hits += metrics['hit_counts']
                    total_il += metrics['il_sum']
                    total_crps += metrics['crps_sum']
                    total_acc += metrics['correct_type']
                    total_events += metrics['total_events']

        if total_events == 0: return {}

        # --- 最终计算 SMURF 指标 ---

        # 1. Accuracy & CRPS
        final_acc = total_acc / total_events
        final_crps = total_crps / total_events

        # 2. Interval Length (at 0.5)
        final_il = total_il / total_events

        # 3. Calibration Score (CS)
        # 计算每个 quantile 的实际覆盖率
        actual_coverage = total_hits / total_events
        target_coverage = torch.arange(0.5, 0.96, 0.05, device=opt.device)

        # RMSE between actual and target coverage
        mse = ((actual_coverage - target_coverage) ** 2).mean()
        final_cs = torch.sqrt(mse).item()

        # 4. Coverage Error (CER) at 0.5 [cite: 237]
        # 0.5 对应索引 0
        cov_05 = actual_coverage[0].item()
        final_cer = abs(cov_05 - 0.5)

        print(
            f'  - (Test) Acc: {final_acc:.4f} | CRPS: {final_crps:.4f} | CS: {final_cs:.4f} | CER: {final_cer:.4f} | IL: {final_il:.4f}')

        return {
            'acc': final_acc,
            'crps': final_crps,
            'cs': final_cs,
            'cer': final_cer,
            'il': final_il
        }

def main():
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('-data', required=True)
    parser.add_argument('-normalize', type=str, default='log', choices=['normal', 'log'])

    # Model
    parser.add_argument('-d_model', type=int, default=64)
    parser.add_argument('-d_inner_hid', type=int, default=128)
    parser.add_argument('-n_head', type=int, default=4)
    parser.add_argument('-n_layers', type=int, default=4)
    parser.add_argument('-dropout', type=float, default=0.1)
    parser.add_argument('-d_k', type=int, default=16)
    parser.add_argument('-d_v', type=int, default=16)

    # Flow Matching
    parser.add_argument('-fm_sigma', type=float, default=0.1)
    parser.add_argument('-solver_method', type=str, default='euler')
    parser.add_argument('-solver_step_size', type=float, default=0.05)
    parser.add_argument('-n_samples', type=int, default=50, help='ODE sampling count')

    # Training
    parser.add_argument('-batch_size', type=int, default=16)
    parser.add_argument('-epoch', type=int, default=50)
    parser.add_argument('-lr', type=float, default=1e-3)
    parser.add_argument('-loss_lambda', type=float, default=1.0, help='Weight for Type Loss')
    parser.add_argument('-eval_epoch', type=int, default=5)  # 每5轮做一次生成评估(慢)

    # Eval
    parser.add_argument('-save_path', default='./checkpoint.pth')
    parser.add_argument('-eval_quantile_step', type=float, default=0.1)
    parser.add_argument('-seed', type=int, default=2023)

    opt = parser.parse_args()
    opt.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Seed
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    # Quantiles
    opt.eval_quantile = torch.arange(opt.eval_quantile_step, 1.0, opt.eval_quantile_step, device=opt.device)

    # Load Data & Model
    trainloader, devloader, testloader, num_types = prepare_dataloader(opt)

    model = FlowMatchingTHP(num_types, opt)

    # Inject Stats to Model (用于 Denormalize)
    model.mean_log_data = getattr(opt, 'mean_log_data', 0)
    model.var_log_data = getattr(opt, 'var_log_data', 1)
    model.mean_data = getattr(opt, 'mean_data', 1)

    model.to(opt.device)

    print(f'[Info] Model Parameters: {sum(p.numel() for p in model.parameters())}')

    optimizer = optim.Adam(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    best_loss = float('inf')

    for epoch in range(1, opt.epoch + 1):
        print(f'[ Epoch {epoch} ]')

        # Train
        t_loss, t_fm, t_type = train_epoch(model, trainloader, optimizer, opt)
        print(f'  - (Train) Loss: {t_loss:.4f} | FM: {t_fm:.4f} | Type: {t_type:.4f}')

        # Validation (Loss Only)
        v_loss, v_acc = eval_epoch(model, devloader, False, opt)
        print(f'  - (Valid) Loss: {v_loss:.4f} | Acc: {v_acc:.4f}')

        if v_loss < best_loss:
            best_loss = v_loss
            torch.save(model.state_dict(), opt.save_path)
            print('    -> Best Model Saved!')

        # Generation Eval (Slow, run periodically)
        if epoch % opt.eval_epoch == 0:
            eval_epoch(model, testloader, True, opt)

        scheduler.step()


if __name__ == '__main__':
    main()
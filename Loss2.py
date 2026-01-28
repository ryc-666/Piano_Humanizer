import torch
import torch.nn as nn
import torch.nn.functional as F


class StableUpenTranslationLoss(nn.Module):
    """
    StableUpenTranslationLoss (v5.0 Adapted)

    适配架构: v5.0 Dynamics-First (Residual Prediction)
    保留特性: 时序平滑约束、权重动态平衡
    """

    def __init__(self,
                 ignore_index=-1,
                 lambda_time=0.5,
                 lambda_vel=1.0,  # 提高力度权重的默认值，因为这是核心任务
                 lambda_smooth=0.1,
                 smooth_threshold=5.0):
        super().__init__()

        # --- 1. 回归损失函数 ---
        # 使用 SmoothL1Loss 对异常值更鲁棒，适合预测 Delta
        self.reg_criterion = nn.SmoothL1Loss(reduction='none')

        # 如果需要更强烈的均方误差惩罚，也可以用 MSELoss
        # self.mse_criterion = nn.MSELoss(reduction='none')

        # --- 2. Loss 权重 ---
        self.w_time = lambda_time
        self.w_vel = lambda_vel
        self.w_smooth = lambda_smooth

        # --- 3. 策略参数 ---
        self.smooth_threshold = smooth_threshold

    def forward(self, model_outputs, batch_data):
        """
        Args:
            model_outputs: 来自 model.py v5.0 的输出
                { 'vel_delta', 'timing_offset', 'arp_gate' }
            batch_data: 来自 dataset.py 的数据
                { 'velocity_in', 'target_vel', ... }
        """

        # =========================
        # 1. 数据解包与归一化
        # =========================
        # 模型输出
        pred_delta = model_outputs.get('vel_delta', None)  # [B, S, 1]
        pred_timing = model_outputs.get('timing_offset', None)  # [B, S, 1]

        # 真实标签
        # 注意：必须转为 float 并归一化到 0-1 之间，否则 loss 会很大
        target_vel = batch_data['target_vel'].float().unsqueeze(-1) / 127.0
        input_vel = batch_data['velocity_in'].float().unsqueeze(-1) / 127.0

        # 时差标签 (如果有的话，没有则忽略)
        target_dt = batch_data.get('target_dt', None)

        # 有效 mask (去除 padding)
        # 假设 target_vel 为 -1 或 0 是 padding，根据你的 dataset 调整
        valid_mask = (batch_data['target_vel'] > 0).float().unsqueeze(-1)

        total_loss = torch.tensor(0.0, device=target_vel.device)

        # =========================
        # 2. Velocity Residual Loss (力度残差损失)
        # =========================
        loss_vel = torch.tensor(0.0, device=target_vel.device)

        if pred_delta is not None:
            # [核心逻辑] v5.0: 预测力度 = 机械输入 + 修正量
            pred_final_vel = input_vel + pred_delta

            # 计算预测值与真实值的差异
            raw_vel_loss = self.reg_criterion(pred_final_vel, target_vel)

            # 只计算有效区域的 loss
            loss_vel = (raw_vel_loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)

            total_loss = total_loss + self.w_vel * loss_vel

        # =========================
        # 3. Timing Loss (微时差损失) - 保留原逻辑
        # =========================
        loss_time = torch.tensor(0.0, device=target_vel.device)

        if pred_timing is not None and target_dt is not None:
            target_dt = target_dt.float().unsqueeze(-1)
            # 简单的数值截断防止爆炸
            pred_t_clamped = torch.clamp(pred_timing, -1000, 1000)

            raw_time_loss = self.reg_criterion(pred_t_clamped, target_dt)
            loss_time = (raw_time_loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)

            total_loss = total_loss + self.w_time * loss_time

        # =========================
        # 4. 平滑性约束 (针对时差 jitter) - 保留原逻辑
        # =========================
        loss_smooth = torch.tensor(0.0, device=target_vel.device)

        if pred_timing is not None:
            # 计算相邻音符的时差变化量
            delta_t = pred_timing[:, 1:] - pred_timing[:, :-1]
            smooth_error = delta_t.abs()

            # Gated: 只有当突变超过阈值时才惩罚 (C同学的巧妙设计)
            # 注意：这里需要根据 timing 的量级调整 threshold，假设 timing 是 ms
            # 如果 timing 是归一化的，threshold 也要很小
            gated_error = F.relu(smooth_error - (self.smooth_threshold / 1000.0))  # 假设归一化了

            mask_s = valid_mask[:, 1:] * valid_mask[:, :-1]
            loss_smooth = (gated_error * mask_s).sum() / (mask_s.sum() + 1e-8)

            total_loss = total_loss + self.w_smooth * loss_smooth

        # =========================
        # 5. 输出 metrics (移除 loss_token)
        # =========================
        metrics = {
            "loss_total": total_loss.item(),
            "loss_vel": loss_vel.item(),  # 现在的重点
            "loss_time": loss_time.item(),
            "loss_smooth": loss_smooth.item()
        }

        return total_loss, metrics
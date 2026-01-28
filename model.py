import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==========================================
# 1. 基础组件：多尺度感知 (保持不变，够用)
# ==========================================
class MultiScaleConvBlock(nn.Module):
    def __init__(self, d_model, dropout=0.2):
        super().__init__()
        self.conv_local = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.conv_phrase = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.conv_long = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        x_in = x.permute(0, 2, 1)
        c1 = F.gelu(self.conv_local(x_in))
        c2 = F.gelu(self.conv_phrase(x_in))
        c3 = F.gelu(self.conv_long(x_in))
        combined = c1 + c2 + c3
        out = combined.permute(0, 2, 1)
        out = self.proj(out)
        return self.norm(x + self.dropout(out))


# ==========================================
# 2. 核心组件：动态感知嵌入 (重大升级)
# ==========================================
class DynamicsAwareEmbedding(nn.Module):
    """
    [v5.0 Upgrade]
    1. 连续化力度输入 (Continuous Velocity)
    2. 力度遮挡机制 (Velocity Dropout)
    """

    def __init__(self, d_model=256, dropout=0.2):
        super().__init__()
        # --- 离散特征 ---
        self.pitch_emb = nn.Embedding(136, d_model)
        self.pos_emb = nn.Embedding(32, d_model)
        self.pedal_emb = nn.Embedding(2, d_model)
        self.chroma_emb = nn.Embedding(12, d_model)

        # --- [关键修改] 连续特征 ---
        # 不再使用 Embedding(128)，而是使用 Linear 投影，保持数值连续性
        self.vel_proj = nn.Linear(1, d_model)
        self.density_proj = nn.Linear(1, d_model)
        self.pitch_scalar_proj = nn.Linear(1, d_model)

        # --- [关键修改] 输入遮挡层 ---
        # 专门针对 velocity_in 的 dropout，防止模型过度依赖输入力度
        self.vel_input_dropout = nn.Dropout(0.5)  # 50% 概率扔掉力度输入

        # --- 门控融合 ---
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 7, d_model),
            nn.Sigmoid()
        )
        self.fusion_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict):
        # 1. 基础 Embedding
        e_pitch = self.pitch_emb(x_dict['pitch'])
        e_pos = self.pos_emb(x_dict['metric_pos'])
        e_pedal = self.pedal_emb(x_dict['pedal'])

        # 2. 连续特征处理
        # (A) Velocity: 先归一化到 0-1
        vel_float = x_dict['velocity_in'].float().unsqueeze(-1) / 127.0
        # (B) [核心策略] 训练时随机将力度置为 0
        # 这样模型必须学会通过 Pitch 和 Position 猜力度
        vel_float = self.vel_input_dropout(vel_float)
        e_vel = self.vel_proj(vel_float)

        # (C) Density & Pitch Scalar
        e_dens = self.density_proj(x_dict['chord_density'])
        pitch_scalar = x_dict['pitch'].float().unsqueeze(-1) / 127.0
        e_scalar = self.pitch_scalar_proj(pitch_scalar)

        # (D) Chroma
        chroma_idx = x_dict['pitch'] % 12
        e_chroma = self.chroma_emb(chroma_idx)

        # 3. 门控融合
        cat_features = torch.cat([e_pitch, e_vel, e_pos, e_pedal, e_dens, e_chroma, e_scalar], dim=-1)
        gates = self.gate_net(cat_features)
        summed = e_pitch + e_vel + e_pos + e_pedal + e_dens + e_chroma + e_scalar
        out = self.fusion_proj(summed * gates)

        return self.dropout(self.norm(out))


# ==========================================
# 3. 主模型：残差预测架构
# ==========================================
class PianoHumanizer(nn.Module):
    """
    v5.0 Dynamics-First Edition
    预测目标改为 Residual (Delta)，而非 Absolute Value
    """

    def __init__(self, d_model=256, n_layers=6, n_heads=8, dropout=0.2):
        super().__init__()

        self.embedding = DynamicsAwareEmbedding(d_model, dropout=dropout)
        self.frontend_cnn = MultiScaleConvBlock(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # --- 输出头改造 ---
        # 1. Delta Head: 预测力度变化量 (-64 到 +64)
        # 相比直接预测 0-127，预测 delta 更容易学到细微变化
        self.vel_delta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)
        )

        # 2. Timing Head (保持不变)
        self.timing_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

        # 3. Arpeggio Gate (针对琶音的轻量级修复)
        # 预测这个音是否属于需要被"琶音化"的段落
        self.arp_gate_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x_dict, src_mask=None):
        x = self.embedding(x_dict)
        x = self.frontend_cnn(x)
        x = self.transformer(x, src_key_padding_mask=src_mask)

        # 输出字典
        return {
            # 输出的是 Delta (变化量)，后续算 Loss 时要和 Input Vel 相加
            'vel_delta': self.vel_delta_head(x),  # [B, S, 1]
            'timing_offset': self.timing_head(x),  # [B, S, 1]
            'arp_gate': self.arp_gate_head(x)  # [B, S, 1] (0-1)
        }
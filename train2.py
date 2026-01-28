import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time
from tqdm import tqdm
import torch.nn.functional as F

# 导入模块
try:
    from model import PianoHumanizer
except ImportError:
    print("❌ ImportError: 找不到 'model.py' 或 'PianoHumanizer'。")
    exit(1)

from dataset import PianoDataset

try:
    from Loss2 import StableUpenTranslationLoss
except ImportError:
    print("❌ ImportError: 找不到 'Loss2.py'。")
    exit(1)


# ==============================================================================
# 训练流程
# ==============================================================================
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch_idx):
    model.train()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc=f"Training Epoch {epoch_idx}")

    for batch_idx, batch in enumerate(pbar):
        inputs = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()

        # v5.0 模型输出
        outputs = model(inputs)

        # 计算 Loss
        loss, metrics = criterion(outputs, inputs)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()

        # 更新进度条 (移除了 token loss)
        pbar.set_postfix({
            'L': f"{loss.item():.4f}",
            'Vel': f"{metrics['loss_vel']:.4f}",
            'Time': f"{metrics['loss_time']:.4f}"
        })

    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(inputs)
            loss, _ = criterion(outputs, inputs)
            val_loss += loss.item()
    return val_loss / len(dataloader)


# ==============================================================================
# 主程序
# ==============================================================================
def main():
    CONFIG = {
        'batch_size': 16,
        'learning_rate': 1e-4,
        'epochs': 50,
        'd_model': 256,
        'n_layers': 6,
        'n_heads': 8,  # v5.0 建议 8 heads
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'checkpoint_dir': 'checkpoints',
        'train_mech': 'data/mechanical_train.upen',
        'train_art': 'data/artistic_train.upen',
        'val_mech': 'data/mechanical_validation.upen',
        'val_art': 'data/artistic_validation.upen'
    }

    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)

    print("Dataset loading...")
    try:
        # ✅ 关键修改 1：训练集开启 augment=True
        train_dataset = PianoDataset(
            CONFIG['train_mech'],
            CONFIG['train_art'],
            seq_len=64,
            stride=16,
            augment=True  # <--- 开启数据增强 (移调/噪声)
        )
        # 验证集保持原样
        val_dataset = PianoDataset(
            CONFIG['val_mech'],
            CONFIG['val_art'],
            seq_len=64,
            stride=64,
            augment=False
        )
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    print(f"🎹 Initializing PianoHumanizer v5.0...")
    # ✅ 关键修改 2：设置 dropout=0.2 (或更高) 抗过拟合
    model = PianoHumanizer(
        d_model=CONFIG['d_model'],
        n_layers=CONFIG['n_layers'],
        n_heads=CONFIG['n_heads'],
        dropout=0.2
    ).to(CONFIG['device'])

    # --- 损失函数 ---
    criterion = StableUpenTranslationLoss(
        lambda_vel=1.0,  # 力度现在是回归任务，权重建议设为 1.0
        lambda_time=0.5,
        lambda_smooth=0.1
    ).to(CONFIG['device'])

    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-2)  # 增加 weight_decay

    best_val_loss = float('inf')

    for epoch in range(1, CONFIG['epochs'] + 1):
        print(f"\n{'=' * 20} Epoch {epoch}/{CONFIG['epochs']} {'=' * 20}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'], epoch)
        print(f"📉 Train Loss: {train_loss:.4f}")

        val_loss = validate(model, val_loader, criterion, CONFIG['device'])
        print(f"🔍 Val Loss: {val_loss:.4f}")

        # 保存策略
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth'))
            print("💾 Best Model Saved!")

    print("\n🎉 Training Complete!")


if __name__ == '__main__':
    main()
import torch
from torch.utils.data import Dataset
from data_parser import PianoStreamParser, load_upen_file


class PianoDataset(Dataset):
    """
    [Phase 2 标准数据工厂]
    职责：
    1. 读取 A 同学交付的二进制 .upen 文件
    2. 使用 Parser 将 Token 流翻译为结构化事件
    3. 将事件转换为 PyTorch Tensor 供 C 同学训练使用
    """

    # 【修改点 1】：在 __init__ 中增加 stride 参数，默认值设为 16 (或其他合理值)
    def __init__(self, mech_path, art_path, seq_len=64, stride=1,augment=False):
        """
        :param mech_path: 机械化输入文件路径 (Input)
        :param art_path: 艺术家标签文件路径 (Target)
        :param seq_len: 训练时的切片长度 (Context Window)
        :param stride: 滑动窗口步长 (关键参数：控制采样密度，防止过拟合)
        :param augment: 是否开启数据增强 (新增参数)
        """
        self.seq_len = seq_len
        self.stride = stride  # <--- 保存步长参数
        self.augment = augment
        self.parser = PianoStreamParser()

        # 1. 加载二进制文件 (利用 data_parser.py 里的工具)
        print(f"🏭 [Dataset] 正在加载输入数据: {mech_path} ...")
        mech_tokens = load_upen_file(mech_path)

        print(f"🏭 [Dataset] 正在加载目标数据: {art_path} ...")
        art_tokens = load_upen_file(art_path)

        # 2. 解析为事件流 (Event Stream)
        print("🔧 [Dataset] 正在解析机械化数据...")
        self.mech_events = self.parser.parse_token_stream(mech_tokens)
        print(f"👉 Mech Events 原始数量: {len(self.mech_events)}")

        print("🔧 [Dataset] 正在解析艺术家数据...")
        self.art_events = self.parser.parse_token_stream(art_tokens)
        print(f"👉 Art Events 原始数量: {len(self.art_events)}")

        # 3. 严格对齐 (Alignment Check)
        min_len = min(len(self.mech_events), len(self.art_events))

        if len(self.mech_events) != len(self.art_events):
            print(f"⚠️ [警告] 数据长度不一致! Mech: {len(self.mech_events)}, Art: {len(self.art_events)}")
            print(f"✂️ [自动处理] 将截断至较短的长度: {min_len}")

        self.mech_events = self.mech_events[:min_len]
        self.art_events = self.art_events[:min_len]

        print(f"📊 [Dataset] 对齐后事件流总长度: {len(self.mech_events)}")
        print(f"✅ [Dataset] 就绪! 步长: {self.stride}, 有效样本总数: {len(self)}")

    def __len__(self):
        # 【修改点 2】：计算总长度时除以 stride
        # 原逻辑：return max(0, len(self.mech_events) - self.seq_len)
        total_len = len(self.mech_events)
        if total_len <= self.seq_len:
            return 0
        # 公式：(总长 - 窗口大小) // 步长 + 1
        return (total_len - self.seq_len) // self.stride + 1

    def __getitem__(self, idx):
        # 【修改点 3】：计算起始索引时乘以 stride
        # 原逻辑：w_mech = self.mech_events[idx : idx + self.seq_len]

        start_idx = idx * self.stride  # <--- 真实的起始位置

        # 1. 滑动窗口切片
        w_mech = self.mech_events[start_idx: start_idx + self.seq_len]
        w_art = self.art_events[start_idx: start_idx + self.seq_len]

        # 2. 转换为 Tensor
        batch = {
            'pitch': torch.tensor([e['pitch'] for e in w_mech], dtype=torch.long),
            'velocity_in': torch.tensor([e['velocity'] for e in w_mech], dtype=torch.long),
            'metric_pos': torch.tensor([e['metric_pos'] for e in w_mech], dtype=torch.long),
            'pedal': torch.tensor([e['pedal_state'] for e in w_mech], dtype=torch.long),
            # float 并增加一个维度 [Seq, 1]
            'chord_density': torch.tensor([e['chord_density'] for e in w_mech], dtype=torch.float).unsqueeze(-1),
            'target_vel': torch.tensor([e['velocity'] for e in w_art], dtype=torch.long)
        }

        return batch
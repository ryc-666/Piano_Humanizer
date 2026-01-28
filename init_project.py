import os

# ==========================================
# 1. 核心配置文件 (已冻结，勿改)
# ==========================================
CODE_CONFIG = """
class CPMEConfig:
    \"\"\"
    [Phase 2 Final] Unified MIDI Token Encoding Configuration
    协议核心：Token 135 = MELODY_NOTE_ON
    \"\"\"
    # --- Token ID 定义 ---
    SOE = 128
    EOE = 129
    DELTA_TIME = 130
    NOTE_ON = 131        # 伴奏音符 (Accompaniment)
    NOTE_OFF = 132
    DAMPER_PEDAL = 133
    TEMPO = 134
    MELODY_NOTE_ON = 135 # 主旋律音符 (Main Melody) - 关键特征

    # --- 数据范围 ---
    VOCAB_SIZE = 136     # 0-135
    HEADER_LEN = 9       # SOE + PPQ(2) + TEMPO(6)
    
    # --- 辅助函数 ---
    @staticmethod
    def decode_14bit(high, low):
        return (high << 7) | low

    @staticmethod
    def decode_24bit_tempo(tokens):
        b1 = (tokens[0] << 7) | tokens[1]
        b2 = (tokens[2] << 7) | tokens[3]
        b3 = (tokens[4] << 7) | tokens[5]
        return (b1 << 16) | (b2 << 8) | b3
"""

# ==========================================
# 2. 数据解析器 (已适配二进制 & Token 135)
# ==========================================
CODE_PARSER = """
import struct
import os
from config import CPMEConfig

def load_upen_file(file_path):
    \"\"\"读取 A 同学交付的二进制 .upen 文件\"\"\"
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件未找到: {file_path}")

    with open(file_path, 'rb') as f:
        if f.read(4) != b'UPEN':
            raise ValueError("文件头错误，非 UPEN 格式")
        version = struct.unpack('<B', f.read(1))[0]
        token_count = struct.unpack('<I', f.read(4))[0]
        tokens = list(f.read(token_count))
        return tokens

class PianoStreamParser:
    \"\"\"将 Token 流翻译为结构化事件\"\"\"
    def __init__(self):
        self.reset()

    def reset(self):
        self.current_time = 0
        self.active_notes = set()
        self.pedal_state = 0
        self.events = []

    def parse_token_stream(self, tokens):
        self.reset()
        length = len(tokens)
        i = 0
        
        # 跳过 Header
        if length > 0 and tokens[0] == CPMEConfig.SOE:
            i = CPMEConfig.HEADER_LEN 

        while i < length:
            cmd = tokens[i]
            
            # --- 核心：识别 131 vs 135 ---
            if cmd == CPMEConfig.NOTE_ON or cmd == CPMEConfig.MELODY_NOTE_ON:
                if i + 2 >= length: break
                pitch, vel = tokens[i+1], tokens[i+2]
                
                # 100% 准确的旋律标记
                is_melody_flag = 1 if cmd == CPMEConfig.MELODY_NOTE_ON else 0
                
                self.events.append({
                    'pitch': pitch,
                    'velocity': vel,                
                    'is_melody': is_melody_flag,    
                    'onset_time': self.current_time,
                    'chord_density': len(self.active_notes), 
                    'pedal_state': self.pedal_state,         
                    'metric_pos': self._calculate_metric_pos() 
                })
                self.active_notes.add(pitch)
                i += 3 
                
            elif cmd == CPMEConfig.DELTA_TIME:
                dt = CPMEConfig.decode_14bit(tokens[i+1], tokens[i+2])
                self.current_time += dt
                i += 3
            elif cmd == CPMEConfig.NOTE_OFF:
                p = tokens[i+1]
                if p in self.active_notes: self.active_notes.remove(p)
                i += 2
            elif cmd == CPMEConfig.DAMPER_PEDAL:
                self.pedal_state = 1 if tokens[i+1] > 63 else 0
                i += 2
            elif cmd == CPMEConfig.TEMPO:
                i += 7 
            elif cmd == CPMEConfig.EOE:
                break
            else:
                i += 1 
        return self.events
    
    def _calculate_metric_pos(self):
        # 简化量化 (假设 PPQ=480)
        return min(int((self.current_time % 1920) / 60), 31)
"""

# ==========================================
# 3. 占位符文件 (待后续对话填充)
# ==========================================
CODE_DATASET_TEMPLATE = """
import torch
from torch.utils.data import Dataset
# 待实现: 将 Parser 解析的数据转换为 Tensor
class PianoDataset(Dataset):
    pass
"""

CODE_MODEL_TEMPLATE = """
import torch.nn as nn
# 待实现: FeatureEmbedding 和 PianoHumanizer
class PianoHumanizer(nn.Module):
    pass
"""

CODE_TRAIN_TEMPLATE = """
# 待实现: 训练循环，适配矩阵云环境
if __name__ == "__main__":
    print("等待模型构建完成...")
"""

CODE_REQ = """
torch>=2.0.0
numpy
tqdm
"""

# ==========================================
# 执行生成
# ==========================================
def init_project():
    # 1. 创建目录
    dirs = ["data", "checkpoints", "logs"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✅ Created directory: {d}/")

    # 2. 写入文件
    files = {
        "config.py": CODE_CONFIG,
        "data_parser.py": CODE_PARSER,
        "dataset.py": CODE_DATASET_TEMPLATE,
        "model.py": CODE_MODEL_TEMPLATE,
        "train.py": CODE_TRAIN_TEMPLATE,
        "requirements.txt": CODE_REQ
    }

    for filename, content in files.items():
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content.strip())
        print(f"✅ Generated file: {filename}")

    print("-" * 40)
    print("🚀 Project initialized successfully!")
    print("Waiting for Student A's data in 'data/' folder.")
    print("Ready to start Model Construction dialogue.")

if __name__ == "__main__":
    init_project()
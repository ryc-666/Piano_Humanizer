import struct
import os
from config import CPMEConfig

def load_upen_file(file_path):
    """读取二进制 .upen 文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件未找到: {file_path}")

    with open(file_path, 'rb') as f:
        # 简单校验
        if f.read(4) != b'UPEN':
            raise ValueError("文件头错误，非 UPEN 格式")
        version = struct.unpack('<B', f.read(1))[0]
        token_count = struct.unpack('<I', f.read(4))[0]
        # 读取全部 Token
        tokens = list(f.read(token_count))
        return tokens

class PianoStreamParser:
    """
    将 Token 流翻译为结构化事件
    [Revised] 移除 is_melody 字段
    """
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
            
            # --- NOTE_ON (131) ---
            if cmd == CPMEConfig.NOTE_ON:
                if i + 2 >= length: break
                pitch, vel = tokens[i+1], tokens[i+2]
                
                self.events.append({
                    'pitch': pitch,
                    'velocity': vel,                
                    # 'is_melody': ... (已移除)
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
                #print(f"⚠️ [Parser] 在位置 {i} 遇到一首曲子的结束符 (EOE)！")
                i+=1
                continue
            else:
                i += 1 
        return self.events
    
    def _calculate_metric_pos(self):
        # 简化量化 (假设 PPQ=480, 1/32 grid)
        return min(int((self.current_time % 1920) / 60), 31)
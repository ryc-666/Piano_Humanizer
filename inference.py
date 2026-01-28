import torch
import struct
import os
from model import PianoHumanizer
from data_parser import PianoStreamParser, load_upen_file
from config import CPMEConfig


def save_upen_file(file_path, tokens):
    """将 Token 流保存为二进制 .upen 文件"""
    with open(file_path, 'wb') as f:
        # 写入文件头 UPEN
        f.write(b'UPEN')
        # 写入版本号 (假设为 1)
        f.write(struct.pack('<B', 1))
        # 写入 Token 总数
        f.write(struct.pack('<I', len(tokens)))
        # 写入数据
        f.write(bytes(tokens))
    print(f"✅ 成功保存至: {file_path}")


def run_inference(model_path, input_upen, output_upen, device='cuda'):
    # 1. 初始化模型
    # 注意：这里的参数必须与 train.py 中的 CONFIG 保持一致
    d_model = 256
    model = PianoHumanizer(d_model=d_model, n_layers=6, n_heads=4).to(device)

    if not os.path.exists(model_path):
        print(f"❌ 找不到模型权重文件: {model_path}")
        return

    # 加载权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"🚀 模型已加载: {model_path}")

    # 2. 加载并解析输入的 .upen
    print(f"📂 正在读取测试文件: {input_upen}")
    raw_tokens = load_upen_file(input_upen)
    parser = PianoStreamParser()
    events = parser.parse_token_stream(raw_tokens)

    if not events:
        print("❌ 解析失败，事件流为空。")
        return

    # 3. 准备 Tensor 输入
    # 提取模型需要的特征
    pitches = torch.tensor([e['pitch'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    vel_in = torch.tensor([e['velocity'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    metric_pos = torch.tensor([e['metric_pos'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    pedal = torch.tensor([e['pedal_state'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    chord_density = torch.tensor([e['chord_density'] for e in events], dtype=torch.float).unsqueeze(0).unsqueeze(-1).to(
        device)
    # 构造 forward 接口需要的字典
    batch_dict = {
        'pitch': pitches,
        'velocity_in': vel_in,
        'metric_pos': metric_pos,
        'pedal': pedal,
        'chord_density': chord_density
    }

    # 4. 模型推理
    print("🧠 正在进行钢琴演奏人性化推理...")
    with torch.no_grad():
        outputs = model(batch_dict)

        # 提取预测结果
        # vel_logits: [1, Seq, 128] -> 取最大值作为预测力度
        pred_vel = outputs['vel_logits'].argmax(dim=-1).squeeze(0).cpu().numpy()
        # timing_offset: [1, Seq, 1] -> 微时差修正
        pred_timing = outputs['timing_offset'].squeeze().cpu().numpy()

    # 5. 将预测结果写回 Token 流
    # 我们需要找到原始 raw_tokens 中每一个 NOTE_ON 的位置并修改它
    out_tokens = list(raw_tokens)
    event_idx = 0
    i = 0

    # 跳过 SOE
    if out_tokens[0] == CPMEConfig.SOE:
        i = 1

    while i < len(out_tokens) and event_idx < len(pred_vel):
        cmd = out_tokens[i]

        if cmd == CPMEConfig.NOTE_ON:
            # NOTE_ON 的格式是 [CMD, PITCH, VELOCITY]
            # 我们修改 VELOCITY 这一位
            new_vel = int(pred_vel[event_idx])
            new_vel = max(1, min(127, new_vel))  # 限制在 MIDI 有效范围
            out_tokens[i + 2] = new_vel

            # 如果你有处理微时差(Delta Time)的逻辑，可以在此根据 pred_timing 修正前后的 DELTA_TIME Token
            # 目前仅演示力度的转化

            event_idx += 1
            i += 3
        elif cmd == CPMEConfig.DELTA_TIME:
            i += 3
        elif cmd == CPMEConfig.NOTE_OFF:
            i += 2
        elif cmd == CPMEConfig.DAMPER_PEDAL:
            i += 2
        elif cmd == CPMEConfig.TEMPO:
            i += 7
        elif cmd == CPMEConfig.EOE:
            break
        else:
            i += 1

    # 6. 保存结果
    save_upen_file(output_upen, out_tokens)
    print(f"✨ 推理完成！共处理了 {event_idx} 个音符。")


if __name__ == "__main__":
    # 配置路径
    MODEL_WEIGHTS = "checkpoints/best_model.pth"
    INPUT_FILE = "fixed天空之城_机械版.upen"
    OUTPUT_FILE = "output天空之城2.upen"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    run_inference(MODEL_WEIGHTS, INPUT_FILE, OUTPUT_FILE, DEVICE)
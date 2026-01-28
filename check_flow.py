import torch
import os
import sys
from dataset import PianoDataset
from model import PianoHumanizer

def run_check():
    print("=" * 60)
    print("🕵️‍♂️ B同学交付前自检程序启动 (v4.0 Arch Compatible)")
    print("=" * 60)

    # ==========================================
    # 1. 设置路径 (指向 A 同学的真实测试集)
    # ==========================================
    mech_path = "data/mechanical_test.upen"
    art_path = "data/artistic_test.upen"

    print(f"\n[Step 1] 检查文件路径...")
    if not os.path.exists(mech_path) or not os.path.exists(art_path):
        print(f"❌ 严重错误: 找不到数据文件!")
        print(f"   Mech: {mech_path}")
        print(f"   Art : {art_path}")
        print("   💡 提示: 请确认文件在 data/ 目录下。")
        return
    else:
        print(f"   ✅ 检测到真实数据文件。")

    # ==========================================
    # 2. 测试 Dataset (读取真实二进制数据)
    # ==========================================
    print("\n[Step 2] 测试 Dataset 读取与解析...")
    try:
        # 使用较短的 seq_len 进行快速测试
        dataset = PianoDataset(mech_path, art_path, seq_len=32)
        
        if len(dataset) == 0:
            print("⚠️ 警告: 数据集有效长度为 0。可能是文件内容太短。")
            return

        sample = dataset[0]
        
        # 核心检查点：确认 is_melody 彻底消失 (协议回退检查)
        if 'is_melody' in sample:
            print("❌ 失败：Dataset 依然包含 'is_melody'，请检查代码！")
            return
        
        print(f"   ✅ 数据解析成功!")
        print(f"   ✅ Input Features: {list(sample.keys())}")
        print(f"   ✅ Tensor Shape (Pitch): {sample['pitch'].shape}")
        
    except ValueError as e:
        print(f"❌ Dataset 读取报错: {e}")
        print("   💡 提示: 如果提示'文件头错误'，请先运行 python repair_data.py")
        return
    except Exception as e:
        print(f"❌ 未知错误: {e}")
        import traceback
        traceback.print_exc()
        return

    # ==========================================
    # 3. 测试 Model (v4.0 多任务输出检查)
    # ==========================================
    print("\n[Step 3] 测试 Model v4.0 前向传播...")
    try:
        # 初始化一个小模型进行通路测试
        model = PianoHumanizer(d_model=128, n_layers=2) 
        
        # 构造 Batch (增加 Batch 维度 [Seq] -> [1, Seq])
        batch_input = {
            k: v.unsqueeze(0) for k, v in sample.items() if k != 'target_vel'
        }
        
        # 前向传播
        outputs = model(batch_input)
        
        # --- 核心检查：v4.0 应该返回一个字典 ---
        if not isinstance(outputs, dict):
            print(f"❌ 失败: 模型输出应为 Dictionary，实际为 {type(outputs)}")
            return
            
        # 检查各个任务头的输出维度
        # 预期: [Batch=1, Seq=32, Dim]
        logits = outputs['vel_logits']
        scalar = outputs['vel_scalar']
        timing = outputs['timing_offset']
        
        expected_seq = 32
        
        # Check Task 1: Classification
        if logits.shape == (1, expected_seq, 128):
            print(f"   ✅ Task 1 (Vel Class) Shape OK: {logits.shape}")
        else:
            print(f"❌ Task 1 Shape Error: {logits.shape}")
            return

        # Check Task 2: Regression
        if scalar.shape == (1, expected_seq, 1):
            print(f"   ✅ Task 2 (Vel Regress) Shape OK: {scalar.shape}")
        else:
            print(f"❌ Task 2 Shape Error: {scalar.shape}")
            return

        # Check Task 3: Timing
        if timing.shape == (1, expected_seq, 1):
            print(f"   ✅ Task 3 (Timing) Shape OK: {timing.shape}")
        else:
            print(f"❌ Task 3 Shape Error: {timing.shape}")
            return

    except Exception as e:
        print(f"❌ Model 运行报错: {e}")
        import traceback
        traceback.print_exc()
        return

    # ==========================================
    # 4. 总结
    # ==========================================
    print("\n" + "=" * 60)
    print("🎉 完美！所有检查通过 (v4.0 Ready)")
    print("   1. 数据流已修复并对齐。")
    print("   2. 模型架构包含 多尺度CNN + 门控和声 + 多任务头。")
    print("🚀 请立即打包发给 C 同学 (Training)！")
    print("=" * 60)

if __name__ == "__main__":
    run_check()
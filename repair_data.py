import os
import struct

def repair_file(file_path):
    print(f"🔧 正在尝试修复: {file_path}")
    
    # 1. 读取原始数据 (Raw Tokens)
    with open(file_path, 'rb') as f:
        raw_data = f.read()
    
    # 2. 检查是否已经是合法的 UPEN 文件
    if raw_data.startswith(b'UPEN'):
        print("   ✅ 已经是合法文件，跳过。")
        return

    # 3. 检查是否是裸 Token 流 (以 SOE=128 开头)
    # 0x80 is 128
    if raw_data[0] != 0x80:
        print("   ⚠️ 未知格式 (不以 128 开头)，无法修复，跳过。")
        return

    # 4. 加上包装盒 (Header)
    # Magic(4) + Version(1) + Count(4)
    magic = b'UPEN'
    version = b'\x01'
    count = len(raw_data)
    
    # 构造新内容
    header = magic + version + count.to_bytes(4, 'little')
    new_content = header + raw_data
    
    # 5. 备份原文件
    bak_path = file_path + ".bak"
    os.rename(file_path, bak_path)
    print(f"   📦 原文件已备份为: {os.path.basename(bak_path)}")
    
    # 6. 写入新文件
    with open(file_path, 'wb') as f:
        f.write(new_content)
    
    print(f"   ✨ 修复成功! 加上了 Header，文件现在符合协议了。")

def batch_repair():
    data_dir = "data"
    if not os.path.exists(data_dir):
        print("Data 目录不存在")
        return

    files = [f for f in os.listdir(data_dir) if f.endswith(".upen")]
    print(f"找到 {len(files)} 个 .upen 文件...")
    
    for f in files:
        repair_file(os.path.join(data_dir, f))

if __name__ == "__main__":
    batch_repair()
    print("-" * 30)
    print("🚀 修复完成。现在请再次运行 check_flow.py")
import os

def inspect_header(file_path):
    print(f"🧐 正在检查文件: {file_path}")
    
    if not os.path.exists(file_path):
        print("❌ 文件不存在！")
        return

    # 1. 检查文件大小
    size = os.path.getsize(file_path)
    print(f"   📂 文件大小: {size} bytes")
    
    if size == 0:
        print("   ❌ 严重错误: 这是一个空文件！")
        return

    # 2. 读取前 50 个字节
    try:
        with open(file_path, 'rb') as f:
            header = f.read(50)
            print(f"   🔢 前50字节(Hex): {header.hex()}")
            print(f"   📝 前50字节(Text): {header}")
            
            # 3. 诊断
            if header.startswith(b'UPEN'):
                print("   ✅ Magic Number 'UPEN' 正常。")
            else:
                print("   ❌ Magic Number 错误！不是 'UPEN'。")
                print("   👉 看起来像是:", header[:10])
                
    except Exception as e:
        print(f"   ❌ 读取出错: {e}")

if __name__ == "__main__":
    # 检查报错的那个文件
    inspect_header("data/mechanical_test.upen")
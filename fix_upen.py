import struct
import os


def force_fix_to_upen(input_path, output_path):
    """
    尝试读取文件并将其强制修复为标准的 .upen 格式
    """
    try:
        with open(input_path, 'rb') as f:
            content = f.read()

        # 如果已经有 UPEN 头了但报错，可能是字节对齐问题，我们重新构建
        # 如果没有 UPEN 头，我们假设文件内容就是纯 Token 字节流
        tokens = list(content)

        # 移除可能存在的错误头部（如果前几个字节类似 UPEN 但不完全是）
        if b'UPEN' in content:
            start_idx = content.find(b'UPEN') + 9  # 跳过 UPEN(4) + Ver(1) + Count(4)
            tokens = list(content[start_idx:])

        with open(output_path, 'wb') as f:
            f.write(b'UPEN')  # 4字节标识
            f.write(struct.pack('<B', 1))  # 1字节版本
            f.write(struct.pack('<I', len(tokens)))  # 4字节长度
            f.write(bytes(tokens))  # 纯数据

        print(f"✅ 修复完成！新文件已保存至: {output_path}")
        print(f"📊 包含 Token 数量: {len(tokens)}")

    except Exception as e:
        print(f"❌ 修复失败: {e}")


if __name__ == "__main__":
    # 将你的测试文件进行修复
    force_fix_to_upen("天空之城_机械版.upen", "fixed天空之城_机械版.upen")
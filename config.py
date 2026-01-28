class CPMEConfig:
    """
    [Phase 2 Final - Revised] Unified MIDI Token Encoding Configuration
    变更：移除显式旋律标记 (Token 135)，回归纯 Note On (131)
    """
    # --- Token ID 定义 ---
    SOE = 128
    EOE = 129
    DELTA_TIME = 130
    NOTE_ON = 131        # 统一使用 131，不再区分旋律/伴奏
    NOTE_OFF = 132
    DAMPER_PEDAL = 133
    TEMPO = 134
    # 135 已被移除

    # --- 数据范围 ---
    VOCAB_SIZE = 135     # 0-134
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
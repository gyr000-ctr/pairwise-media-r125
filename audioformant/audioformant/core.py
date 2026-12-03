"""audioformant 核心 API（初始未实现，仅标准库）。"""


class Formant:
    def __init__(self, order):
        """构造"""
        raise NotImplementedError

    def lpc(self, samples):
        """LPC 系数"""
        raise NotImplementedError

    def formants(self, samples):
        """共振峰"""
        raise NotImplementedError

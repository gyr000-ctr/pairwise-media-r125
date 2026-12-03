"""audioncc 核心 API（初始未实现，仅标准库）。"""


class Ncc:
    def __init__(self, window, step):
        """构造"""
        raise NotImplementedError

    def correlate(self, a, b):
        """互相关"""
        raise NotImplementedError

    def peak(self, a, b):
        """峰值"""
        raise NotImplementedError

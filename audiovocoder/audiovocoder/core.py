"""audiovocoder 核心 API（初始未实现，仅标准库）。"""


class Vocoder:
    def __init__(self, bands, hop):
        """构造"""
        raise NotImplementedError

    def analyze(self, samples):
        """分析"""
        raise NotImplementedError

    def synthesize(self, bands):
        """合成"""
        raise NotImplementedError

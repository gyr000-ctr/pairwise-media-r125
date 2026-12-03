"""audiopowerspec 核心 API（初始未实现，仅标准库）。"""


class PowerSpec:
    def __init__(self, seg, overlap):
        """构造"""
        raise NotImplementedError

    def estimate(self, samples):
        """功率谱"""
        raise NotImplementedError

    def variance(self, samples):
        """方差"""
        raise NotImplementedError

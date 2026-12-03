"""audiocepstrum 核心 API（初始未实现，仅标准库）。"""


class Cepstrum:
    def __init__(self, lifter, frame):
        """构造"""
        raise NotImplementedError

    def cepstrum(self, samples):
        """倒谱"""
        raise NotImplementedError

    def envelope(self, samples):
        """包络"""
        raise NotImplementedError

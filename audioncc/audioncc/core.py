"""audioncc 核心 API（仅标准库）。

归一化互相关（NCC）：
- 能量与点积均通过前缀和表计算，整体 O(N)。
- 支持多帧批处理，按帧序输出。
- 峰值定位使用抛物线插值（亚采样精度，偏移 <= 0.5 采样）。
- 能量为 0 的窗口返回 0.0 而非 NaN。
"""

import math
from itertools import accumulate
from operator import mul

__all__ = ["Ncc"]


def _check_signal(name, x):
    try:
        n = len(x)
    except TypeError:
        raise ValueError("%s must be a sequence of numbers" % name)
    for v in x:
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("%s contains a non-finite or non-numeric value" % name)
    return n


class Ncc:
    """归一化互相关器。"""

    def __init__(self, window, step):
        """构造：window 为窗口长度（正整数），step 为帧移（正整数）。

        非法窗口长度与非法帧移抛出不同信息的 ValueError，可区分。
        """
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            raise ValueError("invalid window length: %r (must be a positive int)" % (window,))
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ValueError("invalid frame step: %r (must be a positive int)" % (step,))
        self.window = window
        self.step = step

    def _prepare(self, a, b):
        na = _check_signal("a", a)
        nb = _check_signal("b", b)
        if na != nb:
            raise ValueError("length mismatch: len(a)=%d != len(b)=%d" % (na, nb))
        if na < self.window:
            raise ValueError(
                "signal length %d shorter than window %d" % (na, self.window))
        a = [float(v) for v in a]
        b = [float(v) for v in b]
        return a, b, na

    @staticmethod
    def _prefix(xs):
        # 前缀和表，长度 n+1，pre[0] = 0.0
        return [0.0] + list(accumulate(xs))

    def correlate(self, a, b):
        """互相关：返回按窗位置排列的归一化互相关系数列表（float）。"""
        a, b, n = self._prepare(a, b)
        w = self.window
        step = self.step

        # 点积与能量全部走前缀和：O(N)
        pre_ab = self._prefix(map(mul, a, b))
        pre_aa = self._prefix(map(mul, a, a))
        pre_bb = self._prefix(map(mul, b, b))

        out = []
        append = out.append
        sqrt = math.sqrt
        for i in range(0, n - w + 1, step):
            j = i + w
            dot = pre_ab[j] - pre_ab[i]
            ea = pre_aa[j] - pre_aa[i]
            eb = pre_bb[j] - pre_bb[i]
            if ea <= 0.0 or eb <= 0.0:
                append(0.0)  # 能量为 0 的窗口返回 0 而非 NaN
                continue
            v = dot / sqrt(ea * eb)
            # 数值误差防护：峰值必须落在 [-1, 1]
            if v > 1.0:
                v = 1.0
            elif v < -1.0:
                v = -1.0
            append(v)
        return out

    def correlate_batch(self, frames_a, frames_b):
        """多帧批处理：对每对帧计算 correlate，按帧序返回结果列表。"""
        frames_a = list(frames_a)
        frames_b = list(frames_b)
        if len(frames_a) != len(frames_b):
            raise ValueError(
                "frame count mismatch: %d != %d" % (len(frames_a), len(frames_b)))
        return [self.correlate(a, b) for a, b in zip(frames_a, frames_b)]

    def peak(self, a, b):
        """峰值：返回 (亚采样峰值位置, 峰值) 元组。

        位置以窗序号（非采样点）为单位，经抛物线插值，偏移 <= 0.5。
        """
        curve = self.correlate(a, b)
        k = 0
        best = curve[0]
        for idx in range(1, len(curve)):
            if curve[idx] > best:
                best = curve[idx]
                k = idx
        offset = 0.0
        if 0 < k < len(curve) - 1:
            y1, y2, y3 = curve[k - 1], curve[k], curve[k + 1]
            denom = y1 - 2.0 * y2 + y3
            if denom != 0.0:
                offset = 0.5 * (y1 - y3) / denom
                # 抛物线插值偏移不超过半个采样
                if offset > 0.5:
                    offset = 0.5
                elif offset < -0.5:
                    offset = -0.5
        return (float(k) + offset, float(curve[k]))

    def peak_batch(self, frames_a, frames_b):
        """多帧批处理峰值：按帧序返回 (位置, 峰值) 元组列表。"""
        frames_a = list(frames_a)
        frames_b = list(frames_b)
        if len(frames_a) != len(frames_b):
            raise ValueError(
                "frame count mismatch: %d != %d" % (len(frames_a), len(frames_b)))
        return [self.peak(a, b) for a, b in zip(frames_a, frames_b)]

    def lag(self, a, b):
        """峰值对应的亚采样滞后（采样点单位，float）。"""
        pos, _ = self.peak(a, b)
        return float(pos * self.step)

"""audioncc 核心实现：归一化互相关（NCC）。

设计要点：
- 能量前缀和：对 a^2、b^2 各做一次 O(N) 前缀累加，每个窗口的能量
  由两次减法得到，避免 O(N*window) 的重复求和。
- 滑动点积：帧间点积以上一帧为基础滑动更新（每帧 O(step)），
  并周期性整窗重算以消除浮点漂移；整体加法计数为 O(N)。
- 多帧批处理：correlate 一次返回所有帧的归一化互相关系数，按帧序排列。
- 亚采样峰：peak/lag 对最大帧做抛物线插值，偏移限制在 [-0.5, 0.5] 采样。
- 能量为 0 的窗口（静音）返回 0.0，不产生 NaN。

仅使用 Python 标准库。
"""

import math
from itertools import accumulate
from operator import mul

__all__ = ["Ncc"]

# 滑动点积每隔多少帧整窗重算一次（控制浮点漂移，远小于 1e-9 容差）
_REFRESH_FRAMES = 1024


class Ncc:
    """归一化互相关计算器。

    window: 窗口长度（正整数）
    step:   帧移 / 帧数步进（正整数）
    """

    def __init__(self, window, step):
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise ValueError(
                "invalid window length: window must be a positive integer, "
                "got %r" % (window,)
            )
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError(
                "invalid frame count/step: step must be a positive integer, "
                "got %r" % (step,)
            )
        self.window = window
        self.step = step

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _prepare(self, a, b):
        """校验并物化输入，返回 (list_a, list_b)。"""
        a = list(a)
        b = list(b)
        if len(a) != len(b):
            raise ValueError(
                "length mismatch: len(a)=%d != len(b)=%d" % (len(a), len(b))
            )
        if len(a) < self.window:
            raise ValueError(
                "signal length %d shorter than window %d" % (len(a), self.window)
            )
        return a, b

    @staticmethod
    def _energy_prefix(x):
        """x^2 的能量前缀和，p[i] = sum(x[0:i]^2)，p[0] = 0。"""
        p = [0.0]
        p.extend(accumulate(map(mul, x, x)))
        return p

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def correlate(self, a, b):
        """对两路等长信号做多帧批处理归一化互相关。

        返回按帧序排列的 list[float]，每个值落在 [-1, 1]；
        能量为 0 的窗口返回 0.0。
        """
        a, b = self._prepare(a, b)
        pa = self._energy_prefix(a)
        pb = self._energy_prefix(b)
        if not (math.isfinite(pa[-1]) and math.isfinite(pb[-1])):
            raise ValueError("input contains non-finite samples (NaN or inf)")

        w = self.window
        step = self.step
        n = len(a)
        nframes = (n - w) // step + 1
        out = [0.0] * nframes
        sqrt = math.sqrt

        # 首帧点积整窗计算
        dot = sum(map(mul, a[:w], b[:w]))
        prev = 0
        since_refresh = 0
        for f in range(nframes):
            i = f * step
            if f:
                if step <= w and since_refresh < _REFRESH_FRAMES:
                    # 滑动更新：移除离开窗口的乘积，加入新进入的乘积
                    d = dot
                    for k in range(prev, i):
                        d += a[k + w] * b[k + w] - a[k] * b[k]
                    dot = d
                    since_refresh += 1
                else:
                    # 整窗重算（step > window 或周期刷新，消除漂移）
                    dot = sum(map(mul, a[i:i + w], b[i:i + w]))
                    since_refresh = 0
            ea = pa[i + w] - pa[i]
            eb = pb[i + w] - pb[i]
            if ea <= 0.0 or eb <= 0.0:
                out[f] = 0.0  # 静音窗口：返回 0 而非 NaN
            else:
                v = dot / sqrt(ea * eb)
                if v > 1.0:
                    v = 1.0
                elif v < -1.0:
                    v = -1.0
                out[f] = v
            prev = i
        return out

    def _peak_frame(self, c):
        """在相关系数序列上找最大帧并做抛物线插值。

        返回 (lag_samples, peak_value)，lag 为亚采样级浮点位置。
        """
        best = 0
        bv = c[0]
        for idx in range(1, len(c)):
            if c[idx] > bv:
                bv = c[idx]
                best = idx
        off = 0.0
        value = bv
        if 0 < best < len(c) - 1:
            y0 = c[best - 1]
            y1 = c[best]
            y2 = c[best + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < 0.0:  # 峰处凹向下才插值
                off = 0.5 * (y0 - y2) / denom
                if off > 0.5:
                    off = 0.5
                elif off < -0.5:
                    off = -0.5
                value = y1 - 0.25 * (y0 - y2) * off
        return float(best * self.step + off), float(value)

    def peak(self, a, b):
        """返回 (lag, value) 元组：亚采样峰值位置（采样数）与峰值。"""
        return self._peak_frame(self.correlate(a, b))

    def lag(self, a, b):
        """返回亚采样峰值位置（浮点采样数）。"""
        return self._peak_frame(self.correlate(a, b))[0]

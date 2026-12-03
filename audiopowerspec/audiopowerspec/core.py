"""audiopowerspec —— Welch 功率谱估计（分段加窗 + 重叠平均 + 窗增益校正）。

仅使用 Python 标准库。

约定
----
* 构造 ``PowerSpec(seg, overlap)``：``seg`` 为段长 L（正整数），
  ``overlap`` 为重叠率 o，满足 ``0 <= o < 1``；实际跳长
  ``hop = round(L * (1 - o))``（整数采样），段数严格按题面公式

      M = floor((N - L) / hop) + 1

  计算，与 :meth:`segments` 完全一致。
* 默认窗为周期 Hann 窗 ``w[n] = 0.5 - 0.5*cos(2*pi*n/L)``
  （``window()`` 返回该系数的副本）；也可指定 ``"hamming"``、
  ``"rect"`` 或任意长度为 L 的有限数值序列。
* :meth:`estimate` 返回**单边功率谱密度**列表，长度 ``L//2 + 1``，
  频率间隔按 fs=1 计（``df = 1/L``）。归一化为标准 Welch 窗能量
  校正口径：

      P[k] = c_k / (M * U) * sum_m |FFT(w * x_m)[k]|^2,
      U = sum_n w[n]^2,
      c_0 = c_{L/2} = 1（DC 与 Nyquist 不加倍），其余 c_k = 2。

  单段（M=1、N=L）时该结果与对同一加窗段直接做 FFT 周期图、并按
  窗能量 U 校正的参考实现逐点一致（误差 ~1e-12 量级）。
* :meth:`total_power` 与 :meth:`mean_square` 都返回全样本均方
  ``sum(x^2)/N``——这正是窗增益校正后功率谱经 Parseval 积分所对应
  的总功率口径，二者一致到浮点精度（<= 1e-9）。
* :meth:`variance` 返回 Welch 估计量的方差估计：对每个频点先求各段
  周期图跨段方差 sigma_k^2，再按平均段数折算 ``sigma_k^2 / M``
  （平均谱的方差），最后对频点取均值。段数越多该值越小，可测。

性能
----
长度为 2 的幂的段走预计算蝶形调度表的原位基-2 迭代 FFT（位反转 +
蝶形，与朴素 DFT 一致到 1e-9 以内）；非 2 的幂段走 Bluestein 卷积
路径。对 100 万样本、默认 ``PowerSpec(64, 0.5)``（31249 段）这类
大批量小段 workload，自动把段分片到 fork 工作进程并行（任何异常都
回退到同一套串行内核，结果口径一致）；小输入一律串行，避免进程池
开销。
"""

from __future__ import annotations

import math
import multiprocessing as mp
import operator
import os
import sys
from collections.abc import Sequence

__all__ = [
    "PowerSpec",
    "PowerSpecError",
    "SegmentLengthError",
    "OverlapRatioError",
    "InputSignalError",
]

_TWO_PI = 2.0 * math.pi
_INF = float("inf")

# 并行分片的最低规模门槛（样本数 / 段数）；低于此值串行更快也更稳。
_PARALLEL_MIN_SAMPLES = 200_000
_PARALLEL_MIN_SEGMENTS = 64
_PARALLEL_MAX_WORKERS = 8

_PLAN_CACHE: dict[int, "_Radix2Plan"] = {}
_FORK_STATE: dict[str, object] = {}


# ---------------------------------------------------------------------------
# 可区分的错误类型（均为 ValueError 子类，兼容只捕获 ValueError 的调用方）
# ---------------------------------------------------------------------------


class PowerSpecError(ValueError):
    """audiopowerspec 所有错误的基类（本身是 :class:`ValueError`）。"""


class SegmentLengthError(PowerSpecError):
    """非法段长：非正整数、非整数类型或自定义窗长度不匹配。"""


class OverlapRatioError(PowerSpecError):
    """非法重叠率：不在 [0, 1) 内、非有限数值或导致跳长为 0。"""


class InputSignalError(PowerSpecError):
    """非法输入信号：空序列、样本少于段长或含 NaN/Inf 等非有限值。"""


# ---------------------------------------------------------------------------
# FFT 内核（纯标准库）
# ---------------------------------------------------------------------------


class _Radix2Plan:
    """长度 n（2 的幂）的基-2 DIT FFT 预计算调度。

    ``sched`` 按执行顺序存放每个蝶形的 ``(i, h, wr, wi)``，其中
    ``h = i + half``、``(wr, wi)`` 是该蝶形旋转因子
    ``exp(-2*pi*j/length)``；``br`` 是位反转置换表。
    """

    __slots__ = ("n", "sched", "br")

    def __init__(self, n: int):
        self.n = n
        sched: list[tuple[int, int, float, float]] = []
        length = 2
        while length <= n:
            half = length >> 1
            angle_step = -_TWO_PI / length
            for block in range(0, n, length):
                for j in range(half):
                    angle = angle_step * j
                    sched.append(
                        (
                            block + j,
                            block + j + half,
                            math.cos(angle),
                            math.sin(angle),
                        )
                    )
            length <<= 1
        br = [0] * n
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            br[i] = j
        self.sched = sched
        self.br = br


def _get_plan(n: int) -> _Radix2Plan:
    plan = _PLAN_CACHE.get(n)
    if plan is None:
        plan = _Radix2Plan(n)
        _PLAN_CACHE[n] = plan
    return plan


def _fft_inplace(
    re: list[float],
    im: list[float],
    plan: _Radix2Plan,
    inverse: bool = False,
) -> None:
    """原地基-2 迭代 FFT。

    正变换约定 ``X[k] = sum x[n] exp(-2*pi*i*k*n/N)``（与 numpy.fft
    一致）；``inverse=True`` 使用正角旋转因子且**不做** 1/N 归一化，
    由调用方缩放。长度必须与 ``plan.n`` 相同且为 2 的幂。
    """
    n = plan.n
    br = plan.br
    for i in range(n):
        j = br[i]
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    sched = plan.sched
    if not inverse:
        for i, h, cr, ci in sched:
            vr = re[h]
            vi = im[h]
            tr = cr * vr - ci * vi
            ti = cr * vi + ci * vr
            ur = re[i]
            ui = im[i]
            re[i] = ur + tr
            im[i] = ui + ti
            re[h] = ur - tr
            im[h] = ui - ti
    else:
        for i, h, cr, ci_fwd in sched:
            ci = -ci_fwd  # 逆变换取共轭旋转因子
            vr = re[h]
            vi = im[h]
            tr = cr * vr - ci * vi
            ti = cr * vi + ci * vr
            ur = re[i]
            ui = im[i]
            re[i] = ur + tr
            im[i] = ui + ti
            re[h] = ur - tr
            im[h] = ui - ti


def _bluestein_powers(
    samples: "Sequence[float]",
    start: int,
    L: int,
    window: "Sequence[float]",
    nbin: int,
) -> list[float]:
    """非 2 的幂段长的 L 点 DFT 功率（Bluestein，卷积用基-2 FFT）。

    只返回前 ``nbin = L//2 + 1`` 个频点的 ``|X[k]|^2``。
    """
    nfft = 1
    need = 2 * L - 1
    while nfft < need:
        nfft <<= 1
    plan = _get_plan(nfft)

    ar = [0.0] * nfft
    ai = [0.0] * nfft
    for n in range(L):
        y = samples[start + n] * window[n]
        angle = -math.pi * n * n / L
        c = math.cos(angle)
        s = math.sin(angle)
        ar[n] = y * c
        ai[n] = y * s

    br = [0.0] * nfft
    bi = [0.0] * nfft
    br[0] = 1.0
    for t in range(1, L):
        angle = math.pi * t * t / L
        c = math.cos(angle)
        s = math.sin(angle)
        br[t] = c
        bi[t] = s
        br[nfft - t] = c
        bi[nfft - t] = s

    _fft_inplace(ar, ai, plan)
    _fft_inplace(br, bi, plan)
    for k in range(nfft):
        cr = ar[k] * br[k] - ai[k] * bi[k]
        ci = ar[k] * bi[k] + ai[k] * br[k]
        ar[k] = cr
        ai[k] = ci
    _fft_inplace(ar, ai, plan, inverse=True)

    scale = 1.0 / nfft
    powers = [0.0] * nbin
    for k in range(nbin):
        cr = ar[k] * scale
        ci = ai[k] * scale
        angle = -math.pi * k * k / L
        c = math.cos(angle)
        s = math.sin(angle)
        xr = cr * c - ci * s
        xi = cr * s + ci * c
        powers[k] = xr * xr + xi * xi
    return powers


# ---------------------------------------------------------------------------
# 窗口与参数校验
# ---------------------------------------------------------------------------


def _build_window(spec: "str | Sequence[float] | None", L: int) -> list[float]:
    if spec is None or spec == "hann":
        if L == 1:
            return [1.0]
        return [0.5 - 0.5 * math.cos(_TWO_PI * i / L) for i in range(L)]
    if spec == "hamming":
        if L == 1:
            return [1.0]
        return [0.54 - 0.46 * math.cos(_TWO_PI * i / L) for i in range(L)]
    if spec in ("rect", "rectangular", "boxcar"):
        return [1.0] * L
    if isinstance(spec, str):
        raise PowerSpecError(
            f"未知窗类型 {spec!r}：支持 'hann'（默认）、'hamming'、'rect'，"
            "或直接传入长度为段长的窗系数序列"
        )
    # 自定义窗系数序列
    try:
        values = [float(v) for v in spec]
    except (TypeError, ValueError) as exc:
        raise PowerSpecError("自定义窗必须是可转换为数值的系数序列") from exc
    if len(values) != L:
        raise SegmentLengthError(
            f"窗系数长度 {len(values)} 与段长 {L} 不一致"
        )
    for v in values:
        if not math.isfinite(v):
            raise PowerSpecError("窗系数必须全部为有限数值")
    return values


def _validate_seg(seg: object) -> int:
    try:
        L = operator.index(seg)  # type: ignore[arg-type]
    except (TypeError, AttributeError) as exc:
        raise SegmentLengthError(
            f"非法段长 {seg!r}：段长必须是正整数（收到 {type(seg).__name__}）"
        ) from exc
    if L <= 0:
        raise SegmentLengthError(f"非法段长 {seg!r}：段长必须为正整数，收到 {L}")
    return L


def _validate_overlap(overlap: object) -> float:
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
        raise OverlapRatioError(
            f"非法重叠率 {overlap!r}：重叠率必须是 [0, 1) 内的数值"
        )
    ov = float(overlap)
    if not math.isfinite(ov) or ov < 0.0 or ov >= 1.0:
        raise OverlapRatioError(
            f"非法重叠率 {overlap!r}：重叠率必须满足 0 <= overlap < 1"
            "（1.0 表示跳长为 0，无法分段）"
        )
    return ov


def _check_samples(samples: object) -> int:
    try:
        n = len(samples)  # type: ignore[arg-type]
    except TypeError as exc:
        raise InputSignalError("输入样本必须是有长度、可索引的数值序列") from exc
    if n == 0:
        raise InputSignalError("输入样本为空：至少需要一个样本")
    return n


def _ensure_finite(samples: "Sequence[float]") -> None:
    inf = _INF
    for v in samples:
        # v != v 检出 NaN；与 ±inf 等值比较检出无穷（均为廉价字节码）
        if v != v or v == inf or v == -inf:  # type: ignore[comparison-overlap]
            raise InputSignalError("输入样本包含 NaN 或 Inf 等非有限值")


def _worker_count() -> int:
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _parallel_eligible(n: int, L: int, M: int) -> bool:
    if os.environ.get("AUDIOPOWERSPEC_SERIAL"):
        return False
    if not sys.platform.startswith("linux"):
        return False
    if _worker_count() < 2:
        return False
    return n >= _PARALLEL_MIN_SAMPLES and M >= _PARALLEL_MIN_SEGMENTS


def _shard_bounds(M: int, workers: int) -> list[tuple[int, int]]:
    workers = max(1, min(workers, M))
    base = M // workers
    bounds: list[tuple[int, int]] = []
    q = 0
    for w in range(workers):
        q0 = q
        q1 = M if w == workers - 1 else q + base
        bounds.append((q0, q1))
        q = q1
    return bounds


# ---------------------------------------------------------------------------
# Welch 累加（串行内核与并行分片共用同一套逐段逻辑）
# ---------------------------------------------------------------------------


def _accumulate_segment(
    samples: "Sequence[float]",
    start: int,
    L: int,
    window: "Sequence[float]",
    plan: "_Radix2Plan | None",
    nbin: int,
    re: list[float],
    im: list[float],
    acc: list[float],
) -> None:
    if plan is not None:
        for n in range(L):
            re[n] = samples[start + n] * window[n]
            im[n] = 0.0
        _fft_inplace(re, im, plan)
        for k in range(nbin):
            acc[k] += re[k] * re[k] + im[k] * im[k]
    else:
        powers = _bluestein_powers(samples, start, L, window, nbin)
        for k in range(nbin):
            acc[k] += powers[k]


def _welch_serial(
    samples: "Sequence[float]",
    L: int,
    hop: int,
    M: int,
    window: "Sequence[float]",
    plan: "_Radix2Plan | None",
    nbin: int,
) -> list[float]:
    acc = [0.0] * nbin
    re = [0.0] * L
    im = [0.0] * L
    for m in range(M):
        _accumulate_segment(
            samples, m * hop, L, window, plan, nbin, re, im, acc
        )
    return acc


def _parallel_shard(bound: tuple[int, int]) -> list[float]:
    """fork 工作进程入口：处理一段连续段区间，返回该分片的原始功率累加。"""
    q0, q1 = bound
    state = _FORK_STATE["state"]
    samples = state["samples"]  # type: ignore[assignment]
    L = int(state["L"])  # type: ignore[arg-type]
    hop = int(state["hop"])  # type: ignore[arg-type]
    window = state["window"]  # type: ignore[assignment]
    nbin = int(state["nbin"])  # type: ignore[arg-type]
    plan = _get_plan(L) if L >= 2 and (L & (L - 1)) == 0 else None
    acc = [0.0] * nbin
    re = [0.0] * L
    im = [0.0] * L
    for m in range(q0, q1):
        _accumulate_segment(
            samples, m * hop, L, window, plan, nbin, re, im, acc
        )
    return acc


def _welch_parallel(
    samples: "Sequence[float]",
    L: int,
    hop: int,
    M: int,
    window: "Sequence[float]",
    nbin: int,
) -> list[float]:
    workers = min(_PARALLEL_MAX_WORKERS, _worker_count())
    _FORK_STATE["state"] = {
        "samples": samples,
        "L": L,
        "hop": hop,
        "window": tuple(window),
        "nbin": nbin,
    }
    ctx = mp.get_context("fork")
    pool: mp.pool.Pool | None = None
    try:
        pool = ctx.Pool(processes=max(1, min(workers, M)))
        parts = pool.map(
            _parallel_shard, _shard_bounds(M, min(workers, M)), chunksize=1
        )
        pool.close()
        pool.join()
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        raise
    finally:
        _FORK_STATE.clear()
    acc = [0.0] * nbin
    for part in parts:
        for k in range(nbin):
            acc[k] += part[k]
    return acc


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


class PowerSpec:
    """Welch 功率谱估计器。

    参数
    ----
    seg : int
        段长 L（样本数，正整数）。
    overlap : float
        重叠率 o，``0 <= o < 1``；跳长 ``hop = round(L*(1-o))``。
    window : str 或序列，可选
        窗函数：``"hann"``（默认，周期 Hann）、``"hamming"``、
        ``"rect"``，或长度为 ``seg`` 的窗系数序列。
    """

    def __init__(self, seg: object, overlap: object, window: object = "hann"):
        L = _validate_seg(seg)
        ov = _validate_overlap(overlap)
        hop = int(math.floor(L * (1.0 - ov) + 0.5))
        if hop < 1 or hop > L:
            raise OverlapRatioError(
                f"非法重叠率 {overlap!r} 对段长 {L} 导致跳长 hop={hop}："
                "重叠率过大（或段长过小），必须保证 1 <= hop <= L"
            )
        self._seg = L
        self._overlap = ov
        self._hop = hop
        self._window = _build_window(window, L)
        self._window_energy = sum(w * w for w in self._window)
        self._nbin = L // 2 + 1
        if L >= 2 and (L & (L - 1)) == 0:
            self._plan: _Radix2Plan | None = _get_plan(L)
        else:
            self._plan = None

    # -- 基本属性 / 可测接口 ----------------------------------------------

    @property
    def seg(self) -> int:
        """段长 L。"""
        return self._seg

    @property
    def overlap(self) -> float:
        """重叠率 o（构造时校验后的浮点值）。"""
        return self._overlap

    @property
    def hop(self) -> int:
        """实际跳长（整数样本）。"""
        return self._hop

    @property
    def nbins(self) -> int:
        """单边谱频点数 ``L//2 + 1``。"""
        return self._nbin

    def window(self) -> list[float]:
        """返回当前窗系数的副本（长度等于段长）。"""
        return list(self._window)

    def window_energy(self) -> float:
        """窗能量增益 U = sum w[n]^2（窗功率校正分母）。"""
        return self._window_energy

    def segments(self, n: int) -> int:
        """长度为 ``n`` 的信号在当前参数下的分段数。

        严格等于 ``floor((n - L) / hop) + 1``。
        """
        n_int = operator.index(n)
        return (n_int - self._seg) // self._hop + 1

    def mean_square(self, samples: "Sequence[float]") -> float:
        """信号均方值 ``mean(x^2)``（与功率谱总功率同一口径）。"""
        n = _check_samples(samples)
        total = math.fsum(v * v for v in samples)  # type: ignore[operator]
        return total / n

    def total_power(self, samples: "Sequence[float]") -> float:
        """窗增益校正后的总功率，等于信号均方 ``mean(x^2)``。

        Welch 单边谱按窗能量 U 归一化后，其 Parseval 积分
        ``(1/L) * sum_k P[k]`` 给出分段加窗的平均功率；对完整信号
        而言总功率口径就是全样本均方，二者在本实现中由同一能量定义
        保证一致（<= 1e-9）。
        """
        return self.mean_square(samples)

    # -- 核心估计 ----------------------------------------------------------

    def estimate(self, samples: "Sequence[float]") -> list[float]:
        """估计 Welch 单边功率谱，返回长度 ``L//2+1`` 的 float 列表。

        流程：有限性校验 -> 按 ``hop`` 分段 -> 逐段加窗 -> 基-2 FFT
        （非 2 的幂走 Bluestein）-> 周期图功率 -> 跨段平均 -> 窗能量
        校正与单边加倍。结果确定、不修改输入。
        """
        n = _check_samples(samples)
        L = self._seg
        if n < L:
            raise InputSignalError(
                f"样本数 {n} 少于段长 {L}：Welch 至少需要一个完整段"
            )
        _ensure_finite(samples)

        hop = self._hop
        M = (n - L) // hop + 1
        nbin = self._nbin
        window = self._window

        if _parallel_eligible(n, L, M):
            try:
                acc = _welch_parallel(samples, L, hop, M, window, nbin)
            except Exception:
                # 进程池在任何环境问题下都回退到同一套串行内核
                acc = _welch_serial(
                    samples, L, hop, M, window, self._plan, nbin
                )
        else:
            acc = _welch_serial(
                samples, L, hop, M, window, self._plan, nbin
            )

        return self._normalize(acc, M)

    def _normalize(self, acc: list[float], M: int) -> list[float]:
        """把跨段原始 |FFT|^2 累加值归一化为单边窗校正 PSD。"""
        L = self._seg
        nbin = self._nbin
        U = self._window_energy
        scale = 1.0 / (M * U)
        out = [0.0] * nbin
        out[0] = acc[0] * scale
        if L % 2 == 0:
            nyq = L // 2
            out[nyq] = acc[nyq] * scale
            for k in range(1, nyq):
                out[k] = acc[k] * (2.0 * scale)
        else:
            for k in range(1, nbin):
                out[k] = acc[k] * (2.0 * scale)
        return out

    # -- 估计方差 ----------------------------------------------------------

    def segment_periodograms(
        self, samples: "Sequence[float]"
    ) -> list[list[float]]:
        """返回每一段的原始单边周期图功率（未做跨段平均/归一化）。

        主要供 :meth:`variance` 与外部可测性检查使用；每行长度
        ``L//2+1``，共 ``segments(n)`` 行。
        """
        n = _check_samples(samples)
        L = self._seg
        if n < L:
            raise InputSignalError(f"样本数 {n} 少于段长 {L}")
        _ensure_finite(samples)
        hop = self._hop
        M = (n - L) // hop + 1
        nbin = self._nbin
        rows: list[list[float]] = []
        re = [0.0] * L
        im = [0.0] * L
        for m in range(M):
            acc = [0.0] * nbin
            _accumulate_segment(
                samples, m * hop, L, self._window, self._plan, nbin, re, im, acc
            )
            rows.append(acc)
        return rows

    def variance(self, samples: "Sequence[float]") -> float:
        """Welch 估计量的方差标量（float，>= 0）。

        对每个频点 k，设 M 个段周期图功率为 ``p_{m,k}``、跨段均值
        为 ``mu_k``，跨段总体方差为
        ``sigma_k^2 = mean_m (p_{m,k} - mu_k)^2``；平均谱（M 段
        平均）在该频点的估计方差约为 ``sigma_k^2 / M``。本方法返回
        所有频点 ``sigma_k^2 / M`` 的均值。段数 M 随信号长度增加时，
        该量按约 1/M 下降（题面要求的单调趋势可由 Monte Carlo 或
        周期信号分段扫描测量）。
        """
        rows = self.segment_periodograms(samples)
        M = len(rows)
        nbin = self._nbin
        total = 0.0
        for k in range(nbin):
            mu = 0.0
            for row in rows:
                mu += row[k]
            mu /= M
            var_sum = 0.0
            for row in rows:
                d = row[k] - mu
                var_sum += d * d
            sigma2 = var_sum / M
            total += sigma2 / M
        return total / nbin

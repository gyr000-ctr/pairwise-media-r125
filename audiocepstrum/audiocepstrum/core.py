"""倒谱分析（实倒谱 + 低通 lifter + 包络恢复），仅依赖 Python 标准库。

数学定义（N 点帧）：
    X[k]  = DFT(x)[k]
    S[k]  = log|X[k]|（|X| < 1e-12 的谱空穴取 0，避免 -inf 与噪声放大）
    c[n]  = IDFT(S)[n]                 实倒谱（实偶序列）

低通 lifter（矩形窗，阶数 L 表示平滑强度，越大越平滑）：
    C = N//2 + 1 为独立倒频率数目，有效截止倒频率 Q = C - L + 1，
    保留倒谱系数 n = 0..Q-1 及其共轭对称镜像，其余置零。
    L = 1 时不做平滑（Q = C），L = C 时仅保留直流项（包络为常数）。

谱包络（恒非负）：
    g[k]  = DFT(c_L)[k]                对数包络
    env[k] = exp(g[k])
激励（倒谱域相减 == 对数谱域相减，DFT 线性性）：
    h[k]  = S[k] - g[k]
卷积定理（对数域相加 = 幅度域相乘）：
    env[k] * exp(h[k]) = exp(S[k]) = |X[k]|

平滑性（可测，关于 L 单调）：对数包络一阶差分能量
    R = Σ_k |g[k+1] - g[k]|^2
由 Parseval 定理 R = (1/N) Σ_n w[n] c_L[n]^2，
w[n] = |1 - e^{-j2πn/N}|^2 = 4sin^2(πn/N) 随 |n| 单调递增；
L 增大只可能去掉高倒频率系数，故 R 关于 L 单调不增（越平滑）。

FFT 引擎优先通过 ctypes（标准库）调用系统 FFTW3；不可用时回退到
内置纯 Python radix-2 Cooley-Tukey FFT，保证无外部依赖可运行。
"""

import math

# 近零幅度阈值：|X[k]| 低于该值视为“谱空穴”，对数谱取 0（而非 -inf）。
# 取 1e-12 与双精度 FFT 的有效精度对齐：低于此值的 bin 主要由舍入噪声构成，
# 置零可避免 log 把 ~1e-16 的幅度噪声放大成 ~-37 的伪谱能量，保证倒谱数值稳定。
_LOG_EPS = 1e-12


def _safe_log_mag(mag):
    """近零置零的对数幅度：|X| < eps -> 0，否则 log|X|。"""
    if mag < _LOG_EPS:
        return 0.0
    return math.log(mag)


class InvalidLifterError(ValueError):
    """非法低通 lifter 阶数。"""


class InvalidFrameError(ValueError):
    """非法帧长。"""


# --------------------------------------------------------------------------
# FFT 引擎
# --------------------------------------------------------------------------
class _FFTWEngine:
    """通过 ctypes 调用 libfftw3 的实序列 r2c / c2r 计划（热路径零拷贝）。"""

    name = "fftw"

    def __init__(self, n):
        import ctypes

        self._n = n
        self._nbins = n // 2 + 1
        # 不同平台/发行版的 FFTW3 共享库候选名
        lib = None
        last_err = None
        for name in ("libfftw3.so.3", "libfftw3.so", "libfftw3.3.dylib",
                     "libfftw3.dylib", "fftw3"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_err = exc
        if lib is None:
            raise OSError(f"libfftw3 not available: {last_err}")
        lib.fftw_plan_dft_r2c_1d.restype = ctypes.c_void_p
        lib.fftw_plan_dft_c2r_1d.restype = ctypes.c_void_p
        lib.fftw_execute.argtypes = [ctypes.c_void_p]
        lib.fftw_destroy_plan.argtypes = [ctypes.c_void_p]
        self._lib = lib

        # A: r2c 输入 / B: r2c 输出（紧缩复数）
        self._a = (ctypes.c_double * n)()
        self._b = (ctypes.c_double * (2 * self._nbins))()
        # C: c2r 输入 / D: c2r 输出
        self._c = (ctypes.c_double * (2 * self._nbins))()
        self._d = (ctypes.c_double * n)()
        # FFTW_ESTIMATE = 64
        self._pf = lib.fftw_plan_dft_r2c_1d(n, self._a, self._b, 64)
        self._pi = lib.fftw_plan_dft_c2r_1d(n, self._c, self._d, 64)

    def pipeline(self, frame, cutoff):
        """一帧完整倒谱流水线，热路径使用 ctypes 批量拷贝（C 级 memcpy）。

        返回 (cep, cep_l, env_log, log_spec)：
            cep      实倒谱（长度 N 的 float list）
            cep_l    lifter 后倒谱（长度 N）
            env_log  对数包络 g（长度 N//2+1）
            log_spec 对数幅度谱 S（长度 N//2+1）
        """
        n = self._n
        nbins = self._nbins
        a = self._a
        b = self._b
        c = self._c
        d = self._d
        lib = self._lib
        hypot = math.hypot
        safe_log = _safe_log_mag

        # 1) r2c: X = DFT(frame)，整帧一次批量写入
        a[:] = frame
        lib.fftw_execute(self._pf)

        # 2) S = log|X|（近零置零），逐元素计算后批量填入 c2r 输入（虚部置 0）
        log_spec = [0.0] * nbins
        for k in range(nbins):
            log_spec[k] = safe_log(hypot(b[2 * k], b[2 * k + 1]))
        c[0:2 * nbins:2] = log_spec
        c[1:2 * nbins:2] = [0.0] * nbins

        # 3) c2r: D = N * IDFT(S) = N * 实倒谱（未归一化），批量读回
        lib.fftw_execute(self._pi)
        scale = 1.0 / n
        cep = [v * scale for v in d]

        # 4) 矩形低通 lifter：保留 0..cutoff-1 及共轭镜像
        cep_l = [0.0] * n
        for i in range(cutoff):
            cep_l[i] = cep[i]
        for i in range(1, cutoff):
            cep_l[n - i] = cep[n - i]
        # 批量写回 r2c 输入
        a[:] = cep_l

        # 5) r2c: g = DFT(c_L)，取实部（理论虚部为 0）
        lib.fftw_execute(self._pf)
        env_log = list(b[0:2 * nbins:2])

        return cep, cep_l, env_log, log_spec


class _PyEngine:
    """纯 Python radix-2 Cooley-Tukey FFT（回退实现）。"""

    name = "python"

    def __init__(self, n):
        self._n = n
        self._nbins = n // 2 + 1
        # 旋转因子表（按 n>>stage 步进索引）
        self._cos = [math.cos(-2.0 * math.pi * k / n) for k in range(n // 2)]
        self._sin = [math.sin(-2.0 * math.pi * k / n) for k in range(n // 2)]

    def _fft(self, re, im):
        n = self._n
        cos_t = self._cos
        sin_t = self._sin
        # 位逆序置换
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                re[i], re[j] = re[j], re[i]
                im[i], im[j] = im[j], im[i]
        # 蝶形
        length = 2
        while length <= n:
            half = length >> 1
            step = n // length
            i = 0
            while i < n:
                k = 0
                j = i
                end = i + half
                while j < end:
                    wr = cos_t[k]
                    wi = sin_t[k]
                    jr = j + half
                    ar = re[jr]
                    ai = im[jr]
                    tr = wr * ar - wi * ai
                    ti = wr * ai + wi * ar
                    re[jr] = re[j] - tr
                    im[jr] = im[j] - ti
                    re[j] = re[j] + tr
                    im[j] = im[j] + ti
                    j += 1
                    k += step
                i += length
            length <<= 1

    def _ifft(self, re, im):
        """通用复数 IFFT：IDFT(x)[n] = conj(DFT(conj(x)))[n] / N（就地）。"""
        n = self._n
        for k in range(n):
            im[k] = -im[k]
        self._fft(re, im)
        scale = 1.0 / n
        for k in range(n):
            re[k] *= scale
            im[k] = -im[k] * scale

    def _rfft_real(self, x):
        """实序列正变换，返回半谱实部/虚部两个 list。"""
        n = self._n
        re = list(x)
        im = [0.0] * n
        self._fft(re, im)
        nbins = self._nbins
        return re[:nbins], im[:nbins]

    def _irfft_logmag(self, half_real):
        """对数幅度半谱（实值、非偶对称）的逆变换 -> 实倒谱。

        先按 Hermitian 共轭对称补全完整 N 点谱，再走通用 IFFT：
        full[N-k] = half[k]，k = 1 .. N/2-1（实序列 DFT 的对称性）。
        """
        n = self._n
        re = [0.0] * n
        im = [0.0] * n
        for k, v in enumerate(half_real):
            re[k] = v
        for k in range(1, n // 2):
            re[n - k] = half_real[k]
        self._ifft(re, im)
        return re

    def pipeline(self, frame, cutoff):
        n = self._n
        nbins = self._nbins
        hypot = math.hypot
        safe_log = _safe_log_mag

        re, im = self._rfft_real(frame)
        log_spec = [safe_log(hypot(re[k], im[k])) for k in range(nbins)]
        cep = self._irfft_logmag(log_spec)

        cep_l = [0.0] * n
        for i in range(cutoff):
            cep_l[i] = cep[i]
        for i in range(1, cutoff):
            cep_l[n - i] = cep[n - i]

        gre, gim = self._rfft_real(cep_l)
        env_log = gre  # 实偶序列正变换的虚部理论为 0
        return cep, cep_l, env_log, log_spec


_ENGINES = {}


def _get_engine(n):
    """按帧长缓存 FFT 引擎（计划/旋转因子只构建一次）。"""
    eng = _ENGINES.get(n)
    if eng is not None:
        return eng
    try:
        eng = _FFTWEngine(n)
    except (OSError, ImportError, AttributeError):
        eng = _PyEngine(n)
    _ENGINES[n] = eng
    return eng


# --------------------------------------------------------------------------
# 倒谱分析
# --------------------------------------------------------------------------
class Cepstrum:
    def __init__(self, lifter, frame):
        """lifter: 低通 lifter 平滑阶数，整数，范围 [1, frame//2+1]；
                阶数越大截止倒频率越低，谱包络越平滑。
        frame: 帧长，2 的幂且 >= 2。
        两类非法参数分别抛出 InvalidLifterError / InvalidFrameError
        （均为 ValueError 子类，可按类型或消息区分）。
        """
        # 帧长校验（与 lifter 独立、可区分）
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 2:
            raise InvalidFrameError(
                "frame must be a power-of-two integer >= 2"
            )
        if frame & (frame - 1) != 0:
            raise InvalidFrameError("frame must be a power of two")

        nbins = frame // 2 + 1
        # lifter 阶数校验
        if (
            not isinstance(lifter, int)
            or isinstance(lifter, bool)
            or lifter < 1
            or lifter > nbins
        ):
            raise InvalidLifterError(
                "lifter order must be an integer in [1, frame//2 + 1]"
            )

        self.lifter = lifter
        self.frame = frame
        self._nbins = nbins
        # 有效截止倒频率（含直流项保留的系数个数）
        self._cutoff = nbins - lifter + 1
        self._engine = _get_engine(frame)

    # -- 输入校验 ----------------------------------------------------------
    @staticmethod
    def _check_samples(samples):
        if not isinstance(samples, (list, tuple)) or len(samples) == 0:
            raise ValueError("samples must be a non-empty sequence of numbers")
        out = []
        append = out.append
        isfinite = math.isfinite
        for v in samples:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("samples must contain only real numbers")
            fv = float(v)
            if not isfinite(fv):
                raise ValueError("samples must be finite (NaN/Inf not allowed)")
            append(fv)
        return out

    # -- 逐帧分析 ----------------------------------------------------------
    def _analyze(self, samples):
        n = self.frame
        cutoff = self._cutoff
        total = len(samples)
        nframes = (total + n - 1) // n
        pipeline = self._engine.pipeline
        exp = math.exp

        cep_all = []
        lif_all = []
        rec_all = []
        env_all = []

        for f in range(nframes):
            base = f * n
            if base + n <= total:
                frame = samples[base:base + n]
            else:
                # 末帧不足：零填充
                frame = samples[base:] + [0.0] * (base + n - total)

            cep, cep_l, env_log, log_spec = pipeline(frame, cutoff)

            # 卷积定理：激励对数谱 h = S - g（倒谱域相减），
            # 重建幅度谱 = exp(g + h) = exp(S) = |X|
            env = [0.0] * self._nbins
            rec = [0.0] * self._nbins
            for k, g in enumerate(env_log):
                e = exp(g)
                env[k] = e
                rec[k] = exp(g + (log_spec[k] - g))

            cep_all.extend(cep)
            lif_all.extend(cep_l)
            env_all.extend(env)
            rec_all.extend(rec)

        return cep_all, lif_all, env_all, rec_all

    # -- 公开 API ----------------------------------------------------------
    def cepstrum(self, samples):
        """实倒谱（每帧 N 点，逐帧拼接）。"""
        data = self._check_samples(samples)
        return self._analyze(data)[0]

    def lifter_of(self, samples):
        """低通 lifter 后的倒谱（每帧 N 点，逐帧拼接）。"""
        data = self._check_samples(samples)
        return self._analyze(data)[1]

    def envelope(self, samples):
        """谱包络 exp(DFT(liftered cepstrum))，恒非负（每帧 N//2+1 点）。"""
        data = self._check_samples(samples)
        return self._analyze(data)[2]

    def reconstruct(self, samples):
        """由包络×激励重建的幅度谱，与原幅度谱一致（每帧 N//2+1 点）。"""
        data = self._check_samples(samples)
        return self._analyze(data)[3]

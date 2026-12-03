"""题面数值约束测试：定义式精度、单调性、非负、卷积定理、性能、错误区分。

仅使用标准库；朴素 DFT 仅用于小 N 交叉验证，不进入性能路径。
带精确零谱 bin 的信号使用与实现一致的近零置零对数（见 _log_magnitude）。
"""

import math
import time

import pytest

import audiocepstrum
from audiocepstrum import core
from audiocepstrum.core import (
    Cepstrum,
    InvalidFrameError,
    InvalidLifterError,
)

# 与实现保持一致的近零阈值
_LOG_EPS = 1e-12


def _naive_dft(x):
    n = len(x)
    return [
        sum(x[t] * math.e ** (-2j * math.pi * k * t / n) for t in range(n))
        for k in range(n)
    ]


def _naive_idft(x):
    n = len(x)
    return [
        sum(x[k] * math.e ** (2j * math.pi * k * t / n) for k in range(n)) / n
        for t in range(n)
    ]


def _log_magnitude(spec):
    """近零置零的对数幅度谱，与 core._safe_log_mag 语义一致。"""
    return [0.0 if abs(v) < _LOG_EPS else math.log(abs(v)) for v in spec]


def _signal(n=256):
    # 多正弦 + 确定性伪随机扰动，保证高/低倒频率都有能量
    return [
        0.5 * math.sin(2 * math.pi * 7 * i / n)
        + 0.3 * math.sin(2 * math.pi * 29 * i / n)
        + 0.05 * (((i * 1103515245 + 12345) & 0x7FFF) / 16384.0 - 0.5)
        for i in range(n)
    ]


def _well_conditioned(n):
    """强直流 + 非整周期分量：所有谱 bin 远离零，朴素浮点 DFT 仍精确。"""
    return [
        5.0
        + math.sin(2 * math.pi * 3.3 * i / n)
        + 0.5 * math.cos(2 * math.pi * 7.7 * i / n)
        + 0.2 * ((i * 13) % 7) / 7.0
        for i in range(n)
    ]


def _roughness(env):
    """对数包络一阶差分能量：越小越平滑。"""
    g = [math.log(max(v, 1e-300)) for v in env]
    return sum((g[k + 1] - g[k]) ** 2 for k in range(len(g) - 1))


# --------------------------------------------------------------------------
# 1. 实倒谱必须由对数幅度谱逆变换得到，与直接定义式 <= 1e-9
# --------------------------------------------------------------------------
def test_cepstrum_matches_direct_definition():
    n = 128
    sig = _well_conditioned(n)
    spec = _naive_dft(sig)
    log_mag = _log_magnitude(spec)
    direct = [v.real for v in _naive_idft(log_mag)]

    got = Cepstrum(1, n).cepstrum(sig)
    assert isinstance(got, list)
    err = max(abs(got[i] - direct[i]) for i in range(n))
    assert err <= 1e-9

    # 实倒谱必须是实数且偶对称（对数幅度谱是实偶函数）
    for k in range(1, n // 2):
        assert abs(got[k] - got[n - k]) <= 1e-9


def test_cepstrum_from_log_magnitude_not_power():
    """倒谱输入必须是对数幅度谱：与 log|X| 路径一致，而非 |X|^2 路径。"""
    n = 64
    sig = _well_conditioned(n)
    spec = _naive_dft(sig)
    log_mag = _log_magnitude(spec)
    direct = [v.real for v in _naive_idft(log_mag)]
    got = Cepstrum(1, n).cepstrum(sig)
    assert max(abs(a - b) for a, b in zip(got, direct)) <= 1e-9


def test_cepstrum_definition_with_zero_bins():
    """含精确零谱 bin 的方波：近零置零语义下仍满足定义式 <= 1e-9。"""
    n = 64
    sig = [0.3 if (i // 12) % 2 == 0 else -0.3 for i in range(n)]
    spec = _naive_dft(sig)
    log_mag = _log_magnitude(spec)
    assert any(v == 0.0 for v in log_mag)  # 确实存在被置零的谱空穴
    direct = [v.real for v in _naive_idft(log_mag)]
    got = Cepstrum(1, n).cepstrum(sig)
    assert all(math.isfinite(v) for v in got)
    assert max(abs(a - b) for a, b in zip(got, direct)) <= 1e-9


# --------------------------------------------------------------------------
# 2. lifter 阶数增加 -> 包络单调更平滑
# --------------------------------------------------------------------------
def test_envelope_smoother_as_lifter_order_grows():
    n = 256
    sig = _signal(n)
    orders = range(1, n // 2 + 2)
    rough = [_roughness(Cepstrum(L, n).envelope(sig)) for L in orders]
    # 单调不增
    for i in range(len(rough) - 1):
        assert rough[i + 1] <= rough[i] + 1e-12
    # 该信号下严格下降（最大阶数的常包络粗糙度为 0）
    assert rough[-1] == pytest.approx(0.0, abs=1e-12)
    assert all(rough[i + 1] < rough[i] - 1e-12 for i in range(len(rough) - 2))


def test_max_lifter_order_gives_constant_envelope():
    n = 128
    sig = _signal(n)
    env = Cepstrum(n // 2 + 1, n).envelope(sig)
    # 仅保留直流倒谱项 -> 对数包络为常数 -> 包络为常数
    assert max(env) - min(env) <= 1e-10 * max(1.0, max(env))


# --------------------------------------------------------------------------
# 3. 包络非负
# --------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 4, 32, 65])
def test_envelope_non_negative(order):
    n = 128
    sig = _signal(n) + [0.0] * 17  # 含零填充末帧
    env = Cepstrum(order, n).envelope(sig)
    assert all(isinstance(v, float) and v >= 0.0 for v in env)


# --------------------------------------------------------------------------
# 4. 卷积定理：包络 × 激励 重建原幅度谱，误差 <= 1e-6
# --------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 8, 32, 65])
def test_reconstruction_convolution_theorem(order):
    n = 128
    sig = _well_conditioned(n)
    magnitude = [abs(v) for v in _naive_dft(sig)[: n // 2 + 1]]
    env = Cepstrum(order, n).envelope(sig)
    rec = Cepstrum(order, n).reconstruct(sig)
    assert len(rec) == len(magnitude)
    err = max(abs(rec[k] - magnitude[k]) for k in range(len(magnitude)))
    assert err <= 1e-6

    # 显式验证乘法关系：激励 = 重建 / 包络，乘积回到原谱
    for k in range(len(magnitude)):
        excitation = rec[k] / env[k] if env[k] > 0.0 else 0.0
        assert abs(env[k] * excitation - magnitude[k]) <= 1e-6


def test_reconstruction_zero_bins_finite_and_unit_floor():
    """含谱空穴时：重建谱有限，空穴位置为 exp(0)=1（近零置零语义）。"""
    n = 64
    sig = [0.3 if (i // 12) % 2 == 0 else -0.3 for i in range(n)]
    spec = _naive_dft(sig)
    rec = Cepstrum(8, n).reconstruct(sig)
    assert all(math.isfinite(v) and v >= 0.0 for v in rec)
    for k in range(n // 2 + 1):
        if abs(spec[k]) < _LOG_EPS:
            assert abs(rec[k] - 1.0) <= 1e-12  # exp(0)
        else:
            assert abs(rec[k] - abs(spec[k])) <= 1e-6


def test_reconstruction_independent_of_lifter_order():
    """卷积定理要求重建谱只由原信号决定，与 lifter 阶数无关。"""
    n = 64
    sig = _signal(n)
    ref = Cepstrum(1, n).reconstruct(sig)
    for order in (2, 10, 33):
        got = Cepstrum(order, n).reconstruct(sig)
        assert all(abs(a - b) <= 1e-12 for a, b in zip(got, ref))


# --------------------------------------------------------------------------
# 5. 100 万样本 <= 800 ms
# --------------------------------------------------------------------------
def test_performance_million_samples():
    n = 256
    big = [
        0.3 * math.sin(2 * math.pi * 10 * i / n)
        for i in range(1_000_000)
    ]
    cep = Cepstrum(8, n)
    t0 = time.perf_counter()
    env = cep.envelope(big)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    nframes = (len(big) + n - 1) // n  # 末帧零填充
    assert len(env) == nframes * (n // 2 + 1)
    assert elapsed_ms <= 800.0


# --------------------------------------------------------------------------
# 6. 非法 lifter 阶数与非法帧长可区分报错
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad_order", [0, -1, 130, 1.5, True])
def test_invalid_lifter_order(bad_order):
    with pytest.raises(InvalidLifterError):
        Cepstrum(bad_order, 256)


@pytest.mark.parametrize("bad_frame", [0, 1, 3, 7, -256, 1.5])
def test_invalid_frame_length(bad_frame):
    with pytest.raises(InvalidFrameError):
        Cepstrum(8, bad_frame)


def test_error_types_are_distinct_and_value_errors():
    assert issubclass(InvalidLifterError, ValueError)
    assert issubclass(InvalidFrameError, ValueError)
    assert InvalidLifterError is not InvalidFrameError
    # 两个参数同时非法时，帧长错误优先且类型可区分
    with pytest.raises(InvalidFrameError):
        Cepstrum(0, 0)


def test_lifter_boundary_valid():
    # 边界值合法
    Cepstrum(1, 256)
    Cepstrum(129, 256)  # frame//2 + 1


@pytest.mark.parametrize(
    "bad",
    [[], [float("nan")], [float("inf")], [float("-inf")], [1, "x"], [True]],
)
def test_invalid_samples(bad):
    with pytest.raises(ValueError):
        Cepstrum(8, 256).cepstrum(bad)
    with pytest.raises(ValueError):
        Cepstrum(8, 256).envelope(bad)


def test_deterministic_and_no_mutation():
    sig = _signal(64)
    snapshot = list(sig)
    c = Cepstrum(4, 64)
    a = c.cepstrum(sig)
    b = c.cepstrum(sig)
    assert a == b
    assert sig == snapshot  # 输入不被修改
    assert a is not b


def test_lifter_of_is_cepstrum_windowed():
    n = 64
    sig = _signal(n)
    c = Cepstrum(10, n)
    cep = c.cepstrum(sig)
    lif = c.lifter_of(sig)
    cutoff = n // 2 + 1 - 10 + 1
    for i in range(n):
        kept = i < cutoff or i > n - cutoff
        assert lif[i] == (cep[i] if kept else 0.0)


# --------------------------------------------------------------------------
# 7. 纯 Python 回退引擎（模拟无 FFTW 环境）：精度、单调性、与主引擎一致
# --------------------------------------------------------------------------
@pytest.fixture
def python_engine(monkeypatch):
    """强制 _get_engine 回退到内置 radix-2 FFT。"""
    monkeypatch.setattr(core, "_ENGINES", {})

    class _Boom(core._FFTWEngine):
        def __init__(self, n):
            raise OSError("simulated: libfftw3 unavailable")

    monkeypatch.setattr(core, "_FFTWEngine", _Boom)
    yield
    monkeypatch.setattr(core, "_ENGINES", {})


def test_fallback_engine_used_when_fftw_missing(python_engine):
    assert core._get_engine(64).name == "python"


def test_fallback_cepstrum_matches_definition(python_engine):
    n = 64
    sig = _well_conditioned(n)
    spec = _naive_dft(sig)
    direct = [v.real for v in _naive_idft(_log_magnitude(spec))]
    got = Cepstrum(1, n).cepstrum(sig)
    assert max(abs(a - b) for a, b in zip(got, direct)) <= 1e-9


def test_fallback_reconstruction_convolution_theorem(python_engine):
    n = 64
    sig = _well_conditioned(n)
    magnitude = [abs(v) for v in _naive_dft(sig)[: n // 2 + 1]]
    rec = Cepstrum(8, n).reconstruct(sig)
    assert max(abs(a - b) for a, b in zip(rec, magnitude)) <= 1e-6


def test_fallback_envelope_non_negative_and_monotone(python_engine):
    n = 64
    sig = _signal(n)
    rough = [
        _roughness(Cepstrum(L, n).envelope(sig))
        for L in range(1, n // 2 + 2)
    ]
    assert all(
        rough[i + 1] <= rough[i] + 1e-12 for i in range(len(rough) - 1)
    )
    assert all(v >= 0.0 for L in (1, 8, 33)
               for v in Cepstrum(L, n).envelope(sig))


def test_engines_agree_on_well_conditioned_signal(monkeypatch):
    """FFTW 与纯 Python 引擎在良态谱上结果一致（<= 1e-9）。"""
    n = 64
    sig = _well_conditioned(n)

    monkeypatch.setattr(core, "_ENGINES", {})
    ref_cep = Cepstrum(1, n).cepstrum(sig)
    ref_env = Cepstrum(8, n).envelope(sig)
    assert core._get_engine(n).name == "fftw"

    class _Boom(core._FFTWEngine):
        def __init__(self, n):
            raise OSError("simulated: libfftw3 unavailable")

    monkeypatch.setattr(core, "_FFTWEngine", _Boom)
    monkeypatch.setattr(core, "_ENGINES", {})
    py_cep = Cepstrum(1, n).cepstrum(sig)
    py_env = Cepstrum(8, n).envelope(sig)

    assert max(abs(a - b) for a, b in zip(ref_cep, py_cep)) <= 1e-9
    assert max(abs(a - b) for a, b in zip(ref_env, py_env)) <= 1e-9

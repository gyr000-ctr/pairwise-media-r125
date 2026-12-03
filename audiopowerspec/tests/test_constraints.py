"""audiopowerspec 题面量化约束的回归测试（仅标准库 + pytest）。

覆盖：
* 单段时与朴素 DFT 直接周期图逐点 <= 1e-9（含非 2 的幂段长）；
* 窗增益校正后 total_power 与 mean_square 一致 <= 1e-9；
* 重叠段数公式 floor((N-L)/hop)+1（<= 1e-12）与默认用例 31；
* 非法段长 / 非法重叠率抛出可区分的 ValueError 子类；
* 方差随段数增加单调下降（variance() 扫描 + estimate 的 Monte Carlo）；
* 并行分片与串行内核一致；100 万样本性能 <= 800 ms；
* 确定性、不修改输入、窗系数契约。
"""

import math
import random
import time

import pytest

import audiopowerspec
from audiopowerspec import PowerSpec
from audiopowerspec.core import (
    InputSignalError,
    OverlapRatioError,
    SegmentLengthError,
)

TWO_PI = 2.0 * math.pi


def _fixture(n=1024):
    """与 tests/test_core.py 相同的确定性周期信号（周期 31 的置换斜坡）。"""
    return [0.2 * ((i * 7) % 31) / 31.0 for i in range(n)]


def _naive_one_sided_psd(x, L, w):
    """直接 DFT 周期图 + 窗能量校正 + 单边加倍（本实现的归一化口径）。"""
    u_energy = sum(v * v for v in w)
    out = []
    for k in range(L // 2 + 1):
        sr = 0.0
        si = 0.0
        for n in range(L):
            angle = -TWO_PI * k * n / L
            v = x[n] * w[n]
            sr += v * math.cos(angle)
            si += v * math.sin(angle)
        power = (sr * sr + si * si) / u_energy
        is_nyquist = L % 2 == 0 and k == L // 2
        if k != 0 and not is_nyquist:
            power *= 2.0
        out.append(power)
    return out


# ---------------------------------------------------------------------------
# 单段 == 直接 FFT/DFT 周期图
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [8, 16, 32, 48, 64, 128])
def test_single_segment_matches_direct_periodogram(L):
    rng = random.Random(0x5EED + L)
    x = [rng.uniform(-1.0, 1.0) for _ in range(L)]
    spec = PowerSpec(L, 0.5)  # N == L -> 恰好 1 段
    got = spec.estimate(x)
    assert len(got) == L // 2 + 1
    ref = _naive_one_sided_psd(x, L, spec.window())
    err = max(abs(a - b) for a, b in zip(got, ref))
    assert err <= 1e-9, (L, err)


def test_single_segment_visible_fixture():
    x = _fixture(64)
    spec = PowerSpec(64, 0.5)
    got = spec.estimate(x)
    ref = _naive_one_sided_psd(x, 64, spec.window())
    assert max(abs(a - b) for a, b in zip(got, ref)) <= 1e-9


# ---------------------------------------------------------------------------
# 总功率 == 信号均方
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [64, 1024, 4096])
def test_total_power_matches_mean_square(n):
    spec = PowerSpec(64, 0.5)
    x = _fixture(n)
    assert abs(spec.total_power(x) - spec.mean_square(x)) <= 1e-9
    direct = sum(v * v for v in x) / len(x)
    assert abs(spec.mean_square(x) - direct) <= 1e-12


def test_total_power_various_signals():
    spec = PowerSpec(32, 0.25)
    rng = random.Random(7)
    signals = [
        [0.5] * 256,
        [math.sin(2 * math.pi * 0.05 * i) for i in range(512)],
        [rng.gauss(0.0, 1.0) for _ in range(2048)],
    ]
    for x in signals:
        assert abs(spec.total_power(x) - spec.mean_square(x)) <= 1e-9


# ---------------------------------------------------------------------------
# 重叠率可配与段数公式
# ---------------------------------------------------------------------------


def test_default_segments_31():
    assert PowerSpec(64, 0.5).segments(1024) == 31


@pytest.mark.parametrize(
    "L,ov,N",
    [
        (64, 0.5, 1024),
        (64, 0.0, 1024),
        (64, 0.25, 1024),
        (64, 0.75, 1024),
        (32, 0.5, 1000),
        (128, 0.75, 4096),
        (48, 0.5, 2000),
        (64, 0.5, 64),
        (64, 0.5, 95),
        (64, 0.5, 96),
    ],
)
def test_segment_count_formula(L, ov, N):
    spec = PowerSpec(L, ov)
    hop = spec.hop
    expected = math.floor((N - L) / hop) + 1
    got = spec.segments(N)
    assert got == expected
    # 与题面浮点写法 floor((N-L)/hop_float)+1 在整数跳长可精确表示时一致
    hop_float = L * (1.0 - ov)
    if abs(hop_float - round(hop_float)) < 1e-9:
        expected_float = math.floor((N - L) / hop_float) + 1
        assert abs(got - expected_float) <= 1e-12


def test_overlap_changes_hop_and_count():
    counts = {ov: PowerSpec(64, ov).segments(1024) for ov in (0.0, 0.25, 0.5, 0.75)}
    assert counts == {0.0: 16, 0.25: 21, 0.5: 31, 0.75: 61}
    hops = [PowerSpec(64, ov).hop for ov in (0.0, 0.25, 0.5, 0.75)]
    assert hops == [64, 48, 32, 16]


# ---------------------------------------------------------------------------
# 非法参数可区分报错
# ---------------------------------------------------------------------------


def test_bad_segment_length_distinct_error():
    for bad in (0, -1, -64):
        with pytest.raises(SegmentLengthError):
            PowerSpec(bad, 0.5)
    with pytest.raises(SegmentLengthError):
        PowerSpec(64.0, 0.5)
    with pytest.raises(SegmentLengthError):
        PowerSpec("64", 0.5)
    assert issubclass(SegmentLengthError, ValueError)


def test_bad_overlap_ratio_distinct_error():
    for bad in (1.0, 1.5, -0.01, float("nan")):
        with pytest.raises(OverlapRatioError):
            PowerSpec(64, bad)
    with pytest.raises(OverlapRatioError):
        PowerSpec(1, 0.99)  # round(1*0.01)=0 -> hop 为 0
    assert issubclass(OverlapRatioError, ValueError)


def test_bad_segment_and_overlap_errors_are_distinct_types():
    with pytest.raises(SegmentLengthError) as seg_info:
        PowerSpec(0, 0.5)
    with pytest.raises(OverlapRatioError) as ov_info:
        PowerSpec(64, 1.0)
    assert type(seg_info.value) is not type(ov_info.value)
    assert "段长" in str(seg_info.value) and "重叠" in str(ov_info.value)


def test_bad_input_signals():
    spec = PowerSpec(64, 0.5)
    with pytest.raises(InputSignalError):
        spec.estimate([])
    with pytest.raises(ValueError):
        spec.estimate([float("nan")])
    with pytest.raises(InputSignalError):
        spec.estimate([float("inf")] * 64)
    assert issubclass(InputSignalError, ValueError)


# ---------------------------------------------------------------------------
# 窗契约
# ---------------------------------------------------------------------------


def test_window_contract_and_copy():
    spec = PowerSpec(64, 0.5)
    w = spec.window()
    assert len(w) == 64
    assert all(isinstance(v, float) for v in w)
    assert abs(w[0]) < 1e-15  # 周期 Hann 在 n=0 处为 0
    expected = [0.5 - 0.5 * math.cos(TWO_PI * i / 64) for i in range(64)]
    assert max(abs(a - b) for a, b in zip(w, expected)) < 1e-15
    w[0] = 12345.0
    assert spec.window()[0] == expected[0]  # 返回的是副本
    assert abs(spec.window_energy() - sum(v * v for v in expected)) < 1e-12


def test_custom_window_and_mismatch():
    w = [1.0] * 16
    spec = PowerSpec(16, 0.5, window=w)
    assert spec.window() == w
    with pytest.raises(SegmentLengthError):
        PowerSpec(16, 0.5, window=[0.5] * 8)
    with pytest.raises(audiopowerspec.PowerSpecError):
        PowerSpec(16, 0.5, window="blackman")


# ---------------------------------------------------------------------------
# 确定性与不修改输入
# ---------------------------------------------------------------------------


def test_deterministic_and_no_mutation():
    spec = PowerSpec(64, 0.5)
    x = _fixture()
    snapshot = list(x)
    a = spec.estimate(x)
    b = spec.estimate(_fixture())
    assert a == b
    assert x == snapshot
    assert all(isinstance(v, float) for v in a)


# ---------------------------------------------------------------------------
# 方差随段数单调下降
# ---------------------------------------------------------------------------


def test_variance_monotonic_with_segment_count():
    spec = PowerSpec(64, 0.5)
    ns = (512, 1024, 2048, 4096)
    values = [spec.variance(_fixture(n)) for n in ns]
    assert all(math.isfinite(v) and v >= 0.0 for v in values)
    # 周期-31 信号在 hop=32（相位步进 1 mod 31）下，段相位循环遍历，
    # variance() = mean_k sigma_k^2 / M 随 M 近似按 1/M 下降，严格递减。
    assert all(values[i + 1] < values[i] for i in range(len(values) - 1)), values


def test_estimate_monte_carlo_variance_decreases_with_segments():
    """对独立白噪声实现做 Monte Carlo：平均谱的跨实现方差应随 M 下降。"""
    rng = random.Random(20261204)
    trials = 24
    mean_vars = {}
    for m_seg in (4, 8, 16):
        L = 64
        hop = 32
        n = L + (m_seg - 1) * hop
        bin_vars = []
        for k in range(1, 32):
            samples_at_bin = []
            for _ in range(trials):
                x = [rng.gauss(0.0, 1.0) for _ in range(n)]
                samples_at_bin.append(PowerSpec(L, 0.5).estimate(x)[k])
            mu = sum(samples_at_bin) / trials
            bin_vars.append(
                sum((v - mu) ** 2 for v in samples_at_bin) / (trials - 1)
            )
        mean_vars[m_seg] = sum(bin_vars) / len(bin_vars)
    assert mean_vars[16] < mean_vars[4] * 0.6
    assert mean_vars[8] < mean_vars[4]
    assert mean_vars[16] < mean_vars[8]


# ---------------------------------------------------------------------------
# 并行路径与串行内核一致 + 性能
# ---------------------------------------------------------------------------


def test_parallel_path_matches_serial(monkeypatch):
    n = 250_000
    x = [0.5 * math.sin(TWO_PI * 0.003 * i) for i in range(n)]
    spec = PowerSpec(64, 0.5)

    monkeypatch.setenv("AUDIOPOWERSPEC_SERIAL", "1")
    serial = spec.estimate(x)
    monkeypatch.delenv("AUDIOPOWERSPEC_SERIAL", raising=False)

    parallel = spec.estimate(x)  # n>=200k 且 M 足够 -> fork 分片并行
    assert len(parallel) == len(serial) == 33
    scale = max(1.0, max(abs(v) for v in serial))
    rel = max(abs(a - b) for a, b in zip(parallel, serial)) / scale
    assert rel < 1e-10


def test_perf_1m_samples_under_800ms():
    n = 1_000_000
    x = [
        0.5 * math.sin(TWO_PI * 0.01 * i)
        + 0.1 * ((i * 7) % 31) / 31.0
        for i in range(n)
    ]
    spec = PowerSpec(64, 0.5)
    timings = []
    for _ in range(2):
        t0 = time.perf_counter()
        out = spec.estimate(x)
        timings.append((time.perf_counter() - t0) * 1000.0)
    assert len(out) == 33
    best = min(timings)
    assert best < 800.0, f"1M samples took {best:.1f} ms (runs={timings})"


def test_serial_kernel_1m_under_800ms(monkeypatch):
    """禁用并行时纯串行内核也应满足预算（内部回退路径的性能下限）。"""
    n = 1_000_000
    x = [0.5 * math.sin(TWO_PI * 0.01 * i) for i in range(n)]
    spec = PowerSpec(64, 0.5)
    monkeypatch.setenv("AUDIOPOWERSPEC_SERIAL", "1")
    t0 = time.perf_counter()
    out = spec.estimate(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(out) == 33
    # 留足机器争用余量：串行实测约 0.52 s，预算 800 ms
    assert elapsed_ms < 700.0, f"serial 1M took {elapsed_ms:.1f} ms"

"""audioformant 核心 API（LPC + Levinson-Durbin 递推 + 根求解，仅标准库）。

约定
----
* 输入样本：任意可迭代的实数（list / tuple / range ...），内部转成 float。
* LPC 系数 ``a[0..order]`` 约定 ``a[0] == 1.0``，预测关系为
  ``x[n] ≈ -sum_{k=1}^{order} a[k] * x[n-k]``，即全极点模型
  ``A(z) = 1 + a[1] z^-1 + ... + a[order] z^-order``。
* 自相关采用有偏（统一除以样本数 N）定义，这是 LPC 自相关法的标准形式：
  自相关序列半正定 ⇒ 正规方程正定 ⇒ Levinson 递推反射系数 |k| < 1，
  因此模型稳定、预测误差逐阶单调不增。
"""

import math
import operator
from itertools import islice

__all__ = [
    "Formant",
    "lpc",
    "formants",
    "prediction_error",
    "error_curve",
    "roots",
    "AudioFormantError",
    "InvalidOrderError",
    "InvalidInputError",
    "UnstableModelError",
]

# 预测误差/能量溢出保护阈值
_OVERFLOW_LIMIT = 1e300

# 根求解可接受的归一化残差上限，超过即判定模型数值病态
_ROOT_RESIDUAL_TOL = 1e-6


# ---------------------------------------------------------------------------
# 异常：均为 ValueError 子类，便于按类型区分不同非法原因
# ---------------------------------------------------------------------------

class AudioFormantError(ValueError):
    """所有本模块可预期错误的基类。"""


class InvalidOrderError(AudioFormantError):
    """构造时的非法阶数（非整数 / 非正）。"""


class InvalidInputError(AudioFormantError):
    """非法输入（空 / 过短 / 含 NaN 或 Inf）。"""


class UnstableModelError(AudioFormantError):
    """阶数相对数据过大或递推数值不稳定。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _as_floats(samples):
    """把输入转成非空 float 列表，遇到 NaN/Inf 抛 ValueError。"""
    if samples is None:
        raise InvalidInputError("samples 不能为 None")
    try:
        values = [float(x) for x in samples]
    except (TypeError, ValueError):
        raise InvalidInputError("samples 必须是实数序列") from None
    if not values:
        raise InvalidInputError("samples 不能为空")
    if not all(math.isfinite(x) for x in values):
        raise InvalidInputError("samples 含有 NaN 或 Inf")
    return values


def _check_order(order):
    if isinstance(order, bool) or not isinstance(order, int):
        raise InvalidOrderError("阶数必须是正整数")
    if order <= 0:
        raise InvalidOrderError("阶数必须为正")
    return order


# ---------------------------------------------------------------------------
# 自相关
# ---------------------------------------------------------------------------

def _autocorrelation(x, max_lag):
    """有偏自相关 r[0..max_lag]，统一除以 N（保证半正定）。"""
    n = len(x)
    max_lag = min(max_lag, n - 1)
    mul = operator.mul
    r = [0.0] * (max_lag + 1)
    r[0] = sum(map(mul, x, x)) / n
    for lag in range(1, max_lag + 1):
        # islice 避免切片复制，长序列上显著提速
        r[lag] = sum(map(mul, x, islice(x, lag, None))) / n
    return r


# ---------------------------------------------------------------------------
# Levinson-Durbin 递推
# ---------------------------------------------------------------------------

def _levinson(r, order):
    """从自相关 r 递推 order 阶 LPC。

    返回 (a, errs)：a[0] == 1.0；errs 为逐阶预测误差（阶 0..order）。

    r[0] == 0（静音）或阶数超过可用自相关长度时判定为不稳定并抛 ValueError。
    """
    if order >= len(r):
        raise UnstableModelError("阶数 %d 超过可用自相关长度 %d，模型不稳定" % (order, len(r) - 1))
    if r[0] == 0.0:
        raise UnstableModelError("输入为静音（能量为零），无法拟合 %d 阶 LPC" % order)
    if any(not math.isfinite(v) for v in r):
        raise UnstableModelError("自相关发散（输入幅值过大），模型不稳定")

    a = [1.0]
    err = r[0]
    errs = [err]
    for m in range(1, order + 1):
        # 反射系数 k = -acc / err, acc = r[m] + sum_{i=1}^{m-1} a[i]*r[m-i]
        acc = r[m]
        for i in range(1, m):
            acc += a[i] * r[m - i]
        if err <= 0.0 or not math.isfinite(err):
            raise UnstableModelError("阶数 %d 导致预测误差非正，模型不稳定" % m)
        k = -acc / err
        if not math.isfinite(k) or abs(k) >= 1.0:
            raise UnstableModelError("阶数 %d 的反射系数 |k|=%.6g 超出稳定域" % (m, abs(k)))
        # a_new[i] = a[i] + k * a[m-i]（i=1..m-1），a_new[m] = k
        new_a = a + [0.0]
        for i in range(1, m):
            new_a[i] = a[i] + k * a[m - i]
        new_a[m] = k
        a = new_a
        err = err * (1.0 - k * k)
        if not math.isfinite(err) or err > _OVERFLOW_LIMIT:
            raise UnstableModelError("阶数 %d 预测误差发散，模型不稳定" % m)
        errs.append(max(err, 0.0))
    return a, errs


# ---------------------------------------------------------------------------
# 稠密直接求解（独立对照实现）
# ---------------------------------------------------------------------------

def _solve_dense(matrix, rhs):
    """带部分主元的高斯消元，解 A x = b。"""
    n = len(matrix)
    m = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            raise UnstableModelError("正规方程奇异，模型不稳定")
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        for r in range(col + 1, n):
            f = m[r][col] / p
            if f:
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][j] * out[j] for j in range(i + 1, n))
        out[i] = s / m[i][i]
    return out


def _dense_lpc(r, order):
    """直接解 Toeplitz 正规方程 R a = -rhs（不经过递推）。"""
    if order >= len(r):
        raise UnstableModelError("阶数 %d 超过可用自相关长度，模型不稳定" % order)
    mat = [[r[abs(i - j)] for j in range(order)] for i in range(order)]
    rhs = [-r[i + 1] for i in range(order)]
    sol = _solve_dense(mat, rhs)
    return [1.0] + sol


# ---------------------------------------------------------------------------
# 求根（Aberth-Ehrlich）
# ---------------------------------------------------------------------------

def _poly_eval_horner(lower, z):
    """首一多项式 p(z)=z^n + lower[n-1]z^(n-1)+...+lower[0]，返回 (p(z), p'(z))。"""
    val = 1.0 + 0j
    deriv = 0j
    for coef in reversed(lower):
        deriv = deriv * z + val
        val = val * z + coef
    return val, deriv


def _roots(coeffs):
    """求多项式全部复根（纯标准库）。

    首项归一化后用 Aberth-Ehrlich（Newton 迭代 + 根间排斥项）同时求根，
    初值取单位圆等分点。返回按模长降序排列的复数列表。

    若最终归一化残差超过容差（模型数值病态），抛 ValueError。
    """
    c = [float(x) for x in coeffs]
    while len(c) > 1 and c[-1] == 0.0:
        c.pop()
    n = len(c) - 1
    if n <= 0:
        return []
    if n == 1:
        return [complex(-c[0] / c[1])]

    lead = c[-1]
    lower = [x / lead for x in c[:-1]]

    best_roots = None
    best_res = float("inf")
    for attempt, radius in enumerate((0.95, 1.15, 0.75, 1.35, 1.0)):
        roots = []
        for k in range(n):
            ang = 2.0 * math.pi * (k + 0.25 + 0.17 * attempt) / n
            rr = radius + 0.05 * attempt
            roots.append(complex(rr * math.cos(ang), rr * math.sin(ang)))

        for _ in range(400):
            max_dz = 0.0
            for i in range(n):
                zi = roots[i]
                pval, dval = _poly_eval_horner(lower, zi)
                if pval == 0.0 or dval == 0.0:
                    continue
                ratio = pval / dval
                repulsion = 0j
                for j in range(n):
                    if i != j:
                        diff = zi - roots[j]
                        if diff != 0.0:
                            repulsion += 1.0 / diff
                denom = 1.0 - ratio * repulsion
                if denom == 0.0:
                    continue
                dz = ratio / denom
                if not (math.isfinite(dz.real) and math.isfinite(dz.imag)):
                    continue
                roots[i] = zi - dz
                mag = abs(dz) / (1.0 + abs(zi))
                if mag > max_dz:
                    max_dz = mag
            if max_dz < 1e-14:
                break

        # Newton 打磨
        for _ in range(3):
            for i in range(n):
                pval, dval = _poly_eval_horner(lower, roots[i])
                if dval != 0.0 and pval != 0.0:
                    step = pval / dval
                    if math.isfinite(step.real) and math.isfinite(step.imag):
                        roots[i] -= step

        residual = 0.0
        finite = True
        for z in roots:
            if not (math.isfinite(z.real) and math.isfinite(z.imag)):
                finite = False
                break
            residual = max(residual, abs(_poly_eval_horner(lower, z)[0]) / (1.0 + abs(z) ** n))
        if not finite:
            continue
        if residual < best_res:
            best_res = residual
            best_roots = list(roots)
        if residual < 1e-12:
            break

    if best_roots is None or best_res > _ROOT_RESIDUAL_TOL:
        raise UnstableModelError("LPC 多项式数值病态（残差 %.3g），模型不稳定" % best_res)

    roots = best_roots

    # 实系数多项式：接近实轴的根落到实轴，并净化共轭对
    for i in range(n):
        z = roots[i]
        if abs(z.imag) < 1e-8 * (1.0 + abs(z.real)):
            roots[i] = complex(z.real, 0.0)
    used = [False] * n
    for i in range(n):
        if used[i] or roots[i].imag <= 0.0:
            continue
        best = None
        best_d = None
        for j in range(n):
            if i == j or used[j] or roots[j].imag >= 0.0:
                continue
            d = abs(roots[j] - roots[i].conjugate())
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is not None:
            re = 0.5 * (roots[i].real + roots[best].real)
            im = 0.5 * (abs(roots[i].imag) + abs(roots[best].imag))
            roots[i] = complex(re, im)
            roots[best] = complex(re, -im)
            used[i] = used[best] = True

    roots.sort(key=lambda z: -abs(z))
    return roots


def _analysis_roots(a):
    """A(z)=a[0]+a[1]z^-1+...+a[n]z^-n 的根。

    乘以 z^n 得 z^n + a[1]z^(n-1)+...+a[n]，升幂系数即 a 的逆序。
    """
    return _roots(list(reversed(a)))


def _conjugate_pairs(roots, sample_rate):
    """提取上半平面共轭根对，返回去重后的 [(频率, 模长)]，按频率严格递增。"""
    raw = []
    for z in roots:
        if z.imag > 0.0 and abs(z) > 1e-12:
            ang = math.atan2(z.imag, z.real)
            freq = ang * sample_rate / (2.0 * math.pi)
            if freq > 0.0:
                raw.append((freq, abs(z)))
    raw.sort(key=lambda p: (p[0], p[1]))
    out = []
    last = None
    for freq, rad in raw:
        if last is None or freq > last:
            out.append((freq, rad))
            last = freq
    return out


def _formants_from_roots(roots, sample_rate):
    """由共轭根对求得共振峰频率列表（严格递增）。"""
    return [freq for freq, _rad in _conjugate_pairs(roots, sample_rate)]


class _Analyzer:
    __slots__ = ("order", "sample_rate", "a", "errs")

    def __init__(self, order, sample_rate, a, errs):
        self.order = order
        self.sample_rate = sample_rate
        self.a = a
        self.errs = errs


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

class Formant:
    def __init__(self, order, sample_rate=8000.0):
        """构造。非法阶数（非整数 / 非正）在此报错。"""
        self.order = _check_order(order)
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
            raise ValueError("采样率必须是正数")
        if not math.isfinite(float(sample_rate)) or sample_rate <= 0.0:
            raise ValueError("采样率必须是正数")
        self.sample_rate = float(sample_rate)

    # -- 内部 ---------------------------------------------------------------

    def _validate(self, samples):
        x = _as_floats(samples)
        if len(x) < 2:
            raise InvalidInputError("样本过少，至少需要 2 个")
        if self.order >= len(x):
            raise UnstableModelError("阶数 %d 不小于样本数 %d，模型不稳定" % (self.order, len(x)))
        return x

    def _analyze(self, samples):
        x = self._validate(samples)
        r = _autocorrelation(x, self.order)
        a, errs = _levinson(r, self.order)
        return _Analyzer(self.order, self.sample_rate, a, errs)

    # -- 公开方法 -----------------------------------------------------------

    def autocorrelation(self, samples):
        """输入信号的有偏自相关 r[0..order]（与 lpc 使用的完全同源）。"""
        x = self._validate(samples)
        return _autocorrelation(x, self.order)

    def lpc(self, samples):
        """LPC 系数 a[0..order]，a[0] == 1.0（Levinson-Durbin 递推）。"""
        return list(self._analyze(samples).a)

    def dense_lpc(self, samples):
        """同一自相关下直接解正规方程得到的 LPC（独立对照，不走递推）。"""
        x = self._validate(samples)
        r = _autocorrelation(x, self.order)
        return _dense_lpc(r, self.order)

    def prediction_error(self, samples):
        """最高阶预测误差（float）。"""
        return float(self._analyze(samples).errs[-1])

    def error_curve(self, samples):
        """逐阶预测误差（阶 0..order），单调不增。"""
        return [float(e) for e in self._analyze(samples).errs]

    def roots(self, samples):
        """LPC 多项式 A(z) 的全部复根，按模长降序。"""
        return _analysis_roots(self._analyze(samples).a)

    def formants(self, samples):
        """由共轭根对求得的共振峰频率（Hz，严格递增）。"""
        an = self._analyze(samples)
        return _formants_from_roots(_analysis_roots(an.a), an.sample_rate)

    def pair_radii(self, samples):
        """每个共振峰对应共轭根对的模长（与 formants 一一对应）。"""
        an = self._analyze(samples)
        pairs = _conjugate_pairs(_analysis_roots(an.a), an.sample_rate)
        return [float(rad) for _freq, rad in pairs]

    def stable(self, samples):
        """所有极点位于闭单位圆内（|z| <= 1）返回 True。"""
        for z in self.roots(samples):
            if abs(z) > 1.0 + 1e-6:
                return False
        return True


# ---------------------------------------------------------------------------
# 模块级便捷函数
# ---------------------------------------------------------------------------

def lpc(samples, order, sample_rate=8000.0):
    return Formant(order, sample_rate).lpc(samples)


def formants(samples, order, sample_rate=8000.0):
    return Formant(order, sample_rate).formants(samples)


def prediction_error(samples, order):
    return Formant(order).prediction_error(samples)


def error_curve(samples, order):
    return Formant(order).error_curve(samples)


def roots(samples, order):
    return Formant(order).roots(samples)

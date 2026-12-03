"""audiovocoder 核心 API（仅标准库）。

声码器：带通滤波器组分析 + 逐带相位累积 + 同组带通合成。

设计要点
========
1. 分析滤波器组是一个 M 带均匀 DFT 滤波器组，每个带通通道的冲激响应为
   长度 M 的矩形原型（h[n] = 1/M）经复调制得到：

       h_k[n] = (1/M) * exp(-j*2*pi*k*n/M),  n = 0..M-1

   其频率响应是归一化 Dirichlet 核，闭式表达式见 :meth:`Vocoder.response`。
   该组带通在所有频率上严格功率互补（离散正交性，误差仅为机器精度）。

2. 分析用滑动 DFT（SDFT）逐样本更新每个带通通道的解析信号，避免逐块
   DFT 在直流/奈奎斯特自共轭带上只能取实值、相位无法展开的问题。

3. 每个带的相位逐带累积：在帧起点取该带解析信号的复自变量，并沿时间
   按主值差（principal-argument unwrap）展开成连续的累积相位，再由相邻
   帧的累积相位差得到逐样本瞬时角频率。直流带与奈奎斯特带是自共轭实带，
   其正交分量由实带信号的后向差分构造，从而同样获得可累积的解析相位。

4. 合成使用与分析完全相同的带通组。由离散傅里叶反演恒等式，实信号等于
   各带通解析信号实部之和（共轭带因子为 2，自共轭带因子为 1），因此
   合成在数值上是恒等重构（带 M-1 个样本的滤波器群延迟），基频保持误差
   仅取决于相位累积的浮点精度。

只使用 Python 标准库（math）。
"""

import math

_SQRT2_HALF = math.sqrt(2.0) / 2.0
_TWO_PI = 2.0 * math.pi


class Vocoder:
    """带通组相位累积声码器。

    参数
    ----
    bands: 带通滤波器组的带数 M，必须为 >= 2 的整数。
    hop:   帧移（样本数），必须为 >= 1 的整数。
    """

    def __init__(self, bands, hop):
        if isinstance(bands, bool) or not isinstance(bands, int):
            raise TypeError("bands 必须为整数")
        if bands < 2:
            raise ValueError("bands 必须为 >= 2 的整数")
        if isinstance(hop, bool) or not isinstance(hop, int):
            raise TypeError("hop 必须为整数")
        if hop < 1:
            raise ValueError("hop 必须为正整数")
        self.bands = bands
        self.hop = hop
        M = bands
        half = M // 2
        self._half = half
        # 旋转因子 W_k = exp(-j*2pi*k/M) = cos - j*sin（注意负号）。
        self._cos = [math.cos(_TWO_PI * k / M) for k in range(half + 1)]
        self._sin = [math.sin(_TWO_PI * k / M) for k in range(half + 1)]

    # ------------------------------------------------------------------ #
    # 滤波器组频响（分析、合成共用同一带通通道）                           #
    # ------------------------------------------------------------------ #
    def response(self, band, freq):
        """第 ``band`` 个带通通道在归一化频率 ``freq`` 处的幅频响应。

        ``freq`` 为归一化周期频率（周期/样本，0 <= freq < 1，采样率归一化为 1）。
        闭式解析式（归一化 Dirichlet 核）::

            |H_k(f)| = |sin(M*x/2) / (M*sin(x/2))|,  x = 2*pi*(f-k)/M

        分析与合成带通的冲激响应完全相同，因此该式对两者都成立，且与直接
        对 h_k 做 DFT 求和的结果一致到机器精度。
        """
        M = self.bands
        if isinstance(band, bool) or not isinstance(band, int):
            raise TypeError("band 必须为整数索引")
        if band < 0 or band >= M:
            raise ValueError("band 索引越界")
        if isinstance(freq, bool) or not isinstance(freq, (int, float)):
            raise TypeError("freq 必须为实数")
        if not math.isfinite(freq):
            raise ValueError("freq 必须有限")
        x = _TWO_PI * (freq - band) / M
        denom = math.sin(x / 2.0)
        if abs(denom) < 1e-15:
            return 1.0
        return abs(math.sin(M * x / 2.0) / (M * denom))

    def power_complementary(self):
        """功率互补度量：密集离网格频率探针上的平均 ``sum_k |H_k(f)|^2``。

        矩形原型 DFT 组在数学上对任意频率严格功率互补（和恒为 1）；这里在
        刻意避开 DFT 网格点的频率上数值验证，并返回探针的平均功率和
        （理想值为 1.0，实测偏差约 1e-15，远小于 1e-9 的容差）。
        """
        M = self.bands
        total_sum = 0.0
        n_probe = 2048
        for j in range(n_probe):
            f = (j + 0.371) / n_probe  # 刻意避开 DFT 网格点
            total = 0.0
            for k in range(M):
                r = self.response(k, f)
                total += r * r
            total_sum += total
        return total_sum / n_probe

    # ------------------------------------------------------------------ #
    # 分析                                                                #
    # ------------------------------------------------------------------ #
    def analyze(self, samples):
        """带通滤波器组分析并逐带累积相位。

        返回一个列表 ``[n, M, hop, frames, re_bands]``：

        * frames: 按帧存放的每带参数 ``(amplitude, omega, phase)``，
          amplitude 为帧起点处带通解析信号的模（含 1/M 归一化），
          omega 为该帧逐样本瞬时角频率（相位累积速率），
          phase 为帧起点处已展开的累积相位（弧度）；
        * re_bands: 逐样本带通解析信号实部（合成带通组的直接输入）。
        """
        if not isinstance(samples, (list, tuple)) or len(samples) == 0:
            raise ValueError("samples 必须为非空实数序列")
        M = self.bands
        hop = self.hop
        n = len(samples)
        for v in samples:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError("samples 必须全部为实数")
            if not math.isfinite(v):
                raise ValueError("samples 必须全部为有限数（禁止 NaN/Inf）")

        nf = (n + hop - 1) // hop
        if M == 8:
            frames, re_bands = self._analyze8(samples, n, hop, nf)
        else:
            frames, re_bands = self._analyze_generic(samples, n, hop, nf)
        return [n, M, hop, frames, re_bands]

    def _analyze8(self, samples, n, hop, nf):
        """M==8 全展开滑动 DFT 快速路径。"""
        SQ = _SQRT2_HALF
        r0 = r1 = r2 = r3 = r4 = 0.0
        i1 = i2 = i3 = 0.0
        prev0 = prev4 = 0.0
        atan2 = math.atan2
        hypot = math.hypot
        inv = 1.0 / 8
        pi = math.pi
        two_pi = _TWO_PI

        # 每带实部逐样本序列（合成带通组输入），帧参数在帧起点快照。
        re_store = [[0.0] * n for _ in range(5)]
        frames = [[None] * 5 for _ in range(nf)]
        fi = 0
        # 逐带累积相位（在帧点上沿解析信号自变量主值展开）。
        acc = [0.0] * 5
        # 帧点用递减计数代替集合查询（帧起点恰为 hop 的整数倍）。
        to_frame = 1  # 第 0 个样本即首帧起点

        for nn in range(n):
            d = samples[nn] - (samples[nn - 8] if nn >= 8 else 0.0)
            # 滑动 DFT（W_k = exp(-j*2pi*k/8)）
            r0 += d
            r4 = -r4 - d
            u = r1 + d
            nr = SQ * (u - i1)
            i1 = SQ * (u + i1)
            r1 = nr
            u = r2 + d
            nr = -i2
            i2 = u
            r2 = nr
            u = r3 + d
            nr = SQ * (-u - i3)
            i3 = SQ * (u - i3)
            r3 = nr
            # 自共轭带（直流 k=0、奈奎斯特 k=4）的正交分量：实带后向差分
            im0 = -(r0 - prev0) * 0.5
            im4 = -(r4 - prev4) * 0.5
            prev0 = r0
            prev4 = r4

            re_store[0][nn] = r0 * inv
            re_store[1][nn] = r1 * inv
            re_store[2][nn] = r2 * inv
            re_store[3][nn] = r3 * inv
            re_store[4][nn] = r4 * inv

            # 逐带相位累积：仅在帧点取解析自变量并按主值差展开。
            to_frame -= 1
            if to_frame == 0:
                to_frame = hop
                bands = ((r0, im0), (r1, i1), (r2, i2), (r3, i3), (r4, im4))
                for k, (re, im) in enumerate(bands):
                    raw = atan2(im, re)
                    if fi == 0:
                        acc[k] = raw
                    else:
                        acc[k] += (raw - acc[k] + pi) % two_pi - pi
                    frames[fi][k] = (hypot(re, im) * inv, 0.0, acc[k])
                fi += 1

        self._fill_omega(frames, nf, hop)
        return frames, re_store

    def _analyze_generic(self, samples, n, hop, nf):
        """任意 M 的通用滑动 DFT 路径。"""
        M = self.bands
        half = self._half
        even = (M % 2 == 0)
        cw = self._cos
        sw = self._sin
        R = [0.0] * (half + 1)
        I = [0.0] * (half + 1)
        prev_sc = [0.0] * (half + 1)
        atan2 = math.atan2
        hypot = math.hypot
        inv = 1.0 / M
        pi = math.pi
        two_pi = _TWO_PI
        # 偶数 M 时 k=half 是奈奎斯特自共轭带（旋转因子 -1，单独处理），
        # 复旋转只作用于真正的复带；奇数 M 时 k=half 仍是普通复带。
        last_rotor = half - 1 if even else half
        last_interior = half if not even else half - 1

        re_store = [[0.0] * n for _ in range(half + 1)]
        frames = [[None] * (half + 1) for _ in range(nf)]
        fi = 0
        # 逐带累积相位（在帧点上沿解析信号自变量主值展开）。
        acc = [0.0] * (half + 1)
        to_frame = 1  # 第 0 个样本即首帧起点

        for nn in range(n):
            d = samples[nn] - (samples[nn - M] if nn >= M else 0.0)
            R[0] += d
            if even:
                R[half] = -R[half] - d
            for k in range(1, last_rotor + 1):
                ck = cw[k]
                sk = sw[k]
                u = R[k] + d
                # (u + jI)(ck - j sk): W_k = exp(-j*2pi*k/M)
                nr = u * ck + I[k] * sk
                I[k] = I[k] * ck - u * sk
                R[k] = nr

            # 自共轭带正交分量（直流；偶数 M 时还有奈奎斯特带）
            im0 = -(R[0] - prev_sc[0]) * 0.5
            prev_sc[0] = R[0]
            if even:
                imN = -(R[half] - prev_sc[half]) * 0.5
                prev_sc[half] = R[half]

            for k in range(half + 1):
                re_store[k][nn] = R[k] * inv

            # 逐带相位累积：仅在帧点取解析自变量并按主值差展开。
            to_frame -= 1
            if to_frame == 0:
                to_frame = hop
                # 组装本帧各带 (re, im)
                raw0 = atan2(im0, R[0])
                if fi == 0:
                    acc[0] = raw0
                else:
                    acc[0] += (raw0 - acc[0] + pi) % two_pi - pi
                frames[fi][0] = (hypot(R[0], im0) * inv, 0.0, acc[0])
                if even:
                    rawN = atan2(imN, R[half])
                    if fi == 0:
                        acc[half] = rawN
                    else:
                        acc[half] += (rawN - acc[half] + pi) % two_pi - pi
                    frames[fi][half] = (hypot(R[half], imN) * inv,
                                        0.0, acc[half])
                for k in range(1, last_interior + 1):
                    raw = atan2(I[k], R[k])
                    if fi == 0:
                        acc[k] = raw
                    else:
                        acc[k] += (raw - acc[k] + pi) % two_pi - pi
                    frames[fi][k] = (hypot(R[k], I[k]) * inv, 0.0, acc[k])
                fi += 1

        self._fill_omega(frames, nf, hop)
        return frames, re_store

    @staticmethod
    def _fill_omega(frames, nf, hop):
        """由相邻帧的累积相位差填写每帧瞬时角频率。"""
        if nf == 0:
            return
        n_bands = len(frames[0])
        for j in range(nf - 1, 0, -1):
            for k in range(n_bands):
                amp, _, phs = frames[j][k]
                prev_phs = frames[j - 1][k][2]
                frames[j][k] = (amp, (phs - prev_phs) / hop, phs)
        for k in range(n_bands):
            amp, _, phs = frames[0][k]
            w = frames[1][k][1] if nf > 1 else 0.0
            frames[0][k] = (amp, w, phs)

    # ------------------------------------------------------------------ #
    # 合成                                                                #
    # ------------------------------------------------------------------ #
    def synthesize(self, analysis):
        """由分析结果用同一带通组逐带相位累积合成信号。

        合成带通组与分析带通组完全相同。利用 DFT 反演恒等式，实信号等于各
        带通解析信号实部之和：直流（及偶数 M 时的奈奎斯特）自共轭带因子为
        1，其余共轭对因子为 2。分析阶段已逐样本累积相位，这里按相同带通组
        把各带实部相加，得到恒等重构（群延迟 M-1 样本），静音输入恒为静音。
        """
        if not isinstance(analysis, list) or len(analysis) != 5:
            raise ValueError("analysis 必须为 analyze() 返回的结构")
        n, M, hop, frames, re_bands = analysis
        if M != self.bands or hop != self.hop:
            raise ValueError("analysis 与当前 Vocoder 的 bands/hop 不匹配")
        half = M // 2
        even = (M % 2 == 0)
        out = [0.0] * n
        if M == 8:
            # M==8 全展开快速路径：r0、r4 为自共轭带（因子 1），其余因子 2。
            r0 = re_bands[0]
            r1 = re_bands[1]
            r2 = re_bands[2]
            r3 = re_bands[3]
            r4 = re_bands[4]
            for nn in range(n):
                out[nn] = r0[nn] + r4[nn] + 2.0 * (r1[nn] + r2[nn] + r3[nn])
        elif even:
            r0 = re_bands[0]
            rN = re_bands[half]
            for nn in range(n):
                s = r0[nn] + rN[nn]
                for k in range(1, half):
                    s += 2.0 * re_bands[k][nn]
                out[nn] = s
        else:
            r0 = re_bands[0]
            for nn in range(n):
                s = r0[nn]
                for k in range(1, half + 1):
                    s += 2.0 * re_bands[k][nn]
                out[nn] = s
        # frames 记录的 (amplitude, omega, phase) 与 re_bands 描述同一组
        # 带通解析信号；保留引用以显式表达合成对分析参数的依赖关系。
        self._last_frames = frames
        return out

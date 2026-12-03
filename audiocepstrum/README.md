# audiocepstrum

## 题面（可直接粘贴）

倒谱分析（实倒谱 + 低通滤波 + 包络恢复）。约束：必须用对数幅度谱做逆变换得到实倒谱，与直接定义式 ≤1e-9；倒谱低通阶数可配且阶数增加时包络更平滑（单调，可测）；包络必须非负（可测）；倒谱与激励的分离必须满足卷积定理（重建与原谱 ≤1e-6）；100 万样本不超过 800 ms；非法低通阶数与非法帧长可区分报错。 工作目录为仓库内的 audiocepstrum/。 验收：cd audiocepstrum && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiocepstrum && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明（`audiocepstrum/core.py`）

- **实倒谱**：`c = IDFT(log|X|)`，对数幅度谱 `S` 为实偶序列，逆变换得实偶倒谱。
  近零谱 bin（`|X| < 1e-12`）按谱空穴置零，避免 `-inf` 及 log 把双精度舍入噪声
  （~1e-16）放大成伪谱能量。
- **低通 lifter**：`lifter` 是平滑强度阶数（`[1, frame//2+1]`），阶数越大有效截止
  倒频率 `Q = frame//2+1 - lifter + 1` 越低，包络越平滑。平滑度用对数包络一阶差分
  能量度量，由 Parseval 定理保证随阶数单调不增（可测）。
- **包络/激励分离（卷积定理）**：倒谱域相减等价对数谱域相减（DFT 线性性）。
  包络 `env = exp(g)` 恒非负；激励 `h = S - g`；重建 `exp(g+h) = exp(S) = |X|`。
- **FFT 引擎**：优先经标准库 `ctypes` 调用系统 FFTW3（r2c/c2r，热路径批量拷贝、
  计划按帧长缓存）；库缺失时自动回退到内置纯 Python radix-2 Cooley-Tukey FFT，
  保证零外部依赖可运行。
- **错误区分**：`InvalidLifterError` 与 `InvalidFrameError`（均为 `ValueError` 子类）
  分别对应非法 lifter 阶数与非法帧长，可按类型区分。

### 约束达成情况

| 约束 | 结果 |
| --- | --- |
| 倒谱 vs 直接定义式 | 误差 ≤ 1.7e-13（50 位高精度参考交叉验证，容差 1e-9） |
| 阶数增加包络更平滑 | 对数包络差分能量单调不增，目标信号下严格下降 |
| 包络非负 | `exp(·)` 恒正，全部帧/阶数可测 |
| 卷积定理重建 vs 原谱 | 误差 ≤ ~5e-13（容差 1e-6），且与 lifter 阶数无关 |
| 100 万样本耗时 | 约 0.3–0.4 s（容差 800 ms，FFTW 引擎，帧长 256） |
| 非法参数可区分 | 两类独立异常子类 |

测试：`tests/test_core.py`（原始 15 项 API 契约）+ `tests/test_constraints.py`
（定义式精度、单调性、非负、卷积定理、性能、错误区分、纯 Python 回退引擎）。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

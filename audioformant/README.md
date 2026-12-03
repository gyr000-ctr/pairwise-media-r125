# audioformant

## 题面（可直接粘贴）

共振峰提取（LPC + Levinson-Durbin + 根求解）。约束：必须用自相关 + Levinson-Durbin 递推求 LPC 系数，与稠密直接求解 ≤1e-9；预测误差必须单调不增（阶数增加时，可测）；共振峰必须由 LPC 多项式的共轭根对求得且频率递增（逐对可测）；阶数过大时必须检测不稳定并报错；100 万样本不超过 900 ms；非法阶数可区分报错。 工作目录为仓库内的 audioformant/。 验收：cd audioformant && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioformant && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

`audioformant/audioformant/core.py` 提供：

- `Formant(order, sample_rate=8000.0)`：构造。非法阶数抛 `InvalidOrderError`
  （`ValueError` 子类）；非法采样率抛 `ValueError`。
- `.autocorrelation(samples)`：有偏自相关 `r[0..order]`（统一除以 N）。
- `.lpc(samples)`：Levinson-Durbin 递推得到的 `a[0..order]`（`a[0] == 1.0`）。
- `.dense_lpc(samples)`：同一自相关下直接解 Toeplitz 正规方程的独立对照结果。
- `.prediction_error(samples)`：最高阶预测误差（`float`）。
- `.error_curve(samples)`：逐阶（0..order）预测误差，单调不增。
- `.roots(samples)`：`A(z)=1+a[1]z^-1+…+a[p]z^-p` 的全部复根，按模长降序。
- `.formants(samples)`：由上半平面共轭根对求得的频率（Hz，严格递增）。
- `.pair_radii(samples)`：与 `formants` 一一对应的共轭根对模长。
- `.stable(samples)`：所有极点在单位圆内返回 `True`。

错误类型（均为 `ValueError` 子类，可区分）：

- `InvalidOrderError`：非整数 / 非正 / `bool` 阶数。
- `InvalidInputError`：空输入、过短、含 NaN/Inf、非实数序列。
- `UnstableModelError`：阶数不小于样本数、静音输入、递推数值不稳定、
  根求解数值病态。

设计要点：

- 自相关采用有偏定义（统一分母 N），保证自相关序列半正定、Levinson 反射
  系数 `|k| < 1`，因此模型稳定、预测误差逐阶单调不增。
- 根求解使用 Aberth-Ehrlich 同时迭代（标准库复数运算），并对实系数多项式做
  共轭对称净化。
- 1,000,000 样本上 `lpc` / `formants` 约 180 ms（远低于 900 ms 上限）。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

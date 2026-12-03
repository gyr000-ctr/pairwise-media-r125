# audioformant

## 题面（可直接粘贴）

共振峰提取（LPC + Levinson-Durbin + 根求解）。约束：必须用自相关 + Levinson-Durbin 递推求 LPC 系数，与稠密直接求解 ≤1e-9；预测误差必须单调不增（阶数增加时，可测）；共振峰必须由 LPC 多项式的共轭根对求得且频率递增（逐对可测）；阶数过大时必须检测不稳定并报错；100 万样本不超过 900 ms；非法阶数可区分报错。 工作目录为仓库内的 audioformant/。 验收：cd audioformant && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioformant && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

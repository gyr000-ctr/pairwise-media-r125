# audiovocoder

## 题面（可直接粘贴）

声码器（分析-合成 + 带通组相位累积）。约束：必须用带通滤波器组做分析并逐带累积相位后合成，分析与合成的带通响应与解析式 ≤1e-9；带通组必须满足功率互补（≤1e-9）；合成后基频与输入相对误差 ≤0.5%（可测）；静音输入必须输出静音（≤1e-12）；100 万样本不超过 900 ms；非法带数与非法帧移可区分报错。 工作目录为仓库内的 audiovocoder/。 验收：cd audiovocoder && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiovocoder && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

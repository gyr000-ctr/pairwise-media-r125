# audiopowerspec

## 题面（可直接粘贴）

功率谱估计（Welch 分段 + 重叠 + 窗校正）。约束：必须做分段加窗并做重叠平均，估计方差随段数增加单调下降（可测）；功率谱与直接 FFT 周期图 ≤1e-9（单段时）；窗增益校正后总功率与信号均方一致（≤1e-9）；重叠率可配且重叠段数 = floor((N-L)/hop)+1（≤1e-12）；100 万样本不超过 800 ms；非法段长与非法重叠率可区分报错。 工作目录为仓库内的 audiopowerspec/。 验收：cd audiopowerspec && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiopowerspec && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

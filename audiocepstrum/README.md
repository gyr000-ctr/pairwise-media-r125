# audiocepstrum

## 题面（可直接粘贴）

倒谱分析（实倒谱 + 低通滤波 + 包络恢复）。约束：必须用对数幅度谱做逆变换得到实倒谱，与直接定义式 ≤1e-9；倒谱低通阶数可配且阶数增加时包络更平滑（单调，可测）；包络必须非负（可测）；倒谱与激励的分离必须满足卷积定理（重建与原谱 ≤1e-6）；100 万样本不超过 800 ms；非法低通阶数与非法帧长可区分报错。 工作目录为仓库内的 audiocepstrum/。 验收：cd audiocepstrum && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiocepstrum && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

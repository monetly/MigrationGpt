# M7b geographic token + smoothed BirdFlow 探索性报告

## 结论

M7b 工程修复成功消除了旧 M7 treatment 的结构性崩溃。使用严格 geographic token、5%
均匀背景平滑和固定弱融合尺度后，BirdFlow treatment 在 5/5 个训练种子上都得到更低的
外部缺口 S1 NLL；汇总点估计从 Observation-only 的 `2.7124` 降至 `2.6659`，描述性改善
为 `+0.0465`。

不过 8 只鸟的配对 bootstrap 区间为 `[-0.0616, 0.1386]`，跨越零。Top-1、Brier 和 ECE
的点估计也都轻微有利于 BirdFlow，但区间同样跨零。因此结果支持“修复后的 BirdFlow
接口可以稳定训练，并呈现值得在新队列检验的正向信号”，不支持新的确认性效果声明。

当前冻结状态：

```text
ENGINEERING_REGRESSION_PASS_NO_TREATMENT_COLLAPSE
FAVORABLE_POINT_ESTIMATES_WITH_UNCERTAINTY
CONFIRMATORY_DECISION_NOT_EVALUATED
```

## 冻结实现

- 完整 `(S1,S2)` 是纯经纬度的 256×256 geographic fine grid；编解码只允许格内量化误差。
- tracking 和 BirdFlow 使用同一个坐标编码函数。
- BirdFlow abundance 与 transition row 均使用 5% uniform background mixture，概率下界为
  `0.0001953125`。
- 固定 log-prior scale 为 `0.04858735157374206`，最坏相对 prior logit 范围为 `0.412498`。
- 平滑和融合只使用 40 只 training 与 8 只 calibration 鸟确定；外部鸟未进入选择或
  preflight 计分。
- Observation-only 与 BirdFlow 各训练种子 42–46，并使用完全一致的 shape-compatible
  初始化；checkpoint 与 temperature 只由 calibration 鸟决定。

## 描述性结果

效应方向与 M7 相同：NLL improvement 为 control minus treatment，正值有利；Top-1 change
为 treatment minus control，正值有利；Brier/ECE change 为 treatment minus control，负值
有利。

| 指标 | Observation-only | BirdFlow | 配对效应 | 95% 鸟级区间 |
|---|---:|---:|---:|---:|
| S1 NLL | 2.7124 | 2.6659 | +0.0465 | [-0.0616, +0.1386] |
| S1 Top-1 | 0.4883 | 0.4967 | +0.0083 | [-0.0450, +0.0733] |
| S1 Brier | 0.6284 | 0.6242 | -0.0042 | [-0.0478, +0.0409] |
| S1 ECE-15 | 0.0663 | 0.0618 | -0.0044 | [-0.0359, +0.0324] |

各种子的 S1 NLL improvement 均为正：

| Seed | NLL improvement | Top-1 change | Brier change | ECE change |
|---:|---:|---:|---:|---:|
| 42 | +0.0526 | -0.0083 | +0.0025 | -0.0109 |
| 43 | +0.0221 | -0.0083 | +0.0193 | -0.0360 |
| 44 | +0.0289 | +0.0250 | -0.0214 | -0.0228 |
| 45 | +0.0655 | +0.0083 | -0.0020 | +0.0084 |
| 46 | +0.0633 | +0.0250 | -0.0195 | -0.0117 |

## 预测跨度

| 缺口步数 | NLL improvement (95% 区间) | Top-1 change | Brier change | ECE change |
|---:|---:|---:|---:|---:|
| 1 | -0.0975 [-0.4043, +0.1136] | -0.0500 | +0.0701 | -0.0063 |
| 2 | +0.0876 [-0.0078, +0.2344] | +0.0125 | -0.0012 | +0.0164 |
| 4 | +0.0894 [+0.0088, +0.1854] | +0.0375 | -0.0382 | -0.0168 |
| 8 | +0.0328 [-0.1052, +0.1422] | 0.0000 | +0.0028 | +0.0023 |

四步缺口的 NLL 区间高于零，但这是暴露队列上的多个探索性分层之一，不能单独解释为
确认性发现。一步缺口的 NLL、Top-1 和 Brier 点估计反而不利，说明当前信号并非所有跨度
一致。

## 验证与限制

- 10/10 个实验单元完成；每个分支共重算 600 个 S1 token score。
- 每个 seed 的 control/treatment 逐 token key 与真实 target 完全一致。
- 5/5 seeds 的 NLL 方向一致有利，旧 M7 的 treatment Top-1=0 和 NLL≈17 未复现。
- 大多数最佳 checkpoint 位于 epoch 19–20，说明 20 epoch 预算可能仍偏紧；本轮在看到
  外部结果后不得延长训练并重新选择。
- 队列来自已发布 flight-altitude 分析子集，并非完整无偏遥测流。
- 当前 8 只外部鸟已在 M7 暴露，所有区间只能描述工程 regression，不能用于强结论。

## 下一步科学实验

保留本轮全部配置不变，在新的未触碰独立个体队列上注册确认性实验。优先候选是取得下载
权限后的 Movebank study，或另一份具有连续 event-level 轨迹、时间戳和个体 ID 的公开
American Woodcock telemetry。新队列不得参与 tokenizer 边界、平滑、融合、训练 epoch、
checkpoint 或 temperature 的选择。

机器可读结果见 `M7B_EXPLORATORY_RESULTS.json` 与 `M7B_EXPLORATORY_EFFECTS.csv`。

最后更新：2026-07-18。

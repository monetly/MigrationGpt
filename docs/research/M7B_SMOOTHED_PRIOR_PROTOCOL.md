# M7b 非零 BirdFlow prior 与探索性训练协议

## 状态与推断边界

M7b 是针对 M7 已发现接口错误的工程修复，不是新的确认性实验。当前 8 只外部测试鸟的
标签已在 M7 暴露，因此它们只可用于训练完成后的描述性 regression，不能选择平滑、融合
强度、checkpoint、temperature 或模型结构。

当前训练前状态为：

```text
PASS_DEVELOPMENT_ONLY_SMOOTHING_SELECTION
PASS_GEOGRAPHIC_PREFLIGHT_READY_FOR_EXPLORATORY_TRAINING
CONFIRMATORY_USE_NOT_ALLOWED
```

## 平滑规则

原始 tracking-free LOO BirdFlow prior 在正确 geographic S1 接口上仍有少量覆盖外事件：

| 角色 | 相邻目标 | 精确零支持 | 零支持率 |
|---|---:|---:|---:|
| Training | 570 | 11 | 1.93% |
| Calibration | 113 | 5 | 4.42% |

M7b 把覆盖外事件建模为均匀背景污染分量。候选背景权重在读取外部测试标签前声明为
`[0.01, 0.02, 0.05, 0.10, 0.20]`，选择规则是取不小于 training/calibration 最大零支持率
的最小候选值，因此冻结为 `epsilon=0.05`：

```text
q = (1 - epsilon) * p_BirdFlow + epsilon / 256
```

该规则同时应用于每周 abundance 和每个 transition row。每个 S1 的概率下界为
`0.05/256 = 0.0001953125`，不会再出现 log-prior 的零概率惩罚。

## 融合强度

predictor 的 coarse logits 使用：

```text
logits = observation_logits + lambda * log(q)
```

`lambda` 从架构原始弱先验初值 `0.04858735157374206` 开始，只在超过预声明的最大相对
prior logit 范围 `0.5` 时向下截断。冻结后的最坏相对 logit 影响为 `0.412498`，因此保留
原始值并在 M7b 中固定，不允许外部标签调节。

## 开发集验证

平滑没有改变 prior Top-1 排序，但消除了全部支持缺口并改善 prior-only NLL：

| 角色 | 原始 NLL | 平滑后 NLL | 平滑后零支持 | Top-1 |
|---|---:|---:|---:|---:|
| Training | 2.176 | 1.836 | 0 / 570 | 79.5% |
| Calibration | 2.949 | 2.107 | 0 / 113 | 75.2% |

M7b geographic preflight 只审计 40 只 training 和 8 只 calibration 鸟，共 731 行；没有计分
外部测试标签。以下检查均为 0：

- 存储 S1/S2 与直接经纬度编码不一致；
- tracking 与 BirdFlow 投影路径 S1 不一致；
- decode→encode token 往返不一致；
- 原坐标或解码格心落到表示格之外；
- 重建距离超过完整 `(S1,S2)` 格子的几何误差界；
- training/calibration 真实目标 prior 概率不大于 `1e-12`。

## 冻结探索性训练

- 数据：M7a geographic token parquet；旧 M7 causal-prefix token 禁止复用。
- 模型：Observation-only 与 smoothed tracking-free BirdFlow Stage 2。
- 鸟级角色：沿用 M7 的 40 training / 8 calibration / 8 exposed external regression。
- 种子：42–46；每对模型复制完全相同的 shape-compatible 初始化。
- 训练：20 epochs；checkpoint 只由 calibration loss 选择。
- calibration temperature：只用 calibration 鸟拟合。
- 外部缺口：沿用冻结的 1/2/4/8 步事件，仅做描述性成对指标和 bootstrap 区间。
- 确认性结论：无；必须等待新的未触碰独立个体队列。

由于 token 语义已经改变，旧 M7 的 Observation-only checkpoint 也不得复用，两个分支都需
重新训练。

## 复现入口

```bash
python scripts/build_m7b_smoothed_prior.py
python scripts/audit_m7a_geographic_preflight.py \
  --config configs/m7b_geographic_preflight.json
python scripts/build_m7b_token_benchmark.py
python scripts/build_m7b_design_manifest.py

python scripts/run_m7b_token_experiment.py
python scripts/analyze_m7_token_results.py \
  --config configs/m7b_token_experiment.json \
  --output docs/research/M7B_EXPLORATORY_RESULTS.json \
  --csv-output docs/research/M7B_EXPLORATORY_EFFECTS.csv
```

最后更新：2026-07-18。

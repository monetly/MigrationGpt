# M7 tracking-free BirdFlow 正式 token 实验报告

## 结论

本次冻结实验不支持“tracking-free BirdFlow 能改善稀缺个体观测下的 token 预测”这一强结论。
在 8 只独立外部测试鸟、5 个冻结训练种子和 1/2/4/8 步连续缺口上，BirdFlow treatment
在所有主要和护栏指标上都显著劣于 Observation-only：S1 NLL 从 `2.8840` 增至
`16.9995`，配对改善量（control minus treatment）为 `-14.1154`，95% 鸟级 bootstrap
CI 为 `[-14.6405, -13.5775]`；5/5 个种子方向一致地不利于 BirdFlow。

但这个负结果不能解释为 BirdFlow 的生态信息没有预测价值。事后接口审计发现，BirdFlow
先验和真实标签虽都命名为 S1，实际来自两种不兼容的编码：跟踪标签使用 causal trajectory
prefix，BirdFlow 栅格使用独立单点 prototype。该 prior 对训练、calibration、外部测试的
全部 784 个相邻目标，以及正式缺口中的全部 120 个计分目标，都赋予精确零概率。因此，
本次实验可靠地否定了**当前 treatment 实现**，但没有完成对 BirdFlow 科学假设的有效检验。

当前冻结状态：

```text
FORMAL_EXPERIMENT_COMPLETE_STRONG_CLAIM_NOT_SUPPORTED
ROOT_CAUSE_FAIL_PRIOR_TOKEN_INTERFACE_MISMATCH
```

## 冻结设计

- 科学问题：不读取目标鸟未来位置、也不借用目标物种跟踪数据调参的 BirdFlow 群体先验，
  能否改善 token 级条件预测。
- Gate A：American Woodcock 的 2023、150 km LOO BirdFlow 模型已从 tracking-free 参数
  重建并通过质量检查。
- Gate B：Berigan et al. (2025) Dryad 发布后队列通过独立性候选审计；结论仅适用于该
  flight-altitude 分析子集及其观测采样机制。
- 鸟级划分：40 只训练、8 只 calibration、8 只外部测试，三者无重叠。
- 外部缺口：每只测试鸟各冻结一个 1、2、4、8 步连续缺口；每个种子共 120 个 S1
  计分 token。
- 模型矩阵：Observation-only 与 tracking-free BirdFlow，各运行种子 42–46；每对模型
  使用相同的 shape-compatible 初始化。
- 主要终点：外部缺口 S1 token NLL。
- 护栏：Top-1、Brier、ECE-15 的实质非劣界均为 `0.02`。
- 推断：先对 5 个冻结种子的预测汇总，再做 10,000 次逐鸟配对 bootstrap；测试标签
  不参与 checkpoint、温度、prior scale 或方法选择。

设计详情和输入哈希见 `M7_TOKEN_BENCHMARK.json`；Gate A/B 详情见
`M7_INDEPENDENT_TRACKING_PROTOCOL.md`。

## 正式结果

效应方向按冻结定义报告。NLL improvement 为 control minus treatment，正值有利于
BirdFlow；Top-1 change 为 treatment minus control，正值有利；Brier/ECE change 为
treatment minus control，负值有利。

| 指标 | Observation-only | BirdFlow treatment | 配对效应 | 95% CI | 冻结判定 |
|---|---:|---:|---:|---:|---|
| S1 NLL | 2.8840 | 16.9995 | -14.1154 | [-14.6405, -13.5775] | 主要终点失败 |
| Top-1 | 0.2817 | 0.0000 | -0.2817 | [-0.3467, -0.2083] | 非劣护栏失败 |
| Brier | 0.8772 | 1.3895 | +0.5123 | [+0.4687, +0.5562] | 非劣护栏失败 |
| ECE-15 | 0.0752 | 0.4720 | +0.3968 | [+0.3296, +0.4137] | 非劣护栏失败 |

跨度分析没有显示某个预测跨度可以挽救 treatment：

| 缺口步数 | NLL improvement (95% CI) | Top-1 change (95% CI) | Brier change (95% CI) | ECE change (95% CI) |
|---:|---:|---:|---:|---:|
| 1 | -13.8328 [-14.6721, -13.0746] | -0.2250 [-0.5250, 0.0000] | +0.4507 [+0.3151, +0.6190] | +0.2467 [+0.0839, +0.3050] |
| 2 | -14.1190 [-15.0828, -13.3274] | -0.2125 [-0.3750, -0.0625] | +0.4920 [+0.3300, +0.6611] | +0.3423 [+0.1644, +0.4184] |
| 4 | -13.8808 [-14.4170, -13.4079] | -0.3375 [-0.4563, -0.2125] | +0.5688 [+0.5081, +0.6269] | +0.3813 [+0.2538, +0.4487] |
| 8 | -14.2672 [-14.9039, -13.6330] | -0.2781 [-0.3438, -0.2031] | +0.4969 [+0.4666, +0.5335] | +0.3993 [+0.3189, +0.4143] |

各种子的 NLL improvement 分别为 `-14.1367`、`-14.1595`、`-14.4399`、
`-13.9527`、`-13.8885`。因此，负结果不是单个随机初始化造成的。

机器可读结果见 `M7_FORMAL_TOKEN_RESULTS.json` 和
`M7_FORMAL_TOKEN_EFFECTS.csv`。其中完整验证了 10 个实验单元、逐 token 配对 key、
目标 ID 一致性及从原始 token score 重算指标。

## 根因证据

### 1. S1 接口不是同一个变量

冻结 M2 tokenizer 的配置未启用 `token_local_geography`；跟踪数据使用
`causal_prefix_last_token` 编码。相反，`project_birdflow_to_s1.py` 把每个 BirdFlow
栅格中心作为 `delta_hours=0` 的 length-one stationary prototype 独立编码。对 840 行
跟踪坐标使用这两种路径复算：

| 接口检查 | 结果 |
|---|---:|
| 相同坐标得到相同 S1 | 56 / 840 (6.67%) |
| 不一致行 | 784 / 840 |
| causal tracking 使用的唯一 S1 | 62 |
| stationary tracking 使用的唯一 S1 | 5 |
| BirdFlow prior 全年正质量 S1 union | 10 |
| causal tracking 与 prior union 的交集 | 3 |

这说明把 BirdFlow 的单点 prototype mass 直接当作 causal trajectory token 的概率，
在数学上没有成立。

### 2. 真实目标支持度为零

| 数据角色 | 相邻转移数 | prior 对真实目标精确零概率 | prior Top-1 |
|---|---:|---:|---:|
| Training | 570 | 570 (100%) | 0.000 |
| Calibration | 113 | 113 (100%) | 0.000 |
| External test | 101 | 101 (100%) | 0.000 |
| 冻结外部缺口计分项 | 120 | 120 (100%) | 0.000 |

predictor 把 prior 先裁到最小 `1e-12`，再以冻结 scale `1.0` 加入
`log(prior)`。因此零支持真实类收到约 `log(1e-12) = -27.631` 的 logit 项；模型必须先
抵消这一结构性惩罚，才能学习观测信号。训练日志中 treatment 的 S1 Top-1 持续为零，
与上述机制一致。

完整审计及其输入哈希见 `M7_PRIOR_SUPPORT_AUDIT.json`。该审计在正式结果暴露后执行，
仅用于解释失败，不能用于在当前外部测试集上选择新方法。

## 科学解释边界

可以据此陈述：

1. 在冻结 M7 数据与配置上，当前 tracking-free BirdFlow treatment 显著且一致地劣于
   Observation-only，强结论不成立。
2. 零支持和 token 接口不一致在 training/calibration 中同样存在，因此根因不是外部测试
   分布偶然漂移。
3. 正式结果没有证据支持当前融合方式可以解决跟踪数据稀缺。

不能据此陈述：

1. BirdFlow 的群体迁徙分布没有个体预测信息。
2. 任何正确对齐到固定地理 token 的 BirdFlow prior 都不会改善预测。
3. 当前 8 只已暴露测试鸟可继续作为下一版方法的确认性测试集。

## 下一轮实验的最低修复条件

下一轮应分成工程验证和新的确认性实验，不能直接在本次 8 只测试鸟上调好后重复声明成功。

1. 使用纯坐标决定的 S1。优先采用已经实现的 fitted equal-area hierarchical grid，或
   明确启用 coordinate-local tokenizer；同一经纬度在跟踪编码和 BirdFlow 投影中必须
   100% 得到同一 S1。
2. 在任何 predictor 训练前设置 fail-fast gate：检查 tokenizer 模式、相同坐标 code
   一致率、每周 prior support 和 training/calibration 真实目标支持度。
3. 对地理覆盖之外的格子预先声明非零背景平滑；平滑常数和融合强度只能由训练/
   calibration 数据确定，不能读取新的外部测试标签。
4. 当前 8 只测试鸟只用于 exploratory regression。确认性结论需要新的、未触碰的独立
   个体队列；受限 Movebank study 可在取得 event 下载权限后成为候选。
5. 新基准仍保留 Observation-only 对照、配对初始化、多个冻结种子、逐鸟 bootstrap 和
   相同 NLL/Top-1/Brier/ECE 护栏。

## 复现入口

在项目根目录、`torch` 环境中运行：

```bash
python scripts/analyze_m7_token_results.py \
  --output docs/research/M7_FORMAL_TOKEN_RESULTS.json \
  --csv-output docs/research/M7_FORMAL_TOKEN_EFFECTS.csv
python scripts/audit_m7_prior_support.py --device cuda
python scripts/build_m7_artifact_manifest.py
```

`M7_ARTIFACT_MANIFEST.json` 冻结正式设计、模型结果、诊断报告和相关工作区工件的内容哈希。

最后更新：2026-07-18。

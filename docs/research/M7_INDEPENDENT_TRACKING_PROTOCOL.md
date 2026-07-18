# M7 独立跟踪数据与 tracking-free BirdFlow 协议

## 科学目标

M7 检验的不是“BirdFlow 能否单独预测轨迹”，而是：在个体跟踪观测稀缺时，
不读取目标鸟未来位置、也不借用目标物种跟踪数据调参的 BirdFlow 群体先验，能否改善
token 级条件预测。主要终点沿用 M6 的外部缺口 S1 token NLL；Top-1、Brier、ECE 和
1/2/4/8 步跨度结果为共同报告的次要指标。

正式实验必须同时通过两个正交门槛：

1. **tracking-free prior gate**：BirdFlow 超参数选择不能读取 American Woodcock
   跟踪数据；
2. **independent-test gate**：评分跟踪事件不能出现在 BirdFlow 调参/验证参考队列中，
   也不能参与本项目 tokenizer、predictor、checkpoint、温度或 residual scale 的选择。

通过其中一个门槛不能补偿另一个门槛失败。

## Gate A：tracking-free BirdFlow prior

M6 使用的 `amewoo_prebreeding.Rds` 是物种特异调参模型。其报告明确使用 Moore et al.
(2021) 的 `10.5441/001/1.8764q39q` 跟踪数据选择 American Woodcock 超参数，因此只保留为
诊断上界，不能成为 M7 正式先验。

官方 `BirdFlowTuning` 仓库给出了新的可复核 LOO 规则：对焦点物种 `sp`，先执行
`filter(sp != focal_species)`，再在其他物种上按参数组合聚合验证指标并选择最优组合。
官方 2026 中间数据归档 `10.5281/zenodo.19634291` 的
`validation_final_summary_filtered.csv` 给出 American Woodcock 的
`LOO_ST098_and_LL` 组合：

| 字段 | 值 |
|---|---:|
| eBird S&T 年份 | 2023 |
| 分辨率 | 150 km |
| `obs_weight` | 1.0 |
| `ent_weight` | 0.001443 |
| `dist_weight` | 0.008658 |
| `dist_pow` | 0.2 |

这些**参数**通过了目标物种 tracking-free 证据门槛。Zenodo 的 `models.tar.gz` 说明为
论文方法选择的物种特异 tuned models；本项目没有把其中 tuned 模型改名为 LOO 模型，
而是从固定的 2023 eBird Status & Trends 输入重新训练目标组合。Gate A 的当前状态是：

```text
LOO_PARAMETER_PROVENANCE = VERIFIED
LOO_MODEL_ARTIFACT = PASS_REBUILT_AND_VALIDATED
```

重建使用 BirdFlowR `0.1.0.9076`、eBird S&T `3.2023.0`、150 km、
`trim_quantile=0.99` 和官方 Americas LAEA 裁剪/投影；BirdFlowPy 固定 seed 17、Adam
学习率 0.1、600 步和归一化距离。模型 HDF5 SHA-256 为
`78034627419e64782690454e380728289865dfebf61fb2b4e9537a3072530e94`。
完整父输入、软件版本和 100 km 官方模型校准见
`configs/m7_birdflow_loo_rebuild.json` 与 `M7_BIRDFLOW_LOO_REBUILD.json`。

质量验收确认 285 个有效栅格、52 个唯一周、52 个联合边际；各周联合质量位于
`[0.9999999687, 1.0000002072]`，非闭环相邻流最大 L1 误差为 `1.14e-7`，BirdFlowR
导入验证为 0 个问题。首周复制为第 53 周的官方训练方式仅以观测损失近似闭环，因此
`M_52-01` 到 `M_01-02` 的端点 L1 为 `0.1171`；相同检查在官方 2026 100 km 模型中为
`0.5531`，不把它误报为精确周期约束。

冻结 M2 tokenizer 后，S1 投影保留全部 52 周和每周质量，最终先验为
`data/derived/birdflow_loo_s1_prior.npz`，SHA-256
`408de7da5299a78b618fde5eef7acb98a1480a322272d75c0c4614e0954c6a27`。不得对 M7
测试数据比较多个 LOO 组合后择优。

预处理的仓库内复现入口为：

```bash
export EBIRDST_DATA_DIR="$PWD/data/external/ebirdst"
Rscript scripts/preprocess_m7_birdflow_loo.R \
  data/external/birdflow/rebuild_loo_2023_150km \
  data/external/birdflow/pipeline_assets/americas_clip.rda \
  data/external/birdflow/pipeline_assets/americas_crs.rda
python "$BIRDFLOWPY_DIR/update_hdf.py" \
  data/external/birdflow/rebuild_loo_2023_150km amewoo 150 \
  --ebirdst_year 2023 --obs_weight 1.0 \
  --ent_weight 0.001443 --dist_weight 0.008658 --dist_pow 0.2 \
  --learning_rate 0.1 --training_steps 600 --rng_seed 17
python scripts/validate_birdflow_hdf.py \
  --input-path data/external/birdflow/rebuild_loo_2023_150km/\
amewoo_2023_150km_obs1.0_ent0.001443_dist0.008658_pow0.2.hdf5 \
  --config-path configs/m7_birdflow_loo_rebuild.json \
  --output-path docs/research/M7_BIRDFLOW_LOO_REBUILD.json
```

`EBIRDST_KEY` 只从环境读取，不写入配置或 provenance。复现检查逐项比较 46 个 HDF5
dataset 和 50 个对象的全部属性，差异均为 0；HDF5 容器的物理字节布局不保证确定性，
因此冻结原始工件 SHA-256，同时以逐 dataset/attribute 比较判断语义重现。

## Gate B：独立跟踪队列

当前候选源为 Berigan et al. (2025) 公开的 Dryad 数据集
`10.5061/dryad.2fqz6130t`，文件 `amwo_flight_altitudes.csv`，许可为 CC0 1.0。原始表包含
2020–2024 年东部种群的 GPS 位置及飞行高度分析协变量；README 明确 `time` 为 UTC。
审计只读取四个直接观测字段：`ID → individual-local-identifier`、`time → timestamp`、
`lon → location-long`、`lat → location-lat`。`migratory_state`、`moving` 和
`possible_flight_location` 等派生状态不作为预测标签或筛选条件。

本地冻结文件：

```text
1751515c105b67c64aa1855e15f4e8928ed60aa6d64ecac85c09512c4ac58cb3  amwo_flight_altitudes.csv
6e8334512fa54eb2657976c03f2da4a2b81bfbe9e7f1d208a2299d8be8dbe9c6  README_source.md
```

运行并冻结审计：

```bash
python scripts/audit_independent_tracking.py \
  --report-path docs/research/M7_DRYAD_TRACKING_AUDIT.json
```

该文件是为飞行高度研究发布的分析子集，不宣称是完整、无选择的连续遥测流。因此正式
结论必须限定在这个可观测采样机制与迁徙期覆盖内；不能把结果外推为所有季节、所有定位
频率下的性能。这个限制不影响坐标作为 token 目标，但会限制结论的总体代表性。

### Gate B 冻结结果

2026-07-17 的自动审计结果为 `ELIGIBLE_POST_RELEASE_CANDIDATE`：

| 检查 | 结果 |
|---|---:|
| 原始行 / 个体 | 16,020 / 339 |
| 无效时间、经纬度、精确重复 | 0 / 0 / 0 |
| 2023-07-20 后行 / 个体 | 3,752 / 106 |
| 达到至少 10 个 ISO 周的个体 | 56 |
| 进入候选的发布后事件 | 1,894 |
| 周四 12:00 最近真实观测候选 | 840 行 / 56 只鸟 |
| 参考 bird ID / 精确时间-坐标重叠 | 0 / 0 |

Dryad 源没有 event ID 和 tag ID，因此这两类“0 重叠”代表字段不可用，不能当成额外的
独立性证据。Gate B 的主要证据是：候选严格取 BirdFlow 发布日之后的事件、56 只鸟满足
预注册覆盖阈值、bird ID 不重叠，且精确时间-坐标不重叠。字段可用性和全部周覆盖已写入
`M7_DRYAD_TRACKING_AUDIT.json`。

周候选 `data/derived/m7_independent_amewoo_weekly.parquet` 的 SHA-256 为
`ea142d08c30d82978b9a9e2926eb4751d985a71203d2e113b2dde94b1a6a63d3`；每鸟 10–23 周，
中位数 13 周，全部位置均为真实观测且没有插值。

### 受限 Movebank 源的状态

Movebank study `351564596`（“American Woodcock Migration Ecology in Eastern North
America”）仍作为可能的未来扩展源。2026-07-17 的 token 认证预检可读取 770 个个体、
764 次部署和 44,442 个已部署位置的元数据，但账户返回 `i_can_see_data=false`、
`i_have_download_access=false`，事件表为 0 行，状态冻结为 `BLOCKED_STUDY_ACCESS`。
这不是自动接受许可可以解决的状态；脚本继续保留权限预检和人工许可停点，但该受限源
不再阻塞当前 Dryad Gate B。

审计执行以下失败即停检查：

- 必需字段、时间戳和经纬度有效性；`visible=false` 不进入候选；
- event ID 与鸟-时间-坐标重复；
- 与已知 BirdFlow 参考队列的 bird ID、tag ID、event ID 和精确时间-坐标重叠；
- 仅保留 2023-07-20 之后的事件作为自动候选；
- 至少 6 只鸟各有至少 10 个不同 ISO 周；
- 每周只选择离周四 12:00 最近的真实观测，不插值。

允许输出的状态为：

| 状态 | 含义 |
|---|---|
| `ELIGIBLE_POST_RELEASE_CANDIDATE` | Gate B 候选通过；仍需 Gate A |
| `REJECT_REFERENCE_OVERLAP` | 与已知调参参考队列重叠，禁止使用 |
| `INSUFFICIENT_POST_RELEASE_COVERAGE` | 有发布后事件，但鸟数/周数不足 |
| `NEEDS_PROVENANCE_CONFIRMATION_PRE_RELEASE_ONLY` | 只有发布前事件，不能自动宣称独立 |
| `MISSING_REQUIRED_COLUMNS` / `NO_VALID_EVENTS` | 数据契约或质量失败 |

## Clements 2017–2022 队列的边界

Clements et al. (2024) 及其 Dryad 数据集 `10.5061/dryad.2bvq83bxq` 描述的是
2017–2022 年捕获的 American Woodcock。该队列早于 2023-07-20，且 2026 BirdFlow
多源调参归档报告 American Woodcock 使用了大量 tracking intervals。仅凭论文年份或
“不同 DOI”不能证明该队列未进入 BirdFlow 调参/验证。

因此当前标记为：

```text
PRE_RELEASE_NOT_PROVEN_INDEPENDENT
```

它可用于数据管线冒烟或在取得作者/模型 provenance 明确确认后重新评估，但不能直接
成为论文独立测试集。Dryad 目前公开文件是季节汇总 RDS，不是可用于 token 目标的原始
逐时位置表。

## 冻结与停止规则

- Gate A 和 Gate B 都通过后，先冻结鸟级 train/calibration/test ID、缺口、随机种子、
  tokenizer、LOO prior 与输入哈希，再运行模型；
- 任何测试标签都不能用于 prior scale、温度、early stopping 或方法选择；
- 若 post-release 合格鸟少于 6 只，不降低阈值；转向新的独立来源或明确登记低功效探索；
- 正式比较仍为 Observation-only 对 Observation + tracking-free BirdFlow，使用相同训练
  鸟子集、相同缺口、相同初始化规则和逐鸟配对 bootstrap；
- 只有主要 NLL 改善且校准/准确率护栏无实质恶化时，才支持强结论。

## 正式实验结果与事后接口审计

56 只候选鸟已按冻结设计分为 40 只训练鸟、8 只 calibration 鸟和 8 只外部测试鸟；
1/2/4/8 步连续缺口、5 个训练种子、相同初始化规则和全部输入哈希见
`M7_TOKEN_BENCHMARK.json`。正式矩阵已完整运行。

主要结果不支持强结论。Observation-only 的 S1 NLL 为 `2.8840`，tracking-free
BirdFlow treatment 为 `16.9995`；control minus treatment 的配对效应为 `-14.1154`
（95% 鸟级 bootstrap CI `[-14.6405, -13.5775]`），5/5 个种子方向均不利于
BirdFlow。Top-1、Brier 和 ECE 三个共同报告护栏也全部失败。完整结果见
`M7_FORMAL_TOKEN_RESULTS.json` 与 `M7_FORMAL_TOKEN_REPORT.md`。

结果揭示的是当前 treatment 的接口失败，不能解释为 BirdFlow 生态先验本身已被证伪。
冻结的 M2 tokenizer 对每个位置使用 causal trajectory prefix，而 BirdFlow 栅格坐标被
编码为独立的 length-one stationary prototype，因此两处 S1 并非同一个随机变量。对
840 个相同坐标逐行复算时，S1 一致率仅为 `6.67%`；prior 全年只覆盖 10 个 code，
而 causal tracking token 使用 62 个 code。更关键的是，训练、calibration、外部测试的
全部 784 个相邻转移目标，以及冻结缺口中的全部 120 个计分目标，在注入 prior 下均为
精确零概率。固定 scale 1.0 的 `log(prior)` 注入会因此给真实类别施加约 `-27.631`
的 logit 项。证据见 `M7_PRIOR_SUPPORT_AUDIT.json`。

该审计是看到正式结果后的诊断，不允许据此在已经暴露的 8 只外部测试鸟上选择新 scale、
平滑常数、tokenizer 或融合方式。下一次确认性实验必须先使用纯坐标决定的 geographic
tokenizer，运行同坐标 token 一致率和 train/calibration prior-support 预检，再冻结
平滑与融合规则，并在新的未触碰独立跟踪队列上评分。当前状态为：

```text
FORMAL_EXPERIMENT_COMPLETE_STRONG_CLAIM_NOT_SUPPORTED
ROOT_CAUSE_FAIL_PRIOR_TOKEN_INTERFACE_MISMATCH
```

## 可核验来源

- BirdFlow 2023 方法与原始 LOO 定义：`10.1111/2041-210X.14052`；
- BirdFlowTuning 代码：`https://github.com/birdflow-science/BirdFlowTuning`，本次核验
  commit `9b8dbafba56bc497dcc7c59de892339e2e556cf3`；
- 2026 中间数据与模型：`10.5281/zenodo.19634291`，`data.tar.gz` MD5
  `fb99925872ab0c32c631c42857ef9dca`；
- Movebank Direct Read API 与许可流程：
  `https://github.com/movebank/movebank-api-doc`；
- Berigan et al. (2025) Dryad GPS/高度数据：`10.5061/dryad.2fqz6130t`，CC0 1.0；
- Berigan et al. (2025) 配套论文：`10.1093/ornithapp/duaf017`；
- Clements et al. (2024)：`10.1093/ornithology/ukae008`；
- Clements Dryad 数据：`10.5061/dryad.2bvq83bxq`。

最后更新：2026-07-18。

# 三阶段 S1/S2 轨迹预测

论文研究计划、数据集来源、文献引用和逐文件施工状态统一维护在
`docs/research/README.md`。正式实验只能使用台账中允许进入论文的数据，并在每个
施工文件完成后更新 `docs/research/CONSTRUCTION_STATUS.md`。

后续序列模型以“一只焦点鸟”为一个自回归序列，主目标固定为：

```text
p(S1[t+1] | history, context)
* p(S2[t+1] | S1[t+1], history, context)
```

不同鸟不会被拼接到同一 token 流。多鸟信息只通过 BirdFlow 条件和阶段 3 的
种群聚合损失进入模型。

## 前置数据

先用空间 tokenizer 生成包含以下字段的 parquet：

- `individual-local-identifier`
- `individual-taxon-canonical-name`
- `datetime`（Movebank 的 `timestamp` 会自动复制为该字段）
- `spatial_coarse_id`
- `spatial_fine_id`

训练、内部校准和外部测试必须按完整鸟个体切分，避免同一只鸟的轨迹窗口跨越角色。
训练集用于梯度更新，内部校准集用于 checkpoint 选择和温度拟合，外部测试集只用于
最终评分。命令分别通过 `--validation-bird-ids` 和 `--test-bird-ids` 冻结后两组。

## 阶段 1：单鸟 S1/S2 基线

```bash
conda run -n torch python scripts/train_trajectory_predictor.py \
  --stage 1 \
  --data-path data/derived/amewoo_kronos_encoded.parquet \
  --output-dir results/paper/m3/amewoo_predictor_contextual_bridge \
  --species-column birdflow_species \
  --sequence-length 128 \
  --batch-size 32 \
  --epochs 20
```

阶段 1 只使用焦点鸟历史和显式指定的连续字段。可通过
`--context-columns delta_hours temperature ndvi` 加入已经存在于 parquet 中的
连续变量；统计量只在训练切分上拟合。

## BirdFlow 先验格式

BirdFlow 网格与学习得到的 S1 不是同一个空间。禁止把原始 raster 行列号直接
当作 S1。需要先把每周 abundance 和 flow 的概率质量投影到 256 个 S1 状态，
再准备成长表。

冻结空间 tokenizer 后，用 `project_birdflow_to_s1.py` 把格点中心编码为长度 1、
`delta_hours=0` 的静止空间原型。该规则只用于确定格点所属 S1；transition 的源点和
目标点分别编码后再聚合质量。脚本默认要求每个物种覆盖完整 52 周，拒绝负质量、
非法坐标和无 CRS 栅格，并为输入、tokenizer 和输出写入 SHA-256 来源记录。

坐标长表输入示例：

```bash
conda run -n torch python scripts/project_birdflow_to_s1.py \
  --abundance-grid-path data/external/birdflow/abundance_grid.parquet \
  --transition-grid-path data/external/birdflow/transition_grid.parquet \
  --tokenizer-dir results/kronos_spatial \
  --abundance-output-path data/derived/birdflow_s1_abundance.parquet \
  --transition-output-path data/derived/birdflow_s1_transitions.parquet
```

GeoTIFF 使用 manifest，字段为 `species,week,path,band`；`path` 相对 manifest 所在
目录解析。默认 `--raster-value-semantics cell_mass`，即每个像元值已经是该像元的
质量。只有输入明确是密度且栅格为投影等面积坐标系时，才使用 `density` 乘以像元
面积。单周示例冒烟必须显式传 `--allow-missing-weeks`，其输出不得进入论文实验。

```bash
conda run -n torch python scripts/project_birdflow_to_s1.py \
  --abundance-raster-manifest data/external/birdflow/ebird_st/manifest.csv \
  --tokenizer-dir results/kronos_spatial \
  --abundance-output-path data/derived/birdflow_s1_abundance.parquet \
  --allow-missing-weeks
```

M2 已取得官方 American Woodcock BirdFlowR RDS。先在装有 `rdata` 与 `pyproj` 的
Python 环境导出禁止 pickle 的可移植归档，再用按鸟留出训练并冻结的 tokenizer
直接投影 52 周 abundance 和 52 个 forward joint marginal：

```bash
python scripts/export_birdflow_rds.py \
  --input-path data/external/birdflow/models/amewoo_prebreeding.Rds \
  --output-path data/external/birdflow/models/amewoo_prebreeding_portable.npz

conda run -n torch python scripts/project_birdflow_to_s1.py \
  --birdflow-archive-path data/external/birdflow/models/amewoo_prebreeding_portable.npz \
  --tokenizer-dir results/paper/m2/amewoo_kronos_tokenizer/best \
  --abundance-output-path data/derived/birdflow_s1_abundance.parquet \
  --transition-output-path data/derived/birdflow_s1_transitions.parquet \
  --provenance-path data/derived/birdflow_s1_projection.provenance.json \
  --week-count 52 \
  --device cuda
```

abundance 表：

```text
species, week, spatial_coarse_id, mass
```

transition 表：

```text
species, week, source_coarse_id, destination_coarse_id, mass
```

生成训练所需 NPZ：

```bash
conda run -n torch python scripts/prepare_birdflow_prior.py \
  --abundance-path data/derived/birdflow_s1_abundance.parquet \
  --transition-path data/derived/birdflow_s1_transitions.parquet \
  --output-path data/derived/birdflow_s1_prior.npz
```

若只有 abundance，可不传 `--transition-path`，但这样的先验只能用于阶段 2。
阶段 3 必须有完整的周转移矩阵。M2 正式 American Woodcock 先验已经同时包含两者；
示例 GeoTIFF 仍只用于冒烟，因为 abundance 栅格不能独立恢复转移矩阵。

运行全年数值与空间 QA：

```bash
conda run -n torch python scripts/visualize_birdflow_s1_projection.py \
  --archive-path data/external/birdflow/models/amewoo_prebreeding_portable.npz \
  --tokenizer-dir results/paper/m2/amewoo_kronos_tokenizer/best \
  --abundance-path data/derived/birdflow_s1_abundance.parquet \
  --transition-path data/derived/birdflow_s1_transitions.parquet \
  --prior-path data/derived/birdflow_s1_prior.npz \
  --output-path results/paper/m2/qa/birdflow_s1_spatial_qa.png \
  --report-path results/paper/m2/qa/birdflow_s1_spatial_qa.json \
  --weeks 1 14 27 40
```

## 阶段 2：BirdFlow 连续上下文与软先验

```bash
conda run -n torch python scripts/train_trajectory_predictor.py \
  --stage 2 \
  --data-path data/derived/amewoo_kronos_encoded.parquet \
  --birdflow-prior data/derived/birdflow_tracking_s1_prior.npz \
  --output-dir results/paper/m3/amewoo_predictor_contextual_bridge \
  --species-column birdflow_species \
  --sequence-length 128 \
  --batch-size 32 \
  --epochs 20
```

每个输入位置新增四个连续量：当前周当前 S1 abundance、目标周当前 S1
abundance、转移熵和停留概率。目标周 abundance 与当前 S1 的转移行还会混合成
next-S1 软先验，以一个可学习的小权重加到 logits，不做硬掩码。

## 阶段 3：多鸟种群与流一致性

```bash
conda run -n torch python scripts/train_trajectory_predictor.py \
  --stage 3 \
  --data-path data/derived/amewoo_kronos_encoded.parquet \
  --birdflow-prior data/derived/birdflow_tracking_s1_prior.npz \
  --output-dir results/paper/m3/amewoo_predictor_contextual_bridge \
  --species-column birdflow_species \
  --population-loss-weight 0.25 \
  --flow-loss-weight 0.25 \
  --min-population-group-size 2 \
  --epochs 20
```

阶段 3 的总损失为：

```text
L = CE(S1) + CE(S2)
  + lambda_population * KL(BirdFlow abundance || multi-bird prediction)
  + lambda_flow * KL(BirdFlow transition || next-S1 prediction)
```

批采样器按物种/目标周组织窗口，并交错选择不同个体。abundance 损失比较目标周
聚合 next-S1 分布；flow 损失进一步按物种、真实源 S1 和目标周建立 cohort，把多鸟
预测的 source→destination joint flow 与 BirdFlow 同源条件转移比较。正式 M5 配置
要求每个 cohort 至少 3 只不同鸟，单只鸟的多个观测点不会被误当成“多鸟”。不规则
或跨多周观测仍参与基础 next-token 损失，但不会错误套用单周转移矩阵。

每个阶段分别保存到 `stage_1`、`stage_2`、`stage_3`，指标包含 S1、S2、联合
Top-1、基础损失、种群损失、流损失以及实际参与的多鸟组数。三个阶段应使用
相同的数据切分与随机种子做对照。

### 历史 M3 的上下文 S1 校准桥

空间 tokenizer 是上下文编码器：同一坐标会随位移、速度、方向、时间间隔和前后文
得到不同的 S1。M2 将 BirdFlow 格点编码为长度 1 的静止原型，适合核验网格投影，
但只覆盖 13 个 S1；正式追踪轨迹使用 223 个 S1。直接把该先验加入 logits 会把多数
真实轨迹码错误视为零支持。

M3 因此用训练鸟估计按周的空间核交叉映射
`P(S1 | BirdFlow grid cell, week)`，再把 BirdFlow abundance 和相邻周 joint marginal
积分到完整上下文 S1 支持。验证鸟必须通过 `--exclude-bird-ids` 明确排除并写入
provenance。American Woodcock 的正式命令为：

```bash
conda run -n torch python scripts/calibrate_birdflow_to_tracking_s1.py \
  --archive-path data/external/birdflow/models/amewoo_prebreeding_portable.npz \
  --tracking-path data/derived/amewoo_kronos_encoded.parquet \
  --abundance-output-path data/derived/birdflow_tracking_s1_abundance.parquet \
  --transition-output-path data/derived/birdflow_tracking_s1_transitions.parquet \
  --provenance-path data/derived/birdflow_tracking_s1_projection.provenance.json \
  --exclude-bird-ids 15LA08 15MN02 15NJ01 15UP01 16LA02 16TX05 \
    LAPP08 MIPP01 WIPP03 'Woodcock 6' \
  --week-radius 2 --neighbors 64 --minimum-bandwidth-km 100 \
  --minimum-mass 1e-12 --device cuda
```

正式 Stage 2/3 使用 `data/derived/birdflow_tracking_s1_prior.npz`。直接格点投影的
`birdflow_s1_prior.npz` 保留为 M2 可追溯制品和 M3 支持空间对照，不作为正式
predictor 的先验输入。验证 S1 的非零覆盖由 4.44% 提升至 98.84%。

当前 M4/M5 分层网格 tokenizer 对坐标确定编码，BirdFlow 直接投影到同一 S1 粗格，
不再调用这层核校准桥；本节仅用于复现历史 M3 工程制品。

## M3：整季 Monte Carlo 轨迹生成

冻结 predictor、空间 tokenizer 和 BirdFlow→S1 先验后，按周生成 100 条整季路径：

```bash
conda run -n torch python scripts/sample_trajectories.py \
  --data-path data/derived/amewoo_kronos_encoded.parquet \
  --predictor-dir \
    results/paper/m3/amewoo_predictor_contextual_bridge/stage_3/best \
  --tokenizer-dir results/paper/m2/amewoo_kronos_tokenizer/best \
  --birdflow-prior data/derived/birdflow_tracking_s1_prior.npz \
  --birdflow-species-column birdflow_species \
  --output-path results/paper/m3/rollouts/stage_3_heldout_52w.parquet \
  --max-birds 10 \
  --history-length 128 \
  --steps 52 \
  --num-samples 100 \
  --rollout-batch-size 32 \
  --step-hours 168 \
  --temperature 0.8 \
  --top-k 20 \
  --seed 20260716 \
  --device cuda
```

每条 Monte Carlo 路径使用独立种子 `seed + sample_id`；多鸟运行时先为每只鸟分配
不重叠的种子区间。`--rollout-batch-size` 只控制模型前向并行度，每个 batch row
仍使用独立 RNG，因此改变 batch 大小不会改变任何路径。输出长表保留
`bird_id`、`species`、`birdflow_species`、`sample_id`、
`sample_seed`、`step`、`timestamp`、`week`、S1/S2、经纬度和 `is_observed`。
相邻的 `.provenance.json` 记录输入、模型、tokenizer、先验、输出 SHA-256 及全部
采样参数。历史中相同时间戳按排序后最后一条确定性保留，逐鸟丢弃数记录在
`history_qa`，自回归历史仍强制严格递增。

rollout 每一步只输入已观测或此前已经采样的前缀；新 S1/S2 立即以当前前缀解码并
冻结，不能利用后续 token 改写坐标。输入窗口和 tokenizer 解码窗口都会独立裁剪到
各自的最大序列长度。BirdFlow 上下文只由当前/已生成的源状态和下一日历周重算，
不读取未来真实 token 或坐标。

使用连续环境变量时必须同时传训练阶段保存的 `training_metrics.json`。推荐通过
`--forecast-context-path` 提供在预测发起时已经可用、且时间戳与 rollout 完全一致的
外生预报；`--future-context-policy last_observed` 只是只依赖历史的保守回退。禁止把
测试期实测天气、NDVI 或由未来轨迹提取的变量伪装成预报输入。

American Woodcock M3 已对同一 10 只留出鸟完成 Stage 1/2/3 各
`100 samples × 52 weeks` 的正式工程输出，每阶段 53,000 行（含锚点）。
`scripts/validate_m3_artifacts.py` 的切分、时间、种子、复现性、坐标、位移、先验一致性
和多样性检查整体为 `PASS`；结果见 `results/paper/m3/m3_qa_summary.json` 和
`docs/research/M3_ARTIFACT_MANIFEST.json`。这些是工程冻结与内部诊断，生态学论文结论
仍必须通过 M4 的公平基线、真实目标误差和置信区间评估。

## M5：三路切分与预测分布校准

正式 M5 固定 48 只训练鸟、10 只内部校准鸟、10 只外部测试鸟。外部测试 ID 会同时
从训练数据、checkpoint 选择和温度拟合中排除。Stage3 从 Stage2 checkpoint 初始化，
群体损失使用 5 轮 warm-up，并按内部校准集 predictive loss 选 checkpoint，避免
验证集中 cohort 数为零时被常数正则项影响选择。

训练后分别拟合 S1/S2 标量温度：

```bash
conda run -n torch python scripts/calibrate_trajectory_predictor.py \
  --data-path data/derived/amewoo_weekly_hierarchical_grid.parquet \
  --predictor-dir results/paper/m5/amewoo_predictor_3way_calibrated/stage_3/best \
  --training-metrics \
    results/paper/m5/amewoo_predictor_3way_calibrated/stage_3/training_metrics.json \
  --output-dir \
    results/paper/m5/amewoo_predictor_3way_calibrated/stage_3/calibrated \
  --device cuda
```

温度只改变采样 logits 尺度，不重新训练权重。Stage3 内部校准集 joint NLL 从 8.4305
降至 8.4119；外部 energy score 从 438.23 降至 437.37 km。校准优化 NLL，所以不能
保证所有下游采样距离指标逐阶段改善。

## M5：NASA POWER 历史气候态

环境输入固定为 2003–2012 年 NASA POWER 周气候态：温度、10 m 风的东西/南北分量
和 `log1p` 降水。测试追踪期 2013–2017 不参与气候统计，连续特征均值和尺度只在
48 只训练鸟上拟合。

```bash
conda run -n torch python scripts/enrich_environmental_context.py \
  --input-path data/derived/amewoo_weekly_hierarchical_grid.parquet \
  --climatology-path \
    data/derived/amewoo_s1_environment_climatology_2003_2012.parquet \
  --output-path \
    data/derived/amewoo_weekly_hierarchical_grid_environment.parquet
```

token 时刻 `t` 的环境特征只由已知源 S1 和目标 ISO 周查表。rollout 生成下一 S1 后，
下一步上下文按该生成位置和随后一周动态更新；禁止读取测试期未来真实坐标或实况天气。
多年平均气候态使 Stage1 energy score 从 595.08 降至 463.46 km，却使 Stage2/3 退化，
因此当前主模型不含环境变量。下一版本应建模相对气候态的预报异常、tailwind/
crosswind 和植被状态，并采用对 BirdFlow 的残差式融合。

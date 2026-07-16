# M4 生态学轨迹评估

M4 使用同一个留出目标集合评估所有生成模型和基线。比较键固定为：

```text
bird_id + timestamp + forecast step
```

任一模型缺少或增加目标都会直接报错，不能用不同鸟、不同起点或不同预测跨度拼接
论文主表。确定性基线可不提供 `sample_id`，评估入口会将其视为单样本分布。

## 输入格式

观测真值至少需要：

```text
bird_id,timestamp,latitude,longitude
```

支持 Movebank 别名 `individual-local-identifier`、`datetime`、`location-lat`、
`location-long`。建议同时保存 `species` 和 `spatial_coarse_id`，否则逐物种标签会是
`unknown`，且不能计算 S1 占据分布指标。

预测表至少需要：

```text
bird_id,sample_id,step,timestamp,latitude,longitude
```

M3 的 `is_observed=true` 或 `step=0` 锚点不参与预测误差和生态路径计算。各模型必须
预先生成相同时间表的轨迹长表，评估阶段不做时间插值或重采样。

## 统一评估

```bash
conda run -n torch python scripts/evaluate_ecological_trajectories.py \
  --observations results/processed/test_observations.parquet \
  --prediction constant_velocity=results/rollouts/constant_velocity.parquet \
  --prediction markov=results/rollouts/markov.parquet \
  --prediction birdflow=results/rollouts/birdflow.parquet \
  --prediction stage_1=results/rollouts/stage_1.parquet \
  --prediction stage_2=results/rollouts/stage_2.parquet \
  --prediction stage_3=results/rollouts/stage_3.parquet \
  --output-dir results/paper_evaluation/main \
  --coverage-levels 0.5 0.95 \
  --bootstrap-replicates 1000 \
  --bootstrap-seed 42
```

输出包括 `summary`、逐预测点误差、逐跨度、逐鸟、逐物种、校准、生态路径和
逐物种/逐跨度群体占据表。Parquet 用于后续统计和绘图，`summary.csv/json` 用于人工
检查，`evaluation_provenance.json` 记录输入与全部输出 SHA-256、指标参数和排除规则。

## 固定指标定义

- `sample_ade_km`：每条 Monte Carlo 路径位置误差的鸟内均值，再对鸟等权平均。
- `sample_fde_km`：每条路径最后预测步误差的鸟内均值，再对鸟等权平均。
- `centroid_ade_km`：球面 ensemble 中心到真实位置的平均距离。
- `energy_score_km`：球面距离下的 proper ensemble score，兼顾准确性和离散度。
- `coverage_50/95`：以球面 ensemble 中心为圆心、样本距离经验分位数为半径的覆盖率。
- 路径生态指标：总路程、净位移、直线度、平均/最大速度、停歇段数和停歇时间比例。
- 群体指标：每个物种和预测步的 S1 占据分布 total variation、ensemble 众数准确率。

主误差、覆盖率和生态指标的 95% 区间按鸟聚类做 percentile bootstrap。只有一只鸟
时区间会退化为点估计；这类结果只能用于冒烟。停歇阈值和最少连续低速段数必须在
正式实验前预注册，不能看到结果后调整。

`minADE/minFDE` 会随采样条数增加而人为变好，因此不进入主表。轨迹 token 对数似然
必须通过教师强制在真实 S1/S2 上计算；评估器不会从 Monte Carlo 样本出现频率伪造
log likelihood。该教师强制评分入口仍是 M4 待施工项。

## 冻结论文实验

复制 `configs/paper_experiments.example.json`，填写真实文件后运行：

```bash
conda run -n torch python scripts/run_paper_experiments.py \
  --config configs/paper_experiments.json
```

入口默认拒绝脏工作树和非空输出目录，并保存解析后的绝对路径、git commit、命令、
输入/输出 SHA-256。`--allow-dirty` 只允许非论文冒烟，生成的 manifest 会明确写入
`paper_eligible=false`。

## 当前边界

美国丘鹬 M3 临时 rollout 已完成双模型、3 个精确目标的端到端评估冒烟，并生成逐物种
结果和冻结 manifest；临时模型、单鸟和合成真值都不能进入论文。仓库历史非因果循环
网络基线及其训练、评估入口已移除。正式 M4 仅保留相同起点/跨度的持续运动、Markov
和 BirdFlow 输出适配器。

# 分层迁徙空间编码

当前论文主线使用训练鸟拟合的等面积分层地理网格。每个空间 token 只由当前
经纬度决定，不读取轨迹历史、速度、方向或未来观测。学习式 BSQ 实现仍保留，
用于加载旧 checkpoint 和复现实验，但不再作为当前数据与论文结果的编码器。

## 当前方法

### 1. 训练集专用拟合

只使用训练鸟的有效坐标拟合地理边界；冻结的验证鸟不参与最小值、最大值或
padding 计算。纬度使用 `sin(latitude)` 参数化，避免普通经纬网格随纬度变化造成
明显的面积不均；经度保持线性。当前 American Woodcock 拟合范围为：

- 纬度：26.6906° 到 60.5532°；
- 经度：−117.6707° 到 −64.4553°；
- 训练范围外扩 1%，留出数据中没有坐标被裁剪。

### 2. S1/S2 分层量化

归一化后的 `(v, u)` 首先映射到 `256 × 256` 的全局细网格：

```text
global_row = floor(256 * v)
global_col = floor(256 * u)
```

再把全局行列拆成两层 8-bit token：

```text
S1_row = global_row // 16       S1_col = global_col // 16
S2_row = global_row % 16        S2_col = global_col % 16

S1 = S1_row * 16 + S1_col
S2 = S2_row * 16 + S2_col
```

因此 `S1` 表示 `16 × 16` 粗格，`S2` 表示当前 S1 内的 `16 × 16` 残差子格；
两者词表都为 256，组合后唯一表示 65,536 个地理单元。S2 的含义条件化于 S1，
下游模型必须先采样 S1，再以该 S1 条件化采样 S2。

### 3. 唯一解码

解码先恢复全局行列，再取格心 `(row + 0.5, col + 0.5)`，反变换得到经纬度与
单位球坐标。同一 `(S1, S2)` 在任意前缀、顺序和轨迹中都解码到相同位置。

## 拟合与编码命令

```bash
conda run -n torch python scripts/fit_hierarchical_grid_tokenizer.py \
  --data-path data/external/birdflow/tracking/american_woodcock/USGS_Woodcock_Migration-argos.csv \
  --output-dir results/paper/m2/amewoo_hierarchical_grid \
  --validation-bird-ids 15LA08 15MN02 15NJ01 15UP01 16LA02 16TX05 \
    LAPP08 MIPP01 WIPP03 "Woodcock 6" \
  --padding-fraction 0.01

conda run -n torch python scripts/encode_kronos_spatial.py \
  --data-path data/derived/amewoo_weekly_observed.parquet \
  --tokenizer-dir results/paper/m2/amewoo_hierarchical_grid/best \
  --output-path data/derived/amewoo_weekly_hierarchical_grid.parquet \
  --birdflow-species-name "American Woodcock"
```

编码结果保留原始字段并新增：

- `spatial_coarse_id`：S1；
- `spatial_fine_id`：S2。

## 当前验收结果

- 11 个 tokenizer 单元测试全部通过；
- 10 只留出鸟的密集 Argos 坐标平均解码误差为 6.57 km，P95 为 9.33 km；
- 相同 188 个 M4 周目标的 oracle 均值为 6.30 km，P95 为 9.52 km；
- 周数据使用 69/256 个 S1 和 236/256 个 S2；
- 训练鸟密集数据使用 1,122 个联合格，联合熵为 7.64 bit；
- 所有留出坐标都在训练鸟拟合边界内，没有裁剪。

## BirdFlow 与序列模型接口

BirdFlow 格点中心可直接映射到相同 S1 粗格，不再需要为上下文相关 token 估计
`P(S1 | grid cell, week)` 的核校准桥。轨迹预测器保持层级因子分解：

```text
P(S1_next, S2_next | history)
= P(S1_next | history, BirdFlow) * P(S2_next | S1_next, history)
```

当前 M4 中 Stage 2 的 energy score 为 364.86 km，较旧编码的 378.43 km 有改善，
但仍高于 BirdFlow 的 292.33 km。因此空间编码阶段已经通过，论文的“优于 BirdFlow”
主张仍需在预测器与生态上下文阶段继续施工。

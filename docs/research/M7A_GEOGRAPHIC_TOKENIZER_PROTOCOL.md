# M7a 严格 geographic tokenizer 协议

## 目标与状态

M7a 只修复 M7 暴露出的空间 token 接口错误，不把当前 8 只已暴露外部测试鸟重新包装成
确认性证据。当前状态为：

```text
PASS_STRICT_GEOGRAPHIC_TOKENIZER_CONTRACT
PASS_TOKENIZER_BLOCKED_PRIOR_SUPPORT_REMEDIATION
CONFIRMATORY_USE_NOT_ALLOWED
```

geographic tokenizer 必须把地理位置本身作为唯一编码输入，并能从完整 token 精确定位回
它所代表的格子。除了格子量化以外，不允许轨迹历史、时间差、速度、神经重建误差或静默
边界裁剪引入额外位置误差。

## 编解码硬契约

1. `encode(latitude, longitude)` 是经纬度的纯函数，与鸟 ID、历史轨迹、时间和批次无关。
2. S1 是 16×16 粗格；S2 是每个 S1 内的 16×16 residual 子格。完整 `(S1,S2)` 在
   每个轴上形成 256 个细格，共 65,536 个可表示地理格子。
3. `decode(S1,S2)` 返回对应细格的地理中心。
4. 对所有 65,536 个合法 token，`encode(decode(S1,S2))` 必须逐 ID 完全一致。
5. 原坐标与解码坐标必须位于同一细格；重建距离不得超过该格中心到最远角的几何上界。
6. 坐标超出冻结地理域时必须立即失败，禁止 clamp 到边界格。
7. 格子采用 lower-inclusive、upper-exclusive 边界；全局最大边界进入最后一个格子。

“仅容许一个表示格子内的误差”特指完整 `(S1,S2)` 所表示的细格。S1 单独表示父粗格，
不能把细格的约 10 km 误差界宣称为 S1-only 空间误差。

## tracking-free 地理域

边界只由冻结的 tracking-free LOO BirdFlow 150 km 网格中心拟合，并在 `sin(latitude)` 与
longitude 两个轴上各增加 5% padding；没有读取任何个体跟踪坐标来选择边界：

| 字段 | 值 |
|---|---:|
| 纬度范围 | 26.428720° – 53.518603° |
| 经度范围 | -103.737989° – -56.452136° |
| S1 每轴格数 | 16 |
| S2 每个 S1 每轴格数 | 16 |
| 完整 token 每轴格数 | 256 |
| 细格面积 | 183.484 km² |
| S1 粗格面积 | 46,971.903 km² |
| 全域细格格心最坏误差 | 10.461 km |

该域覆盖 LOO BirdFlow 的 285/285 个网格中心和 M7 周队列的 840/840 个坐标，越界数均为
0。M7 坐标只参与审计覆盖，不参与边界拟合。

## 编解码验收

| 检查 | 结果 |
|---|---:|
| 65,536 个完整 token 往返不一致 | 0 |
| 解码格心落到原格之外 | 0 |
| M7 存储 token 与直接经纬度编码不一致 | S1 0 / S2 0 |
| M7 tracking 与 BirdFlow 投影路径 S1 不一致 | 0 / 840 |
| M7 原坐标落到编码格之外 | 0 / 840 |
| M7 解码格心落到编码格之外 | 0 / 840 |
| M7 超过格子几何误差界 | 0 / 840 |
| M7 重建误差 mean / P95 / max | 5.388 / 8.237 / 9.467 km |

机器可读证据见 `M7A_GEOGRAPHIC_PREFLIGHT.json`。tokenizer contract、配置、权重、重编码
数据和 BirdFlow 重投影均由 M7a artifact manifest 冻结哈希。

## 禁止复用旧 token 工件

新边界改变了全部 S1/S2 语义，因此以下旧工件均不得复用：

- M7 causal-prefix token parquet；
- 旧 S1 BirdFlow prior；
- 任何基于旧 token vocabulary 训练的 predictor checkpoint 或 calibration temperature。

M7a 已重新编码 840 行跟踪数据，并从 tracking-free LOO BirdFlow archive 重新投影 abundance
和 transitions。

## 当前阻断：prior support

地理接口已经一致，但未平滑 prior 在训练鸟的 570 个相邻目标中仍有 11 个精确零概率，
在 calibration 鸟的 113 个目标中有 5 个精确零概率。因此当前
`ready_for_predictor_training=false`。这属于 BirdFlow support/fusion 问题，不再是 tokenizer
错配。

在继续 predictor 训练前必须：

1. 只用 training/calibration 鸟冻结非零平滑规则和 prior fusion strength；
2. 再运行 preflight，要求训练与 calibration 的真实目标零支持数均为 0；
3. 不使用已暴露的 8 只 M7 外部测试鸟选择 smoothing、scale 或融合结构；
4. 新的确认性结论必须使用新的未触碰独立个体队列。

## 复现入口

```bash
python scripts/build_geographic_grid_tokenizer.py \
  --domain-archive-path \
  data/external/birdflow/models/amewoo_2023_150km_loo_st098_ll_portable.npz \
  --output-dir results/paper/m7a/amewoo_geographic_tokenizer \
  --padding-fraction 0.05

python scripts/encode_kronos_spatial.py \
  --data-path data/derived/m7_independent_amewoo_weekly.parquet \
  --tokenizer-dir results/paper/m7a/amewoo_geographic_tokenizer/best \
  --output-path data/derived/m7a_independent_amewoo_geographic_tokens.parquet \
  --birdflow-species-name "American Woodcock"

python scripts/project_birdflow_to_s1.py \
  --birdflow-archive-path \
  data/external/birdflow/models/amewoo_2023_150km_loo_st098_ll_portable.npz \
  --tokenizer-dir results/paper/m7a/amewoo_geographic_tokenizer/best \
  --abundance-output-path \
  data/derived/birdflow_loo_geographic_s1_abundance.parquet \
  --transition-output-path \
  data/derived/birdflow_loo_geographic_s1_transitions.parquet \
  --provenance-path \
  data/derived/birdflow_loo_geographic_s1_projection.provenance.json

python scripts/prepare_birdflow_prior.py \
  --abundance-path data/derived/birdflow_loo_geographic_s1_abundance.parquet \
  --transition-path data/derived/birdflow_loo_geographic_s1_transitions.parquet \
  --output-path data/derived/birdflow_loo_geographic_s1_prior.npz

python scripts/audit_m7a_geographic_preflight.py
python scripts/build_m7a_artifact_manifest.py
```

最后更新：2026-07-18。

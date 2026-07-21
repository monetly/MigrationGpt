# 数据集来源与引用台账

本表登记本地已经存在或明确计划取得的数据。只有 `citation_status=VERIFIED` 且
`paper_use=YES` 的外部数据可以进入论文正式实验。路径均以 WSL 仓库
`/home/liuxh/opensource/MigrationGpt` 为根，另有说明的除外。

## 可核验的 BirdFlow 相关资源

| ID | 数据集/资源 | 本地路径 | 来源与引用 | 许可 | 下载日期 | citation_status | paper_use |
|---|---|---|---|---|---|---|---|
| `BF-AMEWOO-RASTER-EXAMPLE` | American Woodcock eBird S&T 52-band 示例 GeoTIFF | `data/external/birdflow/ebird_st/amewoo-moll-2019-croptoextent-100.tif` | BirdFlowPy 官方仓库；不是完整论文数据 | 产品版本引用待补 | 2026-07-14 | `PENDING_CITATION` | `NO`，仅冒烟 |
| `MB-AMEWOO-2021` | USGS Woodcock Migration tracking package | `data/external/birdflow/tracking/american_woodcock/` | Moore et al. (2021), Movebank Data Repository, DOI `10.5441/001/1.8764q39q`, BibTeX `moore2021woodcockdataset` | CC0 1.0 | 2026-07-14 | `VERIFIED` | `YES`，历史 predictor 训练；`NO`，独立 BirdFlow 测试 |
| `USGS-BWTE-KMZ` | Blue-winged Teal filtered Argos tracks | `data/external/birdflow/tracking/blue_winged_teal/blueWingedTeal_USGS_ASC_argos_all_filtered.kmz` | USGS Alaska Science Center tracking portal | 许可和推荐引用待核验 | 2026-07-14 | `PENDING_CITATION` | `NO` |
| `BF-COLLECTION-METADATA` | BirdFlow 2026/legacy collection indexes | `data/external/birdflow/metadata/` | BirdFlow S3 collection indexes和美国丘鹬 bitstream 清单 | 元数据镜像，仅用于来源核验 | 2026-07-14 | `VERIFIED` | `NO`，非观测数据 |
| `BF-AMEWOO-LEGACY-MODEL` | American Woodcock 官方 BirdFlowR legacy model，100 km、52 周 | `data/external/birdflow/models/amewoo_prebreeding.Rds`；可移植副本 `amewoo_prebreeding_portable.npz` | BirdFlow 官方 model collection；BirdFlow `fuentes2023birdflow`；模型内 eBird 版本年 2021、BirdFlow v3 | collection 未单列模型许可；只用于研究和派生、不随 Git 再分发 | 2026-07-16 | `VERIFIED` | `YES`，历史 M2–M6 诊断；`NO`，M7 正式 prior |
| `BF-TUNING-2026-AMEWOO-LOO` | 2026 BirdFlow 跨物种 LOO 参数证据 | `docs/research/M7_BIRDFLOW_LOO_PARAMETER_AUDIT.json` | Chen et al. (2026)；Zenodo `10.5281/zenodo.19634291`；BirdFlowTuning commit `9b8dbaf` | CC BY 4.0 | 2026-07-17 | `VERIFIED_PARAMETERS` | `NO`，对应 LOO 模型尚未取得/重建 |
| `DRYAD-AMEWOO-CLEMENTS-2024` | Clements et al. American Woodcock 季节迁徙汇总数据 | 尚未下载；Dryad version `278741` | Dryad `10.5061/dryad.2bvq83bxq`；BibTeX `clements2024woodcockdataset` | Dryad 元数据已核验；下载当前需 API token | 未下载 | `VERIFIED_METADATA` | `NO`，2017–2022 发布前汇总 RDS，不是 token 级原始位置 |
| `DRYAD-AMEWOO-FLIGHT-2025` | American Woodcock GPS 与飞行高度分析数据，2020–2024 | `data/external/dryad/amwo_flight_altitudes/` | Berigan et al. (2025)，Dryad `10.5061/dryad.2fqz6130t`；BibTeX `berigan2025woodcockflightdataset` | CC0 1.0 | 2026-07-17 | `VERIFIED` | `YES`，M7 Gate B 发布后候选；正式评分仍须 Gate A LOO 模型通过 |
| `MB-AMEWOO-EWMRC-351564596` | American Woodcock Migration Ecology in Eastern North America | `data/external/movebank/ewmrc_american_woodcock/`（元数据与空事件响应；原始位置未取得） | Movebank Study ID `351564596`；Clements et al. (2024) 为相关研究 | `CUSTOM`；账户未获 study data download access，未返回可人工接受的许可页面 | 2026-07-17 | `BLOCKED_STUDY_ACCESS` | `NO`，受限扩展源；不再阻塞公开 Dryad Gate B |
| `EBIRD-ST-FULL` | 完整 eBird Status & Trends 周丰度产品 | `data/external/birdflow/ebird_st/`（待下载） | 需通过 eBird S&T access key 获取并记录产品版本、物种、年份、周和裁剪范围 | 待申请时核验 | 未下载 | `PLANNED` | `NO`，取得并核验后改为 YES |
| `M8-MATCH-SCREEN` | Movebank × eBird 2023 exact-species 配对与发布后覆盖审计 | `data/external/m8_screening/`；冻结结果 `docs/research/M8_MOVEBANK_EBIRD_SCREENING.json` | Movebank Direct Read、eBird S&T 2023、BirdFlow 2026 validation archive `10.5281/zenodo.19634291` | 元数据与内存审计；不再分发原始事件 | 2026-07-18 | `VERIFIED_METADATA` | `NO`，仅用于选择下载候选 |
| `MB-BALEAG-430263960` | Bald Eagle in the Pacific Northwest | `data/external/movebank/bald_eagle_430263960/`；7 张 CSV 与无凭据 manifest | Movebank Data Repository `10.5441/001/1.702` | CC BY-NC | 2026-07-18 | `VERIFIED` | `NO`，原始冻结与配对 QA 已通过；待 tracking-free prior、tokenizer 与配对模型评估 |
| `MB-LOBCUR-42451582` | Long-billed Curlew Migration from the Intermountain West | 尚未冻结原始文件；Movebank study `42451582` | study citation 字段为空，须取得推荐引用 | CC BY-NC | 仅完成 API 审计 | `PENDING_CITATION` | `NO`，9只发布后鸟通过配对门槛但引用未闭合 |
| `MB-LOBCUR-1418296656` | Full annual cycle Long-billed Curlews, Montana | 尚未冻结原始文件；Movebank study `1418296656` | Movebank Data Repository `10.5441/001/1.698` | CC BY-NC | 仅完成 API 审计 | `VERIFIED_METADATA` | `NO`，历史训练/复现候选；待下载与标识重叠 QA |
| `MB-TURVUL-481458` | Vultures Acopian Center USA GPS | 尚未冻结原始文件；Movebank study `481458` | Movebank Data Repository `10.5441/001/1.f3qt46r2` | CC BY | 仅完成 API 审计 | `VERIFIED_METADATA` | `NO`，6只发布后鸟通过配对门槛；待下载与标识重叠 QA |
| `MB-TURVUL-1393954358` | Turkey Vulture MPIAB Cuba | 尚未冻结原始文件；Movebank study `1393954358` | study citation 字段为空，须取得推荐引用 | CC BY-NC | 仅完成 API 审计 | `PENDING_CITATION` | `NO`，历史训练/复现候选；待下载与引用闭合 |
| `MB-BRWHAW-28691134` | Broad-winged Hawk habitat use and movement ecology | 尚未冻结原始文件；Movebank study `28691134` | study citation 要求联系 PI | CC BY | 仅完成 API 审计 | `PENDING_CITATION` | `NO`，仅1只鸟达到10个发布后周，保留为 pilot |
| `EBIRD-ST-M8-CANDIDATES` | Bald Eagle、Long-billed Curlew、Turkey Vulture、Broad-winged Hawk 2023 周产品 | 文件目录 API 已验证；除下列 Bald Eagle 外的候选尚未冻结 GeoTIFF | eBird Status Data Products 2023 `10.2173/WZTW8903` | eBird S&T 使用条款；access key 不序列化 | 2026-07-18 元数据审计 | `VERIFIED_METADATA` | `NO`，其余候选仍待下载与哈希 |
| `EBIRD-ST-BALEAG-2023` | Bald Eagle 2023 weekly abundance 27 km | `data/external/ebirdst/2023/baleag/`；`config.json` 与 lower/median/upper GeoTIFF | eBird Status Data Products 2023 `10.2173/WZTW8903` | eBird S&T 使用条款；access key 不序列化 | 2026-07-18 | `VERIFIED` | `NO`，52-band、CRS、网格、uncertainty ordering 与全部目标 support QA 已通过；待 prior 重建 |

### M7 Dryad 独立队列完整性记录

Dryad CSV 有 16,020 行、339 只鸟，时间为 UTC；时间范围 2020-02-04 至
2024-07-29。自动 Gate B 仅保留 2023-07-20 后事件：3,752 行、106 只鸟，其中 56 只
达到每鸟至少 10 个不同 ISO 周，产生 1,894 条合格候选事件。与历史 BirdFlow 调参参考
队列的 bird ID 和精确时间-坐标重叠均为 0。源表不含 event ID/tag ID，这两个检查的字段
可用性为 0，不能解释为额外独立性证据。

```text
1751515c105b67c64aa1855e15f4e8928ed60aa6d64ecac85c09512c4ac58cb3  amwo_flight_altitudes.csv
6e8334512fa54eb2657976c03f2da4a2b81bfbe9e7f1d208a2299d8be8dbe9c6  README_source.md
```

机器可读审计为 `docs/research/M7_DRYAD_TRACKING_AUDIT.json`；周候选为
`data/derived/m7_independent_amewoo_weekly.parquet`，共 840 行/56 只鸟，每鸟 10–23 周，
SHA-256 为 `ea142d08c30d82978b9a9e2926eb4751d985a71203d2e113b2dde94b1a6a63d3`。该源是
飞行高度论文的公开分析子集，并非完整遥测事件流；只使用直接观测的 ID、UTC 时间和坐标
作为 token 目标，正式结论须限定于该采样范围。

### M8 跨物种配对完整性记录

M8 从 8,651 条 Movebank study 元数据与 2,981 个 eBird 2023 Status 物种开始，只保留
科学名精确匹配、API 可下载、GPS/GNSS/Argos、美洲范围、至少6个体/500位置且 eBird
四季最小质量至少2的组合，得到100个 metadata-level 配对。冻结的6个详细 study 中，
Bald Eagle `430263960`、Long-billed Curlew `42451582` 和 Turkey Vulture `481458`
分别有7、9和6只鸟达到每鸟至少10个 2026-04-15 后 ISO 周。

三个通过物种的 eBird 文件目录均为183个对象，且 `config.json` 与 weekly abundance
median/lower/upper 27 km GeoTIFF 全部存在。官方归档均给出相同 tracking-free LOO 参数
`obs1.0_ent0.001443_dist0.008658_pow0.2`。Bald Eagle 的归档 train/test tracking interval
均为0；Long-billed Curlew 和 Turkey Vulture 仍有历史 tracking 评估数据，因此后两者须
继续做 bird/tag/event 标识重叠审计。完整证据与状态边界见
`docs/research/M8_MOVEBANK_EBIRD_PAIR_REPORT.md`。

Bald Eagle 实际冻结共含 2,212 条发布后 Movebank 事件，精确物种过滤后保留 1,813 条、
排除 399 条非目标物种事件；7 只鸟产生 1,801 条候选事件和 86 个无插值周目标。三张
eBird GeoTIFF 均为 52 bands、EPSG:8857、27 km 同网格，候选事件与周目标 raster support
均为 100%，uncertainty ordering 违反为 0。文件级 SHA-256 和完整检查见
`docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json`。

## 环境数据

| ID | 数据集/资源 | 本地路径 | 来源与引用 | 许可/使用要求 | 下载日期 | citation_status | paper_use |
|---|---|---|---|---|---|---|---|
| `NASA-POWER-AMEWOO-2003-2012` | NASA POWER 逐日温度、10 m 风和降水；American Woodcock S1 格心，2003–2012 | WSL 汇总：`data/external/environment/nasa_power/amewoo_s1_environment_climatology_2003_2012.csv`；macOS 原始响应：`/Users/liuxh/Documents/instituteZology/data/external/environment/nasa_power/amewoo_s1_2003_2012_raw/` | NASA POWER Daily API v2.9.4；源数据标记为 MERRA-2/POWER；BibTeX `nasapower2026daily` | NASA POWER 公开服务；论文须报告服务版本、参数和访问日期并引用 POWER | 2026-07-16 | `VERIFIED` | `YES`，只用于 2003–2012 多年周气候态；不把测试期实况当作预测输入 |

下载参数固定为 256 个冻结 S1 格心、`20030101–20121231`、daily、UTC、
`T2M,WS10M,WD10M,PRECTOTCORR`。原始缓存含 256 个 JSON，共解析 935,168 个有效
格点日；周气候态为 `52 × 256 = 13,312` 行。下载、响应头、参数、日期和文件哈希见
`data/external/environment/nasa_power/amewoo_s1_2003_2012.provenance.json` 及
`docs/research/M5_ARTIFACT_MANIFEST.json`。测试追踪期为 2013–2017，未进入气候态统计。

## BirdFlow→S1 派生数据

| ID | 状态 | 本地路径 | 父数据 | 生成脚本 | paper_use |
|---|---|---|---|---|---|
| `DERIVED-AMEWOO-S1-ENCODED` | `VERIFIED` | `data/derived/amewoo_kronos_encoded.parquet` 与 `.stats.json` | `MB-AMEWOO-2021` Argos、冻结 M2 tokenizer | `scripts/encode_kronos_spatial.py`；975 条同时缺失经纬度的记录按显式 `drop` 规则排除 | `YES`，M3 训练/验证；22,824 行、68 只鸟 |
| `DERIVED-BF-S1-ABUNDANCE` | `VERIFIED` | `data/derived/birdflow_s1_abundance.parquet` | `BF-AMEWOO-LEGACY-MODEL`、`MB-AMEWOO-2021` 训练的冻结 tokenizer | `scripts/project_birdflow_to_s1.py`；相邻 provenance JSON | `YES`，American Woodcock；52 周质量与空间 QA 通过 |
| `DERIVED-BF-S1-TRANSITIONS` | `VERIFIED` | `data/derived/birdflow_s1_transitions.parquet` | `BF-AMEWOO-LEGACY-MODEL`、同一冻结 tokenizer | `scripts/project_birdflow_to_s1.py`；相邻 provenance JSON | `YES`，American Woodcock；52 周 joint marginal 质量 QA 通过 |
| `DERIVED-BF-S1-PRIOR` | `VERIFIED` | `data/derived/birdflow_s1_prior.npz` | `DERIVED-BF-S1-ABUNDANCE`、`DERIVED-BF-S1-TRANSITIONS` | `scripts/prepare_birdflow_prior.py` | `YES`，M2 网格投影 QA 和 M3 支持空间对照；不作为正式 contextual predictor 输入 |
| `DERIVED-BF-CONTEXTUAL-S1` | `VERIFIED` | `data/derived/birdflow_tracking_s1_abundance.parquet`、`birdflow_tracking_s1_transitions.parquet`、`birdflow_tracking_s1_prior.npz` 与 provenance | `BF-AMEWOO-LEGACY-MODEL`、`DERIVED-AMEWOO-S1-ENCODED` 中排除 10 只验证鸟后的训练数据 | `scripts/calibrate_birdflow_to_tracking_s1.py`、`scripts/prepare_birdflow_prior.py` | `NO`，历史 M3/M5/M6 诊断；含目标物种 tracking 校准 |
| `DERIVED-MC-ROLLOUTS` | `VERIFIED` | `results/paper/m3/rollouts/stage_1_heldout_52w.parquet` 至 `stage_3_heldout_52w.parquet` 与相邻 provenance JSON | 已核验追踪数据、冻结 tokenizer/predictor、`DERIVED-BF-CONTEXTUAL-S1` | `scripts/sample_trajectories.py`；逐条记录路径种子并自动写输入/模型/输出 SHA-256 | `YES`，M3 工程与 M4 输入；每阶段 10 鸟×100 路径×52 周，M3 QA 通过 |
| `DERIVED-M8-BALEAG-WEEKLY` | `VERIFIED` | `data/derived/m8_bald_eagle_weekly.parquet` | `MB-BALEAG-430263960`、`EBIRD-ST-BALEAG-2023` | `scripts/audit_m8_pair_data.py`；每鸟每 ISO 周取最接近周四 12:00 的真实观测，不插值 | `NO`，86 行/7 只鸟、每鸟 10–14 周；待 prior/tokenizer/实验冻结 |
| `DERIVED-M9B-AMEWOO-BALEAG-TOKENS` | `VERIFIED` | `data/derived/m9b_amewoo_baleag_tokenizer_pretraining.parquet` | `MB-AMEWOO-2021`、M8 frozen Bald Eagle tokenizer | `scripts/build_m9b_cross_species_pretraining.py`；删除并报告 week 53，缺失周分段，bird ID 单向假名化 | `YES`，只用于跨物种 predictor 预训练；不得作为 American Woodcock 独立测试，也不得读取 M8 external labels |

投影固定使用“格点中心、长度 1、`delta_hours=0` 的静止空间原型”；不能使用 raster
行列号作为 S1。默认 raster 值语义为 `cell_mass`。若输入是密度，只允许在投影等
面积栅格上显式使用 `density`，并按像元面积转换质量。输出旁的 provenance JSON
必须与 parquet 一起保存，其中记录输入、tokenizer、输出 SHA-256 和运行参数。

### `BF-AMEWOO-LEGACY-MODEL` 与 M2 派生完整性记录

官方 collection 页面：
`https://birdflow-science.s3.amazonaws.com/collection/index.html`；模型报告：
`https://birdflow-science.s3.amazonaws.com/collection/amewoo_prebreeding.html`。
RDS 中保存 722 个静态活动格点、`722 × 52` 动态 mask、52 周归一化 abundance，
以及 `M_01-02` 至 `M_52-01` 共 52 个相邻周 forward joint marginal。可移植 NPZ
由 `scripts/export_birdflow_rds.py` 导出，不使用 pickle。

```text
cfcbf7fa6887dcfe6cad59605fe341113f5d566414b52381998e247019b8b89f  data/external/birdflow/models/amewoo_prebreeding.Rds
de62b76e7e5b2d8a49fd553ffbb8c6a440ed94359a9f268ac299c5d030b4f7a9  data/external/birdflow/models/amewoo_prebreeding_portable.npz
85c971893bc4bc19c00ed6aa878867ae903b4d8d4ef322c6ca41e93980905902  data/derived/birdflow_s1_abundance.parquet
075f17f269f9ca1e58d592c344dcf7fbe663ee38e4cdd5c2ce84c056a07e2f57  data/derived/birdflow_s1_transitions.parquet
a92adda5795d3d19bc1e1e63fb7d1d14430bf16dca2db21ec7ad075bdae881af  data/derived/birdflow_s1_prior.npz
```

完整训练参数、tokenizer 哈希、命令、行数、质量范围和空间图见
`docs/research/M2_ARTIFACT_MANIFEST.json`。这些派生数据的 `paper_use=YES` 只覆盖当前
American Woodcock 分析，不代表其他物种的 BirdFlow 数据已取得。

### M3 上下文先验与整季输出完整性记录（历史工程冻结）

M3 冻结切分为 58 只训练鸟和 10 只验证鸟；训练/验证分别 20,574/2,250 行，
鸟 ID 无交集。上下文 S1 校准只使用训练鸟，并在 provenance 中保存全部排除鸟 ID。
Stage 1/2/3 使用相同切分、随机种子 42、20 轮训练和相同模型规模。三阶段 rollout
使用同一 10 只验证鸟、100 条路径、52 周跨度、168 小时间隔、温度 0.8、top-k 20
和基础种子 20260716。

`results/paper/m3/m3_qa_summary.json` 对 159,000 行输出整体判定 `PASS`。正式父数据、
派生数据、checkpoint、rollout、provenance、QA 和图表的逐文件 SHA-256 见
`docs/research/M3_ARTIFACT_MANIFEST.json`。这些 rollout 的 `paper_use=YES` 表示可作为
M4 公平评估输入，不表示已经得到“优于 BirdFlow”的论文结论。

M5 发现这 10 只验证鸟同时承担 checkpoint 选择和 M4 评分，存在模型选择偏差；上述
M3/M4 文件继续作为历史工程制品保留，但不再作为论文外部测试结果。M5 正式主线改为
48 只训练鸟、10 只内部校准鸟、10 只外部测试鸟，三者 ID 完全不相交。

## M5 校准、环境和外部测试派生数据

| ID | 状态 | 本地路径 | 父数据 | 生成脚本 | paper_use |
|---|---|---|---|---|---|
| `DERIVED-AMEWOO-ENV-CLIMATOLOGY` | `VERIFIED` | `data/derived/amewoo_s1_environment_climatology_2003_2012.parquet` | `NASA-POWER-AMEWOO-2003-2012`、冻结分层网格 tokenizer | `scripts/download_power_environment.py`；风速/风向转换为东西、南北分量，降水取 `log1p` | `YES`，仅历史周气候态 |
| `DERIVED-AMEWOO-WEEKLY-ENV` | `VERIFIED` | `data/derived/amewoo_weekly_hierarchical_grid_environment.parquet` 与 `.provenance.json` | 周追踪编码、`DERIVED-AMEWOO-ENV-CLIMATOLOGY` | `scripts/enrich_environmental_context.py`；用当前 S1 和目标 ISO 周查表 | `YES`，训练归一化统计只用训练鸟；外部测试标签不参与特征构造 |
| `DERIVED-M5-CALIBRATION` | `VERIFIED` | `results/paper/m5/amewoo_predictor_3way_calibrated/stage_1..3/calibration_metrics.json` 与 `calibrated/` | 48 鸟训练 checkpoint、10 鸟内部校准集 | `scripts/calibrate_trajectory_predictor.py`；S1/S2 分别拟合标量温度 | `YES`，外部测试鸟显式排除 |
| `DERIVED-M5-EXTERNAL-EVALUATION` | `VERIFIED` | `results/paper/m5/m4_3way_calibrated/` | 校准模型、冻结 10 鸟外部测试集、统一基线 | `scripts/run_m4_weekly_heldout.py`；8 鸟具有至少两个未来周，共 188 个精确目标、每模型 100 样本 | `YES`，美国丘鹬单随机种子阶段结果；多种子前不得作最终优越性主张 |

M5 输入、切分、checkpoint、校准、环境消融、Stage3 对照、评估和图表的逐文件哈希见
`docs/research/M5_ARTIFACT_MANIFEST.json`。

## 论文评估派生数据

| ID | 状态 | 本地路径 | 父数据 | 生成脚本 | paper_use |
|---|---|---|---|---|---|
| `DERIVED-PAPER-EVALUATION` | `PLANNED` | `results/paper_evaluation/*` | 冻结测试观测、所有公平基线和 Stage 1/2/3 rollout | `scripts/evaluate_ecological_trajectories.py` 与 `scripts/run_paper_experiments.py`；保存 git 状态及输入/输出 SHA-256 | `NO`，正式父数据/模型、干净 commit、公平目标集和多鸟 QA 通过后改为 YES |

### `MB-AMEWOO-2021` 完整性记录

数据包正式引用：Moore JD, Andersen DE, Cooper TR, Duguay JP, Oldenburger SL,
Stewart CA, Krementz DG. 2021. *Data from: Migration phenology and patterns of
American woodcock in central North America derived using satellite telemetry*.
Movebank Data Repository. https://doi.org/10.5441/001/1.8764q39q

Movebank Study ID：`12170798`；repository handle：
`https://www.datarepository.movebank.org/handle/10255/move.1243`。

```text
3e0653107d8553c6f140e0f11ac89a8ddaa302eb8e80709ee68bb85e3cd5d7a2  README.txt
1da9c9295a2cc4a1edbdcd70cbd134eef40029843a747725785844585ebab088  USGS_Woodcock_Migration-argos.csv
eaee71edb41ead72e8237cbc85e472525046325c3b150fc20d1bd68adc7e937b  USGS_Woodcock_Migration-gps.csv
6c9c239256ff7e3d831607fc858acaa3b15c004e0a526bb8e62a2c1c0b801f25  USGS_Woodcock_Migration-reference-data.csv
```

GPS 表只有 316 条记录，适合管线验证，不足以单独支撑正式比较；正式实验需要按
许可和质量规则评估完整 Argos 记录，并严格按个体切分。该数据已经参与官方
American Woodcock BirdFlow 超参数选择，因此无论怎样重新切分，都不能再充当该模型的
独立测试集。

## 历史 Movebank 下载库存

下列 CSV 已存在于 `data/`，但下载时没有在同目录保存 README、DOI、许可和推荐引用。
它们已经完成“文件存在”登记，但统一标记为 `PENDING_CITATION/NO`。补齐元数据前
不得用于论文结果。

| ID | Movebank study/文件 | 本地文件 | citation_status | paper_use |
|---|---|---|---|---|
| `LEGACY-001` | 1000 Cranes. Russia. Transbaikalia. | `data/1000 Cranes. Russia. Transbaikalia..csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-002` | Age-dependent response to anthropogenic habitat during migration of an endangered raptor | `data/Age-dependent response to anthropogenic habitat during migration of an endangered raptor.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-003` | Black-necked crane Bhutan (UWICE-MPIAB) | `data/Black-necked crane Bhutan (UWICE-MPIAB)-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-004` | Eurasian wigeon Netherlands–Lithuania 2018–2019 | `data/Eurasian wigeon (Mareca penelope) Netherlands Lithuania 2018-2019.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-005` | FTZ Migrating curlews | `data/FTZ Migrating curlews (data from Schwemmer et al. 2021).csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-006` | Fall migration of white storks in 2014 | `data/Fall migration of white storks in 2014-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-007` | Greater white-fronted goose family migration flight | `data/Greater white-fronted goose family migration flight.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-008` | LifeTrack Rough-legged buzzards | `data/LifeTrack Rough-legged buzzards_part-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-009` | LifeTrack White Stork Bavaria | `data/LifeTrack White Stork Bavaria_2014-2023-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-010` | LifeTrack White Stork Oberschwaben | `data/LifeTrack White Stork Oberschwaben_2014-2023-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-011` | LifeTrack White Stork Rheinland-Pfalz | `data/LifeTrack White Stork Rheinland-Pfalz_2015-2023-gps-1of2.csv`; `...-2of2.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-012` | LifeTrack White Stork SW Germany CASCB | `data/LifeTrack White Stork SW Germany CASCB_part-gps-1of4.csv` through `4of4.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-013` | LifeTrack White Stork SW Germany | `data/LifeTrack White Stork SW Germany_2016-2023-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-014` | LifeTrack White Stork Vorarlberg | `data/LifeTrack White Stork Vorarlberg_2016-2023-gps-1of2.csv`; `...-2of2.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-015` | Moult migration of taiga bean geese to Novaya Zemlya | `data/Moult migration of taiga bean geese to Novaya Zemlya.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-016` | NC Wood Stork Tracking | `data/NC Wood Stork Tracking-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-017` | North Sea greater white-fronted geese 2014–2017 | `data/North Sea population tracks of greater white-fronted geese 2014-2017 (data from Kölzsch et al. 2019).csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-018` | Northern gannets, Les Etacs, Alderney | `data/Northern gannets, Les Etacs, Alderney.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-019` | Caspian Terns, Swedish Baltic Sea 2017–2020 | `data/Tracking of Caspian Terns (Hydroprogne caspia) in the Swedish Baltic Sea 2017-2020.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-020` | Vultures Acopian Center USA 2003–2016 | `data/Vultures Acopian Center USA 2003-2016.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-021` | Vultures Acopian Center USA GPS 2003–2021 | `data/Vultures Acopian Center USA GPS_2003-2021-gps.csv` | `PENDING_CITATION` | `NO` |
| `LEGACY-022` | e-Obs GPRS Himalayan Griffon, Bhutan-MPIAB | `data/e-Obs GPRS Himalayan Griffon - Bhutan-MPIAB_part-gps.csv` | `PENDING_CITATION` | `NO` |

原始多段 GNSS 文件位于 `data/inference/sc/sc/`，Oriental Stork、Siberian Crane 和
Black-faced Spoonbill 的合并/标准化 CSV 位于 `data/inference/`。这些文件是历史派生
产物，父数据、许可和生成参数尚未完整登记，状态统一为
`DERIVED + PENDING_PARENT/NO`。

## 派生数据登记模板

每个新派生数据集必须在生成前复制并填写以下字段：

```text
ID:
title:
status: PLANNED | DERIVED | VERIFIED
local_path:
parent_dataset_ids:
generation_script:
command_or_config:
git_commit:
created_at:
row_count:
sha256_or_manifest:
intended_split:
notes:
```

最后更新：2026-07-21。

# 论文施工文件状态

状态只允许：`DONE`、`IN_PROGRESS`、`PLANNED`、`BLOCKED`。每个施工文件完成后必须
单独更新本表，并给出测试、渲染或人工核验依据。

## 已完成：空间编码与数据管线

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/models/kronos_spatial.py` | 当前坐标专用的等面积 S1 粗格 + S2 格内残差；保留学习式 checkpoint 加载兼容 | 188 个 M4 目标 oracle 均值 6.30 km、P95 9.52 km；同码唯一解码 |
| `DONE` | `src/models/kronos_spatial_data.py` | 轨迹窗口、标准化、Movebank timestamp 兼容、按鸟切分与 token-local 批量编码 | 单行/整段编码一致；训练/验证鸟集合不相交 |
| `DONE` | `scripts/fit_hierarchical_grid_tokenizer.py` | 只用训练鸟拟合 `sin(latitude)`/longitude 边界、保存冻结 tokenizer、报告裁剪/误差/熵与哈希 | 61 只训练鸟、10 只留出鸟；留出均值 6.57 km、P95 9.33 km、0 裁剪 |
| `DONE` | `scripts/train_kronos_spatial.py` | 学习式 tokenizer 候选训练、抗塌缩约束、非有限值失败即停和 checkpoint 选择 | 两个 token-local 学习候选均因精度/码本利用冲突被拒绝，作为负结果保留 |
| `DONE` | `scripts/encode_kronos_spatial.py` | 固定 S1/S2 编码入口、无效行策略、物种标签、编码模式和全链路哈希 | 周数据 1,835 行、68 只鸟；S1 69/256、S2 236/256 |
| `DONE` | `docs/KRONOS_SPATIAL_ENCODING.md` | 编码方法、命令与当前边界 | 人工审阅 |
| `DONE` | `tests/test_kronos_spatial.py` | tokenizer、数据、按鸟切分、保存加载、未来不变性、同坐标历史不变性和分层格细化测试 | 11/11 通过；完整项目 36/36 通过 |

## 已完成：三阶段迁徙轨迹模型

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/models/trajectory_predictor.py` | 单鸟层级 S1→S2 自回归模型、单步采样及逐样本独立 RNG 的批量采样 | `tests/test_trajectory_predictor.py`、`tests/test_trajectory_rollout.py` |
| `DONE` | `src/models/trajectory_prediction_data.py` | 按鸟切分、训练集统计、多鸟分组采样 | `tests/test_trajectory_predictor.py` |
| `DONE` | `src/models/birdflow.py` | abundance/transition 上下文、软先验和目标分布 | `tests/test_trajectory_predictor.py` |
| `DONE` | `scripts/prepare_birdflow_prior.py` | 已投影 S1 长表转 NPZ | 合成先验三阶段冒烟 |
| `DONE` | `scripts/train_trajectory_predictor.py` | Stage 1/2/3 确定性训练、鸟级切分和输入/checkpoint 哈希 | 58/10 只鸟冻结切分；三阶段各 20 轮正式训练；鸟 ID 无交集 |
| `DONE` | `scripts/calibrate_birdflow_to_tracking_s1.py` | 为旧上下文 tokenizer 保留的训练鸟空间核校准入口 | 当前分层网格主线不再调用；BirdFlow 直接投影到同一 S1 粗格 |
| `DONE` | `src/models/trajectory_rollout.py` | 多周 Monte Carlo S1/S2 rollout、批量并行、逐路径独立 RNG、逐步地理解码与无泄漏上下文更新 | 批大小不变性、独立种子和上下文揭示测试 5/5 通过 |
| `DONE` | `scripts/sample_trajectories.py` | 多鸟整季长表、重复时间戳显式处理及模型/数据/参数 SHA-256 provenance | Stage 1/2/3 各 10 鸟×100 路径×52 周；每阶段 53,000 行 |
| `DONE` | `scripts/validate_m3_artifacts.py` | 切分、先验桥、模型、整季输出、复现性、位移与分布失败即停 QA | `results/paper/m3/m3_qa_summary.json` 为 `PASS`；完整项目 27/27 通过 |
| `DONE` | `scripts/visualize/m3_rollout_qa.py` | 三阶段空间路径和模型/分布/位移静态 QA 图 | PNG/SVG 已生成并人工检查 |
| `DONE` | `src/models/__init__.py` | 新模型公共导出 | import smoke test |
| `DONE` | `docs/TRAJECTORY_PREDICTION.md` | 三阶段数据格式、命令和损失定义 | 人工审阅 |
| `DONE` | `tests/test_trajectory_predictor.py` | 保存加载、采样、BirdFlow、群体损失与切分测试 | 4/4 通过；全套 8/8 通过 |
| `DONE` | `tests/test_trajectory_rollout.py` | 时间、上下文揭示、独立种子、批大小不变性、BirdFlow 更新与坐标边界测试 | 5/5 通过 |

## 已完成：架构图

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `docs/diagrams/drawio/01_model_architecture.drawio` | 模型架构 draw.io 源文件 | 已导出 PNG/SVG |
| `DONE` | `docs/diagrams/drawio/02_encoding_architecture.drawio` | 编码架构 draw.io 源文件 | 已导出 PNG/SVG |
| `DONE` | `docs/diagrams/drawio/03_overall_architecture.drawio` | 整体架构 draw.io 源文件 | 已导出 PNG/SVG |
| `DONE` | `docs/diagrams/excalidraw/01_model_architecture.excalidraw` | 模型架构 Excalidraw 源文件 | 已渲染预览 |
| `DONE` | `docs/diagrams/excalidraw/02_encoding_architecture.excalidraw` | 编码架构 Excalidraw 源文件 | 已渲染预览 |
| `DONE` | `docs/diagrams/excalidraw/03_overall_architecture.excalidraw` | 整体架构 Excalidraw 源文件 | 已渲染预览 |
| `DONE` | `docs/diagrams/previews/01_model_architecture.png` | 模型架构位图预览 | 文件存在 |
| `DONE` | `docs/diagrams/previews/01_model_architecture.svg` | 模型架构矢量预览 | 文件存在 |
| `DONE` | `docs/diagrams/previews/02_encoding_architecture.png` | 编码架构位图预览 | 文件存在 |
| `DONE` | `docs/diagrams/previews/02_encoding_architecture.svg` | 编码架构矢量预览 | 文件存在 |
| `DONE` | `docs/diagrams/previews/03_overall_architecture.png` | 整体架构位图预览 | 文件存在 |
| `DONE` | `docs/diagrams/previews/03_overall_architecture.svg` | 整体架构矢量预览 | 文件存在 |
| `DONE` | `docs/diagrams/drawio/04_current_tokenizer_architecture.drawio` | M4 重训后 tokenizer 当前架构 draw.io 源文件 | 已导出 PNG/SVG 并人工检查 |
| `DONE` | `docs/diagrams/excalidraw/04_current_tokenizer_architecture.excalidraw` | M4 重训后 tokenizer 当前架构 Excalidraw 源文件 | JSON 解析与场景渲染通过 |
| `DONE` | `docs/diagrams/previews/04_current_tokenizer_architecture.png` | 当前 tokenizer 位图预览 | draw.io 原生导出，文件存在 |
| `DONE` | `docs/diagrams/previews/04_current_tokenizer_architecture.svg` | 当前 tokenizer 矢量预览 | draw.io 原生导出，文件存在 |

## 已完成：M4 生态学评估框架

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/evaluation/__init__.py` | M4 公共评估接口 | import test |
| `DONE` | `src/evaluation/trajectory_metrics.py` | 球面误差、energy score、覆盖率、生态路径、逐物种占据指标和鸟级 bootstrap | `tests/test_ecological_metrics.py` |
| `DONE` | `scripts/evaluate_ecological_trajectories.py` | 多模型精确目标对齐、审计表和 SHA-256 provenance | 美国丘鹬临时输出双模型、3 目标冒烟；非科学结果 |
| `DONE` | `scripts/run_paper_experiments.py` | 冻结配置、git 状态、命令与输入/输出哈希 | 脏树冒烟正确标记 `paper_eligible=false` |
| `DONE` | `configs/paper_experiments.example.json` | 论文基线与 Stage 1/2/3 实验矩阵模板 | JSON 解析与冻结入口冒烟 |
| `DONE` | `docs/ECOLOGICAL_EVALUATION.md` | 输入契约、指标定义、命令和论文使用边界 | 2026-07-15 人工审阅 |
| `DONE` | `tests/test_ecological_metrics.py` | 球面距离、energy score、停歇、公平性和失败边界 | 6/6 通过；全套 25/25 通过 |
| `DONE` | `scripts/run_m4_weekly_heldout.py` | 冻结鸟、精确目标键、六方法 100 样本生成、教师强制评分和统一 M4 评估 | 新编码结果写入 `results/paper/m4/weekly_heldout_hierarchical_grid_h2/`；8 鸟、188 目标 |
| `DONE` | `scripts/visualize/m4_weekly_results.py` | 正式 energy score、跨度曲线和 tokenizer oracle 诊断图 | 新编码 PNG/SVG 已生成；oracle 188/188，均值 6.30 km |

## 已完成：M5 校准、环境与群体约束第一遍施工

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/models/trajectory_predictor.py` | S1/S2 独立温度、环境上下文小门控、按物种/源 S1/周聚合的多鸟 joint-flow KL | 校准 checkpoint 向后兼容；distinct-bird gate、梯度和温度测试通过 |
| `DONE` | `src/models/trajectory_prediction_data.py` | 为群体流约束输出 cohort、源 S1 和个体 ID | 合成 batch 与训练实跑；每轮 54 个 flow cohort 启用 |
| `DONE` | `src/models/birdflow.py` | 构造 source-week cohort ID，保留 abundance/transition 上下文 | `tests/test_trajectory_predictor.py` |
| `DONE` | `src/models/environment.py` | 冻结 52 周 × S1 的环境气候态查表，含 week 53 映射 | `tests/test_environment.py` |
| `DONE` | `src/models/trajectory_rollout.py` | 逐步按已生成 S1 与下一周更新环境上下文，不读取未来真实位置 | 动态环境 rollout 测试与批大小不变性测试通过 |
| `DONE` | `scripts/download_power_environment.py` | NASA POWER 256 个 S1 格心逐日下载、缓存、风分量转换、周气候态和 provenance | 935,168 个格点日；13,312 行气候态；256/256 响应 |
| `DONE` | `scripts/enrich_environmental_context.py` | 当前 S1 × 目标周历史气候态时空对齐及训练输入 provenance | 1,835 行周编码全部连接；不使用未来坐标/实况天气 |
| `DONE` | `scripts/calibrate_trajectory_predictor.py` | 仅在 10 只内部校准鸟上拟合 S1/S2 标量温度；显式排除测试鸟 | Stage3 joint NLL 8.4305→8.4119；外部测试交集为 0 |
| `DONE` | `scripts/train_trajectory_predictor.py` | 48/10/10 三路鸟级切分、初始化微调、群体损失 warm-up、按 predictive loss 选 Stage3 | 外部测试鸟不参与训练、checkpoint 选择或温度拟合 |
| `DONE` | `scripts/run_m4_weekly_heldout.py` | 支持 calibrated checkpoint、真正外部测试分区和动态环境 rollout | 8 鸟、188 目标、每方法 100 样本；评估分区标记 `external_test` |
| `DONE` | `scripts/visualize/m5_predictor_ablation.py` | Stage3 群体约束、环境消融和温度校准图及机器可读汇总 | 3 组 PNG/SVG 人工检查；CSV/JSON 数值交叉核验 |
| `DONE` | `scripts/build_m5_artifact_manifest.py` | 自动冻结并校验 M5 数据、代码、模型、评估和图表哈希 | 缺失文件失败即停；生成后逐项重算 SHA-256 |
| `DONE` | `tests/test_environment.py` | 气候态完整性、查表和 week 53 行为 | 纳入全套 42/42 |
| `DONE` | `tests/test_trajectory_predictor.py` | 温度、门控梯度、群体 flow 与不同鸟门槛 | 纳入全套 42/42 |
| `DONE` | `tests/test_trajectory_rollout.py` | 动态环境上下文随已生成 S1 更新 | 纳入全套 42/42 |
| `DONE` | `docs/research/M5_ARTIFACT_MANIFEST.json` | 数据、切分、代码、模型、校准、对照、外部评估和图表 SHA-256 | JSON、路径、大小与 SHA-256 自动核验 |

当前主结果：不含环境变量的 calibrated Stage3 energy score 为 437.37 km；同等
Stage3 微调对照为 443.33 km，群体约束带来 5.97 km 正信号；BirdFlow 为
292.33 km。NASA 历史气候态将 Stage1 从 595.08 改善到 463.46 km，但使 Stage2/3
退化，因此未选入主模型。以上均为单随机种子第一遍结果，不支持“优于 BirdFlow”。

## 施工中：M6 稀疏观测 token 预测基准

| 状态 | 文件/实验 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/models/sparse_observation.py` | 嵌套训练鸟子集、确定性稀疏采样、固定连续缺口与 split 职责检查 | `tests/test_sparse_benchmark.py` |
| `DONE` | `src/evaluation/token_metrics.py` | token NLL、Top-k、Brier、ECE 与预测集 coverage | 合成概率分布单元测试 |
| `DONE` | `scripts/build_m6_sparse_benchmark.py` | 冻结 5 seeds × 4 fractions × 2 models 实验矩阵 | 共 40 个实验配置 |
| `DONE` | `docs/research/M6_SPARSE_BENCHMARK.json` | 48 训练鸟的 5/12/24/48 嵌套子集及外部测试固定缺口 | 30 个缺口；1/2/4/8 步覆盖 9/8/7/6 鸟 |
| `DONE` | `src/models/trajectory_predictor.py` | BirdFlow log-prior 残差强度可配置为固定或可学习 | 固定 scale 的 logits 精确测试 |
| `DONE` | `scripts/train_trajectory_predictor.py` | 从冻结 benchmark 选择 seed/fraction 训练鸟并记录 prior scale | 25%/seed42 双臂 smoke |
| `DONE` | `scripts/evaluate_m6_token_prediction.py` | 排除右 anchor，在固定缺口上计算因果 teacher-forced 序列 token likelihood | 25%/seed42 双臂外部 smoke |
| `DONE` | `tests/test_sparse_benchmark.py` | 子集、缺口、泄漏边界、指标与 prior 残差测试 | 与 predictor focused tests 合计 12/12 |
| `DONE_SMOKE_ONLY` | `results/paper/m6/smoke_25pct_*` | 小模型单轮打通 Observation-only 与 BirdFlow residual 全链路 | 训练 loss 11.446/7.939，验证 loss 11.513/7.782；不是科学结果 |
| `DONE_DIAGNOSTIC` | M6 完整实验矩阵 | 5 seeds × 4 fractions × 2 models；40/40 训练、校准和外部缺口评估完成 | 600 个完整 pair；16/16 单元 S1 NLL 改善且 5/5 seeds 同向 |
| `DONE_BLOCKED_FOR_PAPER` | `docs/research/M6_FIRST_PASS_RESULTS.md` | 数值、bootstrap、校准与 BirdFlow 数据独立性审计 | 官方模型使用同一 DOI tracking data 调参，结果仅为诊断上界 |

M6 主效应比较是 `Observation + BirdFlow` 对 `Observation-only`；BirdFlow-only 只作为群体
参考线。预注册主要终点是外部测试 S1 token NLL，不能用 smoke loss 或单种子最佳值替代。

## 施工中：M7 独立队列与 tracking-free prior

| 状态 | 文件/门槛 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `src/evaluation/tracking_data_quality.py` | Movebank/Dryad 字段标准化、有效性/重复/重叠、字段可用性、发布后覆盖与资格状态 | Dryad 映射回归通过；全项目 58/58 tests |
| `DONE` | `scripts/download_movebank_study.py` | token/basic auth、可恢复下载、reference tables、人工许可停点、study access 预检与无凭据 manifest | license、secret serialization、错误 ID 和 metadata-only access 回归测试 |
| `DONE` | `scripts/audit_independent_tracking.py` | 默认审计公开 Dryad 队列；仅合格时生成真实周观测候选并冻结源 README/输入/输出哈希 | 16,020 行全部有效；56 只鸟通过 10 周阈值；参考重叠为 0 |
| `DONE` | `notebooks/m7_independent_tracking_quality.ipynb` | Dryad acquisition、候选/参考 profile、审计、字段可用性、周覆盖与冻结哈希复核 | 从头执行；显示 `ELIGIBLE_POST_RELEASE_CANDIDATE`，全部冻结哈希匹配 |
| `DONE` | `docs/research/M7_DRYAD_TRACKING_AUDIT.json` | 冻结 Dryad CC0 来源、原始文件哈希、质量、发布日期切分、重叠和周候选 | 3,752 条发布后事件；56 只鸟、1,894 条合格事件；840 条真实周观测；Gate B 通过 |
| `DONE` | `docs/research/M7_BIRDFLOW_LOO_PARAMETER_AUDIT.json` | 冻结官方 2026 all-species LOO 规则、源文件哈希与 American Woodcock 参数 | Zenodo `data.tar.gz` MD5 和结果行交叉核验 |
| `DONE` | `docs/research/M7_INDEPENDENT_TRACKING_PROTOCOL.md` | 两个正交门槛、阈值、状态、许可和停止规则 | 代码/官方 API/论文与归档逐项对照 |
| `DONE` | Dryad `10.5061/dryad.2fqz6130t` Gate B | CC0 CSV/README 已冻结，发布后覆盖、质量与参考重叠审计通过 | `ELIGIBLE_POST_RELEASE_CANDIDATE`；源缺 event/tag ID 的证据限制已登记 |
| `BLOCKED` | Movebank study `351564596`（可选扩展） | token 与正确 study ID 已核验；770 个体、44,442 个已部署位置的元数据可见，但候选事件为 0 行 | 无下载权限；不再阻塞当前 Dryad Gate B |
| `BLOCKED` | American Woodcock LOO model artifact | LOO 参数已核验；对应 2023 eBird S&T 150 km 模型尚未取得/重建 | 取得后必须做 52 周、质量守恒和 S1 投影 QA |

M7 的两个门槛必须同时通过。`ELIGIBLE_POST_RELEASE_CANDIDATE` 只说明测试队列候选合格；
`LOO_PARAMETER_PROVENANCE=VERIFIED` 只说明参数未读取目标物种 tracking。二者都不等同于
完整论文资格。

## 施工中：M8 跨物种 Movebank × eBird 配对

| 状态 | 文件/门槛 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `configs/m8_movebank_ebird_screening.json` | 冻结物种交集、许可、传感器、区域、发布日与覆盖门槛 | JSON 解析与配置回归测试 |
| `DONE` | `scripts/export_m8_species_metadata.R` | 导出 eBird 2023 可用物种、BirdFlow 2026 模型物种与 validation summary | R 导出行数和关键字段检查 |
| `DONE` | `scripts/screen_m8_movebank_ebird_pairs.py` | exact scientific-name 配对、Movebank 元数据筛选、eBird 文件目录核验与事件级发布后覆盖审计 | API 响应不序列化密钥；候选/覆盖/manifest 一致性测试 |
| `DONE` | `notebooks/m8_movebank_ebird_screening.ipynb` | 复现候选排序、覆盖、许可、引用与 BirdFlow 历史 tracking 泄漏表 | 从头执行；6 个 code cells 全部成功 |
| `DONE` | `docs/research/M8_MOVEBANK_EBIRD_SCREENING.json` | 冻结 100 个元数据级配对、4 个事件级候选及源文件 SHA-256 | 生成结果与 manifest 自动核验 |
| `DONE` | `docs/research/M8_MOVEBANK_EBIRD_PAIR_REPORT.md` | 记录配对结论、审计定义、数据质量、限制和下一步 | 数值与 notebook/manifest 交叉核验 |
| `DONE` | `docs/research/M8_MOVEBANK_EBIRD_REPORT_ARTIFACT.json` | 冻结技术报告叙事、指标、原生图表、审计表与来源映射 | portable artifact validation/package 通过；19 blocks、1 chart、3 tables |
| `DONE` | `docs/research/M8_MOVEBANK_EBIRD_REPORT_SOURCE.sql` | 用可执行 `VALUES` 查询复现报告 bounded snapshot，并指回冻结 manifest/notebook | SQL 语法与 artifact source contract 校验 |
| `DONE_STRUCTURAL_QA` | `results/paper/m8/movebank_ebird_pair_report.html` | 自包含可移植技术报告 | package/structural verification 通过；WSL 无 Chromium，交互/viewport QA 未自动执行 |
| `DONE` | `tests/test_m8_movebank_ebird_screening.py` | 物种交集、候选排名、覆盖阈值与凭据不落盘回归测试 | 3/3 通过 |
| `DONE` | `scripts/download_movebank_study.py` | 新增显式发布日与 `--post-release-only` 查询范围，保留可恢复下载和无凭据 manifest | 默认 M7 行为不变；查询范围与 inclusive cutoff 回归测试 |
| `DONE` | `scripts/download_ebirdst_products.py` | 通过官方 eBird S&T list/fetch API 冻结 `config.json` 和 weekly lower/median/upper 27 km 产品 | 原子下载、大小/魔数/哈希、可恢复与凭据不落盘测试 |
| `DONE` | `scripts/audit_m8_pair_data.py` | 精确物种过滤、筛选对账、周目标构造、52-band/CRS/同网格/uncertainty/raster-support QA | 所有 14 个质量门槛通过；严格 JSON；个体 ID 不写入审计报告 |
| `DONE` | `docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json` | 冻结 Movebank/eBird 文件哈希、1,813 条目标事件、7 只鸟、86 个周目标和 raster QA | `READY_FOR_BIRDFLOW_REBUILD`；`paper_eligible=false` |
| `DONE` | `scripts/build_m8_pair_download_notebook.py` | 生成 Bald Eagle 下载与配对质量 notebook | builder 输出可重复、审计与文件哈希复核 |
| `DONE` | `notebooks/m8_bald_eagle_pair_quality.ipynb` | 展示来源冻结、事件过滤、周覆盖、栅格结构与科学边界 | 从头执行；7 个 code cells 无错误，未显示凭据或个体 ID |
| `DONE` | `tests/test_m8_pair_download.py`、`tests/test_m8_pair_audit.py` | eBird 下载契约、Movebank 范围、严格 JSON 与失败门槛回归测试 | Ruff 全量通过；完整项目 85/85 tests 通过 |
| `READY_REBUILD` | Bald Eagle `430263960` | Movebank 7 张 CSV、eBird 4 个产品与 86 个周目标已冻结并通过 QA | 1,801/1,801 候选事件、86/86 周目标有 raster support；下一步重建 prior |
| `READY_NEXT` | Long-billed Curlew `42451582` | 9 只发布后鸟通过覆盖门槛，为当前最大合格队列 | study citation 字段为空；正式下载前补推荐引用 |
| `READY_NEXT` | Turkey Vulture `481458` | 6 只发布后鸟通过覆盖门槛，可作为生态复制 | DOI/许可已核验；仍需个体标识重叠审计 |
| `PILOT_ONLY` | Broad-winged Hawk `28691134` | 仅 1 只发布后鸟达到 10 周 | 发布后覆盖不足，不能进入确认性比较 |
| `PLANNED` | Bald Eagle LOO prior 重建 | 用已冻结的 2023 eBird weekly 产品与 all-species LOO 参数重建 tracking-free 150 km、52 周 prior | 动态 mask、质量守恒、周间转移、tokenizer 单格误差与投影 QA |
| `PLANNED` | 其余 M8 原始输入冻结 | 按 Bald Eagle 契约下载 Long-billed Curlew 与 Turkey Vulture | 哈希、引用、个体/时间重叠、52 周、raster support 与 S1 投影 QA |

M8 的 `PASS_POST_RELEASE_PAIR` 是数据获取优先级，不是论文资格。正式训练/评估前仍须
冻结原始文件、闭合推荐引用，并证明测试个体和测试时间未进入 BirdFlow tracking 参考或
任何目标物种调参步骤。

## 已完成：研究记录基础设施

| 状态 | 文件 | 完成内容 | 验证 |
|---|---|---|---|
| `DONE` | `docs/research/README.md` | 数据、引用和施工记录强制规则 | 2026-07-15 人工审阅 |
| `DONE` | `docs/research/PAPER_PLAN.md` | 论文主张、假设、实验矩阵和里程碑 | 2026-07-15 人工审阅 |
| `DONE` | `docs/research/DATASET_REGISTRY.md` | 现有下载、缺失引用和正式使用资格 | 路径盘点 + 已知 SHA/DOI 核验 |
| `DONE` | `docs/research/PAPER_REGISTRY.md` | 已下载/引用论文、PDF 路径和 SHA | DOI 页面 + 本地 SHA 核验 |
| `DONE` | `docs/research/REFERENCES.bib` | BirdFlow、Kronos 和美国丘鹬引用 | DOI/正式页面核验 |
| `DONE` | `docs/research/CONSTRUCTION_STATUS.md` | 逐文件完成状态和后续施工清单 | 2026-07-15 人工审阅 |
| `DONE` | `docs/research/M2_ARTIFACT_MANIFEST.json` | M2 父数据、训练参数、冻结 checkpoint、派生数据、QA 与哈希清单 | JSON 解析、路径与 SHA-256 核验 |
| `DONE` | `docs/research/M3_ARTIFACT_MANIFEST.json` | M3 编码、切分、校准先验、三阶段模型、整季输出、QA 与哈希清单 | JSON 解析、路径与 SHA-256 核验 |
| `DONE` | `docs/research/M4_ARTIFACT_MANIFEST.json` | 分层网格拟合、周编码、BirdFlow 直接投影、三阶段重训和新 M4 结果哈希 | JSON 解析、路径与 SHA-256 核验 |
| `DONE` | `docs/research/M5_ARTIFACT_MANIFEST.json` | 三路切分、校准、NASA POWER 环境、Stage3 对照和外部测试结果哈希 | JSON 解析、路径与 SHA-256 核验 |
| `DONE` | `docs/research/MILESTONE_PROVENANCE_POLICY.md` | 区分冻结产物失败与后续源码演化 | `scripts/validate_milestone_manifests.py` |
| `DONE` | `docs/research/M7_INDEPENDENT_TRACKING_PROTOCOL.md` | 独立队列与 tracking-free prior 双门槛 | 官方代码、数据归档和本地审计实现交叉核验 |
| `DONE` | `scripts/build_m1_artifact_manifest.py` | 补齐 M1 研究记录基础设施 manifest | 路径、大小与 SHA-256 |
| `DONE` | `scripts/export_birdflow_rds.py` | 官方 BirdFlowR RDS 导出为可移植无 pickle NPZ，并核验 52 周分布/转移 | American Woodcock 官方模型 722 格点、52 周导出 |
| `DONE` | `scripts/project_birdflow_to_s1.py` | 官方 BirdFlow 归档、坐标长表/GeoTIFF 与流量端点投影到冻结 S1 | 正式 American Woodcock：52 周、338 abundance 行、2,353 transition 行；质量守恒 |
| `DONE` | `scripts/visualize_birdflow_s1_projection.py` | 全年质量/先验自动检查与 4 个代表周空间对照图 | `results/paper/m2/qa/birdflow_s1_spatial_qa.json` 为 `PASS`；PNG 人工审阅通过 |
| `DONE` | `tests/test_birdflow_projection.py` | 官方归档、投影边界、守恒、缺失周和 nodata 测试 | 7/7 通过；完整项目 27/27 通过 |
| `DONE` | 旧循环网络基线目录与入口 | 移除不符合因果整季预测要求的旧基线 | 文件、导入与关键词扫描为空 |

## 待施工文件

| 状态 | 计划文件 | 目标 | 完成后必须验证 |
|---|---|---|---|
| `PLANNED` | `scripts/visualize/generate_migration_paper_figures.py` | 正式论文生态图表 | 图表数据可追溯 |
| `PLANNED` | 环境异常/机制特征施工文件 | 天气预报或训练年代异常、NDVI、tailwind/crosswind 与 BirdFlow 残差融合 | 预报可用性、版本/许可、测试期泄漏和多种子检查 |

## 当前外部阻塞

- M2 的 American Woodcock BirdFlow 官方模型、52 周 abundance/transition 和冻结
  tokenizer 已落地，不再受 eBird 历史栅格 access key 阻塞。
- 扩展到 American Woodcock 之外的物种仍需取得相应官方 BirdFlow 模型；若改为从
  eBird S&T 原始产品重训，则仍需要对应版本访问权。
- M3 的正式 Stage 1/2/3 predictor、整季输出和空间 QA 已冻结，不再是当前阻塞。
- 美国丘鹬的持续运动、Markov 和官方 BirdFlow 公平基线已经生成；地理解码误差
  已降至 6.30 km。M5 已修复历史验证集复用问题；真正外部测试上当前最佳 Stage3
  为 437.37 km，仍未优于 BirdFlow 的 292.33 km。此前 Stage2 364.86 km 只保留为
  存在 checkpoint 选择偏差的历史诊断，不能作为论文主结果。
- M5 第一遍校准、历史气候态和群体约束已完成。M6 的五种子完整矩阵及逐鸟配对推断
  已冻结；因目标物种 tracking 调参泄漏，只能作为诊断上界。
- BirdFlow 数据独立性核验已完成且 legacy prior 不通过：官方 American Woodcock 模型用
  `10.5441/001/1.8764q39q` tracking dataset 做物种特异超参数选择。2026 官方归档已将
  all-species LOO 组合核验为 `obs1.0/ent0.001443/dist0.008658/pow0.2`。公开 Dryad 队列已
  通过 Gate B；当前正式实验的唯一资格阻塞是重建/取得对应 LOO 模型并完成 52 周、质量
  守恒和 S1 投影 QA。Movebank `351564596` 无权限只影响可选扩展。
- M8 已找到三个可操作的跨物种配对。Bald Eagle 的 Movebank/eBird 原始输入、86 个周目标
  与 raster support 已冻结并通过 QA，解除首个确认物种的原始数据阻塞；当前阻塞转为
  tracking-free BirdFlow prior 重建、tokenizer 冻结和配对模型评估。Long-billed Curlew 与
  Turkey Vulture 仍待原始文件冻结及历史 tracking 标识审计；Broad-winged Hawk 仅保留为 pilot。
- 历史 `data/*.csv` 尚未补齐 DOI、许可和推荐引用，暂不能进入正式论文实验。

最后更新：2026-07-18。

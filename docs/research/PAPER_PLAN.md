# 鸟类迁徙论文研究与施工计划

- 状态：`ACTIVE`
- 分支：`kronos-birdflow`
- 本地仓库：`/home/liuxh/opensource/MigrationGpt`
- 建立日期：2026-07-15

## 暂定题目

**Bridging Individual History and Population Flow Improves Multi-step Forecasting of Bird Migration**

中文工作题目：**融合个体历史与群体迁徙流的鸟类多步轨迹预测**。

## 核心论点

我们提出一种连接个体迁徙历史与群体迁徙流的层级生成模型。模型使用训练鸟拟合、
对当前坐标确定的 S1 粗格/S2 格内残差表示，以个体完整历史进行自回归预测，并使用 BirdFlow 周丰度和
转移概率作为软先验及群体约束。核心目标是检验：在跟踪个体和连续观测稀缺时，
tracking-free BirdFlow 群体先验能否改善未见个体的 token 级条件预测，同时保持概率
校准和生态真实性。

“优于 BirdFlow”只限定在相同训练数据预算、相同测试个体和相同预测任务下；不作
全面替代 BirdFlow 的表述。

## 研究问题与可检验假设

- `RQ1/H1`：完整个体历史是否比群体 Markov 流更准确地预测未来个体位置？
- `RQ2/H2`：BirdFlow 软先验是否在追踪样本稀疏和长预测跨度下改善个体预测？
- `RQ3/H3`：群体 abundance/transition 约束能否提升生态真实性而不抹去个体差异？
- `RQ4/H4`：温度、风和 NDVI 异常能否解释个体偏离多年平均迁徙流的时间和方向？

## 固定实验矩阵

1. 持续运动或简单位移基线。
2. 一阶空间 Markov 基线。
3. 官方 BirdFlow 或与官方输出等价的 BirdFlow 基线。
4. Stage 1：个体历史 + S1/S2。
5. Stage 2：Stage 1 + BirdFlow 连续上下文和软先验。
6. Stage 3：Stage 2 + 多鸟 abundance KL + transition KL。
7. Stage 3 + 温度、风、NDVI 等环境变量。

所有模型必须使用相同的训练/验证/测试个体、预测起点和预测跨度。主要切分为未见
个体；正式结果另做留出年份/迁徙季，数据量允许时增加留出物种或种群。

## 主要评估指标

- 预测：球面 ADE、FDE、多时间跨度误差、轨迹对数似然。
- 不确定性：50%/95%生成区间覆盖率、校准曲线和分布距离。
- 生态真实性：迁徙速度、路径直线度、停歇次数和停歇地重合、出发/到达时间。
- 群体规律：每周空间分布、迁徙走廊覆盖和迁徙连通性。
- 数据效率：10%、25%、50%、100%追踪个体训练量下的性能。

Token Top-1 只作为训练诊断，不作为论文主要生态学结论。

## 本地施工路线

### M0：现有方法闭环 — `DONE`

- 固定双 8-bit 接口的 S1/S2 分层空间 tokenizer。
- 单鸟层级 next-token 模型。
- BirdFlow 连续上下文和 S1 软先验。
- 多鸟 abundance/transition 一致性损失。
- 三阶段训练入口、文档、架构图和单元测试。

### M1：来源与施工追踪 — `DONE`

- 建立本计划、数据集台账、论文台账、BibTeX 引用库和逐文件施工表。
- 登记当前 BirdFlow、美国丘鹬、蓝翅鸭、历史 Movebank CSV 和已下载 PDF。

### M2：真实 BirdFlow 到 S1 的数据桥 — `DONE`

- `DONE`：取得并校验官方 American Woodcock BirdFlowR 模型；原始 RDS 与可移植、
  禁止 pickle 的 NPZ 都保存于 `data/external/birdflow/models/`。
- `DONE`：新建 `scripts/export_birdflow_rds.py`，从官方 RDS 导出格点中心、52 周
  abundance 和 52 个相邻周 joint marginal，并验证坐标、动态 mask、形状和概率质量。
- `DONE`：扩展 `scripts/project_birdflow_to_s1.py`，同时支持官方模型归档、坐标长表、
  流量端点和 GeoTIFF manifest；投影均输入冻结的空间 tokenizer。
- `DONE`：按鸟留出 8 只验证个体，在完整 American Woodcock Argos 数据上训练并冻结
  `results/paper/m2/amewoo_kronos_tokenizer/best`；S1/S2 分别使用 168/243 个码。
- `DONE`：输出完整 52 周 `birdflow_s1_abundance.parquet`、
  `birdflow_s1_transitions.parquet` 和 `birdflow_s1_prior.npz`。
- `DONE`：`scripts/visualize_birdflow_s1_projection.py` 对全年概率、先验形状和代表周
  空间迁移做自动与人工 QA；结果为 `PASS`。

完成门槛已通过：所有周的 abundance/transition 质量守恒，American Woodcock 周和
物种覆盖完整，空间图显示季节性南北迁移保留，父数据、训练参数、输出和 SHA-256
已登记在 `docs/research/M2_ARTIFACT_MANIFEST.json`。M2 的 `DONE` 范围只覆盖当前论文
首个物种 American Woodcock；新增物种需要分别取得官方模型并重跑同一桥接流程。

### M3：整季多步生成与地理解码 — `DONE`

- `DONE_DATA`：将完整 American Woodcock Argos 数据编码为 22,824 条正式 S1/S2
  记录；975 条同时缺失经纬度的记录按显式 `drop` 规则排除，输入、输出、tokenizer
  和参数哈希保存在同名 `.stats.json`。
- `DONE_SPLIT`：随机种子 42、按鸟留出 15%，冻结为 58 只训练鸟和 10 只验证鸟，
  训练/验证分别为 20,574/2,250 行、366/42 个窗口，鸟 ID 无交集。
- `DONE_BRIDGE`：发现 M2 单点静止格点投影只覆盖 13 个 S1，而上下文轨迹使用 223
  个 S1；新增训练鸟专用、按周和空间核平滑的 `P(S1 | BirdFlow grid cell, week)`
  校准层。10 只验证鸟明确排除，验证 S1 的先验非零覆盖从 4.44% 提升到 98.84%。
- `DONE_MODEL`：冻结 `results/paper/m3/amewoo_predictor_contextual_bridge/stage_1..3`
  三阶段模型。最佳 held-out predictive token NLL 依次为 7.485、7.465、7.368；
  Stage 3 验证批中实际启用 80 个多鸟组。
- `DONE_RUN`：Stage 1/2/3 均对同一 10 只留出鸟生成 `100 paths × 52 weeks`，每阶段
  53,000 行（含每条路径的观测锚点）；批量并行采样保持逐路径独立 RNG 流。
- `DONE_QA`：`scripts/validate_m3_artifacts.py` 对切分、时间、种子、锚点、坐标、
  token、provenance、复现性、位移、分布和多样性执行失败即停检查，结果为 `PASS`。
  Stage 3 周丰度 JSD 为 0.245（Stage 1 为 0.276），1,000 条 S1 序列全部不同，
  三阶段均无单周位移超过 2,000 km。
- `DONE_FIGURES`：空间路径和指标 QA 的 PNG/SVG 已写入
  `results/paper/m3/figures/` 并人工检查布局。

M3 完成门槛已通过。正式父数据、切分、模型、先验、rollout、QA 和 SHA-256 清单见
`docs/research/M3_ARTIFACT_MANIFEST.json`。这些数值是 M3 工程与内部 held-out 诊断，
不能替代 M4 对 BirdFlow 和其他公平基线的正式生态学比较。

### M4：生态学评估与公平基线 — `DONE`（美国丘鹬、单随机种子）

- `DONE`：新建 `src/evaluation/trajectory_metrics.py`，实现球面 ADE/FDE、ensemble
  energy score、覆盖率、路径生态指标和逐物种/逐跨度 S1 占据分布指标。
- `DONE`：主指标按鸟等权汇总，并提供按鸟聚类的 95% percentile bootstrap 区间。
- `DONE`：新建 `scripts/evaluate_ecological_trajectories.py`，强制所有模型使用完全相同
  的鸟、时间戳和预测步，并保存审计明细与 SHA-256 provenance。
- `DONE`：新建 `scripts/run_paper_experiments.py` 和示例 JSON，冻结 git commit、配置、
  命令、输入及输出哈希；脏工作树结果自动标为非论文结果。
- `DONE`：`scripts/run_m4_weekly_heldout.py` 统一生成持续运动、训练鸟专用 Markov、
  官方 BirdFlow、Stage 1/2/3 六种方法；所有方法严格使用相同鸟、时间戳和目标键。
- `DONE`：冻结 10 只验证鸟；其中 8 只满足至少 2 个未来真实周观测，共 188 个精确
  目标。每种概率模型每鸟采样 100 条路径，历史窗固定为 2 个真实周观测。
- `DONE`：教师强制评分写入 `teacher_forced_scores.parquet` 和汇总表；Stage 1/2/3
  joint NLL 分别为 7.002、6.894、6.749。
- `DONE_TOKENIZER_DIAGNOSIS`：证明上下文学习式 token 不是稳定地理位置：相同
  token pair 的空间直径中位数为 367 km，改变历史可使同一最终 token 的解码位置
  平均移动 267.7 km；覆盖不足不是主因，留出点到最近训练点仅约 53.7 km。
- `DONE_TOKENIZER_REDESIGN`：两个 token-local 学习式候选分别出现码本塌缩以及
  精度/利用率冲突，均作为负结果保留。当前主线改为只用 61 只训练鸟拟合的
  `sin(latitude)` 等面积分层格：S1 为 `16 × 16` 粗格，S2 为每个 S1 内的
  `16 × 16` 残差格，组合得到 `256 × 256 = 65,536` 个唯一地理单元。
- `DONE_TOKENIZER_ACCEPTANCE`：10 只验证鸟完全排除于边界拟合；密集留出坐标
  平均误差 6.57 km、P95 9.33 km。相同 188 个 M4 周目标的 oracle 均值 6.30 km、
  中位 6.35 km、P95 9.52 km、最大 10.78 km；没有坐标被边界裁剪。
- `DONE_RESULT`：历史 M4 相同 8 鸟/188 目标上，BirdFlow energy score 为 292.33 km；
  新 Stage 1/2/3 分别为 575.30、364.86、518.56 km。Stage 2 相比旧地理损失
  tokenizer 的 378.43 km 改善 13.57 km，但仍不支持“优于 BirdFlow”。编码误差
  已不再是主瓶颈，下一阶段应集中在预测器校准、环境上下文与多种子验证。
- `DONE_FIGURES`：正式主表、逐跨度结果、oracle 解码误差和 PNG/SVG 图均保存在
  `results/paper/m4/weekly_heldout_hierarchical_grid_h2/`；输入、模型、命令和结果哈希见
  `docs/research/M4_ARTIFACT_MANIFEST.json`。

M4 的首物种、单随机种子完成门槛已通过。结果否定当前版本的主要优势假设，因此
不得使用“优于 BirdFlow”的结论。多随机种子、更多物种和环境变量属于 M5/M6，
不影响本轮 M4 工程完成状态。

M5 审计确认历史 M4 的 10 只验证鸟也用于 checkpoint 选择，因此这些数值只保留为
工程诊断，不能称为外部测试结果。后续论文结果统一使用 M5 的三路鸟级切分。

### M5：校准、环境变量与 Stage3 群体约束 — `DONE_FIRST_PASS`

- `DONE_SPLIT`：冻结 48 只训练鸟、10 只内部校准鸟和 10 只外部测试鸟；训练、
  checkpoint 选择/温度拟合和最终评分职责分离，三组 ID 无交集。外部测试中 8 只鸟
  具有至少两个未来真实周观测，共 188 个精确目标。
- `DONE_CALIBRATION`：新增 `scripts/calibrate_trajectory_predictor.py`，在内部校准鸟上
  为 S1/S2 分别拟合标量温度。Stage3 内部联合 NLL 从 8.4305 降至 8.4119；外部
  energy score 从 438.23 降至 437.37 km。校准目标是 NLL，因此不承诺每阶段 energy
  score 都改善；Stage2 本次从 448.88 轻微变为 449.68 km。
- `DONE_ENVIRONMENT_DATA`：通过 NASA POWER Daily API v2.9.4 下载 2003–2012 年
  256 个 S1 格心的 `T2M,WS10M,WD10M,PRECTOTCORR`，解析 935,168 个格点日并冻结
  13,312 行周气候态。追踪测试期 2013–2017 未进入统计。
- `DONE_ENVIRONMENT_ALIGNMENT`：新增 `src/models/environment.py`、
  `scripts/enrich_environmental_context.py` 和动态 rollout 查表。每步只按当前已观测或
  已生成的 S1 与下一 ISO 周读取历史气候态，不读取未来真实坐标或测试期实况。
- `DONE_STAGE3_GROUPS`：flow KL 改为物种/源 S1/目标周 cohort 上的多鸟预测 joint
  flow，再与 BirdFlow 条件转移比较；只有至少 3 只不同鸟时启用。训练期每轮实际
  启用 64 个 abundance cohort 和 54 个 flow cohort，并设 5 轮权重 warm-up。
- `DONE_STAGE3_ABLATION`：无群体损失、仅等量 Stage3 微调的对照为 443.33 km；
  群体约束 Stage3 为 437.37 km，约改善 5.97 km。Stage2 到 Stage3 总改善 12.31 km，
  其中其余部分不能与继续微调混淆。
- `DONE_ENVIRONMENT_ABLATION`：气候态使 Stage1 从 595.08 改善至 463.46 km，
  但 Stage2/3 分别退化至 476.86/471.09 km；小门控版本也未恢复优势。因此历史
  气候态可解释纯个体模型的季节位置，但当前直接拼接会与 BirdFlow 平均季节流冗余
  或冲突，不进入当前主模型。
- `DONE_RESULT`：当前选择的主模型是“不含环境变量的校准 Stage3”，外部 energy
  score 为 437.37 km（鸟级 bootstrap 95% CI 329.50–572.38）；BirdFlow 为
  292.33 km，差 145.03 km。区间重叠且只有单随机种子，当前仍不支持优越性主张。
- `DONE_FIGURES`：Stage3 对照、环境消融和温度校准 PNG/SVG 及源汇总保存于
  `results/paper/m5/`；全链路哈希见 `docs/research/M5_ARTIFACT_MANIFEST.json`。

本轮完成的是“校准 + 历史气候态 + 群体约束”的第一遍可复现实验。`RQ4/H4` 中真正
需要检验的天气/植被异常尚未完成：下一步必须使用预测发起时可获得的天气预报或只由
训练年代拟合的异常，并增加 NDVI/植被状态、tailwind/crosswind 等迁徙机制变量。

### M6：BirdFlow 引导的稀疏观测 token 预测 — `DONE_DIAGNOSTIC`

M6 不再把“整体轨迹误差直接击败 BirdFlow”作为唯一切入口。核心科学问题改为：当个体
跟踪训练数据更少、连续观测缺口更长时，BirdFlow 的群体迁徙分布能否作为 population
prior，改善由有限个体历史驱动的空间 token 条件预测。

- 主比较：`Observation + BirdFlow` 对 `Observation-only`。`BirdFlow-only` 作为群体
  参考线，不承担主效应检验。
- 数据稀缺轴：冻结训练鸟的 10%、25%、50%、100% 嵌套子集。
- 观测稀疏轴：外部测试鸟上固定 1、2、4、8 步连续缺口；右侧 anchor 不进入预测条件。
- 重复：随机种子 42–46；每个种子内两模型共享相同训练鸟、缺口与评估 token。
- 主要终点：外部测试 S1 token NLL；同时报告 S2/joint NLL、Top-k、Brier、ECE 和预测集
  coverage。多步缺口以因果自回归分解计算真实 token 序列似然。
- 推断单位：先保留逐鸟结果，再做配对 bird-level bootstrap；不得把 token 当作独立生物学
  重复。
- 冻结缺口的可用样本量受真实轨迹长度限制：1/2/4/8 步分别覆盖 9/8/7/6 只外部测试鸟，
  不补造不满足长度的样本。
- 官方 American Woodcock BirdFlow 模型与本项目 tracking data 的独立性属于论文资格
  门槛；核验结果必须记录在方法与限制中。

第一遍 40/40 组实验完成后，独立性核验确认不通过：官方 `amewoo_prebreeding` 使用
`real_tracking` 选择超参数，BirdFlow 论文列出的 American Woodcock tracking 来源正是
本项目数据的 DOI `10.5441/001/1.8764q39q`。因此第一遍显著结果只作为诊断上界；论文
主实验必须换用独立 tracking cohort，或使用完全不读取 woodcock tracking 的跨物种 LOO
超参数重建 prior。详见 `M6_FIRST_PASS_RESULTS.md`。

## M6 结果的通过标准

1. 最低成功标准：在 10% 或 25% 训练数据条件下，`Observation + BirdFlow` 相比
   `Observation-only` 的配对逐鸟 S1 NLL 改善，其 95% bootstrap CI 不含 0，且至少
   4/5 个随机种子方向一致。
2. 强成功标准：BirdFlow 增益随训练数据减少或缺口增长而增强，同时校准指标没有系统性
   恶化。这一交互趋势比单个最佳配置更接近论文的科学主张。
3. 若只改善短缺口、单一种子或 S2 而不改善预注册的 S1 主终点，则仅报告探索性信号。
4. 若不满足成功标准，保留为有信息的负结果，并明确 BirdFlow prior 在何种数据量与跨度下
   没有帮助。
5. 数据许可、引用、BirdFlow 数据独立性、完整配置、checkpoint 与结果 hash 必须在最终
   manifest 中登记后，结果才具备论文使用资格。

### M7：论文资格修复 — `IN_PROGRESS`

M7 不改变 M6 的预注册主终点和矩阵，只修复两个互不替代的资格门槛：

- `tracking-free prior gate`：使用官方跨物种 LOO 规则选择、完全排除 American
  Woodcock tracking 的 BirdFlow 参数；
- `independent-test gate`：取得未进入 BirdFlow 调参/验证参考队列的跟踪事件，并在任何
  模型选择前冻结鸟、周、缺口和哈希。

官方 2026 BirdFlowTuning 数据已核验 American Woodcock 的 all-species LOO 参数为
`obs1.0/ent0.001443/dist0.008658/pow0.2`（2023 eBird S&T、150 km）。参数来源已通过
Gate A 的参数 provenance，但对应 American Woodcock LOO 模型尚未取得或重建。

Gate B 已改用公开 CC0 Dryad 队列 `10.5061/dryad.2fqz6130t` 并通过冻结审计：16,020 条
GPS 记录中，发布后有 3,752 条/106 只鸟；56 只鸟达到至少 10 个 ISO 周，1,894 条事件
进入候选，与历史调参参考的 bird ID 和精确时间-坐标重叠为 0。该源缺 event/tag ID，且是
飞行高度研究分析子集而非完整遥测流；这两个证据限制已冻结，结论必须限定于该采样范围。
Movebank study `351564596` 仍无下载权限，但只作为可选扩展，不再阻塞 Gate B。详细规则、
哈希与停止条件见 `M7_INDEPENDENT_TRACKING_PROTOCOL.md` 和
`M7_DRYAD_TRACKING_AUDIT.json`。

只有两个门槛都通过，才复制 M6 的 5 seeds × 4 fractions × 2 arms 正式矩阵。不得根据
新测试队列结果改变 LOO 参数、阈值、残差强度或缺口定义。

最后更新：2026-07-17。

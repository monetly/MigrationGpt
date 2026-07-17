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

这些**参数**通过了目标物种 tracking-free 证据门槛，但当前仓库尚无用该组合训练的
American Woodcock HDF5/RDS 模型。Zenodo 的 `models.tar.gz` 说明为论文方法选择的
物种特异 tuned models；不能把其中 tuned 模型改名为 LOO 模型。Gate A 的当前状态是：

```text
LOO_PARAMETER_PROVENANCE = VERIFIED
LOO_MODEL_ARTIFACT = BLOCKED_REBUILD_OR_AUTHOR_RELEASE
```

下一步必须用官方 BirdFlowPipeline 和固定的 2023 eBird S&T 输入，以以上参数重建模型，
或取得作者发布且哈希可核验的对应 LOO 模型。重建后先完成质量守恒、52 周完整性和
S1 投影 QA，再冻结模型及所有父输入哈希。不得对 M7 测试数据比较多个 LOO 组合后择优。

## Gate B：独立跟踪队列

首选候选源为 Movebank study `351564596`，研究名
“American Woodcock Migration Ecology in Eastern North America”。下载必须通过账户权限
和数据管理者指定的许可流程。脚本不会自动同意许可：首次遇到条款时保存
`license_terms.html`、打印 MD5 并停止；研究者阅读条款后才可显式传入该 MD5。

```bash
export MOVEBANK_API_TOKEN='...'
python scripts/download_movebank_study.py --study-id 351564596

# 仅在人工阅读保存的条款后执行；使用脚本打印的真实值
python scripts/download_movebank_study.py \
  --study-id 351564596 \
  --license-md5 '<reviewed-md5>'
```

也可使用 `MOVEBANK_USERNAME` 与 `MOVEBANK_PASSWORD`。凭据只从环境变量读取，不写入
URL 日志、manifest 或仓库。

2026-07-17 的 token 认证预检已能读取该研究的元数据：770 个个体、764 次部署、
44,442 个已部署位置，最后位置时间为 2026-05-18；但账户返回
`i_can_see_data=false` 和 `i_have_download_access=false`，因此事件表为 0 行，状态冻结为
`BLOCKED_STUDY_ACCESS`。这不是可通过自动接受许可解决的状态；必须先由研究数据管理者
授予下载权限。脚本在研究元数据后执行权限预检，禁止把只有表头的 CSV 记为成功下载。

下载完成后运行：

```bash
python scripts/audit_independent_tracking.py
```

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

## 可核验来源

- BirdFlow 2023 方法与原始 LOO 定义：`10.1111/2041-210X.14052`；
- BirdFlowTuning 代码：`https://github.com/birdflow-science/BirdFlowTuning`，本次核验
  commit `9b8dbafba56bc497dcc7c59de892339e2e556cf3`；
- 2026 中间数据与模型：`10.5281/zenodo.19634291`，`data.tar.gz` MD5
  `fb99925872ab0c32c631c42857ef9dca`；
- Movebank Direct Read API 与许可流程：
  `https://github.com/movebank/movebank-api-doc`；
- Clements et al. (2024)：`10.1093/ornithology/ukae008`；
- Clements Dryad 数据：`10.5061/dryad.2bvq83bxq`。

最后更新：2026-07-17。

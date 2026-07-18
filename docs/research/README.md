# 论文研究记录规范

本目录是鸟类迁徙论文的数据来源、文献引用、研究计划和施工状态的唯一记录入口。
大体积数据仍保存在本机 `data/`，PDF 可保存在主机论文目录；可追踪的元数据、
引用和施工状态必须进入本目录并随代码一同版本管理。

## 文件职责

- `PAPER_PLAN.md`：论文问题、假设、实验矩阵、里程碑和完成门槛。
- `DATASET_REGISTRY.md`：每个下载或派生数据集的来源、许可、引用和本地路径。
- `PAPER_REGISTRY.md`：已下载或已引用论文的 DOI、BibTeX key、PDF 路径和校验和。
- `REFERENCES.bib`：论文、数据集和方法的可直接使用 BibTeX 引用库。
- `CONSTRUCTION_STATUS.md`：逐文件标记 `DONE`、`IN_PROGRESS`、`PLANNED` 或
  `BLOCKED`，并记录验证证据。
- `M*_ARTIFACT_MANIFEST.json`：每阶段的输入、代码、模型、评估结果和 SHA-256
  冻结清单；M5 另记录校准集与外部测试集角色。
- `M7_INDEPENDENT_TRACKING_PROTOCOL.md`：独立测试队列与 tracking-free BirdFlow
  prior 的双门槛、停止规则和授权流程。
- `M7_BIRDFLOW_LOO_PARAMETER_AUDIT.json`：官方跨物种 LOO 选择实现、归档哈希和
  American Woodcock 参数证据。
- `M7_DRYAD_TRACKING_AUDIT.json`：公开 Dryad 候选的源文件哈希、字段可用性、质量、
  发布后覆盖和历史参考重叠证据。
- `M8_MOVEBANK_EBIRD_SCREENING.json`：跨物种 Movebank × eBird 候选、事件级发布后
  覆盖、许可/引用状态和 BirdFlow LOO 参数证据的冻结清单。
- `M8_MOVEBANK_EBIRD_PAIR_REPORT.md`：M8 配对结论、审计定义、质量限制、候选优先级
  和进入正式实验前的停止条件。
- `M8_MOVEBANK_EBIRD_REPORT_ARTIFACT.json`：可移植 HTML 技术报告的完整 manifest、
  bounded snapshot、图表/表格和来源映射。
- `M8_MOVEBANK_EBIRD_REPORT_SOURCE.sql`：复现报告 bounded snapshot 的 SQL，并指回
  M8 冻结筛选 manifest 与执行 notebook。
- `M8_BALD_EAGLE_PAIR_AUDIT.json`：首个确认物种的 Movebank/eBird 原始文件哈希、
  事件过滤、周目标、raster support、质量门槛和论文资格边界。

## 强制规则

1. 下载数据前先在 `DATASET_REGISTRY.md` 建立条目；下载后补齐日期、本地路径、
   文件大小或 SHA-256、来源 URL/DOI、许可和引用 key。
2. `citation_status` 不是 `VERIFIED` 的外部数据不得进入论文正式实验或结果表。
3. 引用论文时必须在 `PAPER_REGISTRY.md` 和 `REFERENCES.bib` 同时登记；下载 PDF
   后补齐本地路径、下载日期和 SHA-256。
4. 派生数据必须记录父数据集、生成脚本和参数；模型输出必须记录数据切分、随机
   种子、Git commit 和配置。
5. 每完成一个施工文件，立即在 `CONSTRUCTION_STATUS.md` 将该文件标为 `DONE`，
   同时写明测试命令或人工检查证据。目录完成不能代替逐文件完成标记。
6. Movebank 数据必须保留 study、animal、deployment 和原始事件标识。许可允许重用
   不等于免除数据集引用、致谢或联系数据作者的学术责任。
7. 任何密码、access key、Cookie 或私有下载链接都不得写入这些文件。

## 状态定义

- `VERIFIED`：来源、许可、引用、本地文件和完整性信息均已核验。
- `PENDING_CITATION`：文件存在，但 DOI/作者/许可等元数据尚不完整。
- `DERIVED`：由已登记数据通过已登记脚本生成。
- `PLANNED`：尚未下载或尚未生成。
- `NOT_FOR_PAPER`：仅供冒烟、调试或历史兼容，不得形成论文结论。

最后更新：2026-07-18。

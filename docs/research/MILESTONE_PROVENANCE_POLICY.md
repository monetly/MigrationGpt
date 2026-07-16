# 里程碑 provenance 与 manifest 校验规则

本项目把“冻结产物仍可复核”和“源代码继续演化”分成两类事实，避免后续 Ruff、重构或
新增实验使历史里程碑被误判为损坏。

## 冻结规则

1. `data/`、`results/`、模型 checkpoint、配置与图表属于里程碑产物。
   manifest 中记录的路径、字节数和 SHA-256 必须保持不变；缺失或漂移均是产物失败。
2. `scripts/`、`src/` 和 `tests/` 是里程碑生成时的源代码快照。其 hash 表示当时版本，
   当前分支上的后续演化报告为 `source_drift`，不会改写历史 hash，也不会单独否定已冻结
   产物。
3. `PAPER_PLAN.md`、registries、`REFERENCES.bib` 与 `CONSTRUCTION_STATUS.md` 是跨里程碑持续
   更新的研究记录；历史 manifest 冻结其当时快照，但当前版本差异同样归为
   `source_drift`。里程碑专属 manifest、benchmark 与结果文件仍属于冻结产物。
4. `--strict-source` 用于需要逐字重建历史源码和研究记录的审计；常规产物审计不启用。
5. 新里程碑应尽量从 clean commit 运行，并记录 commit、dirty 状态、命令、输入和输出
   hash。无法避免 dirty tree 时必须明确写入 manifest，不能把该结果描述为论文最终结果。

## M1–M5 历史解释

- M1 研究记录基础设施此前没有独立 manifest；现由 `M1_ARTIFACT_MANIFEST.json` 补齐。
- M2、M3 是在早期源码快照上冻结的工程里程碑。后续数据管线演化和 Ruff 格式化会产生
  source drift，但其数据、checkpoint、输出和 QA 产物仍按原 hash 校验。
- M4、M5 的冻结产物在 M6 开工前已逐项通过路径、大小和 SHA-256 校验。
- 不允许为了让当前源码“通过”而覆盖历史 manifest hash；若需重跑，应创建新的里程碑或
  明确版本化的再生产物。

统一入口：

```bash
python scripts/validate_milestone_manifests.py
python scripts/validate_milestone_manifests.py --strict-source
```

第一条命令只以冻结产物失败作为非零退出；第二条也要求当前源码与历史快照逐字一致。

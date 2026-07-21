# M9b 选择性跨物种预训练结果

## 结果

American Woodcock 选择性预训练通过四鸟 primary development gate，并在预冻结的
8/12/20 鸟扩展中通过 2/3 个预算的稳健性门槛。所有数值都是 M8 tracking-free
BirdFlow 减去 M9b 的 leave-one-bird-out calibrated NLL；正值表示 M9b 更好。

| Bald Eagle 训练鸟 | S2 NLL 改善 | S1 NLL 改善 | Joint NLL 改善 | S2 Top-1 变化 | S2 改善鸟 | 冻结门槛 |
|---:|---:|---:|---:|---:|---:|---|
| 4 | +0.161191 | -0.000924 | +0.160267 | +0.049959 | 6/6 | PASS |
| 8 | +0.323761 | -0.007602 | +0.316159 | +0.116833 | 6/6 | PASS |
| 12 | +0.168270 | -0.013986 | +0.154283 | +0.007466 | 5/6 | FAIL：S1 guardrail |
| 20 | +0.115150 | -0.008680 | +0.106470 | +0.002548 | 5/6 | PASS |

四鸟 primary 的五个 seed 平均 S2 NLL 改善全部为正：0.185343、0.119295、
0.189394、0.099803、0.212119。扩展的每个预算也都是 5/5 seed mean 为正。

12 鸟没有通过单预算门槛的唯一原因是 S1 NLL 改善 -0.013986，低于预冻结的
-0.01 下限；S2 与 joint NLL 均改善。门槛未在看到结果后调整。

## 机制与完整性

- 来源只包含已核验、CC0 的 American Woodcock 数据；Bald Eagle 不在 source 中。
- 删除并报告 14 条 ISO week 53，缺失周均开启新 segment。
- 1,821 个 source rows、68 birds、234 segments；49 birds 有可用窗口，共 106 windows。
- source 和 Bald Eagle development 的精确时间—坐标重叠为 0。
- 两物种 S1 只重叠 1 个，联合 S1/S2 cell 和转移均不重叠；局部 S2 code 重叠
  125/171，支持“局部细粒度表示可迁移”的设计。
- 每个 seed 复制 58 个、共 3,308,288 个 fine/shared temporal parameters。
- coarse embedding/head、next-coarse embedding 和全部 BirdFlow 专属参数均逐 tensor
  与对应 M8 初始化精确相同。
- 除初始化路径、输出目录和 DataLoader worker 数外，M8 与 M9b 目标训练参数无差异。
- 60 条 primary LOO records、30 个 seed×bird effects 均唯一，两方法对应 token 数一致。

## 验证判断

本结果足以支持内部开发决策：选择性跨物种预训练是比直接 S2 population prior 更有希望的
下一条路线。它在四个预算上都给出正的平均 S2 与 joint NLL 效应，并在四鸟 primary 的
6/6 birds 和 5/5 seeds 上方向一致。

但该结果只能标为 **development-only，share with caveats**：

- 六只 calibration birds 同时参与 checkpoint selection 和机制筛选，不是独立测试集；
- source 只有一个物种和 106 个窗口，尚不能声称广泛的跨物种迁移规律；
- 迁移包同时包含 fine 参数和共享 Transformer，当前实验不能区分哪一部分贡献改善；
- 8 鸟均值受一只高收益鸟影响明显，虽然六只鸟均为正；
- M8 external 结果已经影响后续研究方向，重新评分同一 cohort 不能恢复 prospective
  independence。

因此不得把本结果写成新的外部验证，也不再打开 M8 external labels。下一次可发表的确认应
使用新的时间前瞻 Bald Eagle 观测或事先冻结的新 study cohort；在新标签到达前，可以只做
不读取目标结果的迁移消融（fine-only、shared-only）和增加许可闭合的北美 source species。

## 可复现制品

- 协议：`configs/m9b_cross_species_pretraining_protocol.json`
- source audit：`docs/research/M9B_CROSS_SPECIES_PRETRAINING_AUDIT.json`
- 四鸟结果：`docs/research/M9B_CROSS_SPECIES_PRETRAINING_DEVELOPMENT.json`
- 扩展协议：`configs/m9b_cross_species_pretraining_expansion.json`
- 扩展结果：`docs/research/M9B_CROSS_SPECIES_PRETRAINING_EXPANSION.json`
- source builder：`scripts/build_m9b_cross_species_pretraining.py`
- primary runner：`scripts/run_m9b_cross_species_pretraining.py`
- expansion runner：`scripts/run_m9b_cross_species_expansion.py`

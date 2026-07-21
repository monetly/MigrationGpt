# M9b 跨物种预训练预算扩展协议

四鸟 primary screen 在五个 seed 和六只 development calibration birds 上通过所有冻结
门槛后，才冻结本协议。扩展不修改数据、预训练 checkpoint、迁移 tensor 白名单、目标模型、
BirdFlow prior、训练参数或分析方法。

扩展预算固定为 8、12、20 只 Bald Eagle，继续使用 M8 的 nested training subsets 与
seed 42–46。每个 budget/seed 从对应的 M8 tracking-free BirdFlow initialization 开始，
复制同 seed American Woodcock checkpoint 中已经冻结的 58 个 fine/shared tensors，然后
按该 budget/seed 的 M8 参数完整微调。

每个预算仍用六只 development calibration birds 做 leave-one-bird-out temperature 分析。
单预算通过条件与四鸟 screen 相同：平均 S2 NLL 和 joint NLL 改善为正，至少 4/6 鸟的
S2 NLL 改善为正，S1 NLL 改善不低于 -0.01，S2 Top-1 变化不低于 0。三个扩展预算中
至少两个通过，才把机制视作具有跨数据预算的开发集稳健性。

本扩展明确禁止打开或评分 M8 external cohort。M8 external 结果已经参与后续研究方向选择，
因此再次评分不能恢复 prospective independence；真正的外部确认必须等待新的时间前瞻数据或
新 study cohort。

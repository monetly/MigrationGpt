# M9b 跨物种轨迹预训练协议

## 结论先行

M9 的直接 S2 BirdFlow prior 没有通过开发门槛，因此 M9b 转向独立跟踪数据预训练。
本实验只使用来源、许可和引用均已闭合的 American Woodcock CC0 数据；本地其余
Wood Stork、Vulture 等历史 CSV 在引用台账闭合前不得进入正式实验。

M8 冻结 Bald Eagle tokenizer 对 American Woodcock 的所有周坐标均可编码，但两物种
只有 1 个 S1 code 重叠，联合 S1/S2 cell 和相邻转移均无重叠；局部 S2 code 则重叠
125/171。因此，M9b 不迁移物种/区域特异的 S1 参数，只迁移 S2 局部表示及共享时序
编码器，再在 Bald Eagle development 数据上微调全部参数。

## 数据防火墙

- 预训练父数据固定为 `MB-AMEWOO-2021`，许可 CC0 1.0，科学名 `Scolopax minor`。
- 预训练源必须不含 `Haliaeetus leucocephalus`。
- tokenizer 固定为 M8 tracking-free Bald Eagle geographic tokenizer；域外坐标硬失败。
- ISO week 53 明确删除并报告；每个缺失周都开启新 segment，窗口不得跨 gap。
- 源 bird ID 使用单向 SHA-256 假名；10 只可用 source birds 按 identifier-only 哈希排序
  固定为预训练 checkpoint selection 集。
- 目标训练和分析进程只能读取 M8 development tokens；禁止打开 M8 external tokens。
- M8 冻结 tracking-free BirdFlow 四鸟模型作为比较器，不重新训练、不调参。

## 选择性迁移

从每个 seed 的 American Woodcock stage-1 最佳 checkpoint 复制：

- fine embedding；
- position embedding；
- Transformer；
- input/output norm；
- fine conditioning norm 与 fine head。

以下参数必须逐 tensor 与同 seed 的 M8 tracking-free BirdFlow 初始 checkpoint 完全相同：

- coarse embedding 与 coarse head；
- next-coarse conditioning embedding；
- BirdFlow projection 与固定 prior scale。

初始化完成后，所有参数均在相同的四只 Bald Eagle 训练子集上按 M8 的 20 epoch、学习率、
batch、窗口和 checkpoint selection 规则微调。

当前 WSL 执行环境将 DataLoader `num_workers` 固定为 0，以绕开不支持 multiprocessing
resource-sharing socket 的挂载限制；这只改变取数并行度，不改变样本、batch 顺序、随机种子、
模型或优化规则。该修订发生在首个 M9b 模型分数产生之前。

## 开发门槛

只先运行四鸟预算和 M8 的五个种子。对每个方法、seed 和 held-out calibration bird，
用另外五只 calibration birds 拟合 S1/S2 temperature，再评分 held-out bird。每只鸟先跨
seed 平均，随后检查：

1. 平均 S2 NLL improvement（M8 minus M9b）必须大于 0；
2. 至少 4/6 只 calibration birds 的 S2 NLL improvement 为正；
3. 平均 S1 NLL improvement 不得低于 -0.01；
4. 平均 joint NLL improvement 必须为正；
5. S2 Top-1 变化不得为负。

任一门槛失败即停止该机制，不扩展 8/12/20 鸟预算，也不重新评分 M8 external cohort。
全部通过后，须另行冻结预算扩展协议，仍不得用 external labels 选择方法。

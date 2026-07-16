# M6 稀疏观测 token 预测：第一遍结果与资格审计

状态：`DONE_DIAGNOSTIC_NOT_PAPER_ELIGIBLE_TRACKING_REUSE`

## 实验完成度

- 5 个训练随机种子（42–46）× 4 个训练鸟比例（10%、25%、50%、100%）× 2 个模型，
  共 40/40 组完成。
- 两臂均只用 48 只训练鸟的冻结嵌套子集训练，只用 10 只内部 calibration birds 拟合
  S1/S2 温度；10 只外部测试鸟不参与 predictor 训练、checkpoint 选择或温度拟合。
- 外部固定缺口为 1/2/4/8 步，分别覆盖 9/8/7/6 只鸟。共得到 600 个完整配对的
  bird-gap-seed S1 NLL 比较。
- treatment 为固定系数 1.0 的 BirdFlow log-prior residual；control 为
  Observation-only。模型容量、训练 seed、训练鸟与评估 token 成对一致。

## 主要数值结果

正值表示 BirdFlow residual 的 S1 NLL 更低。对每只鸟先跨 seed 聚合，再进行 10,000 次
bird-level bootstrap。

| 训练鸟比例 | 跨缺口平均 S1 NLL 改善 | 95% CI |
|---:|---:|---:|
| 10% | 3.338 | [2.835, 3.800] |
| 25% | 3.150 | [2.546, 3.723] |
| 50% | 3.082 | [2.305, 3.789] |
| 100% | 2.966 | [2.102, 3.771] |

16 个“训练比例 × 缺口长度”单元全部改善，且每个单元 5/5 seeds 同向；所有单元的
逐鸟 bootstrap CI 都高于 0。按预注册的纯数值最低门槛，10% 和 25% 条件均通过。

BirdFlow 增益在 10% 训练鸟时比 100% 更大，1/2/4/8 步缺口的交互差分别为
0.308、0.713、0.154、0.723 NLL；只有 2 步缺口的 95% CI 明确高于 0
（[0.021, 1.532]），其余区间跨 0。因此数据稀缺交互方向一致但证据尚不全面；增益也
没有随缺口长度单调增长。

校准证据混合：BirdFlow residual 在所有 16 个单元提高 Top-1 并降低 multiclass Brier，
但 top-label ECE 相对 control 增加 0.121–0.288。保守结论是“概率准确性与分类准确性
改善，但 top-label calibration 未通过不恶化标准”，因此强成功标准不成立。

## 关键资格失败：BirdFlow 与测试 tracking data 同源

本轮所谓“外部测试”只对本项目 predictor 训练流程外部，并不独立于 BirdFlow prior：

1. 官方 American Woodcock 模型报告说明 `amewoo_prebreeding` 使用
   `real_tracking` desirability，在 225 个候选中选择超参数；优化目标包含真实轨迹的
   stopover 数与 straightness。
2. BirdFlow 方法论文说明 American Woodcock 的 tracking 数据来自
   `10.5441/001/1.8764q39q`。
3. 本项目的 68 只周轨迹及 10 只测试鸟正来自同一 DOI 和同一下载文件。

因此当前显著增益可能部分反映 BirdFlow 已通过同源 tracking data 得到物种特异调参，
不能支持“在缺少 tracking data 时，独立的群体观测先验改善个体 token 预测”的论文主张。
这些结果必须标记为诊断上界，不能通过更换本项目 bird split 消除这一问题。

官方证据：

- <https://birdflow-science.s3.amazonaws.com/collection/amewoo_prebreeding.html>
- <https://doi.org/10.1111/2041-210X.14052>
- <https://doi.org/10.5441/001/1.8764q39q>

## 下一步的合格实验

优先级如下：

1. 获得未参与 2023 BirdFlow 调参的独立 American Woodcock tracking cohort（例如不同
   年代/项目），冻结后只用于最终测试。
2. 或重新拟合 American Woodcock BirdFlow，使用从其他物种转移的 leave-one-species-out
   超参数，整个拟合和选择过程不得读取任何 woodcock tracking data。
3. 在完成 1 或 2 后原样复用当前 40 组矩阵、固定缺口、指标和 bootstrap 代码；不得根据
   本轮结果改变主要终点或成功门槛。

本轮机器可读结果位于 `results/paper/m6/formal_calibrated/paired_summary.json`，运行清单位于
同目录的 `run_manifest.json`。

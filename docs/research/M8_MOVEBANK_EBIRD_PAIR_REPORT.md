# M8 Movebank × eBird 匹配数据筛选报告

## 技术结论

不需要等待受限的 American Woodcock study `351564596`。在账号当前可下载的
Movebank 研究与 eBird Status & Trends 2023 产品之间，严格按科学名、传感器、许可、
美洲范围和发布后周覆盖筛选后，已有三个研究通过 M8 数据配对门槛：

1. Long-billed Curlew，Movebank `42451582`；
2. Turkey Vulture，Movebank `481458`；
3. Bald Eagle，Movebank `430263960`。

这里的 `PASS_POST_RELEASE_PAIR` 只表示“同物种数据可取得 + 发布后事件覆盖合格 +
eBird 周产品完整 + BirdFlow LOO 参数行存在”，还不等于论文正式实验资格。正式使用前
仍须冻结原始文件、核验推荐引用、审计训练/测试个体标识重叠，并验证 eBird raster 对
全部 token 目标的空间支持。

## 冻结筛选契约

- Movebank 与 eBird 只接受 canonical scientific name 精确匹配；
- Movebank 必须返回 `i_can_see_data=true` 与 `i_have_download_access=true`；
- 只接受 GPS、GNSS 或 Argos Doppler Shift 位置传感器；
- study 元数据至少 6 个体、500 个已部署位置；
- eBird 2023 必须是迁徙物种，四季可用质量最小值至少为 2；
- eBird 文件目录必须同时包含 `config.json` 和 weekly abundance
  median/lower/upper 27 km GeoTIFF；
- 确认候选只读取 2026-04-15 之后的事件；
- 至少 6 只鸟各有至少 10 个不同 ISO 周的有效经纬度；
- 不自动接受 Movebank license，不保存 Movebank/eBird credential。

筛选总体读取 8,651 条 Movebank study 元数据、2,981 个 eBird 2023 物种和 152 个
存在 `LOO_ST098_and_LL` 行的 BirdFlow 验证物种。应用上述美洲与质量门槛后得到 100 个
metadata-level 配对，并对冻结的 6 个 study 做事件级详细审计。

## 详细候选结果

| 物种 | Movebank study | 角色 | 目标物种个体/终身事件 | 发布后有效事件 | ≥10周鸟数 | 许可 | 状态 |
|---|---:|---|---:|---:|---:|---|---|
| Long-billed Curlew | `42451582` | 确认候选 | 100 / 431,242 | 5,638 | 9 | CC BY-NC | `PASS_POST_RELEASE_PAIR` |
| Long-billed Curlew | `1418296656` | 历史训练/复现 | 31 / 425,412 | 258 | 1 | CC BY-NC | `READY_HISTORICAL_TRAINING_SOURCE` |
| Turkey Vulture | `481458` | 确认候选 | 57 / 1,560,479 | 6,578 | 6 | CC BY | `PASS_POST_RELEASE_PAIR` |
| Turkey Vulture | `1393954358` | 历史训练/复现 | 19 / 29,011,623 | 34,816 | 1 | CC BY-NC | `READY_HISTORICAL_TRAINING_SOURCE` |
| Bald Eagle | `430263960` | 次级确认候选 | 35 / 122,683 | 1,813 | 7 | CC BY-NC | `PASS_POST_RELEASE_PAIR` |
| Broad-winged Hawk | `28691134` | 官方 collection pilot | 50 / 75,882 | 2,009 | 1 | CC BY | `PILOT_INSUFFICIENT_POST_RELEASE_COVERAGE` |

Long-billed Curlew `42451582` 的发布后响应另有 121 条无效坐标和 1,408 条
`visible=false` 记录，均未进入有效事件；9 只发布后鸟全部达到 10 周。Turkey Vulture
`481458` 与 Bald Eagle `430263960` 的发布后目标物种响应没有无效时间、无效坐标、
不可见事件或重复 event ID。Broad-winged Hawk 的 4,496 条目标物种响应中只有 2,009 条
有效坐标，且仅 1 只鸟达到 10 周，因此不能降阈值冒充确认集。

## BirdFlow 独立性边界

四个详细物种在官方 2026 验证归档中的 tracking-free 参数均为：

```text
obs_weight=1.0
ent_weight=0.001443
dist_weight=0.008658
dist_pow=0.2
```

`LOO_ST098_and_LL` 的选择规则在聚合参数表现前排除焦点物种，因此这些参数不读取焦点
物种 tracking。归档中的焦点行仍使用焦点数据做事后评估，不能把“LOO 参数选择独立”
误写成“整个归档从未看过该物种”。

| 物种 | BirdFlow train tracking intervals | test tracking intervals | 解释 |
|---|---:|---:|---|
| Bald Eagle | 0 | 0 | 最干净；归档焦点验证只使用 banding，发布后 GPS 是新观测机制 |
| Long-billed Curlew | 6,777 | 2,905 | LOO 参数仍独立，但须核对历史 tracking 与候选鸟/tag 的标识重叠 |
| Turkey Vulture | 6,738 | 2,900 | LOO 参数仍独立，但须核对历史 tracking 与候选鸟/tag 的标识重叠 |
| Broad-winged Hawk | 3,844 | 1,650 | 除发布后覆盖不足外，也需要历史标识审计 |

因此 M8 推荐顺序是：以 Bald Eagle 作为最干净的首个确认物种；Long-billed Curlew
提供最高发布后合格鸟数并作为第二确认物种；Turkey Vulture 作为第三个运动生态差异较大
的复现物种。Broad-winged Hawk 仅保留 pipeline pilot，不进入主要推断。

## 引用与许可状态

- Bald Eagle `430263960`：Movebank Data Repository
  `10.5441/001/1.702`，CC BY-NC；
- Long-billed Curlew `1418296656`：Movebank Data Repository
  `10.5441/001/1.698`，CC BY-NC；
- Long-billed Curlew `42451582`：CC BY-NC，但 study citation 字段为空，正式使用前必须
  取得推荐引用；
- Turkey Vulture `481458`：Movebank Data Repository
  `10.5441/001/1.f3qt46r2`，CC BY；
- Turkey Vulture `1393954358`：CC BY-NC，但 study citation 字段为空，只能暂作候选；
- Broad-winged Hawk `28691134`：CC BY，citation 字段要求联系 PI，暂不具备论文资格；
- eBird Status Data Products 2023：`10.2173/WZTW8903`；
- BirdFlow 2026 方法：`10.1186/s40462-026-00651-z`；归档：
  `10.5281/zenodo.19634291`。

## 下一施工门槛

1. 先冻结三个通过 study 的发布后 event/reference/deployment 表和 SHA-256，不下载整个
   数千万行历史事件库；
2. 冻结 Bald Eagle、Long-billed Curlew、Turkey Vulture 的 eBird weekly
   median/lower/upper 与 `config.json`；
3. 用相同 LOO 参数分别重建 150 km、52 周 BirdFlow prior；
4. geographic tokenizer 的格网只由冻结 eBird/BirdFlow 支持域定义，不读取测试轨迹，
   并保持 encode/decode 误差最多为一个格内误差；
5. 对训练、校准、测试做 bird/tag/event ID、精确时间坐标和 raster-support 审计；
6. 在任何 token score 计算前冻结物种、study、个体 ID、周目标、融合权重与停止规则。

机器可读结果见 `docs/research/M8_MOVEBANK_EBIRD_SCREENING.json`；可复跑 notebook 为
`notebooks/m8_movebank_ebird_screening.ipynb`。

最后更新：2026-07-18。

# 论文下载与引用台账

BibTeX 正文保存在 `REFERENCES.bib`。本表负责记录论文是否实际下载、PDF 在哪台
本机、下载日期以及文件校验和。

| BibTeX key | 论文/资源 | DOI或正式链接 | PDF本地状态 | citation_status |
|---|---|---|---|---|
| `fuentes2023birdflow` | BirdFlow: Learning seasonal bird movements from eBird data | `10.1111/2041-210X.14052` | 已下载预印本：macOS `/Users/liuxh/Documents/instituteZology/paper/BirdFlow_Learning_Seasonal_Bird_Movements_from_eBird_Data_preprint.pdf` | `VERIFIED` |
| `chen2026birdflow` | Population-level migration modeling of North America's birds through data integration with BirdFlow | `10.1186/s40462-026-00651-z` | 尚未保存 PDF；已核验正式网页 | `VERIFIED` |
| `chen2026birdflowdata` | 2026 BirdFlow 模型、网格搜索摘要与 LOO 结果 | `10.5281/zenodo.19634291` | `data.tar.gz` 已在 macOS 临时核验；未纳入 Git | `VERIFIED` |
| `shi2026kronos` | Kronos: A Foundation Model for the Language of Financial Markets | `10.1609/aaai.v40i30.39730` | 已下载：macOS `/Users/liuxh/Documents/instituteZology/paper/Kronos_A_Foundation_Model_for_the_Language_of_Financial_Markets.pdf` | `VERIFIED` |
| `moore2021woodcockdataset` | USGS Woodcock Migration data package | `10.5441/001/1.8764q39q` | 数据包 README 已保存于 WSL | `VERIFIED` |
| `moore2021woodcockphenology` | Migration phenology and patterns of American woodcock... | `10.2981/wlb.00816` | 未下载 PDF；数据包 README 提供正式引用 | `VERIFIED` |
| `moore2019woodcockconnectivity` | Migratory connectivity of American woodcock derived using satellite telemetry | `10.1002/jwmg.21741` | 未下载 PDF；数据包 README 提供正式引用 | `VERIFIED` |
| `moore2019woodcocksurvey` | Assessment of the American woodcock singing-ground survey zone timing and coverage | `10.24926/AWS.0124` | 未下载 PDF；数据包 README 提供正式引用 | `VERIFIED` |
| `clements2024woodcockstrategies` | Satellite tracking of American Woodcock reveals a gradient of migration strategies | `10.1093/ornithology/ukae008` | PDF 已临时核验；鸟捕获年份为 2017–2022 | `VERIFIED` |
| `clements2024woodcockdataset` | Clements American Woodcock seasonal migration data | `10.5061/dryad.2bvq83bxq` | 元数据与文件清单已核验；文件下载需 token | `VERIFIED_METADATA` |
| `berigan2025woodcockflightaltitudes` | Low migratory flight altitudes may explain increased collision risk for American Woodcock | `10.1093/ornithapp/duaf017` | 尚未保存 PDF；Dryad 关联作品与 DOI 已核验 | `VERIFIED` |
| `berigan2025woodcockflightdataset` | American Woodcock GPS 与飞行高度分析数据 | `10.5061/dryad.2fqz6130t` | CC0 CSV 与 README 已保存于 WSL 并冻结 SHA-256 | `VERIFIED` |
| `fuentes2022birdflowcode` | BirdFlow source code archive | `10.5281/zenodo.7324572` | 未下载归档；Wiley 数据可用性声明核验 | `VERIFIED` |
| `nasapower2026daily` | NASA POWER Source Native Resolution Daily Data API | `https://power.larc.nasa.gov/docs/services/api/temporal/daily/` | 数据服务，无 PDF；API 文档、版本和访问日期已登记 | `VERIFIED` |

## 已下载 PDF 完整性

```text
175756bd3720dc8af373dbb89b7a0008cfa9dc922f7e8caced20cceae32ffebd  BirdFlow_Learning_Seasonal_Bird_Movements_from_eBird_Data_preprint.pdf
5d39f93cfaeeff869d24cf2039f0e044b7557cd54f448f34b07471d6686cda57  Kronos_A_Foundation_Model_for_the_Language_of_Financial_Markets.pdf
```

- BirdFlow PDF：13,293,016 bytes；本地修改/下载时间 2026-07-14 16:40:21 +0800。
- Kronos PDF：11,260,064 bytes；本地修改/下载时间 2026-07-14 16:34:08 +0800。
- BirdFlow 本地文件是预印本，正式稿件中引用 2023 年 MEE 版本 DOI。
- Kronos 正式发表信息以 AAAI-26 版本为准，而不是只引用 arXiv 编号。
- 2026 BirdFlow Zenodo `data.tar.gz` 为 46,948,696 bytes，MD5
  `fb99925872ab0c32c631c42857ef9dca`；American Woodcock 的 all-species LOO
  参数证据冻结于 `M7_BIRDFLOW_LOO_PARAMETER_AUDIT.json`。

## 新引用登记模板

```text
BibTeX key:
title:
authors:
year:
journal_or_repository:
doi_or_url:
role_in_paper:
local_pdf_path:
downloaded_at:
sha256:
citation_status:
```

最后更新：2026-07-17。

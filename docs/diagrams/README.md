# Kronos / BirdFlow 架构图

本目录按同一套架构信息提供两种可编辑格式：Excalidraw 手绘风与 draw.io 工程图。

| 视图 | Excalidraw | draw.io | PNG / SVG 预览 |
| --- | --- | --- | --- |
| 模型架构 | [01_model_architecture.excalidraw](excalidraw/01_model_architecture.excalidraw) | [01_model_architecture.drawio](drawio/01_model_architecture.drawio) | [PNG](previews/01_model_architecture.png) · [SVG](previews/01_model_architecture.svg) |
| 编码架构 | [02_encoding_architecture.excalidraw](excalidraw/02_encoding_architecture.excalidraw) | [02_encoding_architecture.drawio](drawio/02_encoding_architecture.drawio) | [PNG](previews/02_encoding_architecture.png) · [SVG](previews/02_encoding_architecture.svg) |
| 整体架构 | [03_overall_architecture.excalidraw](excalidraw/03_overall_architecture.excalidraw) | [03_overall_architecture.drawio](drawio/03_overall_architecture.drawio) | [PNG](previews/03_overall_architecture.png) · [SVG](previews/03_overall_architecture.svg) |
| 当前 tokenizer | [04_current_tokenizer_architecture.excalidraw](excalidraw/04_current_tokenizer_architecture.excalidraw) | [04_current_tokenizer_architecture.drawio](drawio/04_current_tokenizer_architecture.drawio) | [PNG](previews/04_current_tokenizer_architecture.png) · [SVG](previews/04_current_tokenizer_architecture.svg) |

## 视图边界

- 模型架构：展开 `KronosSpatialTokenizer` 的标准化、球面 Fourier 特征、Transformer、16-bit Binary Spherical Quantizer、S1/S2 分层码、共享解码器与训练目标。
- 编码架构：展开原始遥测到 11 维连续特征、S1/S2 字段、固定词表和 Kronos 序列接口。
- 整体架构：只保留训练、编码、序列学习、采样、解码和评估模块，不展开模块内部实现；BirdFlow 信息作为连续生态先验进入序列学习器。
- 当前 tokenizer：对应训练鸟拟合的等面积分层地理网格，展开当前坐标、
  `sin(latitude)` 等面积归一化、`256 × 256` 全局格、S1 粗格、S2 格内残差、
  唯一格心解码和 188 个留出目标验收结果。该主线编码器不读取轨迹前缀，
  也不使用神经编码器、BSQ 或神经解码器。

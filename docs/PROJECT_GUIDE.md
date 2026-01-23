# MigrationGPT 项目总结与指引

MigrationGPT 是一个基于 LLM 的鸟类迁徙轨迹建模与评估框架。它将轨迹点编码为 H3 空间 token，并结合时间与位移特征，训练因果语言模型以学习迁徙序列分布。推理阶段通过困惑度衡量轨迹与历史模式的一致性，并支持按个体与物种的统计分析和可视化。

## 1. 快速上手

### 1.1 环境准备
安装依赖：

```bash
pip install -r requirements.txt
```

### 1.2 最短工作流
从原始数据到评估结果的最短路径：

```bash
# 1) 过滤并合并原始 CSV
python scripts/filter_data.py \
  --input data/raw_csvs \
  --output results/filtered \
  --min-hours 5000

# 2) 重采样与特征工程
python scripts/process_new_data.py \
  --input results/filtered/processed.parquet \
  --output results/processed \
  --interval-hours 2 \
  --h3-resolution 6

# 3) 训练
python scripts/train.py \
  --data-path results/processed/features.parquet \
  --model-name-or-path Qwen/Qwen3-0.6B \
  --output-dir results/training \
  --epochs 3 \
  --batch-size 4

# 4) 推理评估（全量）
python scripts/inference.py \
  --model-dir results/training/final_model \
  --data-path results/processed/features.parquet \
  --output results/perplexity.csv \
  --all
```

## 2. 项目结构速览

```text
MigrationGpt/
├── data/                     # 原始数据
├── results/                  # 过程与产出
├── scripts/                  # 命令行脚本入口
├── src/                      # 核心算法与数据处理
└── docs/                     # 文档
```

## 3. 核心流程解读

### 3.1 数据筛选与清洗
- 按个体聚合并保留时长超过阈值的鸟类轨迹。
- 时间字段统一解析为 datetime，坐标转换为浮点。
- 以流式读取降低内存占用。

对应脚本：`scripts/filter_data.py`

### 3.2 规则重采样
- 以固定间隔（默认 2 小时）对时间序列稀疏采样。
- 目标是统一时间间隔，减少高频噪声。

对应脚本：`scripts/process_new_data.py`

### 3.3 特征工程与混合编码
- 空间：经纬度映射为 H3 索引 token。
- 位移：计算短期/中期球面距离。
- 时间：一天/一年内分钟数及其 sin/cos 周期编码。
- 连续值标准化，异常时间差裁剪。

对应逻辑：`src/models/encoding.py`、`src/pre_process/pipeline_polars.py`

### 3.4 语料构造与训练
- 使用 H3 词表构建专用 tokenizer。
- 滑动窗口拼接 token 序列，因果 LM 目标训练。
- 训练中自动调整词表大小与 embedding。

对应脚本：`scripts/train.py`

### 3.5 推理与评估
- 对每个窗口计算 NLL，聚合为个体平均 NLL 与困惑度。
- 物种级聚合用于跨物种对比。

对应脚本：`scripts/inference.py`

### 3.6 可视化
- 输出箱线图、小提琴图、密度曲线等。

对应脚本：`scripts/visualize_perplexity.py`

## 4. 关键配置建议

### 4.1 H3 分辨率
`--h3-resolution` 决定空间离散粒度。分辨率越高，词表越大，序列越长。建议结合数据规模与训练资源试验。

### 4.2 窗口与步长
`--window-size` 与 `--stride` 决定训练样本密度。较小步长会增加样本数量，但训练成本更高。

### 4.3 词表覆盖
若新数据覆盖的地理范围超出训练词表，可能导致 OOV token。最佳实践是使用覆盖面更广的训练集重训或合并数据再训练。

## 5. 输出与产物说明

- `results/filtered/processed.parquet`: 过滤后的轨迹合并文件。
- `results/processed/resampled.parquet`: 重采样后的轨迹。
- `results/processed/features.parquet`: 训练/推理特征。
- `results/training/final_model`: 训练好的模型与 tokenizer。
- `results/perplexity.csv`: 个体或物种的困惑度结果。

## 6. 常见问题与排查

### 6.1 显存/内存不足
- 降低 batch size 或窗口长度。
- 使用混合精度 `--bf16`/`--fp16`。

### 6.2 训练效果不稳定
- 检查词表覆盖范围与数据质量。
- 适当增大数据量或延长训练 epoch。

### 6.3 推理慢
- 减小窗口数或仅评估指定鸟类。

## 7. 二次开发建议

- 扩展特征：在 `src/models/encoding.py` 中加入新的时空统计特征。
- 新评估指标：在 `scripts/inference.py` 中增加聚合策略。
- 可视化扩展：在 `scripts/visualize_perplexity.py` 中增加新的图表样式。

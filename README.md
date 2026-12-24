# 对话问答回避检测的跨场景迁移与数据效率研究

深圳大学《自然语言处理》期末大作业（2026-2027 学年第一学期）

- 姓名：周梓锋
- 学号：2025150126
- 专业：计算机科学与技术（2025 级）
- 指导教师：陈俊扬

## 研究问题

1. **RQ1 基础模型表现**：在 QEvasion 回答清晰度三分类任务上，多数类基线、TF-IDF+LR、MiniLM 句向量+LR 与 DistilRoBERTa 句对微调各能达到什么水平？误差集中在哪些类别？
2. **RQ2 跨场景迁移边界**：将 QEvasion 上建立的字段适配器、预处理、模型与评估流程迁移到 QNLI 时，直接迁移与目标域重训的差距多大？哪些可以复用、哪些必须修改？
3. **RQ3 数据效率扩展（本文所选扩展）**：在 QNLI 迁移场景中，标注比例从 0%（直接迁移）增加到 10%、30%、100% 时，三种模型的收益曲线如何？

## 主要结果

### QEvasion 三分类（测试集 308 条）

| 模型 | Accuracy | Macro-F1 |
|---|---|---|
| 多数类基线 | 0.6688 | 0.2672 |
| TF-IDF + LR（加权 uni+bigram） | 0.5455 | 0.4318 |
| MiniLM 句向量 + LR | 0.6201 | 0.4674 |
| DistilRoBERTa 微调（基础版） | 0.6688 | 0.5556 |
| DistilRoBERTa 微调（改进版） | 0.6526 | 0.5607 |

### QNLI 跨场景迁移（测试集 5463 条）

| 设置 | Accuracy | Macro-F1 |
|---|---|---|
| 直接迁移（QEvasion → QNLI） | 0.5078 | 0.4672 |
| QNLI 重训 TF-IDF + LR | 0.5863 | 0.5840 |
| QNLI 重训 MiniLM + LR | 0.7364 | 0.7363 |

### 数据效率扩展（QNLI Macro-F1）

| 模型 | 0%（直接迁移） | 10%（2000） | 30%（6000） | 100%（20000） |
|---|---|---|---|---|
| TF-IDF + LR | 0.4672 | 0.5549±0.0018 | 0.5673±0.0069 | 0.5840 |
| MiniLM + LR | 0.5793 | 0.6994±0.0072 | 0.7154±0.0040 | 0.7363 |
| DistilRoBERTa 微调 | — | 0.7924 | 0.8475 | 0.8695 |

主要结论：10% 标注已让 TF-IDF 与 MiniLM 达到各自全量效果的约 95%；DistilRoBERTa 使用 10% 数据（0.7924）即超过 MiniLM 使用全部数据的结果（0.7363）。表示方式比标注数量更决定性能上限；跨场景迁移时接口与评估流程可复用，模型参数与词表必须重训。

## 仓库结构

```
.
├── README.md
├── paper/                         # 期末论文（docx + pdf）
└── code/
    ├── common.py                  # 数据读取、评价指标、结果保存、混淆矩阵
    ├── 01_eda.py                  # 探索性数据分析
    ├── 02_baselines.py            # 多数类基线 + TF-IDF + LR 基线
    ├── 03_pretrained.py           # MiniLM 句向量特征 + LR
    ├── 03b_finetune.py            # DistilRoBERTa 句对微调（基础版/改进版）
    ├── 04_transfer.py             # QNLI 跨场景迁移（直接迁移/重训/适配）
    ├── 05_error_analysis.py       # 错误分析、长度/总统分组分析
    ├── 06_data_preview.py         # 数据读取与标签映射预览
    ├── 07_data_efficiency.py      # 数据效率扩展：TF-IDF+LR 与 MiniLM+LR
    ├── 07b_data_efficiency_roberta.py  # 数据效率扩展：DistilRoBERTa 微调
    ├── 08_paper_figures.py        # 生成论文图表
    ├── processed/                 # 处理后的 QEvasion / QNLI 数据
    ├── results/                   # 指标 JSON、逐样本预测 CSV、数据效率结果
    └── paper_figures/             # 论文中使用的图表
```

## 复现步骤

环境：Windows 11，Python 3.14.10，PyTorch 2.15.0+cu132（CUDA 13.2），
scikit-learn 1.10.0，transformers 5.27.1，sentence-transformers 6.3.0，
datasets 5.2.0，numpy 2.5.5，pandas 3.1.2，matplotlib 3.11.2，
seaborn 0.13.2。GPU：NVIDIA GeForce RTX 5060 Laptop GPU（CPU 也可运行，预训练模型编码会变慢）。

在 `code/` 目录下按顺序执行：

```bash
python 01_eda.py
python 06_data_preview.py
python 02_baselines.py
python 03_pretrained.py
python 03b_finetune.py
python 04_transfer.py
python 05_error_analysis.py
python 07_data_efficiency.py
python 07b_data_efficiency_roberta.py
python 08_paper_figures.py
```

说明：

- 随机种子固定为 42；数据效率 10%/30% 采样额外使用 43、44 并报告均值±标准差。
- 若本地已有预训练模型缓存，可设置 `HF_HUB_OFFLINE=1` 离线运行。
- `processed/` 已包含从 HuggingFace 下载并处理好的 CSV，可直接从第 7 步开始运行数据效率实验；重新下载原始数据时使用 `datasets.load_dataset("ailsntua/QEvasion")` 与 `SetFit/qnli`。

## 数据来源

- QEvasion: https://huggingface.co/datasets/ailsntua/QEvasion
- QNLI (GLUE): https://huggingface.co/datasets/SetFit/qnli

## 引用

主要参考 Thomas 等（2024）"I Never Said That": A dataset, taxonomy and baselines on response clarity classification（Findings of EMNLP 2024）以及论文中的完整参考文献列表。

# 图 3 · 任务表现、推理开销与多智能体通信

[English](README.md) · 中文 · [创建环境、下载数据、运行实验和绘图](../../src/experiments/README.md#figure-3)

图 3a 在每个模型和数据集内配对，附[绝对准确率](qa-and-retention.csv)、[答对数](qa-counts.csv)和[15 组汇总输入](qa-summary-inputs.csv)。图 3b 提供[分箱中位数](length-bin-medians.csv)，3c 提供[逐题用量](reasoning-per-question.csv)，3d 提供[每队投票和输入量](hiddenbench/teams.jsonl.gz)，3e 提供[逐场通信指标](cross-model/dialogues.csv)。

[配对计数表](qa-paired-counts.csv)按模型和数据集列出四种结果的题数，分别为两种条件都答对、仅自然语言答对、仅内言答对和两种条件都答错。

[13 组配对答题结果](qa-paired-scores.csv) · [28 组字节保留率与选题数量](qa-retention-inputs.csv)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| 3a | 相对问答准确率与字节保留率 | [qa-relative.csv](qa-relative.csv) | [summarize_utility.py](../../src/experiments/fig03_utility/summarize_utility.py) | [plot_accuracy_retained_scatter.py](../../plotting/fig03-utility/task-accuracy-compression-row/plot_accuracy_retained_scatter.py) |
| 3b | 文档长度与字节保留率 | [verified-lengths.csv](verified-lengths.csv) | [summarize_utility.py](../../src/experiments/fig03_utility/summarize_utility.py) | [plot_length_retention.py](../../plotting/fig03-utility/document-length-bubbles/plot_length_retention.py) |
| 3c | 每次作答的推理 token 数 | [reasoning-boxplot-statistics.csv](reasoning-boxplot-statistics.csv) | [summarize_reasoning_tokens.py](../../src/experiments/fig03_utility/summarize_reasoning_tokens.py) | [plot_reasoning_tokens.py](../../plotting/fig03-utility/plot_reasoning_tokens.py) |
| 3d | HiddenBench 同模型智能体扩展 | [summary.csv](hiddenbench/summary.csv) | [summarize_agents.py](../../src/experiments/fig03_utility/summarize_agents.py) | [plot_hiddenbench.py](../../plotting/fig03-utility/plot_hiddenbench.py) |
| 3e | AirDialogue 与 DialOp 跨模型通信 | [summary.csv](cross-model/summary.csv) | [summarize_agents.py](../../src/experiments/fig03_utility/summarize_agents.py) | [plot_cross_model.py](../../plotting/fig03-utility/plot_cross_model.py) |

[离线复核论文结果](../../plotting/README_chinese.md#fig-3) · [补充结果](../appendix/README_chinese.md)

```bash
python plotting/reproduce_figures.py --figure fig03 --plots
```

## 论文子图

[![3a · 相对问答准确率与字节保留率](panels/3a.jpg)](panels/3a.jpg)

[![3b · 文档长度与字节保留率](panels/3b.jpg)](panels/3b.jpg)

[![3c · 每次作答的推理 token 数](panels/3c.jpg)](panels/3c.jpg)

[![3d · HiddenBench 同模型智能体扩展](panels/3d.jpg)](panels/3d.jpg)

[![3e · AirDialogue 与 DialOp 跨模型通信](panels/3e.jpg)](panels/3e.jpg)

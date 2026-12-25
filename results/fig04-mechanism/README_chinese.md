# 图 4 · 词类变化与信息保留

[English](README.md) · 中文 · [创建环境、下载数据、运行实验和绘图](../../src/experiments/README.md#figure-4)

图 4a 是词性标注示例。示例中的计数不参与图 4b–d 的统计。

请区分[示例计数](examples.csv)和[逐文档测量](word-class-per-document.csv)。另有[原文长度](source-lengths.csv)、[逐文档信息单元计数](reference-counts-by-text.csv)及[MiniLM 原始相似度](minilm/source-scores.csv.gz)。图 4d 每个数据集均保留自然语言基线和七个模型。

[图 4c、4d 使用的文本大小、保留标记与 MiniLM 相似度](minilm/observations.npz)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| 4a | 内容词与功能词标注示例 | [illustrative-word-units.json](illustrative-word-units.json) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4b | 内容词与功能词占比变化 | [word-class-changes.csv](word-class-changes.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4c | 信息单元相对数量、密度与原文平均长度 | [relative-references.csv](relative-references.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4d | 信息单元与问题的相似度分布 | [quartiles.csv](minilm/quartiles.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_similarity_distributions.py](../../plotting/fig04-mechanism/plot_similarity_distributions.py) |

[离线复核论文结果](../../plotting/README_chinese.md#fig-4) · [补充结果](../appendix/README_chinese.md)

```bash
python plotting/reproduce_figures.py --figure fig04 --plots
```

## 论文子图

[![4a · 内容词与功能词标注示例](panels/4a.jpg)](panels/4a.jpg)

[![4b · 内容词与功能词占比变化](panels/4b.jpg)](panels/4b.jpg)

[![4c · 信息单元相对数量、密度与原文平均长度](panels/4c.jpg)](panels/4c.jpg)

[![4d · 信息单元与问题的相似度分布](panels/4d.jpg)](panels/4d.jpg)

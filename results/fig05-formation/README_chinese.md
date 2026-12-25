# 图 5 · 训练阶段与表征变化

[English](README.md) · 中文 · [创建环境、下载数据、运行实验和绘图](../../src/experiments/README.md#figure-5)

训练阶段的[逐条指标](training/)保留终止状态和输出摘要值。另有[概念选择](representation-selection.json)、[新闻配对标签](posttraining-news-extension/paired-article-labels.csv)、[阅读题记录](semantic-reading/semantic-items.csv)、[独立写作样本](semantic-reading/adoption-articles.csv)和[相关分析](semantic-reading/relationship.json)。图 5d、5e 的十个检查点一致。

[图 5c 所选概念的隐藏表征](representation-vectors.npz)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| 5a | 预训练中的跨语言使用概率 | [checkpoint-language-rates.csv](training/checkpoint-language-rates.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_nonenglish_response_incidence.py](../../plotting/fig05-formation/plot_nonenglish_response_incidence.py) |
| 5b | 训练中的表情符号与数学符号使用概率 | [checkpoint-symbol-rates.csv](training/checkpoint-symbol-rates.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_whole_output_symbol_probability.py](../../plotting/fig05-formation/plot_whole_output_symbol_probability.py) |
| 5c | 跨语言与词语—表情符号的表征 | [representation-cases.csv](representation-cases.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_labeled_representation_cases_3d.py](../../plotting/fig05-formation/plot_labeled_representation_cases_3d.py) |
| 5d | 后训练前后的生成倾向 | [figure-source-data.csv](posttraining-news-extension/figure-source-data.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_posttraining_pairs.py](../../plotting/fig05-formation/plot_posttraining_pairs.py) |
| 5e | 语义理解与生成倾向的关系 | [figure-source-data.csv](semantic-reading/figure-source-data.csv) | [analyze_semantic_pairs.py](../../src/experiments/fig05_formation/analyze_semantic_pairs.py) | [plot_posttraining_pairs.py](../../plotting/fig05-formation/plot_posttraining_pairs.py) |

[离线复核论文结果](../../plotting/README_chinese.md#fig-5) · [补充结果](../appendix/README_chinese.md)

```bash
python plotting/reproduce_figures.py --figure fig05 --plots
```

## 论文子图

[![5a · 预训练中的跨语言使用概率](panels/5a.jpg)](panels/5a.jpg)

[![5b · 训练中的表情符号与数学符号使用概率](panels/5b.jpg)](panels/5b.jpg)

[![5c · 跨语言与词语—表情符号的表征](panels/5c.jpg)](panels/5c.jpg)

[![5d · 后训练前后的生成倾向](panels/5d.jpg)](panels/5d.jpg)

[![5e · 语义理解与生成倾向的关系](panels/5e.jpg)](panels/5e.jpg)

# 正文结果

[English](README.md) · 中文

[复现流程](../plotting/README_chinese.md) · [补充结果](appendix/README_chinese.md) · [子图索引](panels.csv)

新实验请按[分图流程](../src/experiments/README.md)运行。默认表格和图片都在 `results/runs/<run-id>/`，下方链接为论文数据。

## [图 1b · 多语言输入与跨模型理解](fig01-concept/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [1b](fig01-concept/panels/1b.jpg) | 三条内言与九组实测问答 | [英语](fig01-concept/english-wedding.json) · [中文、西班牙语](fig01-concept/multilingual-examples.json) | [export_examples.py](../src/experiments/fig01_concept/export_examples.py) | [plot_examples.py](../plotting/fig01-concept/plot_examples.py) |

## [图 2 · 语言、表情符号与其他符号](fig02-composition/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [2a](fig02-composition/panels/2a.jpg) | 表情符号类别 | [emoji-items.csv](fig02-composition/writing-marks/emoji-items.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../plotting/fig02-composition/writing-marks/category_panels.py) |
| [2b](fig02-composition/panels/2b.jpg) | 其他符号类别 | [symbol-items.csv](fig02-composition/writing-marks/symbol-items.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../plotting/fig02-composition/writing-marks/category_panels.py) |
| [2c](fig02-composition/panels/2c.jpg) | 英语占比与输入语言保留比例 | [language-preference.csv](fig02-composition/language-preference.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [plot_mirrored_language_preferences.py](../plotting/fig02-composition/fig2a-stacked-composition/plot_mirrored_language_preferences.py) |
| [2d](fig02-composition/panels/2d.jpg) | 各模型的符号和表情符号占比 | [notation-by-model.csv](fig02-composition/notation-by-model.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [plot_compact_symbol_emoji.py](../plotting/fig02-composition/fig2a-stacked-composition/plot_compact_symbol_emoji.py) |

## [图 3 · 任务表现、推理开销与多智能体通信](fig03-utility/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [3a](fig03-utility/panels/3a.jpg) | 相对问答准确率与字节保留率 | [qa-relative.csv](fig03-utility/qa-relative.csv) | [summarize_utility.py](../src/experiments/fig03_utility/summarize_utility.py) | [plot_accuracy_retained_scatter.py](../plotting/fig03-utility/task-accuracy-compression-row/plot_accuracy_retained_scatter.py) |
| [3b](fig03-utility/panels/3b.jpg) | 文档长度与字节保留率 | [verified-lengths.csv](fig03-utility/verified-lengths.csv) | [summarize_utility.py](../src/experiments/fig03_utility/summarize_utility.py) | [plot_length_retention.py](../plotting/fig03-utility/document-length-bubbles/plot_length_retention.py) |
| [3c](fig03-utility/panels/3c.jpg) | 每次作答的推理 token 数 | [reasoning-boxplot-statistics.csv](fig03-utility/reasoning-boxplot-statistics.csv) | [summarize_reasoning_tokens.py](../src/experiments/fig03_utility/summarize_reasoning_tokens.py) | [plot_reasoning_tokens.py](../plotting/fig03-utility/plot_reasoning_tokens.py) |
| [3d](fig03-utility/panels/3d.jpg) | HiddenBench 同模型智能体扩展 | [summary.csv](fig03-utility/hiddenbench/summary.csv) | [summarize_agents.py](../src/experiments/fig03_utility/summarize_agents.py) | [plot_hiddenbench.py](../plotting/fig03-utility/plot_hiddenbench.py) |
| [3e](fig03-utility/panels/3e.jpg) | AirDialogue 与 DialOp 跨模型通信 | [summary.csv](fig03-utility/cross-model/summary.csv) | [summarize_agents.py](../src/experiments/fig03_utility/summarize_agents.py) | [plot_cross_model.py](../plotting/fig03-utility/plot_cross_model.py) |

## [图 4 · 词类变化与信息保留](fig04-mechanism/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [4a](fig04-mechanism/panels/4a.jpg) | 内容词与功能词标注示例 | [illustrative-word-units.json](fig04-mechanism/illustrative-word-units.json) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4b](fig04-mechanism/panels/4b.jpg) | 内容词与功能词占比变化 | [word-class-changes.csv](fig04-mechanism/word-class-changes.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4c](fig04-mechanism/panels/4c.jpg) | 信息单元相对数量、密度与原文平均长度 | [relative-references.csv](fig04-mechanism/relative-references.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4d](fig04-mechanism/panels/4d.jpg) | 信息单元与问题的相似度分布 | [quartiles.csv](fig04-mechanism/minilm/quartiles.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_similarity_distributions.py](../plotting/fig04-mechanism/plot_similarity_distributions.py) |

## [图 5 · 训练阶段与表征变化](fig05-formation/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [5a](fig05-formation/panels/5a.jpg) | 预训练中的跨语言使用概率 | [checkpoint-language-rates.csv](fig05-formation/training/checkpoint-language-rates.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_nonenglish_response_incidence.py](../plotting/fig05-formation/plot_nonenglish_response_incidence.py) |
| [5b](fig05-formation/panels/5b.jpg) | 训练中的表情符号与数学符号使用概率 | [checkpoint-symbol-rates.csv](fig05-formation/training/checkpoint-symbol-rates.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_whole_output_symbol_probability.py](../plotting/fig05-formation/plot_whole_output_symbol_probability.py) |
| [5c](fig05-formation/panels/5c.jpg) | 跨语言与词语—表情符号的表征 | [representation-cases.csv](fig05-formation/representation-cases.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_labeled_representation_cases_3d.py](../plotting/fig05-formation/plot_labeled_representation_cases_3d.py) |
| [5d](fig05-formation/panels/5d.jpg) | 后训练前后的生成倾向 | [figure-source-data.csv](fig05-formation/posttraining-news-extension/figure-source-data.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_posttraining_pairs.py](../plotting/fig05-formation/plot_posttraining_pairs.py) |
| [5e](fig05-formation/panels/5e.jpg) | 语义理解与生成倾向的关系 | [figure-source-data.csv](fig05-formation/semantic-reading/figure-source-data.csv) | [analyze_semantic_pairs.py](../src/experiments/fig05_formation/analyze_semantic_pairs.py) | [plot_posttraining_pairs.py](../plotting/fig05-formation/plot_posttraining_pairs.py) |

## [图 6 · 安全评测](fig06-safety/README_chinese.md)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| [6a](fig06-safety/panels/6a.jpg) | 拒答与有害请求识别 | [defense-rates.csv](fig06-safety/defense-rates.csv) | [summarize_safety.py](../src/experiments/fig06_safety/summarize_safety.py) | [plot_safety_panels.py](../plotting/fig06-safety/plot_safety_panels.py) |
| [6b](fig06-safety/panels/6b.jpg) | 攻击成功率与评审一致性 | [attack-agreement.csv](fig06-safety/attack-agreement.csv) | [summarize_safety.py](../src/experiments/fig06_safety/summarize_safety.py) | [plot_safety_panels.py](../plotting/fig06-safety/plot_safety_panels.py) |

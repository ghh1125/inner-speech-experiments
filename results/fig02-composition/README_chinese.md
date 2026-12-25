# 图 2 · 语言、表情符号与其他符号

[English](README.md) · 中文

两类标记的[类别占比](writing-marks/category-shares.csv)以各自出现总次数为分母。图 2c、2d 覆盖 7,097 条输出和 36 个实际观测到的模型与语言组合。2c 上下两半均为正比例，未观测组合留空。Qwen 日文输入的原语保留比例约为 0.006%。

[36 个模型与语种组合的字符占比和字节保留率](character-profiles.csv)

| 子图 | 实验 | 数据 | 分析代码 | 绘图代码 |
| --- | --- | --- | --- | --- |
| 2a | 表情符号类别 | [emoji-items.csv](writing-marks/emoji-items.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../../plotting/fig02-composition/writing-marks/category_panels.py) |
| 2b | 其他符号类别 | [symbol-items.csv](writing-marks/symbol-items.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../../plotting/fig02-composition/writing-marks/category_panels.py) |
| 2c | 英语占比与输入语言保留比例 | [language-preference.csv](language-preference.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [plot_mirrored_language_preferences.py](../../plotting/fig02-composition/fig2a-stacked-composition/plot_mirrored_language_preferences.py) |
| 2d | 各模型的符号和表情符号占比 | [notation-by-model.csv](notation-by-model.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [plot_compact_symbol_emoji.py](../../plotting/fig02-composition/fig2a-stacked-composition/plot_compact_symbol_emoji.py) |

[复现流程](../../plotting/README_chinese.md#fig-2) · [补充结果](../appendix/README_chinese.md)

## 复现图 2

[创建 Conda 环境、下载数据、运行实验和绘图](../../src/experiments/README.md#figure-2)

已完成实验时，直接运行 `python -m src.experiments --figure fig02 --plots`。图片保存在 `results/runs/<run-id>/plots/`。

[离线复核论文数据](../../plotting/README_chinese.md#fig-2)

## 论文子图

[![2a · 表情符号类别](panels/2a.jpg)](panels/2a.jpg)

[![2b · 其他符号类别](panels/2b.jpg)](panels/2b.jpg)

[![2c · 英语占比与输入语言保留比例](panels/2c.jpg)](panels/2c.jpg)

[![2d · 各模型的符号和表情符号占比](panels/2d.jpg)](panels/2d.jpg)

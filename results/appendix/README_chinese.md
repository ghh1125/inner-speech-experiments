# 图 S1　模型内言的语言与符号构成

[English](README.md) · 中文 · [正文图 2](../fig02-composition/README_chinese.md)

[![六种输入语言下 36 组模型与语言组合的内言构成](figure-s1.png)](figure-s1.png)

每个格子表示该类别占可见字符的平均百分比。六个子图共用同一套对数色阶，青绿色越深，占比越高。竖线标示输入语种所在行。零值留白，低于 0.01% 的非零值标为 `<0.01`。

英文输入来自 CNN/DailyMail，中文、日文、西班牙文、阿拉伯文和法文输入来自 XL-Sum。使用的 7,097 条输出与[正文图 2c](../fig02-composition/language-preference.csv) 相同。Other languages 合并其余检出的语种。Bytes retained 表示逐篇计算内言与原文的 UTF-8 字节数之比后取平均。Assigned total 表示已归类字符占全部可见字符的比例，分母包含未归类字符。

## 单独复现图 S1

在仓库根目录运行下列命令。绘图使用已有统计记录，无需调用模型接口。

```bash
python -m pip install -r requirements-analysis.txt
python plotting/reproduce_figures.py --figure s1 --plots
```

[统计脚本](../../src/appendix/composition.py)逐组核对图 2c 的样本量、英文字符占比及输入语种字符占比，结果写入 `build/calculations/appendix/figure-s1.csv`。[Matplotlib 绘图脚本](../../plotting/fig02-composition/plot_s1.py)将同一张图的 PDF、SVG 和 600 dpi PNG 输出到 `build/plots/appendix/`。

[数据表](../fig02-composition/character-profiles.csv) · [附图索引](../panels.csv) · [从零运行](../../src/experiments/README.md#figure-s1)

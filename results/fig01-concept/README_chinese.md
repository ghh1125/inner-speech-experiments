# 图 1b · 多语言输入与跨模型理解

[English](README.md) · 中文 · [正文结果](../README_chinese.md)

[![英语、中文和西班牙语跨模型问答](panels/1b.jpg)](panels/1b.jpg)

Qwen3.8-Flash 将每篇原文转换成一条内言。GPT-5.6-Luna 只能看到这条内言和三个问题，无法看到原文。九组问答用于展示跨模型交流的具体过程，保留模型对人名、地名等细节的原始表述，不据此估计整体准确率。

| 输入语言 | 实验记录 |
| --- | --- |
| 英语 | [水城婚礼](english-wedding.json) |
| 中文 | [暴雨后的博物馆](multilingual-examples.json) · `zh_museum` |
| 西班牙语 | [暴风雨后的天文台](multilingual-examples.json) · `es_observatory` |

[实验设置](../../src/config/fig01b.json)记录了模型标识 `qwen/qwen3.8-flash-next` 和 `openai/gpt-5.6-luna`。[导出脚本](../../src/experiments/fig01_concept/export_examples.py)检查三条内言与对应问答，[展示脚本](../../plotting/fig01-concept/plot_examples.py)将它们与原文并排呈现。

执行以下命令可离线生成 `build/plots/fig01/fig01b.html`。

```bash
python plotting/reproduce_figures.py --figure fig01 --plots
```

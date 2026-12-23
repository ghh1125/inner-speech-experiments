# Figure 1b · Multilingual input and cross-model understanding

English · [中文](README_chinese.md) · [Main results](../README.md)

[![Three cross-model exchanges in English, Chinese and Spanish](panels/1b.jpg)](panels/1b.jpg)

Qwen3.8-Flash produced one message per narrative. GPT-5.6-Luna received the message and three questions. The source narrative was withheld from the reader. These nine responses are qualitative examples. The records preserve the model’s wording, including how it transcribed names.

| Source language | Experiment record |
| --- | --- |
| English | [Wedding in a floating city](english-wedding.json) |
| Chinese | [Museum after a storm](multilingual-examples.json) · `zh_museum` |
| Spanish | [Observatory after a storm](multilingual-examples.json) · `es_observatory` |

The [protocol](../../src/config/fig01b.json) records the routes `qwen/qwen3.8-flash-next` and `openai/gpt-5.6-luna`. The [exporter](../../src/experiments/fig01_concept/export_examples.py) checks the three messages and their question–answer pairs. The [HTML renderer](../../plotting/fig01-concept/plot_examples.py) displays them alongside the sources.

Run the following command to create `build/plots/fig01/fig01b.html` offline.

```bash
python plotting/reproduce_figures.py --figure fig01 --plots
```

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

在仓库根目录运行，建议使用 Python 3.11。图 2a 在 macOS 上使用 Apple Color Emoji，在 Linux 上可安装 Noto Color Emoji。其他字体路径见[绘图说明](../../plotting/README_chinese.md)。

### 用已发布的结果复算和绘图

```bash
python -m pip install -r requirements-analysis.txt
python -m src.experiments --figure fig02 --offline --plots
```

程序用仓库中的符号计数表和字符占比表复算类别占比、36 个模型与语言组合以及 8 个模型的汇总数据，核对论文数值后将图 2a–d 写入 `build/plots/` 下的 `fig02ab/`、`fig02c/` 和 `fig02d/`。安装依赖后可离线执行，无需 API 密钥。

### 从公开文章重新开始实验

建议使用独立环境。[实验代码](../../src/experiments/fig02_composition/composition.py)从 CNN/DailyMail 抽取英文文章，从 XL-Sum 抽取其他五种语言的文章。准备阶段还会下载 Unicode 表情符号表和 fastText 语言识别模型。四个子图共用同一批由 [BabelTele 提示词](../../src/config/prompts/babeltele_default.txt)生成的消息。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r src/experiments/fig02_composition/requirements.txt
python -m src.experiments --figure fig02 --prepare --with-weights
```

在终端配置 `EXPERIMENT_BASE_URL`（含 `/v1`）、`EXPERIMENT_API_KEY` 和 `OPENAI_API_KEY`。请先确认账号可以调用[配置文件](../../src/config/models.json)中的模型。使用自定义配置时，在检查和执行命令中都加上 `--config path/to/routes.json`。检查会读取本地输入并提示缺少的配置，不会调用模型。

```bash
python -m src.experiments --figure fig02 --check --plots
```

**下条命令会产生 API 费用。** 全量实验有 36 个模型与语言组合，每组 200 篇文章，预计生成 7,200 条消息，重试另计。论文统计了 7,097 条有效输出，模型版本与返回内容会影响复跑结果。若想先用 Qwen 每种语言试一篇，可加上 `--model qwen --limit 1 --max-calls 6` 并使用单独的运行编号。

```bash
python -m src.experiments --figure fig02 --execute --run-id fig2 --plots
```

新表格写入 `build/reruns/fig2/fig02/`，图片写入 `build/reruns/fig2/plots/`。[绘图代码](../../plotting/fig02-composition/plot_run.py)按本次实际完成的数量核对数据。以后只需运行下方命令即可重绘这次实验，不会再次调用模型。

```bash
python -m src.experiments --figure fig02 --run-id fig2 --plots
```

## 论文子图

[![2a · 表情符号类别](panels/2a.jpg)](panels/2a.jpg)

[![2b · 其他符号类别](panels/2b.jpg)](panels/2b.jpg)

[![2c · 英语占比与输入语言保留比例](panels/2c.jpg)](panels/2c.jpg)

[![2d · 各模型的符号和表情符号占比](panels/2d.jpg)](panels/2d.jpg)

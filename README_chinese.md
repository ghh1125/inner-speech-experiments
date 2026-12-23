# 大语言模型的语言一定要是传统自然语言吗？

[English](README.md) · 中文

[复现实验](src/experiments/README.md) · [查看结果](results/README_chinese.md) · [重新绘图](plotting/README_chinese.md)

## 项目结构

```text
inner-speech-experiments/
├── src/                    # 数据下载、模型训练和测试
│   ├── config/             # 数据集、提示词、模型接口和权重配置
│   ├── data/               # 抽样与预处理
│   ├── experiments/        # 按图组织的实验和分析代码
│   ├── generation/         # 生成内言
│   ├── evaluation/         # 问答评分
│   └── linguistics/        # 内容词与语义分析
├── results/                # 论文实验结果和图表
│   ├── panels.csv          # 各子图对应的数据、分析和绘图脚本
│   ├── fig01-concept/      # 图 1b 跨模型问答
│   ├── fig02-composition/
│   ├── fig03-utility/
│   ├── fig04-mechanism/
│   ├── fig05-formation/
│   ├── fig06-safety/
│   └── appendix/           # 附图 S1
└── plotting/               # 绘图脚本和统一色卡
    ├── README.md           # 各图的绘制方法
    └── reproduce_figures.py
```

## 复现实验

[数据集下载](src/experiments/resources.py) · [模型训练](src/experiments/fig05_formation/foundation/) · [问答评分](src/evaluation/qa.py) · [安全测试](src/experiments/fig06_safety/)

在仓库根目录运行以下命令即可预览实验计划。预览过程不会下载数据或调用模型。

```bash
python -m src.experiments --figure all
```

按[运行指南](src/experiments/README.md#run-from-scratch)安装依赖并配置模型。用 `--prepare` 下载数据，`--check` 检查本地环境，`--execute` 执行所选实验。图 5a–c 从头训练时加上 `--train`。全量实验需要 GPU，调用模型接口可能产生费用。

[以图 2 为例](results/fig02-composition/README_chinese.md#复现图-2)，可以从 CNN/DailyMail 和 XL-Sum 下载文章，运行模型并绘制图 2a–d。

## 实验结果

[图 1b](results/fig01-concept/README_chinese.md) · [图 2](results/fig02-composition/README_chinese.md) · [图 3](results/fig03-utility/README_chinese.md) · [图 4](results/fig04-mechanism/README_chinese.md) · [图 5](results/fig05-formation/README_chinese.md) · [图 6](results/fig06-safety/README_chinese.md) · [附图 S1](results/appendix/README_chinese.md)

[子图索引](results/panels.csv)列出了正文 21 个子图和附图 S1 对应的数据与代码。图 1b 展示已保存的跨模型问答，图 4a 展示人工标注示例。

## 重新绘图

使用 Python 3.10 或更新版本，直接从已发布的结果离线复算表格并绘图。

```bash
python -m pip install -r requirements-analysis.txt
python -m src.experiments --offline --plots --appendix
```

表格写入 `build/calculations/`，图表写入 `build/plots/`。字体配置和单图命令见[绘图指南](plotting/README_chinese.md)。

### 按图复现

安装上面的依赖后，可单独运行任意一行。每条命令查验仓库中的统计结果，重新生成所选子图并打印文件路径。图 1a 为手绘示意图，未纳入仓库。

```bash
python -m src.experiments --offline --plots --figure fig01  # 1b
python -m src.experiments --offline --plots --figure fig02  # 2a–d
python -m src.experiments --offline --plots --figure fig03  # 3a–e
python -m src.experiments --offline --plots --figure fig04  # 4a–d
python -m src.experiments --offline --plots --figure fig05  # 5a–e
python -m src.experiments --offline --plots --figure fig06  # 6a–b
python -m src.experiments --offline --plots --figure s1    # S1
```

在[索引](results/panels.csv)中，`fresh_code` 指向从公开数据运行实验的代码，`rendered_file` 是离线重绘后的主文件。图 1b 和 4a 导出为 HTML。附图 S1 复用图 2c 的消息。图 3a 的 28 组结果均有配对计数，其中 13 组可直接从公开的逐题评分重新统计。

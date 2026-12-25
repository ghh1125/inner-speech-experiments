# 大语言模型的语言一定要是传统自然语言吗？

[English](README.md) · 中文

[复现实验](src/experiments/README.md) · [查看结果](results/README_chinese.md) · [重新绘图](plotting/README_chinese.md)

## 项目结构

```text
inner-speech-experiments/
├── .env.example            # API 接口和模型下载权限配置模板
├── src/                    # 数据下载、模型训练和测试
│   ├── config/             # 数据集、提示词、模型接口和权重配置
│   ├── data/               # 抽样与预处理
│   ├── experiments/        # 按图组织的实验和分析代码
│   ├── generation/         # 生成内言
│   ├── evaluation/         # 问答评分
│   └── linguistics/        # 内容词与语义分析
├── results/                # 论文实验结果和本地新结果
│   ├── runs/               # 新实验的结果和图片，Git 忽略此目录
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
    ├── plot_run.py         # 读取新实验结果
    └── reproduce_figures.py
```

## 复现实验

[数据集下载](src/experiments/resources.py) · [模型训练](src/experiments/fig05_formation/foundation/) · [问答评分](src/evaluation/qa.py) · [安全测试](src/experiments/fig06_safety/)

[分图运行指南](src/experiments/README.md#run-from-scratch)按五步组织。创建 Conda 环境、下载数据、配置接口或本地模型、运行实验、绘图。

| 五步命令 | 实验 | 环境 |
| --- | --- | --- |
| [图 2](src/experiments/README.md#figure-2) | 语言、表情符号与其他符号 | 模型 API、fastText |
| [图 3](src/experiments/README.md#figure-3) | 问答、压缩、推理词元与多智能体通信 | 模型 API、LoCoMo 评审服务 |
| [图 4](src/experiments/README.md#figure-4) | 词汇构成、信息密度与语义相关性 | 模型 API、UDPipe、Stanza、MiniLM |
| [图 5](src/experiments/README.md#figure-5) | 训练、语义表征与后训练对照 | Linux、CUDA |
| [图 6](src/experiments/README.md#figure-6-on-a-local-gpu) | 防御、攻击成功率与评审一致性 | Linux、CUDA、获授权的数据和权重 |
| [附图 S1](src/experiments/README.md#figure-s1) | 六种语言的字符构成 | 可复用图 2c 的结果 |

### 以图 2 为例

在仓库根目录用 Bash 执行。完整运行图 2 时，按 [`.env.example` 模板](.env.example)在本地 `.env` 填写三个 API 变量，并确认[模型 ID](src/config/models.json) 和 [emoji 字体](src/experiments/README.md#fonts-for-2a-and-5c)。`--execute` 会产生模型调用费用。

```bash
# 1. Create the environment
conda create -n inner-fig02 python=3.11 -y
conda activate inner-fig02
python -m pip install -r src/experiments/fig02_composition/requirements.txt

# 2. Download the data
python -m src.experiments --figure fig02 --prepare --with-weights

# 3. Configure .env and the models
test -e .env || (umask 077 && cp .env.example .env)
```

打开 `.env`，取消以下三行的注释并填入自己的配置，再继续执行。

| 变量 | 图 2 使用的配置 |
| --- | --- |
| `EXPERIMENT_BASE_URL` | 兼容 OpenAI 的服务地址，以 `https://` 开头、`/v1` 结尾 |
| `EXPERIMENT_API_KEY` | 调用 Gemini、DeepSeek、Qwen、GLM、MiniMax、Hunyuan 和 Doubao 的服务密钥 |
| `OPENAI_API_KEY` | 调用 GPT 5.6 Luna 的 OpenAI 密钥 |

第 2 步会下载 fastText 语言识别模型 `lid.176.bin`。其余各图见 [API 与本地模型配置](src/experiments/README.md#api-and-model-setup)。

```bash
source ./.env

# 4. Run the experiment
python -m src.experiments --figure fig02 --check --plots
python -m src.experiments --figure fig02 --execute

# 5. Plot the new results
python -m src.experiments --figure fig02 --plots
```

新数据写入 `results/runs/<run-id>/fig02/`，图片写入同一次运行的 `plots/`。`--plots` 默认指向对应实验最近一次运行。用 `--run-id` 可指定其他已完成的运行。

## 论文结果

[图 1b](results/fig01-concept/README_chinese.md) · [图 2](results/fig02-composition/README_chinese.md) · [图 3](results/fig03-utility/README_chinese.md) · [图 4](results/fig04-mechanism/README_chinese.md) · [图 5](results/fig05-formation/README_chinese.md) · [图 6](results/fig06-safety/README_chinese.md) · [附图 S1](results/appendix/README_chinese.md)

[子图索引](results/panels.csv) · [离线复核与绘图](src/experiments/README.md#published-results)

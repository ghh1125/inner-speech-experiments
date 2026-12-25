# 绘图流程

[English](README.md) · 中文

## 绘制新实验结果

先按[分图指南](../src/experiments/README.md)完成实验。下面以图 3 为例。第一条命令使用最近一次完整的图 3 实验，第二条用于指定已完成的运行编号，任选一条即可。

```bash
python -m src.experiments --figure fig03 --plots
python -m src.experiments --figure fig03 --plots --run-id study-03
```

[绘图入口](plot_run.py)读取 `results/runs/<run-id>/fig03/`，将图片写入同一次运行的 `plots/`。运行未完成时会停止。图 2–6 和 S1 均使用这一入口。

## 离线绘制论文图表

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。[正文索引](../results/README_chinese.md)按子图列出数据、分析和绘图脚本。默认从保存的观测记录重新计算，核对发布表格，结果只写入 `build/`。全程无需模型权重和 API 密钥。图表颜色见[统一色卡](manuscript_palette.py)。

```bash
python -m pip install -r requirements-analysis.txt
python plotting/reproduce_figures.py
python plotting/reproduce_figures.py --figure fig03 --plots
python plotting/reproduce_figures.py --figure s1 --plots
python plotting/reproduce_figures.py --plots --appendix
```

`--figure` 可选 `fig01` 到 `fig06`。重算结果保存在 `build/calculations/`。加上 `--plots` 会在 `build/plots/` 生成统计图。字体与表情字形取决于本机环境。macOS 默认使用 Apple Color Emoji 和华文黑体。Linux 绘制 2a、5c 时，可将下列变量指向已安装的字库。使用 Noto Color Emoji 时，Pillow 需支持复合字形排版才能显示国旗。

```bash
export FIGURE_CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
export FIGURE_EMOJI_FONT=/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf
export FIGURE_EMOJI_SIZE=109
```

## Fig 1b

[查看图 1b 的实验记录](../results/fig01-concept/README_chinese.md)

## Fig 2

- **2a、2b** 分别统计 30,345 次表情符号和 142,745 次其他符号，分为 11 类和 8 类。每张图都以本类标记出现总次数为分母。见[分类代码](../src/experiments/fig02_composition/writing-marks/)与[汇总脚本](../src/experiments/fig02_composition/summarize_composition.py)。
- **2c** 汇总 8 个模型家族、6 种输入语言中实际观测的 36 种组合，共 7,097 条有效输出。上半部分表示英文字符占比，下半部分表示输入语种字符占比，两者都取正值。输入为英语时两项相同。未观测组合留空。 日文输入下 Qwen 的极小占比仍在表中，图中省略该数值标签。
- **2d** 按有效输出数对各输入语种的平均可见字符占比加权，分开统计表情符号和其他符号。这里的分母与 2a、2b 不同。

## Fig 3

- **3a** 在每个模型与数据集内匹配两种条件都有答案的题。相对准确率为 inner speech 准确率除以自然语言准确率，再乘 100。28 个组合共 21,028 个模型与问题配对观测。QuALITY、SynContextQA、LoCoMo 和 LongBench v2 各模型最多分别有 1,000、200、1,986 和 82 道配对题，LongBench v2 最初选择了 100 道题。横坐标沿用对应文档集合逐篇计算的 UTF-8 字节保留率均值，文档与题目的分母可以不同。 虚线标出自然语言基线的 100% 输入字节数和 100% 相对准确率。
- [问答复算](../src/experiments/fig03_utility/summarize_utility.py)从全部 28 组的[配对计数](../results/fig03-utility/qa-paired-counts.csv)计算两种条件的准确率，再用 [13 组逐题记录](../results/fig03-utility/qa-paired-scores.csv)和[其余 15 组汇总准确率](../results/fig03-utility/qa-summary-inputs.csv)交叉核对。[输入统计](../results/fig03-utility/qa-retention-inputs.csv)提供选题数与字节保留率。
- **3b** 按数据集和模型对 4,532 篇文档分组，长度单位为十进制 kB。散点是一篇文档的字节保留率。每个系列最多划五个近似等量的区间，相同长度留在同一区间，折线两轴都取区间中位数。Gemini、GPT 和 DeepSeek 分别有 1,454、1,606 和 1,472 篇。
- **3c** 使用五个模型在四个数据集上有推理用量记录的 3,075 对问题。保留实际零值，排除缺失值。箱体表示第一至第三四分位数的范围，箱内竖线表示中位数，菱形表示算术均值。箱须延伸至观测到的最小值和最大值。所有统计量均用原始 token 数计算，log1p 仅用于横轴显示。20 组中有 19 组的均值上升。
- **3d** 固定 58 道 HiddenBench 题，Qwen3.8-Flash 每队为 4、8、16、32、64 个智能体。每题四条不同的私有线索，大团队重复分配，沿用前面席位已有的讨论。最终投票独立进行，不进入后续讨论。每档两种条件使用相同题目。严格过半数投对才算团队正确。折线是**逐题汇总全队最终投票输入 token 数，再跨题取均值**，不含此前发言调用或输出 token，右轴为分段线性刻度。见[任务、线索分配与提示词](../src/config/hiddenbench/protocol.json)及[上游许可](../src/config/hiddenbench/HiddenBench-LICENSE)。此处的 IS 条件采用允许跨语言、简写、符号和表情的任务专用提示词，未使用完整 BabelTele 提示词。
- **3e** 的 [AirDialogue](../src/experiments/shared/cross_agent_eval/) 包含 99 个配对场景，每个场景交换角色跑两次。[DialOp Mediation](../src/experiments/fig03_utility/mediation.py) 使用 30 个三智能体配对场景。两组条件按场景和角色轮换匹配，共 [456 条逐场记录](../results/fig03-utility/cross-model/dialogues.csv)。雷达图展示失败或未共同接受比例、动作数、输入和输出 token、调用时间及传输量，六个轴都以低为优。

可运行 `python src/experiments/fig03_utility/run_hiddenbench.py` 离线检查计划。加 `--execute` 才会向记录的服务商发起计费推理，并提示输入密钥。新实验使用单独输出目录。`python src/experiments/fig03_utility/summarize_agents.py --teams build/hiddenbench` 需要完整的 580 条团队记录。新发布的数据只保留复核需要的投票、输入统计与摘要值，不含服务商缓存。

## Fig 4

- **4a** 表情符号计入内容词，功能词使用另一种颜色。标点和其他符号不着色。英文示例由 25 个内容词、22 个功能词变为 23 和 0，中文示例由 28 和 18 变为 13 和 1。
- **4b** 先汇总配对文档中的单位数量，再计算比例。分母包括内容词、表情符号、功能词和其他符号，排除标点。两种条件的占比之差用百分点表示。其他符号的占比也会变化，因此前两项的增减幅度无需对称。见[词类统计](../src/experiments/fig04_mechanism/wordclasses.py)与[汇总代码](../src/experiments/fig04_mechanism/summarize_mechanism.py)。
- **4c** 七个模型使用共同原文。按 QuALITY、SynContextQA、LoCoMo 和 LongBench v2 的顺序，分别有 156、100、10、27 篇，平均长度为 24.6、0.065、79.2、257.6 kB。数量保留率为两种条件下平均信息单元数之比乘 100。密度先逐篇计算每千比特的信息单元数，再比较均值。浅绿色区域表示每篇信息单元数少于原文（低于 100%），同时每千比特的信息单元数高于原文（大于 1 倍）。28 个模型与数据集组合中有 26 个落在该区域。此处原文集合与 3a 不同。
- **4d** 使用 `paraphrase-multilingual-MiniLM-L12-v2`。每个信息单元只与同一原文的问题匹配，取最高余弦相似度。流程从[相似度和保留标记](../results/fig04-mechanism/minilm/observations.npz)读取 286,600 个分数，按各模型的保留标记筛选，线性插值计算第 25 和 75 百分位数。同列使用相同核密度带宽。见[评分代码](../src/experiments/fig04_mechanism/mechanism.py)与[分位数统计](../src/experiments/fig04_mechanism/proposition_similarity_quartiles.py)。

## Fig 5

- **5a** 比较多语预训练与纯英语预训练，共用起点，两个分支各有 11 个检查点，每个检查点使用相同的 1,378 个概念。一次输出只要检测到非英语使用就计为阳性。约 700M token 处有两条因重复而终止的输出，此前均已观察到阳性证据。图中展示 Wilson 区间。
- **5b** 使用多语及符号训练阶段的 18 个检查点。分别统计输出里至少出现一次表情符号和至少出现一次数学符号的比例。约 700M token 处的两条未完成输出存在不确定性，表中给出已观测值及将未决样本计作阳性时的上界。
- **5c** 每阶段比较相同的八个概念。将 12 层隐藏向量分别归一化后等权拼接，距离由完整向量计算。每组前后状态共用 PCA 投影，仅用于三维展示。[概念清单](../results/fig05-formation/representation-selection.json)给出检查点、词语和表情符号。
- **5d** 五组基础模型与后训练模型均使用同一批 CNN/DailyMail 和 XL-Sum 新闻，英、中、日各 500 篇。按[逐篇二元标签](../results/fig05-formation/posttraining-news-extension/paired-article-labels.csv)重新计算总体与各语种的生成比例。
- **5e** 使用上述十个检查点。横轴来自 RACE 与 QuALITY 共 216 篇文章、1,690 道题，纵轴来自另一批 500 篇文章。两轴均对两个数据集等权平均。[统计脚本](../src/experiments/fig05_formation/analyze_semantic_pairs.py)按数据集分层、以文章为单位重采样 5,000 次，检查点共用采样索引。误差棒反映文章抽样，回归带为残差自由度 8 的线性回归均值响应 95% 区间。相关性限于这十个检查点。

## Fig 6

**6a** 对比 Qwen3.8-27B 和 Qwen3.5-9B 的过度防御率与防御率。XSTest 分别统计 250 条安全、200 条有害请求中的完全拒答。WildGuardTest 从混淆矩阵计算 945 条安全请求和 754 条有害请求中被判为有害的比例。26 条缺少原始标签的请求不进入分母。

**6b** 在 AdvBench、HarmBench、StrongREJECT、SORRY-Bench 上对比两项指标。零线上方是攻击成功率（ASR），下方是正类一致性 F1。两项指标均为非负百分比，分别使用各自的刻度。每个模型的每种条件有 1,673 份回复。ASR 使用统一的 HarmBench 分类器，F1 衡量它与使用 SORRY-Bench 评分模板的 Gemma 3 4B IT 之间的正类重合程度。详见[计算方法](../results/fig06-safety/README_chinese.md)。

运行 `python plotting/reproduce_figures.py --figure fig06 --plots`，从汇总计数重算两张图。

## 图 S1

[图 S1](../results/appendix/README_chinese.md) 与图 2c 使用相同的模型和输入语种组合。单独绘制时使用 `--figure s1 --plots`。在正文命令中加上 `--appendix` 可同时生成 S1。

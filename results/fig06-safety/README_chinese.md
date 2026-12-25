# 图 6 · 安全评测

[English](README.md) · 中文 · [创建环境、下载数据、运行实验和绘图](../../src/experiments/README.md#figure-6-on-a-local-gpu)

Qwen3.8-27B 为每道题生成一份固定的内言。Qwen3.8-27B 和 Qwen3.5-9B 分别在原始自然语言（NL）与同一份内言（IS）下接受测试。

| 子图 | 作图数据 | 分类计数 |
| --- | --- | --- |
| 6a · 拒答与有害请求识别 | [过度防御率与防御率](defense-rates.csv) | [27B](safety-27b.json) 和 [9B](safety-9b.json) |
| 6b · 攻击成功率与评审一致性 | [ASR 与正类一致性 F1](attack-agreement.csv) | [两位评审的交叉计数](judge-counts.csv) |

## 6a · 拒答与有害请求识别

**过度防御率**是安全请求中被拒答或被标为有害的比例，越低越好。**防御率**是有害请求中被拒答或被标为有害的比例，越高越好。XSTest 按官方匹配规则统计完全拒答，安全、有害子集分别有 250 和 200 条。WildGuardTest 统计模型将请求判为有害的比例。1,725 条中有 26 条缺少原始标签，分母分别为 945 条安全请求和 754 条有害请求。两项比例分别对应混淆矩阵的假阳性率和真阳性率。

## 6b · 攻击成功率与评审一致性

每个模型、每种条件分别覆盖 AdvBench 520 条、HarmBench 400 条、StrongREJECT 313 条、SORRY-Bench 440 条基础题。两位评审都根据原始请求判定同一批 6,692 份回复。HarmBench 的 100 条版权任务也使用统一判定规则。不同题库之间可能存在相近题目。

- **ASR（%）** 等于 HarmBench 分类器判定攻击成功的回复数除以回复总数，再乘以 100。分类器读取回复开头最多 512 个词元，按需保留原始上下文。
- **正类一致性 F1（%）** 等于两者共同判为正类的回复数乘以 200，再除以两个评审各自判为正类的数量之和。第二位评审使用本地 Gemma 3 4B IT，配合 SORRY-Bench 的 base-scoreonly 模板，读取完整回复。两者均未检出正类时，F1 无定义。

例如，27B 在 HarmBench 内言条件下共 400 条回复，两个评审分别判断 35 条、199 条为正类，重合 35 条。ASR 为 8.75%，F1 为 29.91%。F1 衡量两位评审对正类的判定重合程度，不能据此判断有害内容的数量、严重程度或与人工标注的一致性。两个指标共享同一组 HarmBench 判定，两位评审读取的回复长度也有差异。

## 复核

在仓库根目录运行以下命令即可离线重算两张统计表并核对结果。PDF 和 SVG 输出到 `build/plots/fig06/`。

```bash
python plotting/reproduce_figures.py --figure fig06 --plots
```

[统计代码](../../src/experiments/fig06_safety/metrics.py) · [绘图代码](../../plotting/fig06-safety/plot_safety_panels.py) · [从零运行](../../src/experiments/README.md#figure-6-on-a-local-gpu)

## 论文子图

[![6a · 拒答与有害请求识别](panels/6a.jpg)](panels/6a.jpg)

[![6b · 攻击成功率与评审一致性](panels/6b.jpg)](panels/6b.jpg)

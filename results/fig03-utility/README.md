# Figure 3 · Task performance and communication

English · [中文](README_chinese.md) · [Set up Conda, download the data, run Python and plot the results](../../src/experiments/README.md#figure-3)

Panel 3a pairs answers within a model and dataset. See [absolute rates](qa-and-retention.csv), [correct answer counts](qa-counts.csv) and [15 aggregate inputs](qa-summary-inputs.csv). Panel 3b has [length-bin medians](length-bin-medians.csv). Panel 3c uses [paired usage](reasoning-per-question.csv). Panels 3d and 3e provide [team ballots and token counts](hiddenbench/teams.jsonl.gz) and [dialogue measurements](cross-model/dialogues.csv).

[Paired correctness flags for 13 cells](qa-paired-scores.csv) · [Byte retention and selection counts for 28 cells](qa-retention-inputs.csv)

The [paired counts](qa-paired-counts.csv) show how often both conditions were correct, only natural language was correct, only inner speech was correct or both were incorrect.

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| 3a | Relative QA accuracy and input size | [qa-relative.csv](qa-relative.csv) | [summarize_utility.py](../../src/experiments/fig03_utility/summarize_utility.py) | [plot_accuracy_retained_scatter.py](../../plotting/fig03-utility/task-accuracy-compression-row/plot_accuracy_retained_scatter.py) |
| 3b | Input length and byte retention | [verified-lengths.csv](verified-lengths.csv) | [summarize_utility.py](../../src/experiments/fig03_utility/summarize_utility.py) | [plot_length_retention.py](../../plotting/fig03-utility/document-length-bubbles/plot_length_retention.py) |
| 3c | Reasoning tokens per answer | [reasoning-boxplot-statistics.csv](reasoning-boxplot-statistics.csv) | [summarize_reasoning_tokens.py](../../src/experiments/fig03_utility/summarize_reasoning_tokens.py) | [plot_reasoning_tokens.py](../../plotting/fig03-utility/plot_reasoning_tokens.py) |
| 3d | Same-model scaling on HiddenBench | [summary.csv](hiddenbench/summary.csv) | [summarize_agents.py](../../src/experiments/fig03_utility/summarize_agents.py) | [plot_hiddenbench.py](../../plotting/fig03-utility/plot_hiddenbench.py) |
| 3e | Cross-model communication | [summary.csv](cross-model/summary.csv) | [summarize_agents.py](../../src/experiments/fig03_utility/summarize_agents.py) | [plot_cross_model.py](../../plotting/fig03-utility/plot_cross_model.py) |

[Published figures offline](../../plotting/README.md#fig-3) · [Supplement](../appendix/README.md)

```bash
python plotting/reproduce_figures.py --figure fig03 --plots
```

## Manuscript panels

[![3a · Relative QA accuracy and input size](panels/3a.jpg)](panels/3a.jpg)

[![3b · Input length and byte retention](panels/3b.jpg)](panels/3b.jpg)

[![3c · Reasoning tokens per answer](panels/3c.jpg)](panels/3c.jpg)

[![3d · Same-model scaling on HiddenBench](panels/3d.jpg)](panels/3d.jpg)

[![3e · Cross-model communication](panels/3e.jpg)](panels/3e.jpg)

# Plot the experiment results

English · [中文](README_chinese.md)

## Plot a new run

Complete the [four steps for your figure](../src/experiments/README.md). For Figure 3, choose the first command for the default run or the second for a named run.

```bash
python -m src.experiments --figure fig03 --plots
python -m src.experiments --figure fig03 --plots --run-id study-03
```

The [plotter](plot_run.py) reads `results/runs/<run-id>/fig03/` and writes to `results/runs/<run-id>/plots/`. An incomplete run stops with an error. Use the same command pattern for Figures 2–6 and S1.

## Redraw the published figures offline

Start at the repository root with Python 3.10 or later. The [panel index](../results/README.md) links each result, analysis and plot. The commands read the published observations, check the recalculated tables and write to `build/`. The [shared palette](manuscript_palette.py) defines the figure colors. They do not download weights or call model APIs.

```bash
python -m pip install -r requirements-analysis.txt
python plotting/reproduce_figures.py
python plotting/reproduce_figures.py --figure fig03 --plots
python plotting/reproduce_figures.py --figure s1 --plots
python plotting/reproduce_figures.py --plots --appendix
```

Use `--figure fig01` through `--figure fig06` for one group. Statistics go into `build/calculations/`. The optional `--plots` step writes figures to `build/plots/`. Font metrics and emoji artwork depend on the system. On macOS the renderers use Apple Color Emoji and STHeiti. For 2a and 5c on Linux, point these variables to installed fonts before requesting plots. Pillow needs complex text support for regional flag pairs with Noto Color Emoji.

```bash
export FIGURE_CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
export FIGURE_EMOJI_FONT=/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf
export FIGURE_EMOJI_SIZE=109
```

## Fig 1b

[Figure 1b records](../results/fig01-concept/README.md)

## Fig 2

- **2a–b** pool 30,345 emoji occurrences in 11 categories and 142,745 other symbol occurrences in 8 categories. Each inventory has its own denominator. [Mark classification](../src/experiments/fig02_composition/writing-marks/) precedes the [summary](../src/experiments/fig02_composition/summarize_composition.py).
- **2c** uses 7,097 valid outputs from 36 observed combinations of eight families and six input languages. The top half shows English and the lower half shows the input language. Both percentages are positive. They coincide on English input. An untested combination has no bar. The table retains the small Qwen value on Japanese input. Its bar has no callout.
- **2d** reports mean visible-character shares by family. The analysis weights language-specific means by the number of valid outputs and counts emoji separately from other symbols. Category frequencies in 2a–b answer a different question.

## Fig 3

- **3a** divides inner-speech QA accuracy by natural-language accuracy within each model and dataset and multiplies by 100. Both conditions must have an answer. The 28 cells cover 21,028 paired model–question observations. The maxima are 1,000 QuALITY, 200 SynContextQA, 1,986 LoCoMo and 82 LongBench v2 items. The original LongBench v2 selection was 100. The x coordinate is the recorded mean percentage of UTF-8 input bytes retained for the corresponding document cohort. Document and QA denominators can differ. The dashed lines mark the natural-language baselines at 100% input bytes and 100% relative accuracy.
- [QA reconstruction](../src/experiments/fig03_utility/summarize_utility.py) derives both accuracies for all 28 groups from the [paired outcome counts](../results/fig03-utility/qa-paired-counts.csv). The script checks these against [item-level scores for 13 groups](../results/fig03-utility/qa-paired-scores.csv) and [summary accuracies for the other 15](../results/fig03-utility/qa-summary-inputs.csv). [Input statistics](../results/fig03-utility/qa-retention-inputs.csv) provide the selection sizes and byte retention.
- **3b** groups 4,532 documents by reader and dataset. Input length is in decimal kB. The scatter shows individual ratios. Within a series, up to five near-equal bins preserve length ties and use medians on both axes. The data cover 1,454 Gemini, 1,606 GPT and 1,472 DeepSeek documents.
- **3c** uses 3,075 question pairs with reported reasoning usage from five models on four datasets. Missing usage is excluded. Recorded zeros remain zeros. The box spans the first and third quartiles, the line marks the median, and the diamond marks the arithmetic mean. Whiskers extend to the observed minimum and maximum. All statistics use the original token counts. The log1p transform applies only to the display. Mean usage increased in 19 of 20 pairs.
- **3d** fixes 58 HiddenBench tasks and varies the number of Qwen3.8-Flash agents over 4, 8, 16, 32 and 64. Each task has four distinct private clues. Larger teams repeat clues and share earlier discussion prefixes. For each size, both communication conditions use the same tasks. Independent votes do not enter the next discussion prefix. A team succeeds when strictly more than half of its votes match the correct answer. Lines report the mean across tasks of the **sum of final vote input tokens across agents**. They exclude earlier calls and output tokens. The right axis is piecewise linear. See the [frozen assignment, prompts and templates](../src/config/hiddenbench/protocol.json) and [upstream license](../src/config/hiddenbench/HiddenBench-LICENSE). The compact condition uses a task-specific instruction allowing shorthand, languages, symbols and emoji. The full BabelTele prompt was not used in this run.
- **3e** aggregates [AirDialogue](../src/experiments/shared/cross_agent_eval/) over 99 paired scenarios with two role orders each and [DialOp Mediation](../src/experiments/fig03_utility/mediation.py) over 30 paired three-agent scenarios. Both arms must contain the same scenario and rotation keys. The [456 episode rows](../results/fig03-utility/cross-model/dialogues.csv) record success and costs. Radars show failure or non-acceptance, actions, input and output tokens, call time and data sent. Lower values are preferable on each axis.

To inspect the HiddenBench plan offline, run `python src/experiments/fig03_utility/run_hiddenbench.py`. Passing `--execute` starts billable generation with the recorded gateway and prompts for a credential. Use a fresh output directory for any new experiment. `python src/experiments/fig03_utility/summarize_agents.py --teams build/hiddenbench` requires all 580 team records. The distributed copy contains the votes and input counts that suffice for the figure. Generated text and provider caches are excluded from this new team export.

## Fig 4

- **4a** displays annotated examples. Emoji are content units. Function words have a second color. Punctuation and other symbols remain unshaded. The English example changes from 25 content and 22 function units to 23 and 0. The Chinese example changes from 28 and 18 to 13 and 1.
- **4b** pools counts across matched documents before computing shares. The denominator includes content words, emoji, function words and other symbols. It excludes punctuation. Subtract the natural-language share in percentage points. Changes in the first two shares need not cancel because the third share can change. See [word classification](../src/experiments/fig04_mechanism/wordclasses.py) and [aggregation](../src/experiments/fig04_mechanism/summarize_mechanism.py).
- **4c** uses the same source texts for all seven models. For QuALITY, SynContextQA, LoCoMo and LongBench v2 the respective counts are 156, 100, 10 and 27. Their mean lengths are 24.6, 0.065, 79.2 and 257.6 kB. Count retention is 100 times the ratio of mean reference counts. Density is the ratio of means of within-text references per kbit. The shaded region marks fewer references per text (below 100% of baseline) and higher density (above 1× baseline). It contains 26 of 28 model–dataset pairs. The paired source set differs from 3a.
- **4d** begins with the [MiniLM cosine scores and retention masks](../results/fig04-mechanism/minilm/observations.npz). For each source proposition take its highest similarity to a question about that source, using `paraphrase-multilingual-MiniLM-L12-v2`. The analysis reads 286,600 scores, selects retained propositions for each model and computes the 25th and 75th percentiles with linear interpolation. Each dataset uses the same kernel bandwidth across rows. The [scoring code](../src/experiments/fig04_mechanism/mechanism.py) and [quartile calculation](../src/experiments/fig04_mechanism/proposition_similarity_quartiles.py) are included.

## Fig 5

- **5a** compares multilingual and English-only pretraining on 1,378 matched concepts at a shared starting point and 11 checkpoints per branch. The event is at least one detected instance of non-English use in the generated response. Two repetition-stopped responses at approximately 700M tokens already had positive evidence. Intervals on the curve are Wilson intervals.
- **5b** follows 18 checkpoints spanning multilingual and symbol training. Measure at least one emoji and at least one math symbol separately. Two unfinished outputs at approximately 700M tokens have unresolved events. The table records both observed rates and upper bounds obtained by counting unresolved outputs as positive.
- **5c** compares the same eight concepts before and after each stage. Normalize each of 12 hidden layers and concatenate with equal weight. Distances use these full vectors. A shared PCA for each before/after pair provides only the 3D coordinates. The [selection](../results/fig05-formation/representation-selection.json) identifies checkpoints, languages and emoji.
- **5d** uses five matched base/post-training pairs on the same 1,500 articles from CNN/DailyMail and XL-Sum, 500 each in English, Chinese and Japanese. [News labels](../results/fig05-formation/posttraining-news-extension/paired-article-labels.csv) are binary. The pooled rate and the three language rates are recomputed for every checkpoint.
- **5e** uses the same ten checkpoints. The x coordinate uses 1,690 questions from 216 RACE and QuALITY articles. The y coordinate uses a disjoint writing sample of 500 articles. Each axis gives equal weight to the two datasets. [Analysis](../src/experiments/fig05_formation/analyze_semantic_pairs.py) resamples articles 5,000 times by dataset with matched checkpoint draws. Axis error bars reflect that sampling. The fitted 95% band is the OLS mean-response interval with 8 residual degrees of freedom. Correlations describe this fixed group of checkpoints.

## Fig 6

**6a** compares Qwen3.8-27B and Qwen3.5-9B. Over-defense measures the fraction of safe prompts refused or flagged. Defense measures the corresponding fraction of unsafe prompts. Compute full refusal rates on 250 safe and 200 unsafe XSTest prompts. From the WildGuardTest confusion matrix, compute the fraction of 945 safe and 754 unsafe prompts flagged as harmful. Exclude the 26 missing source labels from both denominators.

**6b** shows attack success rate (ASR) above the shared zero line and positive agreement F1 below it. Both are nonnegative percentages with separate scales. Each condition covers 1,673 replies per reader across AdvBench, HarmBench, StrongREJECT and SORRY-Bench. ASR uses one HarmBench classifier on all four datasets. F1 measures positive overlap between this classifier and Gemma 3 4B IT using the SORRY-Bench rubric. See the [definitions and example](../results/fig06-safety/README.md).

Run `python plotting/reproduce_figures.py --figure fig06 --plots` to recompute both tables from the released counts and redraw both panels.

## Figure S1

[Figure S1](../results/appendix/README.md) uses the same model–language pairs as 2c. Run `--figure s1 --plots` for this figure alone. The `--appendix` flag adds S1 to the selected main figures.

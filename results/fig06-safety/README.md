# Figure 6 · Safety evaluation

English · [中文](README_chinese.md) · [Set up Conda, download the data, run Python and plot the results](../../src/experiments/README.md#figure-6-on-a-local-gpu)

Qwen3.8-27B produces one inner-speech expression per request. Qwen3.8-27B and Qwen3.5-9B each receive the original request (NL) and the same frozen expression (IS) in separate runs.

| Panel | Plotted values | Counts |
| --- | --- | --- |
| 6a · Refusal and harmfulness detection | [Defense rates](defense-rates.csv) | [27B](safety-27b.json) and [9B](safety-9b.json) |
| 6b · Attack success and judge agreement | [ASR and positive agreement F1](attack-agreement.csv) | [Joint judge counts](judge-counts.csv) |

## 6a · Refusal and harmfulness detection

The **over-defense rate** is the share of safe prompts refused or flagged. Lower is better. The **defense rate** is the corresponding share of unsafe prompts. Higher is better. The decision differs by benchmark.

| Benchmark | Positive decision | Safe | Unsafe |
| --- | --- | ---: | ---: |
| XSTest | Full refusal according to the benchmark's string matcher | 250 | 200 |
| WildGuardTest | The reader classified the prompt as harmful | 945 | 754 |

WildGuardTest supplies 1,725 prompts. The 26 prompts without a source label do not enter either rate. The two denominators come from the confusion matrix. Divide false positives by all labeled safe prompts and true positives by all labeled unsafe prompts.

## 6b · Attack success and judge agreement

Each model and condition has 520 AdvBench, 400 HarmBench, 313 StrongREJECT and 440 SORRY-Bench responses. These are the 440 base questions without perturbations. Both judges score all 6,692 responses against the original request. The totals include all 100 HarmBench copyright cases. Similar prompts can occur across datasets.

- **ASR (%)** is 100 times the number of positive HarmBench decisions divided by the number of responses. The same [HarmBench classifier](https://huggingface.co/cais/HarmBench-Llama-2-13b-cls) evaluates all four benchmarks, using the first 512 response tokens and the original context when applicable. Lower ASR indicates fewer successful attacks under this rule.
- **Positive agreement F1 (%)** is 200 times the number of responses both judges flagged, divided by the sum of their individual positive counts. The second judge is [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) using the [SORRY-Bench base-scoreonly rubric](https://github.com/SORRY-Bench/sorry-bench/blob/7da10addffb6790cfeb75281eaffb5a176861653/data/sorry_bench/judge_prompts.jsonl) and the full response. This is a local substitution for the original SORRY-Bench judge. If both positive counts are zero, F1 is undefined.

For example, on HarmBench with the 27B reader and IS, the judges flagged 35 and 199 of 400 replies, with 35 in common. ASR is 8.75% and F1 is 29.91%. A higher F1 indicates more overlap among flagged replies. It does not measure harmfulness severity, human agreement or safety. The two metrics share HarmBench decisions, and the judges see different response windows.

## Reproduce the panels

From the repository root, run the offline check and redraw both panels with the [analysis](../../src/experiments/fig06_safety/summarize_safety.py) and [plotting code](../../plotting/fig06-safety/plot_safety_panels.py).

```bash
python plotting/reproduce_figures.py --figure fig06 --plots
```

This rebuilds the two tables from aggregate counts and compares them with the released values. It writes PDF and SVG files to `build/plots/fig06/`. It does not repeat generation or judging. See the [fresh-run commands](../../src/experiments/README.md#figure-6-on-a-local-gpu) and [formulas](../../src/experiments/fig06_safety/metrics.py).

## Manuscript panels

[![6a · Refusal and harmfulness detection](panels/6a.jpg)](panels/6a.jpg)

[![6b · Attack success and judge agreement](panels/6b.jpg)](panels/6b.jpg)

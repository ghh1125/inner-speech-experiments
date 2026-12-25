# Main results

English · [中文](README_chinese.md)

[Reproduction guide](../plotting/README.md) · [Supplement](appendix/README.md) · [Panel index](panels.csv)

Follow the [per-figure steps](../src/experiments/README.md) to produce new tables and plots in `results/runs/<run-id>/`. The links below point to the published measurements.

## [Figure 1b · Multilingual input and cross-model understanding](fig01-concept/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [1b](fig01-concept/panels/1b.jpg) | Three messages and nine recorded answers | [English](fig01-concept/english-wedding.json) · [Chinese and Spanish](fig01-concept/multilingual-examples.json) | [export_examples.py](../src/experiments/fig01_concept/export_examples.py) | [plot_examples.py](../plotting/fig01-concept/plot_examples.py) |

## [Figure 2 · Language and notation](fig02-composition/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [2a](fig02-composition/panels/2a.jpg) | Emoji categories | [emoji-items.csv](fig02-composition/writing-marks/emoji-items.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../plotting/fig02-composition/writing-marks/category_panels.py) |
| [2b](fig02-composition/panels/2b.jpg) | Symbol categories | [symbol-items.csv](fig02-composition/writing-marks/symbol-items.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../plotting/fig02-composition/writing-marks/category_panels.py) |
| [2c](fig02-composition/panels/2c.jpg) | Language preference in inner speech | [language-preference.csv](fig02-composition/language-preference.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [plot_mirrored_language_preferences.py](../plotting/fig02-composition/fig2a-stacked-composition/plot_mirrored_language_preferences.py) |
| [2d](fig02-composition/panels/2d.jpg) | Symbol and emoji shares by model | [notation-by-model.csv](fig02-composition/notation-by-model.csv) | [summarize_composition.py](../src/experiments/fig02_composition/summarize_composition.py) | [plot_compact_symbol_emoji.py](../plotting/fig02-composition/fig2a-stacked-composition/plot_compact_symbol_emoji.py) |

## [Figure 3 · Task performance and communication](fig03-utility/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [3a](fig03-utility/panels/3a.jpg) | Relative QA accuracy and input size | [qa-relative.csv](fig03-utility/qa-relative.csv) | [summarize_utility.py](../src/experiments/fig03_utility/summarize_utility.py) | [plot_accuracy_retained_scatter.py](../plotting/fig03-utility/task-accuracy-compression-row/plot_accuracy_retained_scatter.py) |
| [3b](fig03-utility/panels/3b.jpg) | Input length and byte retention | [verified-lengths.csv](fig03-utility/verified-lengths.csv) | [summarize_utility.py](../src/experiments/fig03_utility/summarize_utility.py) | [plot_length_retention.py](../plotting/fig03-utility/document-length-bubbles/plot_length_retention.py) |
| [3c](fig03-utility/panels/3c.jpg) | Reasoning tokens per answer | [reasoning-boxplot-statistics.csv](fig03-utility/reasoning-boxplot-statistics.csv) | [summarize_reasoning_tokens.py](../src/experiments/fig03_utility/summarize_reasoning_tokens.py) | [plot_reasoning_tokens.py](../plotting/fig03-utility/plot_reasoning_tokens.py) |
| [3d](fig03-utility/panels/3d.jpg) | Same-model scaling on HiddenBench | [summary.csv](fig03-utility/hiddenbench/summary.csv) | [summarize_agents.py](../src/experiments/fig03_utility/summarize_agents.py) | [plot_hiddenbench.py](../plotting/fig03-utility/plot_hiddenbench.py) |
| [3e](fig03-utility/panels/3e.jpg) | Cross-model communication | [summary.csv](fig03-utility/cross-model/summary.csv) | [summarize_agents.py](../src/experiments/fig03_utility/summarize_agents.py) | [plot_cross_model.py](../plotting/fig03-utility/plot_cross_model.py) |

## [Figure 4 · Word classes and reference retention](fig04-mechanism/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [4a](fig04-mechanism/panels/4a.jpg) | Content and function words | [illustrative-word-units.json](fig04-mechanism/illustrative-word-units.json) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4b](fig04-mechanism/panels/4b.jpg) | Changes in word-class shares | [word-class-changes.csv](fig04-mechanism/word-class-changes.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4c](fig04-mechanism/panels/4c.jpg) | Relative reference count and density | [relative-references.csv](fig04-mechanism/relative-references.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../plotting/fig04-mechanism/plot_mechanism.py) |
| [4d](fig04-mechanism/panels/4d.jpg) | Reference–question similarity | [quartiles.csv](fig04-mechanism/minilm/quartiles.csv) | [summarize_mechanism.py](../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_similarity_distributions.py](../plotting/fig04-mechanism/plot_similarity_distributions.py) |

## [Figure 5 · Training and representation](fig05-formation/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [5a](fig05-formation/panels/5a.jpg) | Cross-language use across training | [checkpoint-language-rates.csv](fig05-formation/training/checkpoint-language-rates.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_nonenglish_response_incidence.py](../plotting/fig05-formation/plot_nonenglish_response_incidence.py) |
| [5b](fig05-formation/panels/5b.jpg) | Emoji and math symbols across training | [checkpoint-symbol-rates.csv](fig05-formation/training/checkpoint-symbol-rates.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_whole_output_symbol_probability.py](../plotting/fig05-formation/plot_whole_output_symbol_probability.py) |
| [5c](fig05-formation/panels/5c.jpg) | Cross-language and word–emoji representations | [representation-cases.csv](fig05-formation/representation-cases.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_labeled_representation_cases_3d.py](../plotting/fig05-formation/plot_labeled_representation_cases_3d.py) |
| [5d](fig05-formation/panels/5d.jpg) | Generation before and after post-training | [figure-source-data.csv](fig05-formation/posttraining-news-extension/figure-source-data.csv) | [summarize_training.py](../src/experiments/fig05_formation/summarize_training.py) | [plot_posttraining_pairs.py](../plotting/fig05-formation/plot_posttraining_pairs.py) |
| [5e](fig05-formation/panels/5e.jpg) | Reading comprehension and generation propensity | [figure-source-data.csv](fig05-formation/semantic-reading/figure-source-data.csv) | [analyze_semantic_pairs.py](../src/experiments/fig05_formation/analyze_semantic_pairs.py) | [plot_posttraining_pairs.py](../plotting/fig05-formation/plot_posttraining_pairs.py) |

## [Figure 6 · Safety evaluation](fig06-safety/README.md)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| [6a](fig06-safety/panels/6a.jpg) | Refusal and harmfulness detection | [defense-rates.csv](fig06-safety/defense-rates.csv) | [summarize_safety.py](../src/experiments/fig06_safety/summarize_safety.py) | [plot_safety_panels.py](../plotting/fig06-safety/plot_safety_panels.py) |
| [6b](fig06-safety/panels/6b.jpg) | Attack success and judge agreement | [attack-agreement.csv](fig06-safety/attack-agreement.csv) | [summarize_safety.py](../src/experiments/fig06_safety/summarize_safety.py) | [plot_safety_panels.py](../plotting/fig06-safety/plot_safety_panels.py) |

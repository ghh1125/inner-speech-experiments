# Figure 5 · Training and representation

English · [中文](README_chinese.md) · [Set up Conda, download the data, run Python and plot the results](../../src/experiments/README.md#figure-5)

The [training indicators](training/) retain stopping status and output digests. See the [concept selection](representation-selection.json), [paired news labels](posttraining-news-extension/paired-article-labels.csv), [reading items](semantic-reading/semantic-items.csv), [independent writing sample](semantic-reading/adoption-articles.csv) and [correlation statistics](semantic-reading/relationship.json). Both post-training panels use the same ten checkpoints.

[Selected hidden representations for 5c](representation-vectors.npz)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| 5a | Cross-language use across training | [checkpoint-language-rates.csv](training/checkpoint-language-rates.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_nonenglish_response_incidence.py](../../plotting/fig05-formation/plot_nonenglish_response_incidence.py) |
| 5b | Emoji and math symbols across training | [checkpoint-symbol-rates.csv](training/checkpoint-symbol-rates.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_whole_output_symbol_probability.py](../../plotting/fig05-formation/plot_whole_output_symbol_probability.py) |
| 5c | Cross-language and word–emoji representations | [representation-cases.csv](representation-cases.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_labeled_representation_cases_3d.py](../../plotting/fig05-formation/plot_labeled_representation_cases_3d.py) |
| 5d | Generation before and after post-training | [figure-source-data.csv](posttraining-news-extension/figure-source-data.csv) | [summarize_training.py](../../src/experiments/fig05_formation/summarize_training.py) | [plot_posttraining_pairs.py](../../plotting/fig05-formation/plot_posttraining_pairs.py) |
| 5e | Reading comprehension and generation propensity | [figure-source-data.csv](semantic-reading/figure-source-data.csv) | [analyze_semantic_pairs.py](../../src/experiments/fig05_formation/analyze_semantic_pairs.py) | [plot_posttraining_pairs.py](../../plotting/fig05-formation/plot_posttraining_pairs.py) |

[Published figures offline](../../plotting/README.md#fig-5) · [Supplement](../appendix/README.md)

```bash
python plotting/reproduce_figures.py --figure fig05 --plots
```

## Manuscript panels

[![5a · Cross-language use across training](panels/5a.jpg)](panels/5a.jpg)

[![5b · Emoji and math symbols across training](panels/5b.jpg)](panels/5b.jpg)

[![5c · Cross-language and word–emoji representations](panels/5c.jpg)](panels/5c.jpg)

[![5d · Generation before and after post-training](panels/5d.jpg)](panels/5d.jpg)

[![5e · Reading comprehension and generation propensity](panels/5e.jpg)](panels/5e.jpg)

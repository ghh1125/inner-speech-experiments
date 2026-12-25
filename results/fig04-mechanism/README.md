# Figure 4 · Word classes and reference retention

English · [中文](README_chinese.md) · [Set up Conda, download the data, run Python and plot the results](../../src/experiments/README.md#figure-4)

Panel 4a is an authored illustration of the annotation scheme. Its counts are excluded from the measurements in panels 4b–d.

The [example counts](examples.csv) are separate from the [per-document measurements](word-class-per-document.csv). See [source lengths](source-lengths.csv), [reference counts](reference-counts-by-text.csv) and [source-level MiniLM scores](minilm/source-scores.csv.gz). Panel 4d includes the natural-language reference and all seven readers for each dataset.

[Text sizes, retention flags and MiniLM similarity scores for 4c–d](minilm/observations.npz)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| 4a | Content and function words | [illustrative-word-units.json](illustrative-word-units.json) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4b | Changes in word-class shares | [word-class-changes.csv](word-class-changes.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4c | Relative reference count and density | [relative-references.csv](relative-references.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_mechanism.py](../../plotting/fig04-mechanism/plot_mechanism.py) |
| 4d | Reference–question similarity | [quartiles.csv](minilm/quartiles.csv) | [summarize_mechanism.py](../../src/experiments/fig04_mechanism/summarize_mechanism.py) | [plot_similarity_distributions.py](../../plotting/fig04-mechanism/plot_similarity_distributions.py) |

[Published figures offline](../../plotting/README.md#fig-4) · [Supplement](../appendix/README.md)

```bash
python plotting/reproduce_figures.py --figure fig04 --plots
```

## Manuscript panels

[![4a · Content and function words](panels/4a.jpg)](panels/4a.jpg)

[![4b · Changes in word-class shares](panels/4b.jpg)](panels/4b.jpg)

[![4c · Relative reference count and density](panels/4c.jpg)](panels/4c.jpg)

[![4d · Reference–question similarity](panels/4d.jpg)](panels/4d.jpg)

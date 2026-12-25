# Figure 2 · Language and notation

English · [中文](README_chinese.md)

See [pooled shares](writing-marks/category-shares.csv) for both inventories. Panels 2c and 2d cover 7,097 outputs across 36 observed model–language combinations. Empty combinations are absent. Both halves of 2c are positive percentages. The Japanese-input Qwen value is about 0.006%.

[Mean character shares and byte retention for all 36 model–language pairs](character-profiles.csv)

| Panel | Experiment | Data | Analysis | Plot |
| --- | --- | --- | --- | --- |
| 2a | Emoji categories | [emoji-items.csv](writing-marks/emoji-items.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../../plotting/fig02-composition/writing-marks/category_panels.py) |
| 2b | Symbol categories | [symbol-items.csv](writing-marks/symbol-items.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [category_panels.py](../../plotting/fig02-composition/writing-marks/category_panels.py) |
| 2c | Language preference in inner speech | [language-preference.csv](language-preference.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [plot_mirrored_language_preferences.py](../../plotting/fig02-composition/fig2a-stacked-composition/plot_mirrored_language_preferences.py) |
| 2d | Symbol and emoji shares by model | [notation-by-model.csv](notation-by-model.csv) | [summarize_composition.py](../../src/experiments/fig02_composition/summarize_composition.py) | [plot_compact_symbol_emoji.py](../../plotting/fig02-composition/fig2a-stacked-composition/plot_compact_symbol_emoji.py) |

[Reproduction guide](../../plotting/README.md#fig-2) · [Supplement](../appendix/README.md)

## Reproduce Figure 2

[Create the Conda environment, download the data, run the experiment and plot the results](../../src/experiments/README.md#figure-2)

After completing the experiment, run `python -m src.experiments --figure fig02 --plots`. Open `results/runs/<run-id>/plots/` for the plots.

[Check the published figures offline](../../plotting/README.md#fig-2)

## Manuscript panels

[![2a · Emoji categories](panels/2a.jpg)](panels/2a.jpg)

[![2b · Symbol categories](panels/2b.jpg)](panels/2b.jpg)

[![2c · Language preference in inner speech](panels/2c.jpg)](panels/2c.jpg)

[![2d · Symbol and emoji shares by model](panels/2d.jpg)](panels/2d.jpg)

# Figure S1. Language and notation in inner speech

English · [中文](README_chinese.md) · [Main Figure 2](../fig02-composition/README.md)

[![Language and notation shares across six input languages and 36 model–language pairs](figure-s1.png)](figure-s1.png)

Each cell shows the mean percentage of visible characters in one category. Darker teal indicates a higher share on a common logarithmic scale. The vertical mark identifies the input language. Blank cells represent zero. Positive shares below 0.01% appear as `<0.01`.

Panels a–f cover English from CNN/DailyMail and Chinese, Japanese, Spanish, Arabic and French from XL-Sum. The 7,097 outputs match [Figure 2c](../fig02-composition/language-preference.csv). **Other languages** combines the remaining detected languages. **Bytes retained** averages the ratio of output to input UTF-8 bytes for each document. **Assigned total** excludes unclassified characters from the numerator while retaining them in the denominator.

## Reproduce this figure

From the repository root, run the following commands without model inference or API access.

```bash
python -m pip install -r requirements-analysis.txt
python plotting/reproduce_figures.py --figure s1 --plots
```

The [analysis](../../src/appendix/composition.py) checks each group's sample count and both language shares against Figure 2c. It writes `build/calculations/appendix/figure-s1.csv`. The [Matplotlib script](../../plotting/fig02-composition/plot_s1.py) exports one figure as PDF, SVG and a 600 dpi PNG in `build/plots/appendix/`.

[Data table](../fig02-composition/character-profiles.csv) · [Figure index](../panels.csv) · [Fresh runs](../../src/experiments/README.md#figure-s1)

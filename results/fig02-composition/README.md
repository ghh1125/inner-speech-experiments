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

Run these commands from the repository root. Python 3.11 is recommended. For panel 2a, use Apple Color Emoji on macOS or install Noto Color Emoji on Linux. See the [font settings](../../plotting/README.md) for other paths.

### Rebuild the published panels

```bash
python -m pip install -r requirements-analysis.txt
python -m src.experiments --figure fig02 --offline --plots
```

This recomputes the category shares, 36 language pairs and eight model summaries from the released inventories and character profiles. It checks the numbers against the published tables and renders 2a–d in `build/plots/fig02ab/`, `fig02c/` and `fig02d/`. Once the dependencies are installed, this step needs no network or API key.

### Run the experiment from public articles

Use a separate environment. The [experiment](../../src/experiments/fig02_composition/composition.py) samples English articles from CNN/DailyMail and five other languages from XL-Sum. Preparation also retrieves the Unicode emoji reference and fastText language identifier. The [BabelTele prompt](../../src/config/prompts/babeltele_default.txt) is shared across panels.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r src/experiments/fig02_composition/requirements.txt
python -m src.experiments --figure fig02 --prepare --with-weights
```

Set `EXPERIMENT_BASE_URL` (including `/v1`), `EXPERIMENT_API_KEY` and `OPENAI_API_KEY` in your shell. Check that the [model IDs](../../src/config/models.json) match your deployments. For a custom configuration, pass `--config path/to/routes.json` to the check and execution commands. The check loads local inputs and reports missing settings without contacting a provider.

```bash
python -m src.experiments --figure fig02 --check --plots
```

**The next command makes billable requests.** A complete run selects 200 articles in each of 36 model–language groups (7,200 planned generations before retries). The paper reports 7,097 valid outputs. Model access, versions and responses can change the results. To try only Qwen with one article per language, add `--model qwen --limit 1 --max-calls 6` and use a separate run ID.

```bash
python -m src.experiments --figure fig02 --execute --run-id fig2 --plots
```

Tables go to `build/reruns/fig2/fig02/` and plots to `build/reruns/fig2/plots/`. The [plotting code](../../plotting/fig02-composition/plot_run.py) checks the observed counts against the completed run. To redraw these new results without more requests, run the following command.

```bash
python -m src.experiments --figure fig02 --run-id fig2 --plots
```

## Manuscript panels

[![2a · Emoji categories](panels/2a.jpg)](panels/2a.jpg)

[![2b · Symbol categories](panels/2b.jpg)](panels/2b.jpg)

[![2c · Language preference in inner speech](panels/2c.jpg)](panels/2c.jpg)

[![2d · Symbol and emoji shares by model](panels/2d.jpg)](panels/2d.jpg)

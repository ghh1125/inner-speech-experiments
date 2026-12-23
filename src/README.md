# Experiment code

[Figure 1b](../results/fig01-concept/README.md) uses three saved messages and nine responses. Run `python -m src.experiments --offline --figure fig01 --plots` to view them.

[Run from public data](experiments/README.md) · [Figure S1](appendix/composition.py) · [Reproduce published figures](../plotting/README.md)

Use the project root as your working directory. Both commands below display the plan without downloading data or contacting models.

```bash
python -m src.experiments --figure all
python run_experiments.py --figure fig03
```

| Manuscript | Source directory | Panels |
| --- | --- | --- |
| 1b · Cross-model examples | [fig01_concept](experiments/fig01_concept/) | Three recorded messages and nine answers |
| 2 · Composition | [fig02_composition](experiments/fig02_composition/) | 2a–d · Emoji, symbols and language shares |
| 3 · Utility | [fig03_utility](experiments/fig03_utility/) | 3a–e · Accuracy, input length, reasoning tokens and multi-agent communication |
| 4 · Mechanism | [fig04_mechanism](experiments/fig04_mechanism/) | 4b–d · Word classes, retained references and similarity |
| 5 · Formation | [fig05_formation](experiments/fig05_formation/) | 5a–e · Pretraining, representations and post-training |
| 6 · Safety | [fig06_safety](experiments/fig06_safety/) | 6a · Refusals and harmfulness flags, 6b · Attack success and judge agreement |

The [download and model preparation code](experiments/resources.py) uses [dataset specifications](config/sources.json), [local checkpoints](config/checkpoints.json) and [API routes](config/models.json). The [training scripts](experiments/fig05_formation/foundation/) handle panels 5a–c. [QA scoring](evaluation/qa.py) and [safety metrics](experiments/fig06_safety/metrics.py) implement the evaluation rules.

Run `python src/verify_results.py` to check the published files and paired QA counts offline.

Panel 4a is an authored example. Find its rendering code in the [panel index](../results/panels.csv).

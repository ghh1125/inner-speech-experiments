# Experiment code

[Run experiments](experiments/README.md) · [Published results](../results/README.md) · [Plotting guide](../plotting/README.md) · [Panel index](../results/panels.csv)

## Code structure

```text
src/
├── experiments/                 # Experiment runners and analyses
│   ├── cli.py                   # Select figures, panels and run modes
│   ├── resources.py             # Download and verify datasets and weights
│   ├── core.py                  # Model requests, caching and output files
│   ├── native.py                # Local model and GPU jobs
│   ├── shared/                  # Sampling, language detection and dialogue tasks
│   ├── fig01_concept/           # 1b    Recorded cross-model exchanges
│   ├── fig02_composition/       # 2a–d  Languages, emoji and symbols
│   ├── fig03_utility/           # 3a–e  QA, compression, reasoning and agents
│   ├── fig04_mechanism/         # 4a–d  Word classes, density and similarity
│   ├── fig05_formation/         # 5a–e  Training and model representations
│   │   └── foundation/          #       Training stages and representation probes
│   └── fig06_safety/            # 6a–b  Refusals, attacks and judge agreement
├── appendix/
│   └── composition.py           # S1    Character profiles from Figure 2c
├── config/                      # Datasets, model routes and checkpoints
│   └── prompts/                 # BabelTele prompt
├── data/                        # Sample, normalize and match input records
├── generation/                  # Generate inner speech from source texts
├── evaluation/                  # Construct QA prompts and score answers
├── linguistics/                 # Parse text and extract semantic information
├── utils/                       # File formats and experiment paths
├── rerun/                       # Compatibility entry point for older commands
└── verify_results.py            # Check released files and paired QA counts
```

## Code by figure

| Panels | Main scripts | What they do |
| --- | --- | --- |
| 1b | [export_examples.py](experiments/fig01_concept/export_examples.py) | Validate three recorded messages and nine answers. |
| 2a–d | [composition.py](experiments/fig02_composition/composition.py) · [writing-marks/](experiments/fig02_composition/writing-marks/) | Measure language shares and classify emoji and symbols. |
| 3a–c | [qa.py](experiments/fig03_utility/qa.py) · [lengths.py](experiments/fig03_utility/lengths.py) | Compare QA accuracy, byte retention and reasoning tokens. |
| 3d–e | [agents.py](experiments/fig03_utility/agents.py) · [mediation.py](experiments/fig03_utility/mediation.py) | Evaluate same-model scaling and cross-model communication. |
| 4a | [summarize_mechanism.py](experiments/fig04_mechanism/summarize_mechanism.py) | Count words in the [annotated examples](../results/fig04-mechanism/illustrative-word-units.json). |
| 4b–d | [wordclasses.py](experiments/fig04_mechanism/wordclasses.py) · [mechanism.py](experiments/fig04_mechanism/mechanism.py) | Measure word-class shares, reference density and similarity to questions. |
| 5a–c | [formation.py](experiments/fig05_formation/formation.py) · [foundation/](experiments/fig05_formation/foundation/) | Train the model and compare language use, symbol use and representations across checkpoints. |
| 5d–e | [posttraining.py](experiments/fig05_formation/posttraining.py) · [analyze_semantic_pairs.py](experiments/fig05_formation/analyze_semantic_pairs.py) | Compare base and post-trained models on comprehension and inner-speech generation. |
| 6a–b | [safety.py](experiments/fig06_safety/safety.py) · [judges.py](experiments/fig06_safety/judges.py) · [metrics.py](experiments/fig06_safety/metrics.py) | Measure refusal, harmfulness detection, attack success and judge agreement. |
| S1 | [composition.py](appendix/composition.py) | Build the supplementary table from the Figure 2c character profiles. |

## Run from the repository root

See [API keys, endpoints and local weights](experiments/README.md#api-and-model-setup) and the five-step instructions for [Figure 2](experiments/README.md#figure-2), [Figure 3](experiments/README.md#figure-3), [Figure 4](experiments/README.md#figure-4), [Figure 5](experiments/README.md#figure-5), [Figure 6](experiments/README.md#figure-6-on-a-local-gpu) or [S1](experiments/README.md#figure-s1).

The runner saves measurements under `results/runs/<run-id>/`. After a run finishes, the [plotter](../plotting/plot_run.py) reads that directory and saves the figures under `plots/`. Preview any plan without downloading data or running a model.

```bash
python -m src.experiments --figure all
```

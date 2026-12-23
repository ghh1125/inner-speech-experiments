# Must the Language of Large Language Models Be Conventional Natural Language?

English · [中文](README_chinese.md)

[Reproduce the experiments](src/experiments/README.md) · [Browse the results](results/README.md) · [Redraw the figures](plotting/README.md)

## Project Structure

```text
inner-speech-experiments/
├── src/                    # Download data, train models and evaluate them
│   ├── config/             # Datasets, prompts, model routes and checkpoints
│   ├── data/               # Sampling and preprocessing
│   ├── experiments/        # Experiment and analysis code by figure
│   ├── generation/         # Inner-speech generation
│   ├── evaluation/         # QA scoring
│   └── linguistics/        # Word classes and semantic analysis
├── results/                # Published measurements and figures
│   ├── panels.csv          # Data, analysis and plotting script for each panel
│   ├── fig01-concept/      # Figure 1b cross-model exchanges
│   ├── fig02-composition/
│   ├── fig03-utility/
│   ├── fig04-mechanism/
│   ├── fig05-formation/
│   ├── fig06-safety/
│   └── appendix/           # Figure S1
└── plotting/               # Figure scripts and shared colors
    ├── README.md           # Plotting instructions
    └── reproduce_figures.py
```

## Reproduce the experiments

[Dataset downloads](src/experiments/resources.py) · [Model training](src/experiments/fig05_formation/foundation/) · [QA scoring](src/evaluation/qa.py) · [Safety evaluation](src/experiments/fig06_safety/)

Run commands from the repository root. Preview the experiment plan without downloading data or making model calls.

```bash
python -m src.experiments --figure all
```

Follow the [setup and execution guide](src/experiments/README.md#run-from-scratch) to install dependencies and configure models. Use `--prepare` to download inputs, `--check` to check prerequisites and `--execute` to run the selected experiment. Add `--train` to train the models for panels 5a–c. Full runs require GPU resources and may incur API charges.

## Results

[Figure 1b](results/fig01-concept/) · [Figure 2](results/fig02-composition/) · [Figure 3](results/fig03-utility/) · [Figure 4](results/fig04-mechanism/) · [Figure 5](results/fig05-formation/) · [Figure 6](results/fig06-safety/) · [Figure S1](results/appendix/)

The [panel index](results/panels.csv) links 21 main panels and Figure S1 to their data and code. Figure 1b uses recorded exchanges. Figure 4a is an annotated example.

## Redraw the figures

With Python 3.10 or later, rebuild the tables and plots from the published results offline.

```bash
python -m pip install -r requirements-analysis.txt
python -m src.experiments --offline --plots --appendix
```

Tables go to `build/calculations/` and figures to `build/plots/`. See the [plotting guide](plotting/README.md) for font settings and commands for individual figures.

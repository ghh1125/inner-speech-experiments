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
├── results/                # Published results and local runs
│   ├── runs/               # Fresh measurements and plots, ignored by Git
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
    ├── plot_run.py         # Plot a new run
    └── reproduce_figures.py
```

## Reproduce the experiments

[Dataset downloads](src/experiments/resources.py) · [Model training](src/experiments/fig05_formation/foundation/) · [QA scoring](src/evaluation/qa.py) · [Safety evaluation](src/experiments/fig06_safety/)

Choose a figure for the [step-by-step instructions](src/experiments/README.md#run-from-scratch). Each guide covers Conda setup, dataset downloads, Python execution and plotting.

| Commands | Experiment | Requirements |
| --- | --- | --- |
| [Figure 2](src/experiments/README.md#figure-2) | Languages, emoji and symbols | Model APIs and fastText |
| [Figure 3](src/experiments/README.md#figure-3) | QA, compression, reasoning and multi-agent communication | Model APIs and a LoCoMo judge endpoint |
| [Figure 4](src/experiments/README.md#figure-4) | Word classes, reference density and semantic similarity | Model APIs, UDPipe, Stanza and MiniLM |
| [Figure 5](src/experiments/README.md#figure-5) | Training, representations and post-training | Linux and CUDA |
| [Figure 6](src/experiments/README.md#figure-6-on-a-local-gpu) | Defense, attack success and judge agreement | Linux, CUDA and authorized datasets and weights |
| [Figure S1](src/experiments/README.md#figure-s1) | Character shares across six languages | Reuse the Figure 2c run |

### Figure 2 example

Run from the repository root after setting up the [model routes and fonts](src/experiments/README.md#run-from-scratch). **The `--execute` step makes billable requests.**

```bash
# 1. Create the environment
conda create -n inner-fig02 python=3.11 -y
conda activate inner-fig02
python -m pip install -r src/experiments/fig02_composition/requirements.txt

# 2. Download the data
python -m src.experiments --figure fig02 --prepare --with-weights

# 3. Run the experiment
python -m src.experiments --figure fig02 --check --plots
python -m src.experiments --figure fig02 --execute

# 4. Plot the new results
python -m src.experiments --figure fig02 --plots
```

New measurements go to `results/runs/<run-id>/fig02/`. The plots go to `results/runs/<run-id>/plots/`. By default, `--plots` selects the latest matching run and checks that it finished. Use `--run-id` to [choose another run](src/experiments/README.md#full-runs).

## Published results

[Figure 1b](results/fig01-concept/) · [Figure 2](results/fig02-composition/) · [Figure 3](results/fig03-utility/) · [Figure 4](results/fig04-mechanism/) · [Figure 5](results/fig05-formation/) · [Figure 6](results/fig06-safety/) · [Figure S1](results/appendix/)

[Panel index](results/panels.csv) · [Verify and redraw the published figures offline](src/experiments/README.md#published-results)

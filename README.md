# Must the Language of Large Language Models Be Conventional Natural Language?

English · [中文](README_chinese.md)

[Reproduce the experiments](src/experiments/README.md) · [Browse the results](results/README.md) · [Redraw the figures](plotting/README.md)

## Project Structure

```text
inner-speech-experiments/
├── .env.example            # API keys, endpoints and model access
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

Choose a figure for the [step-by-step instructions](src/experiments/README.md#run-from-scratch). Each guide covers Conda setup, data downloads, API or local model setup, running the experiment and plotting.

Run `--check` after setting up each figure. It checks the selected inputs, local models, API settings, hardware and plotting requirements without submitting prompts. A successful check cannot confirm remote model access. For a key-free redraw of the paper, go to [Published results](#published-results).

| Commands | Experiment | Requirements |
| --- | --- | --- |
| [Figure 2](src/experiments/README.md#figure-2) | Languages, emoji and symbols | OpenAI and compatible chat APIs, local fastText |
| [Figure 3](src/experiments/README.md#figure-3) | QA, compression, reasoning and multi-agent communication | OpenAI and compatible chat APIs, [hosted or local LoCoMo judge](src/experiments/README.md#locomo-judge-for-3a) |
| [Figure 4](src/experiments/README.md#figure-4) | Word classes, reference density and semantic similarity | OpenAI and compatible chat APIs, local UDPipe, Stanza and MiniLM |
| [Figure 5](src/experiments/README.md#figure-5) | Training, representations and post-training | Linux with CUDA and [sufficient memory and storage](src/experiments/README.md#figure-5), Hugging Face and ModelScope weights |
| [Figure 6](src/experiments/README.md#figure-6-on-a-local-gpu) | Defense, attack success and judge agreement | Local CUDA inference, gated datasets and weights |
| [Figure S1](src/experiments/README.md#figure-s1) | Character shares across six languages | Reuse Figure 2c or use the Figure 2 setup |

### Figure 2 example

Use Bash in the repository root. For a full Figure 2 run, use the [`.env.example` template](.env.example) to set three API variables in your local `.env`. Check the [model IDs](src/config/models.json) and [emoji font](src/experiments/README.md#fonts-for-2a-and-5c). **`--execute` makes billable requests.**

```bash
# 1. Create the environment
conda create -n inner-fig02 python=3.11 -y
conda activate inner-fig02
python -m pip install -r src/experiments/fig02_composition/requirements.txt

# 2. Download the data
python -m src.experiments --figure fig02 --prepare --with-weights

# 3. Configure .env and the models
test -e .env || (umask 077 && cp .env.example .env)
```

Edit `.env` and uncomment these three lines before continuing.

| Variable | Value for Figure 2 |
| --- | --- |
| `EXPERIMENT_BASE_URL` | Your OpenAI-compatible provider's HTTPS base URL ending in `/v1` |
| `EXPERIMENT_API_KEY` | The key for Gemini, DeepSeek, Qwen, GLM, MiniMax, Hunyuan and Doubao |
| `OPENAI_API_KEY` | The OpenAI key for GPT 5.6 Luna |

Step 2 downloads the fastText language identifier (`lid.176.bin`). See the [API and model guide](src/experiments/README.md#api-and-model-setup) for other figures.

```bash
source ./.env

# 4. Run the experiment
python -m src.experiments --figure fig02 --check &&
python -m src.experiments --figure fig02 --execute

# 5. Plot the new results
python -m src.experiments --figure fig02 --plots
```

New measurements go to `results/runs/<run-id>/fig02/`. The plots go to `results/runs/<run-id>/plots/`. By default, `--plots` selects the latest matching run and checks that it finished. Use `--run-id` to [choose another run](src/experiments/README.md#full-runs).

## Published results

[Figure 1b](results/fig01-concept/) · [Figure 2](results/fig02-composition/) · [Figure 3](results/fig03-utility/) · [Figure 4](results/fig04-mechanism/) · [Figure 5](results/fig05-formation/) · [Figure 6](results/fig06-safety/) · [Figure S1](results/appendix/)

[Panel index](results/panels.csv) · [Verify and redraw the published figures offline](src/experiments/README.md#published-results)

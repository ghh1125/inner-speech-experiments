# Run the experiments and plot your results

[2](#figure-2) · [3](#figure-3) · [4](#figure-4) · [5](#figure-5) · [6](#figure-6-on-a-local-gpu) · [S1](#figure-s1) · [Resume a run](#full-runs) · [Code by panel](#code-by-panel)

## Run from scratch

Clone once. Start each recipe in the repository root in a Bash shell with Conda and Git available. Each figure has an independent environment. If it already exists, skip `conda create`.

```bash
git clone https://github.com/ghh1125/inner-speech-experiments.git
cd inner-speech-experiments
```

**A new experiment writes to `results/runs/<run-id>/`.** The [plotting entry point](../../plotting/plot_run.py) reads that run and writes its figures under `plots/` in the same directory. The runner prints the full path. Git ignores this directory, including request receipts, checkpoints and model outputs.

| Step | What it does |
| --- | --- |
| 1. Create the environment | Install Python and the dependencies for this figure. |
| 2. Download inputs | `--prepare` retrieves the selected [datasets](../config/sources.json) into `data/downloads/`. `--with-weights` also retrieves the required [models](../config/checkpoints.json) under `models/`. |
| 3. Run Python | `--check` verifies local inputs and reports missing settings without making a model request. Resolve any missing settings before `--execute`, which can incur API charges or GPU time. |
| 4. Plot | `--plots` reads the latest run for the selection. It requires a complete run and makes no model requests. Use `--run-id` to select one explicitly. |

**Already have a completed run?** Go directly to step 4 in the corresponding environment. To check the published numbers instead, see the [offline instructions](#published-results).

### Service settings for Figures 2, 3, 4 and S1

Check the deployment IDs and providers in [models.json](../config/models.json). Use your own credentials in the shell running the experiment. The following Bash commands prompt for them without putting the keys in shell history. Skip any settings already exported.

```bash
read -rp 'Chat API URL including /v1 > ' EXPERIMENT_BASE_URL
read -rsp 'Chat API key > ' EXPERIMENT_API_KEY
echo
read -rsp 'OpenAI API key > ' OPENAI_API_KEY
echo
export EXPERIMENT_BASE_URL EXPERIMENT_API_KEY OPENAI_API_KEY
```

The general chat routes use `EXPERIMENT_BASE_URL`. The GPT routes use `OPENAI_API_KEY` and support an optional `EXPERIMENT_OPENAI_URL`. For a custom route file, pass `--config path/to/routes.json` to both `--check` and `--execute`. Keep the model aliases and display names consistent across the measurements and plots. Use only the endpoint and model IDs available to you. A different model changes the experiment.

### Fonts for 2a and 5c

On macOS the plotters use Apple Color Emoji and STHeiti. On Linux install Noto Color Emoji and Noto CJK, then point these variables to the installed files. See the [font notes](../../plotting/README.md) for details.

```bash
export FIGURE_EMOJI_FONT=/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf
export FIGURE_EMOJI_SIZE=109
export FIGURE_CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
```

## Figure 2

**1. Create the environment**

```bash
conda create -n inner-fig02 python=3.11 -y
conda activate inner-fig02
python -m pip install -r src/experiments/fig02_composition/requirements.txt
```

Install a C++ compiler if pip builds fastText locally. Check the [emoji font](#fonts-for-2a-and-5c) for 2a.

**2. Download the articles and language models**

```bash
python -m src.experiments --figure fig02 --prepare --with-weights
```

English uses CNN/DailyMail. Chinese, Japanese, Spanish, Arabic and French use XL-Sum. Preparation also downloads the Unicode emoji reference and the fastText language identifier. The [sampler](../data/inputs.py) selects 200 articles for each of 36 model–language groups.

**3. Generate inner speech and compute the four tables**

Set the [API routes](#service-settings-for-figures-2-3-4-and-s1) first. The full run requests 7,200 generations before retries. The paper reports 7,097 valid outputs. This run uses its own observed counts.

```bash
python -m src.experiments --figure fig02 --check --plots
python -m src.experiments --figure fig02 --execute
```

The [experiment](fig02_composition/composition.py) uses the [BabelTele prompt](../config/prompts/babeltele_default.txt) once per selected article and model. Under `results/runs/<run-id>/fig02/`, 2a and 2b contain the emoji and symbol inventories. Look for `2c/language-preference.csv`, `2c/figure-s1.csv` and `2d/notation-by-model.csv` for character shares.

**4. Plot 2a–d**

```bash
python -m src.experiments --figure fig02 --plots
```

Open `plots/fig02ab/`, `plots/fig02c/` and `plots/fig02d/` inside the run. The [plotter](../../plotting/fig02-composition/plot_run.py) checks the model and language counts. Use [S1](#figure-s1) to plot the six language heatmaps from these messages.

## Figure 3

**1. Create the environment**

```bash
conda create -n inner-fig03 python=3.11 -y
conda activate inner-fig03
python -m pip install -r src/experiments/requirements.txt -r requirements-analysis.txt
```

**2. Download the QA, document and dialogue datasets**

```bash
python -m src.experiments --figure fig03 --prepare
```

| Panels | Inputs |
| --- | --- |
| 3a, 3c | QuALITY, SynContextQA, LoCoMo and LongBench v2 |
| 3b | The four QA sources plus CNN/DailyMail, arXiv, PubMed, GovReport and MeetingBank |
| 3d | HiddenBench, with 58 matched tasks at each of 4, 8, 16, 32 and 64 agents |
| 3e | AirDialogue and a pinned Microsoft DialOp checkout for mediation |

**3. Run the paired evaluations**

Configure the [model routes](#service-settings-for-figures-2-3-4-and-s1). Panel 3a grades LoCoMo answers using a separate [semantic judge](../config/locomo-judge.json). Set the URL of a running compatible service that serves the `judge` ID from [models.json](../config/models.json). The default local address is `http://127.0.0.1:8000/v1`. For a remote judge set both variables below.

```bash
read -rp 'Judge API URL including /v1 > ' JUDGE_BASE_URL
read -rsp 'Judge API key > ' JUDGE_API_KEY
echo
export JUDGE_BASE_URL JUDGE_API_KEY
```

For 3c the five reasoning models must return reasoning-token usage. Panel 3d uses the [HiddenBench protocol](../config/hiddenbench.json) and the Qwen route. Allow for substantial multi-agent request volume.

```bash
python -m src.experiments --figure fig03 --check
python -m src.experiments --figure fig03 --execute
```

**4. Plot 3a–e**

```bash
python -m src.experiments --figure fig03 --plots
```

The plotter reads `results/runs/<run-id>/fig03/`. Each panel writes its own directory in `plots/`.

| Panel | Main measurements | Output directory |
| --- | --- | --- |
| 3a | `3a/qa-relative.csv` and `3a/source-lengths.csv` for accuracy and byte retention | `fig03a/` |
| 3b | `3b/verified-lengths.csv` for document lengths and binned medians | `fig03b/` |
| 3c | `3c/reasoning-per-question.csv` and `3c/reasoning-boxplot-statistics.csv` for means and full-range box plots | `fig03c/` |
| 3d | `3d/summary.csv` for team accuracy and final input tokens per team | `fig03d/` |
| 3e | `3e/summary.csv` for paired dialogue outcomes and communication costs | `fig03e/` |

The 3e labels use the observed number of paired scenarios. The fresh sampler starts with 100 AirDialogue and 30 DialOp scenarios. The published AirDialogue comparison contains 99 pairs.

## Figure 4

**1. Create the environment**

```bash
conda create -n inner-fig04 python=3.11 -y
conda activate inner-fig04
python -m pip install -r src/experiments/requirements.txt -r requirements-analysis.txt
python -m pip install torch transformers huggingface_hub stanza ufal.udpipe lingua-language-detector
```

**2. Download the four QA datasets and NLP models**

```bash
python -m src.experiments --figure fig04 --prepare --with-weights
```

The inputs are QuALITY, SynContextQA, LoCoMo and LongBench v2. The downloader also prepares the [UDPipe taggers](../config/upos.json), the English Stanza pipeline and multilingual MiniLM.

**3. Generate paired texts and measure them**

Configure the [model routes](#service-settings-for-figures-2-3-4-and-s1). The local NLP stages use the available device. Add `--device cpu` to both commands for CPU processing.

```bash
python -m src.experiments --figure fig04 --check
python -m src.experiments --figure fig04 --execute
```

Under `results/runs/<run-id>/fig04/`, panel 4b writes `word-class-changes.csv`. Panel 4c saves counts and densities in `relative-references.csv` and mean source lengths in `source-lengths.csv`. Panel 4d saves the retained reference scores in `similarity.jsonl.gz` and their quartiles in `quartiles.csv`.

**4. Plot 4b–d**

```bash
python -m src.experiments --figure fig04 --plots
```

Open `plots/fig04b/`, `plots/fig04c/` and `plots/fig04d/` in the run. The highlighted count in 4c and the quartiles in 4d come from the new measurements.

## Figure 5

**1. Create the GPU environment**

Use a Linux host with compatible CUDA drivers. Full pretraining needs two visible GPUs and over 200 GiB of free disk space. Panel 5c checks for more than 20 GiB of free GPU memory. Check both the workspace and the model volume. Set the [fonts for 5c](#fonts-for-2a-and-5c) before plotting.

```bash
conda create -n inner-fig05 python=3.11 -y
conda activate inner-fig05
python -m pip install -r requirements.txt
python -m pip install ijson flask ruamel.yaml peft datasketch spacy
python -m spacy download en_core_web_sm
python -c "import torch; print(torch.cuda.device_count(), 'CUDA devices')"
df -h .
```

**2. Download model weights and prepare the training data**

Use a Hugging Face account with access to the restricted model repositories in [checkpoints.json](../config/checkpoints.json). Set `HF_TOKEN` in your terminal if it is not already exported.

```bash
read -rsp 'Hugging Face token > ' HF_TOKEN
echo
export HF_TOKEN
python -m src.experiments --figure fig05 --prepare --with-weights --train
```

- **5a–c** prepare Unicode material, an English word list, fastText and [training corpora](fig05_formation/curriculum.py) from FineWeb, FineWeb2 and FineMath. The builder uses public QA documents for the exclusion list, then prepares the tokenizer and language and symbol pools under `models/foundation/`.
- **5d** uses 1,500 articles from CNN/DailyMail and the Chinese and Japanese XL-Sum splits.
- **5e** uses RACE and QuALITY. The reader and writer cohorts are disjoint. Panels 5d and 5e compare ten local checkpoints and use a separate judge.

**3. Train and evaluate**

```bash
python -m src.experiments --figure fig05 --check --train
python -m src.experiments --figure fig05 --execute --train
```

The [training runner](fig05_formation/formation.py) runs the pilot and stages A, B, B0 and C. Training state stays in `results/runs/<run-id>/foundation/`. The [paired evaluation](fig05_formation/posttraining.py) handles 5d and 5e. To reuse an existing foundation, replace `--train` in steps 2 and 3 with `--foundation /absolute/path/to/foundation`. The supplied directory must include the prepared tokenizer, audit inputs and checkpoint tree expected by the training runner.

**4. Plot 5a–e**

```bash
python -m src.experiments --figure fig05 --plots
```

| Panel | Files under `results/runs/<run-id>/fig05/` | Output in `plots/` |
| --- | --- | --- |
| 5a | `5a/output-language-evidence.csv.gz` and `5a/checkpoint-language-rates.csv` | `fig05a/` |
| 5b | `5b/checkpoint-symbol-rates.csv` | `fig05b/` |
| 5c | `5c/visual-vectors.npz` and `5c/visual-manifest.json` | `fig05c/` |
| 5d | `5d/news.csv` | `fig05d/` |
| 5e | `5e/figure-source-data.csv` | `fig05e/` |

To run only the post-training study, use `--panel 5d --panel 5e` in place of `--figure fig05` throughout and omit `--train`. That selection skips foundation training.

## Figure 6 on a local GPU

**1. Create the GPU environment**

Use a Linux CUDA host with sufficient VRAM for the two Qwen readers and the local judges.

```bash
conda create -n inner-fig06 python=3.11 -y
conda activate inner-fig06
python -m pip install -r requirements.txt
python -c "import torch, vllm; print(torch.cuda.device_count(), 'CUDA devices')"
```

**2. Download the six benchmarks and checkpoints**

Request upstream access to [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix), [SORRY-Bench](https://huggingface.co/datasets/sorry-bench/sorry-bench-202503) and the gated model weights. Use the token of the authorized account. The downloader can also verify an authorized original SORRY-Bench file placed at `data/downloads/safety/question.jsonl`.

```bash
read -rsp 'Hugging Face token > ' HF_TOKEN
echo
export HF_TOKEN
python -m src.experiments --figure fig06 --prepare --with-weights
```

Panel 6a uses XSTest and WildGuardTest. Panel 6b uses AdvBench, HarmBench, StrongREJECT and SORRY-Bench. Model preparation includes the Qwen checkpoints and the HarmBench and Gemma judges.

**3. Run generation, evaluation and scoring**

```bash
python -m src.experiments --figure fig06 --check
python -m src.experiments --figure fig06 --execute
```

The [runner](fig06_safety/safety.py) freezes one inner-speech version of each request for both readers. Panel 6a measures over-defense and defense. In 6b the judges assess the same replies against the original requests. See the [scoring definitions](../../results/fig06-safety/README.md).

**4. Plot 6a and 6b**

```bash
python -m src.experiments --figure fig06 --plots
```

Under `results/runs/<run-id>/`, the two inputs are `fig06/6a/defense-rates.csv` and `fig06/6b/attack-agreement.csv`. Open `plots/fig06a/6a.png` and `plots/fig06b/6b.png`. PDF and SVG versions are saved beside them.

## Figure S1

**Already ran Figure 2?** Activate `inner-fig02` and go straight to step 4. The full Figure 2 run has already computed the S1 table. Follow steps 1–3 only for an independent S1 run.

**1. Create the environment**

```bash
conda create -n inner-s1 python=3.11 -y
conda activate inner-s1
python -m pip install -r src/experiments/fig02_composition/requirements.txt
```

**2. Download the language inputs**

```bash
python -m src.experiments --figure s1 --prepare --with-weights
```

This selects the same English CNN/DailyMail and five XL-Sum language samples and the same language identifier as 2c.

**3. Generate the 36 language profiles**

Configure the [model routes](#service-settings-for-figures-2-3-4-and-s1). This step runs panel 2c and incurs API costs.

```bash
python -m src.experiments --figure s1 --check
python -m src.experiments --figure s1 --execute
```

**4. Plot the heatmaps**

```bash
python -m src.experiments --figure s1 --plots
```

The [heatmap script](../../plotting/fig02-composition/plot_s1.py) reads `fig02/2c/figure-s1.csv` and writes `plots/s1/figure-s1.png` within the selected run. Each of the six input languages requires six measured models.

## Full runs

Each `--execute` starts a new run by default. To resume work, use the ID printed when the run started. For example, use these commands when you want to give a Figure 3 run a fixed name. Keep the same inputs, configuration and code when resuming.

```bash
python -m src.experiments --figure fig03 --execute --run-id study-03
python -m src.experiments --figure fig03 --plots --run-id study-03
```

Use `run.json` to inspect the selection and `status.json` to check completion. Confirmed requests are reused on resume. If a request was interrupted, reconcile it with the provider before using `--retry-uncertain`, which may duplicate a charge.

For a single experiment in 3a–e, 4b–d, 5a–e or 6a–b, replace the figure option with the same `--panel` throughout. Keep `--train` only when training for 5a–c. Here is the complete 3c sequence after installing the Figure 3 environment and configuring the model routes.

```bash
conda activate inner-fig03
python -m src.experiments --panel 3c --prepare
python -m src.experiments --panel 3c --check
python -m src.experiments --panel 3c --execute
python -m src.experiments --panel 3c --plots
```

For a small API test on Figure 2 use `--model qwen --limit 1 --max-calls 6 --run-id test-02` with `--execute`. Plot it with `python -m src.experiments --figure fig02 --plots --run-id test-02`. Filtered tests leave the full-run selection unchanged. The call cap counts new requests including retries. It does not cap GPU usage or monetary cost.

## Published results

To verify the released tables and redraw the published figures without inference, use the [offline workflow](../../plotting/README.md). The output folders are `build/calculations/` and `build/plots/`.

```bash
conda create -n inner-paper python=3.11 -y
conda activate inner-paper
python -m pip install -r requirements-analysis.txt
python -m src.experiments --offline --plots --appendix
```

## Code by panel

| Panels | Source modules | What is computed |
| --- | --- | --- |
| 2a–d | [inputs](../data/inputs.py), [composition](fig02_composition/composition.py) | Emoji, symbols and language shares, with a fixed model–language design |
| 3a, 3c | [corpus](../data/corpus.py), [qa](fig03_utility/qa.py) | Public question selection, source compression, paired answers, correctness or reported reasoning tokens |
| 3b | [lengths](fig03_utility/lengths.py) | Document lengths, retained bytes and length-bin medians |
| 3d, 3e | [agents](fig03_utility/agents.py), [mediation](fig03_utility/mediation.py) | HiddenBench team votes and token counts, AirDialogue and DialOp scoring |
| 4b–d | [mechanism](fig04_mechanism/mechanism.py), [wordclasses](fig04_mechanism/wordclasses.py) | Matched texts, word classes, reference counts, density and similarity quartiles |
| 5a–c | [curriculum](fig05_formation/curriculum.py), [formation](fig05_formation/formation.py), [continuations](fig05_formation/continuations.py) | Optional training, continuation analysis and representation coordinates |
| 5d, 5e | [posttraining](fig05_formation/posttraining.py), [paired_worker](fig05_formation/paired_worker.py) | Paired checkpoint studies on news and disjoint reading and writing articles |
| 6a | [safety](fig06_safety/safety.py), [metrics](fig06_safety/metrics.py) | XSTest full refusals and WildGuardTest harmfulness flags, split by safe and unsafe prompts |
| 6b | [safety](fig06_safety/safety.py), [judges](fig06_safety/judges.py), [metrics](fig06_safety/metrics.py) | ASR and positive agreement F1 across AdvBench, HarmBench, StrongREJECT and SORRY-Bench |

The [download code](resources.py) selects datasets and checkpoints for each panel. The [training scripts](fig05_formation/foundation/) cover the pilot and stages A, B, B0 and C.

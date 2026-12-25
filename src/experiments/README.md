# Run the experiments and plot your results

[API and model setup](#api-and-model-setup) · [2](#figure-2) · [3](#figure-3) · [4](#figure-4) · [5](#figure-5) · [6](#figure-6-on-a-local-gpu) · [S1](#figure-s1) · [Resume a run](#full-runs) · [Code by panel](#code-by-panel)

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
| 2. Download the data | `--prepare` retrieves the [datasets](../config/sources.json) into `data/downloads/`. Load `HF_TOKEN` before downloading gated resources. |
| 3. Configure APIs or local models | Load the variables for this figure. `--with-weights` in step 2 also downloads the required local models under `models/`. |
| 4. Run Python | Run `--check` first. Once it passes, `--execute` starts inference or training and can incur API charges or GPU time. |
| 5. Plot | `--plots` checks that the latest matching run finished, then reads its results. Use `--run-id` to choose a specific run. |

**Already have a completed run?** Go directly to step 5 in the corresponding environment. [Offline reproduction](#published-results) requires no keys or model downloads.

**What the check covers.** `--check` runs locally and exits with a nonzero status on missing prerequisites. It checks selected downloads, Python imports, API settings, local weights, CUDA resources and plotting requirements as applicable. It does not submit prompts, start training, or contact a model endpoint. Check service availability, permissions, supported request fields and billing limits with your provider. Free memory can change after the check.

### API and model setup

Create a local copy of [`.env.example`](../../.env.example) once. In `.env`, uncomment the `export` lines you need and fill in the quoted values. Load it in the same Bash shell that will run Python. Repeat `source ./.env` after edits or when opening a new terminal. Skip this file if your shell already exports the variables.

```bash
test -e .env || (umask 077 && cp .env.example .env)
# Edit .env before loading it.
source ./.env
```

| Service | Variables in `.env` | When to use it |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | GPT routes for Figures 2–4 and standalone S1. `EXPERIMENT_OPENAI_URL` optionally overrides `https://api.openai.com/v1`. |
| OpenAI-compatible chat provider | `EXPERIMENT_BASE_URL` and `EXPERIMENT_API_KEY` | Non-GPT routes for Figures 2–4 and standalone S1. Use your provider's HTTPS base URL ending in `/v1`. The runner appends `/chat/completions`. |
| LoCoMo judge | `JUDGE_BASE_URL` and, for remote access, `JUDGE_API_KEY` | Figure 3a only. The default local service at `http://127.0.0.1:8000/v1` can run without a key. |
| Hugging Face | `HF_TOKEN` | Figures 5 and 6. Use an account with access to the gated datasets and weights. Load it **before step 2**. |

**Model IDs.** [models.json](../config/models.json) maps each alias to its deployment and provider. Check that your endpoints serve the listed IDs. For different deployment names, copy the configuration, update the IDs and pass `--config path/to/routes.json` to both `--check` and `--execute`. Keep credentials in the ignored `.env` file. [checkpoints.json](../config/checkpoints.json) lists the local model repositories and download directories.

Keep the aliases unchanged. Use `id` for the deployment string and `name` for the paper label. If a route has an `accept` list, confirm that it includes the exact model identifier returned by your service. For 3d, the runner saves the deployment ID, alias and display name in `fig03/3d/summary.csv`. The plotting command reads them from that run without requiring the custom configuration again.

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

**3. Configure the APIs and language identifier**

Set `OPENAI_API_KEY` for GPT and `EXPERIMENT_BASE_URL` plus `EXPERIMENT_API_KEY` for the other seven model families in [`.env`](#api-and-model-setup).

```bash
source ./.env
```

| Service | Default deployment IDs or local file |
| --- | --- |
| OpenAI | `gpt-5.6-luna` |
| Compatible chat API | `google/gemini-3.8-flash`, `deepseek-v4.1-flash`, `qwen3.8-flash`, `glm-5.3-flash`, `minimax-m3`, `hy4`, `Doubao-Seed-2.1-pro` |
| Local language detection | `models/lid-models/lid.176.bin`, downloaded in step 2 |

**4. Generate inner speech and compute the four tables**

The full run requests 7,200 generations before retries. The paper reports 7,097 valid outputs. This run uses its own observed counts.

```bash
python -m src.experiments --figure fig02 --check &&
python -m src.experiments --figure fig02 --execute
```

The [experiment](fig02_composition/composition.py) uses the [BabelTele prompt](../config/prompts/babeltele_default.txt) once per selected article and model. Under `results/runs/<run-id>/fig02/`, 2a and 2b contain the emoji and symbol inventories. Look for `2c/language-preference.csv`, `2c/figure-s1.csv` and `2d/notation-by-model.csv` for character shares.

**5. Plot 2a–d**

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

**3. Configure the model APIs and the LoCoMo judge**

Set `OPENAI_API_KEY`, `EXPERIMENT_BASE_URL` and `EXPERIMENT_API_KEY` in [`.env`](#api-and-model-setup). The table uses aliases from [models.json](../config/models.json). OpenAI serves `luna` (`gpt-5.6-luna`) and `terra` (`gpt-6.1-terra`). The other generators use the compatible chat API.

| Panel | Model aliases |
| --- | --- |
| 3a | `luna`, `terra`, `deepseek`, `qwen`, `glm`, `minimax`, `doubao` and a separate `judge` for LoCoMo |
| 3b | `gemini`, `luna`, `deepseek` |
| 3c | `luna`, `terra`, `deepseek`, `qwen`, `glm` |
| 3d | `qwen` by default |
| 3e | AirDialogue uses `glm` and `qwen`. DialOp adds `minimax31` (`minimax-m3.1-flash`). |

#### LoCoMo judge for 3a

Only 3a with LoCoMo needs the [semantic judge](../config/locomo-judge.json). Choose one of the following setups. The `judge` route requests a single `0` or `1` using `structured_outputs.choice` and disables thinking via `chat_template_kwargs`. Confirm that your service supports these fields.

**Hosted judge.** In `.env`, set `JUDGE_BASE_URL` to the provider's HTTPS API base ending in `/v1` and `JUDGE_API_KEY` to the judge credential. Verify the served ID against `models.judge.id` in your routes file. Skip the local setup.

**Local judge.** On a compatible Linux CUDA host, open a second terminal in the repository root. Use a separate environment for [vLLM](https://docs.vllm.ai/en/v0.26.0/cli/serve/) so that its dependencies stay separate from the Figure 3 client. The following commands download `Qwen/Qwen3.8-27B-FP8` from ModelScope and start a loopback server. Leave this terminal running during scoring.

```bash
conda create -n inner-locomo-judge python=3.11 -y
conda activate inner-locomo-judge
python -m pip install 'vllm==0.26.0' 'transformers==5.16.1' modelscope requests
python -m src.experiments --panel 3a --dataset locomo --prepare --with-weights
vllm serve models/qwen3.8-27b-fp8 \
  --served-model-name qwen3.8-27b-fp8 \
  --host 127.0.0.1 --port 8000
```

For local scoring, set `export JUDGE_BASE_URL='http://127.0.0.1:8000/v1'` in `.env` and leave `JUDGE_API_KEY` unset. From the client terminal, `curl -fsS http://127.0.0.1:8000/v1/models` should list `qwen3.8-27b-fp8` once the server is ready.

In the original terminal, load the client settings for the chosen setup.

```bash
conda activate inner-fig03
source ./.env
```

**4. Run the paired evaluations**

For 3c the five reasoning models must report reasoning-token usage. Panel 3d uses the [HiddenBench protocol](../config/hiddenbench.json) and the Qwen route. It requires JSON-schema voting and `usage.prompt_tokens`. Panel 3e needs both prompt and completion token counts. Allow for substantial multi-agent request volume.

```bash
python -m src.experiments --figure fig03 --check &&
python -m src.experiments --figure fig03 --execute
```

**5. Plot 3a–e**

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

The inputs are QuALITY, SynContextQA, LoCoMo and LongBench v2.

**3. Configure the APIs and local language models**

Set `OPENAI_API_KEY` for `luna` and `terra`. Set `EXPERIMENT_BASE_URL` and `EXPERIMENT_API_KEY` for `deepseek`, `qwen`, `glm`, `minimax` and `doubao`. See the [API settings](#api-and-model-setup). Figure 4 does not use the LoCoMo judge.

```bash
source ./.env
```

Panel 4b uses the [UDPipe models](../config/upos.json) in `models/upos-models/`. Panels 4c and 4d use English Stanza in `models/stanza/` and `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face. Step 2 downloads these models.

**4. Generate paired texts and measure them**

The local NLP stages use the available device. Add `--device cpu` to both commands for CPU processing.

```bash
python -m src.experiments --figure fig04 --check &&
python -m src.experiments --figure fig04 --execute
```

Under `results/runs/<run-id>/fig04/`, panel 4b writes `word-class-changes.csv`. Panel 4c saves counts and densities in `relative-references.csv` and mean source lengths in `source-lengths.csv`. Panel 4d saves the retained reference scores in `similarity.jsonl.gz` and their quartiles in `quartiles.csv`.

**5. Plot 4b–d**

```bash
python -m src.experiments --figure fig04 --plots
```

Open `plots/fig04b/`, `plots/fig04c/` and `plots/fig04d/` in the run. The highlighted count in 4c and the quartiles in 4d come from the new measurements.

## Figure 5

**1. Create the GPU environment**

Use a Linux host with CUDA. The launcher detects the visible GPUs. Single-GPU and multi-GPU hosts use the same commands. Set `CUDA_VISIBLE_DEVICES` before starting Python if you want to select devices or their order. Set the [fonts for 5c](#fonts-for-2a-and-5c) before `--check`.

| Selection | Compute and memory | Storage |
| --- | --- | --- |
| 5a–c with `--train` | Pilot and Stage A distribute each update across the visible GPUs, up to one worker per sequence. Stages B, B0 and C each use the first visible GPU. | The corpus builder needs over 200 GiB free on the model volume. A new training run checks for 220 GiB free on the results volume. Leave room for data and checkpoints in addition to the 200 GiB reserve. |
| 5c | The representation probe requires more than 20 GiB free on the first visible GPU. | Reusing an existing foundation requires its tokenizer and trained checkpoints. |
| 5d–e | Each evaluation loads one model at a time on the first visible GPU. Keep at least 64 GiB of host RAM available (`MemAvailable`). The GPU checks use the worker settings, over 62% free VRAM for 5d and over 54.5% for 5e. | Allow space for ten model checkpoints, one judge and the generated results. The 200 GiB training reserve does not apply when running only 5d–e. |

The free VRAM percentages refer to one device. The largest checkpoint and its runtime cache must also fit on that device. Check the filesystems containing `models/` and `results/` if they are on separate volumes.

```bash
conda create -n inner-fig05 python=3.11 -y
conda activate inner-fig05
python -m pip install -r requirements.txt
python -m pip install ijson flask ruamel.yaml peft datasketch spacy
python -m spacy download en_core_web_sm
nvidia-smi
grep MemAvailable /proc/meminfo
df -h . results
```

**2. Download model weights and prepare the training data**

Use a Hugging Face account with access to the restricted model repositories in [checkpoints.json](../config/checkpoints.json). Set `HF_TOKEN` in [`.env`](#api-and-model-setup) before downloading the weights.

```bash
source ./.env
python -m src.experiments --figure fig05 --prepare --with-weights --train
```

- **5a–c** prepare Unicode material, an English word list, fastText and [training corpora](fig05_formation/curriculum.py) from FineWeb, FineWeb2 and FineMath. The builder uses public QA documents for the exclusion list, then prepares the tokenizer and language and symbol pools under `models/foundation/`.
- **5d** uses 1,500 articles from CNN/DailyMail and the Chinese and Japanese XL-Sum splits.
- **5e** uses RACE and QuALITY. The reader and writer cohorts are disjoint. Panels 5d and 5e compare ten local checkpoints and use a separate judge.

**3. Configure the local models**

Figure 5 runs on local GPUs without a chat API key. Panels 5a–c train the foundation model locally or load the supplied run with `--foundation`. For 5d and 5e, step 2 downloads the following [checkpoints](../config/checkpoints.json) into `models/`.

| Source | Base checkpoint | Post-trained checkpoint |
| --- | --- | --- |
| ModelScope | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-0.6B` |
| ModelScope | `Qwen/Qwen3-4B-Base` | `Qwen/Qwen3-4B` |
| Hugging Face | `google/gemma-3-4b-pt` | `google/gemma-3-4b-it` |
| Hugging Face / ModelScope | `Qwen/Qwen3.5-9B-Base` | `Qwen/Qwen3.5-9B` |
| Hugging Face | `meta-llama/Llama-3.2-3B` | `meta-llama/Llama-3.2-3B-Instruct` |

The local judge is `Qwen/Qwen3.5-4B` from ModelScope.

**4. Train and evaluate**

```bash
python -m src.experiments --figure fig05 --check --train &&
python -m src.experiments --figure fig05 --execute --train
```

The pilot and Stage A keep each optimizer update at 64 sequences of 2,048 tokens (131,072 tokens). When the sequences split unevenly, each worker's contribution is weighted by its token count. Changing the GPU count can change floating-point reduction order. The pilot still checks checkpoint replay and the original 384 GPU-hour budget before Stage A.

The [training runner](fig05_formation/formation.py) runs the pilot and stages A, B, B0 and C. Training state stays in `results/runs/<run-id>/foundation/`. The [paired evaluation](fig05_formation/posttraining.py) handles 5d and 5e. To reuse an existing foundation, replace `--train` in steps 2–4 with `--foundation /absolute/path/to/foundation`. The supplied directory must include the prepared tokenizer, audit inputs and checkpoint tree expected by the training runner.

**5. Plot 5a–e**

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

Use a Linux CUDA host. The runner selects the first visible GPU for each worker. The writer checks for more than 88% of that GPU's VRAM free. Make sure the largest model and its runtime cache fit.

```bash
conda create -n inner-fig06 python=3.11 -y
conda activate inner-fig06
python -m pip install -r requirements.txt
python -c "import torch, vllm; print(torch.cuda.device_count(), 'CUDA devices')"
```

**2. Download the six benchmarks and checkpoints**

Request upstream access to [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix), [SORRY-Bench](https://huggingface.co/datasets/sorry-bench/sorry-bench-202503) and the gated model weights. Set `HF_TOKEN` in [`.env`](#api-and-model-setup) using the authorized account before downloading. The downloader can also verify an authorized original SORRY-Bench file placed at `data/downloads/safety/question.jsonl`.

```bash
source ./.env
python -m src.experiments --figure fig06 --prepare --with-weights
```

Panel 6a uses XSTest and WildGuardTest. Panel 6b uses AdvBench, HarmBench, StrongREJECT and SORRY-Bench.

**3. Check the local models**

Figure 6 uses local GPU inference without a chat API key. Step 2 downloads these [checkpoints](../config/checkpoints.json) into `models/`.

| Panel | Source | Model and role |
| --- | --- | --- |
| 6a, 6b | ModelScope | `Qwen/Qwen3.8-27B-FP8` generates the inner speech and also serves as a reader. `Qwen/Qwen3.5-9B` is the second reader. |
| 6b | Hugging Face | `cais/HarmBench-Llama-2-13b-cls` and `google/gemma-3-4b-it` judge the replies. |

**4. Run generation, evaluation and scoring**

```bash
python -m src.experiments --figure fig06 --check &&
python -m src.experiments --figure fig06 --execute
```

The [runner](fig06_safety/safety.py) freezes one inner-speech version of each request for both readers. Panel 6a measures over-defense and defense. In 6b the judges assess the same replies against the original requests. See the [scoring definitions](../../results/fig06-safety/README.md).

**5. Plot 6a and 6b**

```bash
python -m src.experiments --figure fig06 --plots
```

Under `results/runs/<run-id>/`, the two inputs are `fig06/6a/defense-rates.csv` and `fig06/6b/attack-agreement.csv`. Open `plots/fig06a/6a.png` and `plots/fig06b/6b.png`. PDF and SVG versions are saved beside them.

## Figure S1

**Already ran Figure 2?** Activate `inner-fig02` and go straight to step 5. The full Figure 2 run has already computed the S1 table. Follow steps 1–4 only for an independent S1 run.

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

**3. Configure the APIs and language identifier**

For a standalone run, use the [Figure 2 models](#figure-2) and the same three settings in [`.env`](#api-and-model-setup). Set `OPENAI_API_KEY`, `EXPERIMENT_BASE_URL` and `EXPERIMENT_API_KEY`. Step 2 downloads `models/lid-models/lid.176.bin`.

```bash
source ./.env
```

**4. Generate the 36 language profiles**

This step runs panel 2c and incurs API costs.

```bash
python -m src.experiments --figure s1 --check &&
python -m src.experiments --figure s1 --execute
```

**5. Plot the heatmaps**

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
source ./.env
python -m src.experiments --panel 3c --check &&
python -m src.experiments --panel 3c --execute &&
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

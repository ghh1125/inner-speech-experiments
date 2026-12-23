# Run the experiments from public sources

[Figure 1b](../../results/fig01-concept/README.md) uses three saved messages and nine responses. Run `python -m src.experiments --offline --figure fig01 --plots` to view them.

[Figure index](../README.md) · [Model routes](../config/models.json) · [Public sources](../config/sources.json)

## Run from scratch

From the repository root, preview the plan for the manuscript figures. This command does not download data, call a model or start training.

```bash
python -m src.experiments --figure all
```

Use `--figure fig03` for Figure 3 or `--panel 3a` for a single panel. Add `--prepare` to download public inputs, `--check` to verify local dependencies and configuration, or `--execute` to start inference or training. Only panels 5a–c use `--train`.

The runner downloads public datasets and selects examples before inference. The commands `python run_experiments.py` and `python -m src.rerun` use the same entry point.

## Figure 2

The [Figure 2 walkthrough](../../results/fig02-composition/README.md#reproduce-figure-2) gives the dependencies, model settings and commands for panels 2a–d. Use `--figure fig02 --offline --plots` to recalculate published results. For a fresh run, add `--plots` to `--figure fig02 --execute --run-id fig2`. To replot the completed run, omit `--execute`. New measurements stay in `build/reruns/fig2/`.

## Figure S1

Use `python -m src.experiments --offline --figure s1 --plots` to rebuild the [appendix figure](../../results/appendix/README.md) from published observations. A fresh run of panel 2c also writes `figure-s1.csv` beside `language-preference.csv` using the same generated messages. Rendering requires all 36 model–language groups. For a complete run named `my-run`, use the following command.

```bash
python plotting/fig02-composition/plot_s1.py --data build/reruns/my-run/fig02/2c/figure-s1.csv --out build/reruns/my-run/plots
```

## Start with a single panel

For API-based QA, use a clean Python 3.11 environment and install the small requirements file. The first example targets the Qwen route and QuALITY. The last command makes real requests and may incur charges.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r src/experiments/requirements.txt
python -m src.experiments --figure fig03
python -m src.experiments --panel 3a --dataset quality --model qwen --prepare
python -m src.experiments --panel 3a --dataset quality --model qwen --check
# Configure EXPERIMENT_BASE_URL and EXPERIMENT_API_KEY in your shell first.
python -m src.experiments --panel 3a --dataset quality --model qwen \
    --execute --limit 1 --max-calls 3 --run-id qa-smoke
```

Set the base URL including `/v1`. Configure keys through the environment. Use `--config path/to/routes.json` to change provider-specific IDs, endpoints or generation settings. The supplied IDs represent the study deployments. Availability and token reporting vary across providers. The runner never silently substitutes another model.

| Environment setting | Use |
| --- | --- |
| `EXPERIMENT_BASE_URL`, `EXPERIMENT_API_KEY` | OpenAI-compatible chat server for the general routes |
| `OPENAI_API_KEY`, optional `EXPERIMENT_OPENAI_URL` | Routes marked `official` |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY` | LoCoMo semantic judge for 3a. The default is a local vLLM endpoint on port 8000 |
| `HF_TOKEN` | Access to approved gated datasets or checkpoints, including WildGuardMix, SORRY-Bench and Gemma |

## Select an experiment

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

Panel 4a is an annotated example and requires no model inference. The [download code](resources.py) selects datasets and checkpoints for each panel. The [training scripts](fig05_formation/foundation/) cover the pilot and stages A, B, B0 and C.

## Run one figure from public data

Use the [Figure 2 instructions](../../results/fig02-composition/README.md#reproduce-figure-2) for language and notation. For Figures 3–5, install the dependencies and configure the services described under [full runs](#full-runs). In a Bash shell, choose one figure and prepare the inputs. Use a new run ID for each configuration.

```bash
figure=fig03  # fig03, fig04 or fig05
options=(--figure "$figure")
if [[ "$figure" == fig05 ]]; then options+=(--train); fi
python -m src.experiments "${options[@]}" --prepare --with-weights
python -m src.experiments "${options[@]}" --check
```

**Preparing Figure 5 with `--train` builds the training corpus.** Use the resource estimates below before starting. For existing foundation checkpoints, replace `--train` with `--foundation /path/to/prepared/tree`. Figure 3 requires a LoCoMo judge for 3a and token usage reporting for 3c. Figure 4 requires the taggers and semantic models. Panel 4a uses the annotated example.

Only launch the following command when the required providers or GPUs are available. It can incur substantial costs.

```bash
python -m src.experiments "${options[@]}" --execute --run-id "$figure-01"
```

Figures 3–5 write **new measurements** under `build/reruns/`. Their published plotting commands read the released cohorts. Running an offline plot after an experiment will still draw the published results. For example, the released 3e plot uses 99 paired AirDialogue scenarios while the fresh sampler starts with 100.

## Figure 6 on a local GPU

Use a Linux CUDA host with the [full dependencies](../../requirements.txt). Each panel needs two Qwen checkpoints. Only 6b requires the HarmBench and Gemma judges. Only 6a requires WildGuardMix. The pinned inputs and hashes are in [sources.json](../config/sources.json). Obtain permission from the publishers for [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix), [SORRY-Bench](https://huggingface.co/datasets/sorry-bench/sorry-bench-202503) and the gated model weights before downloading. You can also place the unmodified, authorized base file at `data/downloads/safety/question.jsonl`. Keep these files and per-response outputs local.

```bash
python -m src.experiments --figure fig06 --prepare --with-weights
python -m src.experiments --figure fig06 --check
python -m src.experiments --figure fig06 --execute --run-id safety-01
python plotting/fig06-safety/plot_safety_panels.py --panel 6a --data-dir build/reruns/safety-01/fig06/6a --output build/reruns/safety-01/plots
python plotting/fig06-safety/plot_safety_panels.py --panel 6b --data-dir build/reruns/safety-01/fig06/6b --output build/reruns/safety-01/plots
```

For a single panel, replace `--figure fig06` with `--panel 6a` or `--panel 6b` throughout and run its plot command. The writer creates one expression per request and both readers receive that exact expression. The two judges score the same responses against the original requests. [Metric definitions and published tables](../../results/fig06-safety/README.md) explain the denominators and judge settings. To check the published figures offline, run `python plotting/reproduce_figures.py --figure fig06 --plots` instead.

## Full runs

Training for Figure 5 and local evaluation for Figure 6 require GPUs. On a Linux GPU host, install the [full dependencies](../../requirements.txt) and the additional packages listed below. Check disk space before downloading. The optional foundation curriculum needs two CUDA devices for pilot and stage A, large public corpora and more than 200 GiB free space. Without `--train`, 5a–c expect local checkpoints underneath `--foundation`. The local studies use complete cohorts. Use `--limit` on Figures 2–4 only.

```bash
python -m pip install -r requirements.txt
python -m pip install ijson flask ruamel.yaml peft datasketch spacy
python -m spacy download en_core_web_sm
python -m src.experiments --figure all --prepare --with-weights --train
# Start the LoCoMo judge in a separate process or use an existing compatible endpoint.
# Set --served-model-name to the judge ID in your route configuration.
python -m src.experiments --figure all --check --train
python -m src.experiments --figure all --execute --train --run-id full-01
```

For a single figure, use the same selection for preparation, checks and execution. For example, use `--figure fig03` without `--train`. `--prepare` obtains public inputs and `--with-weights` also fetches the relevant local models. Some upstream releases have access conditions. If a dataset requires permission, obtain access from its publisher before preparation. A remote judge can be used independently of local model downloads.

`--check` checks local prerequisites and reports missing provider settings without sending prompts. `--execute` requires those settings and can consume substantial API credit or GPU time. `--max-calls` limits new chat requests per invocation, including retries. It does not cap local training or the cash cost. Inputs for chat tasks are sent to the configured providers only during execution.

## Outputs and reproducibility

New outputs go to `build/reruns/<run-id>/fig0N/<panel>/`. For 3a, inspect `qa-relative.csv`, `qa-counts.csv` and `qa-per-question.csv`. Other panels write their own summaries, with progress in `status.json` and run settings in `run.json`. Rerun the same command with the same ID to reuse confirmed responses. If the process stopped during a request, reconcile it with the provider before using `--retry-uncertain`, which may duplicate a charge. Change the ID for a different subset, configuration or code revision.

Sampling and model availability can change the scores. AirDialogue starts with 100 scenarios before availability filtering. HiddenBench uses the task-specific compact-message prompt and a seeded clue order. Foundation training rebuilds the exclusion list from public QA data and uses a public English word list. It skips an auxiliary English diagnostic and checks long repetitions automatically.

The [offline reproduction guide](../../plotting/README.md) covers redrawing the released figures. `--offline --plots` uses the existing released records. It is independent of fresh inference and does not plot new run data.

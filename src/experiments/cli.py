"""Command line for Figure 1b, Figures 2–6 and supplementary Figure S1."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .core import (
    CONFIG,
    DATASETS,
    PROMPT,
    ROOT,
    Client,
    Stop,
    canonical,
    dump,
    module,
    read,
    require,
    rows,
    sha,
)

PANELS = {
    r["panel"]: r["experiment"]
    for r in rows(ROOT / "results/panels.csv")
    if r["panel"] != "S1"
}
RUNS = ROOT / "results/runs"
DISPLAY_ONLY = {"1b", "4a"}
RESOURCES = {
    "1b": "recorded cross-model answers, offline only",
    "2a": "public articles / Unicode emoji table",
    "2b": "public articles / symbol rules",
    "2c": "public articles / fastText + Lingua",
    "2d": "public articles / Unicode categories",
    "3a": "four QA datasets / seven readers / LoCoMo semantic judge",
    "3b": "public articles / SynContextQA + LongBench v2",
    "3c": "four QA datasets / five readers with token usage",
    "3d": "58 HiddenBench tasks / Qwen / 4, 8, 16, 32, 64 seats",
    "3e": "100 AirDialogue and 30 DialOp scenarios / public releases",
    "4b": "QA source texts / UDPipe",
    "4c": "QA source texts / Stanza or source frames / MiniLM",
    "4d": "full question stems / Stanza or source frames / MiniLM",
    "5a": "training corpus / local GPU / cross-language readouts",
    "5b": "symbol curriculum / local GPU / notation readouts",
    "5c": "trained checkpoints / representation probes",
    "5d": "ten local checkpoints / multilingual news",
    "5e": "ten local checkpoints / RACE + QuALITY",
    "6a": "XSTest and WildGuardTest / two local readers",
    "6b": "four benchmarks / two readers / HarmBench and Gemma judges",
}


@dataclass
class Job:
    panels: str
    description: str
    clients: tuple
    calls: int | None
    run: Callable


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(
        description="Fresh inference, scoring and training for the manuscript. "
        "Default: print a plan without downloads, inference or training."
    )
    p.add_argument("--figure", choices=["all", *(f"fig0{i}" for i in range(1, 7)), "s1"], default="all")
    p.add_argument("--panel", action="append", choices=tuple(PANELS), help="Repeat to select multiple panels")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare", action="store_true", help="Download and verify public inputs for the selected panels"
    )
    mode.add_argument(
        "--check", action="store_true", help="Check inputs, API settings, hardware and plotting locally. No inference."
    )
    mode.add_argument(
        "--execute", action="store_true", help="Start real inference/training. Can incur substantial cost."
    )
    mode.add_argument(
        "--offline",
        action="store_true",
        help="Recompute from published records with plotting/reproduce_figures.py",
    )
    p.add_argument(
        "--plots", action="store_true",
        help="Render the latest fresh run for the selection, an explicit --run-id, or --offline records",
    )
    p.add_argument("--appendix", action="store_true", help="Include Figure S1 in --offline mode")
    p.add_argument("--run-id", help="New run name, or the same name to resume in results/runs/")
    p.add_argument(
        "--limit", type=positive, help="Smoke run. Cap cases within each cell. Not a paper estimate."
    )
    p.add_argument("--max-calls", type=positive, help="Stop after this many new chat requests per invocation")
    p.add_argument("--max-agents", type=int, choices=(4, 8, 16, 32, 64), default=64)
    p.add_argument(
        "--model", action="append", help="Select model alias(es) on 2a–d, 3a–d, 4b–d. See models.json"
    )
    p.add_argument(
        "--dataset", action="append", choices=tuple(DATASETS), help="Select dataset(s) on 3a/c and 4b–d"
    )
    p.add_argument(
        "--with-weights",
        action="store_true",
        help="Also download local model checkpoints and NLP models when preparing",
    )
    p.add_argument(
        "--config", type=Path, default=CONFIG / "models.json", help="Chat routes, deployment IDs and settings"
    )
    p.add_argument("--raw", type=Path, default=ROOT / "data/downloads")
    p.add_argument(
        "--processed", type=Path, help="Optional original QA JSONL directory instead of raw downloads"
    )
    p.add_argument("--models", type=Path, default=ROOT / "models", help="Local model root")
    p.add_argument(
        "--frames", type=Path, help="Optional pre-parsed source propositions, keyed by dataset/source hash"
    )
    p.add_argument("--dialop", type=Path, help="Checkout containing dialop/games")
    p.add_argument(
        "--foundation",
        type=Path,
        help="Prepared foundation tree, including runs/ for evaluation without --train",
    )
    p.add_argument("--wordlist", type=Path, help="English lexicon used in 5a, one word per line")
    p.add_argument(
        "--train",
        action="store_true",
        help="Retrain the 202M foundation from prepared pools using available CUDA devices (5a–c)",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument(
        "--retry-uncertain",
        action="store_true",
        help="Resubmit interrupted requests after reconciling receipts. May double charge.",
    )
    p.add_argument("--timeout", type=positive, default=300)
    return p


def select(args):
    wanted = [p for p in PANELS if args.figure == "all" or args.figure == "fig0" + p[0]]
    if args.figure == "s1" and not args.offline:
        wanted = ["2c"]
    if args.panel:
        require(set(args.panel) <= set(wanted), "A panel is outside --figure")
        wanted = [p for p in wanted if p in args.panel]
    if not args.offline and (args.prepare or args.check or args.execute):
        require(wanted != ["1b"], "Use --offline --figure fig01 --plots to view the recorded answers")
    if args.model:
        require(
            set(wanted) <= set("2a 2b 2c 2d 3a 3b 3c 3d 4b 4c 4d".split()),
            "Use --model with an explicit compatible panel",
        )
    if args.dataset:
        require(set(wanted) <= set("3a 3c 4b 4c 4d".split()), "Use --dataset with 3a, 3c or 4b–d")
    require(
        not args.train or (not args.offline and set(wanted).intersection(("5a", "5b", "5c"))),
        "--train only applies to 5a–c in fresh runs",
    )
    require(not args.with_weights or args.prepare, "Use --with-weights with --prepare")
    require(
        not args.limit or not set(wanted).intersection(("5a", "5b", "5c", "5d", "5e", "6a", "6b")),
        "Select panels in Figures 2–4 for --limit. The local studies use fixed cohorts.",
    )
    require(not args.execute or __debug__, "Scientific checks require Python assertions. Disable -O.")
    require("3d" in wanted or args.max_agents == 64, "--max-agents applies to 3d")
    require(not args.appendix or args.offline, "--appendix applies to --offline only")
    if args.plots and not args.offline:
        require(not args.prepare, "Prepare the inputs first, then run the experiment and plot it.")
        require(set(wanted) - DISPLAY_ONLY, "Use --offline --plots for recorded examples.")
        group2 = {p for p in wanted if p.startswith("2")}
        require(not group2 or args.figure == "s1" or len(group2) == 4,
                "Plot all four panels with --figure fig02 or use --figure s1 for the 2c heatmap.")
        filtered = args.limit or args.model or args.dataset or args.max_agents != 64
        if args.execute or args.check:
            require(not filtered or len(group2) == len(wanted) == 4,
                    "This plot needs the complete cohort. Omit --plots for a filtered test.")
        else:
            require(not (filtered or args.max_calls),
                    "Replotting reads the completed run. Remove sampling and call options.")
    require(
        not args.offline
        or not (
            args.panel
            or args.limit
            or args.run_id
            or args.max_calls
            or args.model
            or args.dataset
            or args.max_agents != 64
        ),
        "Published offline analyses run by figure. Remove fresh-run options.",
    )
    return wanted


def selection_key(panels):
    return "-".join(p for p in panels if p not in DISPLAY_ONLY)


def run_path(name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", name),
            "--run-id must be a simple directory name")
    return RUNS / name


def plot_input(args, panels):
    if args.run_id:
        return run_path(args.run_id)
    index = RUNS / ".latest" / (selection_key(panels) + ".json")
    require(index.is_file(), "No fresh run for this selection. Run --execute first, specify --run-id, "
            "or use --offline for the published records.")
    return run_path(read(index)["run_id"])


def remember_run(ctx, identity):
    # A small test must never silently replace the full figure. An unfinished
    # run stays selected so a failed restart cannot show an older plot.
    if identity["subset"]:
        return
    panels = [p for p in ctx.panels if p not in DISPLAY_ONLY]
    keys = {selection_key(panels), *panels}
    for number in {p[0] for p in panels}:
        group = [p for p in PANELS if p[0] == number and p not in DISPLAY_ONLY]
        if set(group) <= set(panels):
            keys.add(selection_key(group))
    for key in keys:
        dump(RUNS / ".latest" / (key + ".json"), {"run_id": ctx.run_id})


class Context:
    def __init__(self, args, panels):
        self.__dict__.update(vars(args))
        self.panels = panels
        self.foundation = (args.foundation or args.models / "foundation").expanduser().resolve()
        self.wordlist = (args.wordlist or self.foundation / "english-words.txt").resolve()
        for name in ("raw", "models", "processed", "frames", "dialop"):
            path = getattr(self, name)
            if path:
                setattr(self, name, path.expanduser().resolve())
        self.config_data = read(args.config)
        require(isinstance(self.config_data, dict), "Invalid route configuration")
        for field in ("models", "providers"):
            entries = self.config_data.get(field)
            require(isinstance(entries, dict) and entries, f"Missing or invalid {field} in {args.config}")
        self.run_id = args.run_id or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
        self.run = run_path(self.run_id)
        self.client = Client(
            self.run,
            self.config_data,
            execute=self.execute,
            max_calls=args.max_calls,
            timeout=args.timeout,
            retry_uncertain=args.retry_uncertain,
        )

    def datasets(self):
        return [d for d in DATASETS if not self.dataset or d in self.dataset]

    def name(self, alias):
        return self.client.info(alias)["name"]

    def pick(self, available):
        if self.model:
            require(set(self.model) <= set(available), "Allowed models here: " + ", ".join(available))
        return [m for m in available if not self.model or m in self.model]

    def out(self, panel):
        return self.run / ("fig0" + panel[0]) / panel

    def job(self, panels, description, clients, calls, run):
        return Job(panels, description, tuple(sorted(clients)), calls, run)

    def identity(self, jobs):
        # Credentials, timeouts and the per-process call budget are deliberately excluded.
        providers = {m: self.client.service(m, auth=False)[0] for j in jobs for m in j.clients}
        files = sorted((ROOT / "src/experiments").rglob("*.py")) + sorted(CONFIG.glob("*.json"))
        files.extend(ROOT / "src" / path for path in (
            "data/corpus.py", "data/inputs.py", "data/dataset.py", "generation/encode.py",
            "evaluation/qa.py", "linguistics/local_semantics.py", "linguistics/surface_linguistic_ud.py",
            "linguistics/surface_linguistic_analysis.py",
        ))
        from .resources import fingerprints

        return dict(
            panels=self.panels,
            models=self.model,
            datasets=self.dataset,
            inputs=fingerprints(self),
            max_agents=self.max_agents,
            limit=self.limit,
            device=self.device,
            train=self.train,
            config_hash=sha(canonical(self.config_data)),
            pipeline_hash=sha(canonical([sha(p.read_text(encoding="utf-8")) for p in files])),
            options_hash=sha(canonical(providers)),
            prompt_sha256=sha(PROMPT),
            roots={
                k: str(Path(v).resolve()) if v else None
                for k, v in (
                    ("models", self.models),
                    ("raw", self.raw),
                    ("processed", self.processed),
                    ("frames", self.frames),
                    ("dialop", self.dialop),
                    ("foundation", self.foundation),
                    ("wordlist", self.wordlist),
                )
            },
            fresh=True,
            subset=bool(self.limit or self.model or self.dataset or self.max_agents != 64),
        )


def builders(ctx):
    active = [p for p in ctx.panels if p not in DISPLAY_ONLY]
    for p in active:
        if p[0] in "24" or p in ("5a", "5b", "5c"):
            group = [v for v in active if v[0] == p[0] and (p[0] != "5" or v in ("5a", "5b", "5c"))]
            if p != group[0]:
                continue

            def prepare(p=p, group=group):
                if p[0] == "2":
                    from .fig02_composition.composition import composition

                    return composition(ctx, group)
                if p[0] == "4":
                    from .fig04_mechanism.mechanism import prepare

                    return prepare(ctx, group)
                from .fig05_formation.formation import training

                return training(ctx, group)

            yield ",".join(group), prepare
        elif p in ("3a", "3c"):
            from .fig03_utility import qa

            yield p, lambda p=p: qa.prepare(ctx, p)
        elif p == "3b":
            from .fig03_utility.lengths import lengths

            yield p, lambda: lengths(ctx)
        elif p in ("3d", "3e"):
            from .fig03_utility import agents

            yield p, lambda p=p: agents.hiddenbench(ctx) if p == "3d" else agents.cross(ctx)
        elif p in ("5d", "5e"):

            def prepare(p=p):
                from .fig05_formation.formation import posttraining

                return posttraining(ctx, p)

            yield p, prepare
        elif p in ("6a", "6b"):

            def prepare(p=p):
                from .fig06_safety.safety import prepare as safety_job

                return safety_job(ctx, p)

            yield p, prepare
        else:
            raise Stop(f"Unknown panel {p}")


def validate(ctx, plots=None):
    from .resources import check_inputs

    jobs = []
    failures = []
    print("Checking inputs before starting any model inference.", flush=True)
    check_inputs(ctx)
    if plots is not None:
        try:
            plots.check_plotting(ctx.panels)
        except (ImportError, ValueError, OSError, RuntimeError) as exc:
            failures.append(f"Plotting  {exc or type(exc).__name__}")
    for panel, prepare in builders(ctx):
        try:
            job = prepare()
            jobs.append(job)
            count = f"{job.calls:,} chat calls" if job.calls is not None else "variable workload"
            print(f"  {panel}  {job.description}  ({count})", flush=True)
        except (Stop, ImportError, ValueError, OSError, KeyError, AssertionError, RuntimeError) as exc:
            failures.append(f"{panel}  {exc or type(exc).__name__}")
    providers = {m for job in jobs for m in job.clients}
    if providers:
        if importlib.util.find_spec("requests") is None:
            failures.append("Install requests to run chat experiments")
        missing = set()
        for model in sorted(providers):
            try:
                ctx.client.service(model)
            except (Stop, KeyError, ValueError) as err:
                missing.add(str(err))
        failures.extend(sorted(missing))
        print("API settings checked locally. Endpoint availability and model access are untested.")
        print("Call estimates precede retries and cache reuse. They are not spending limits.")
    if failures:
        for failure in failures:
            print("  BLOCKED", failure, file=sys.stderr)
        raise Stop("Preflight incomplete. No inference was launched.")
    return jobs


def execute(ctx, jobs):
    import fcntl

    ctx.run.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = (ctx.run / ".lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Stop("This run is active. Wait or choose a different --run-id.") from None
    identity = ctx.identity(jobs)
    manifest = ctx.run / "run.json"
    if manifest.exists():
        require(read(manifest) == identity, "Run settings or code changed. Use a different --run-id.")
    else:
        dump(manifest, identity)
    print("Fresh output:", ctx.run, flush=True)
    done = {}
    status = ctx.run / "status.json"

    def report(state):
        dump(status, dict(status=state, completed=done, new_calls=ctx.client.calls, reused=ctx.client.hits))

    try:
        report("running")
        remember_run(ctx, identity)
        for job in jobs:
            print(f"Running {job.panels}  {job.description}", flush=True)
            done[job.panels] = job.run()
            report("running")
        report("complete")
    except BaseException:
        report("interrupted")
        raise
    finally:
        handle.close()
    print(f"Complete. New chat calls {ctx.client.calls:,}, cached replies {ctx.client.hits:,}.")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        panels = select(args)
        if args.offline:
            cmd = [sys.executable, str(ROOT / "plotting/reproduce_figures.py"), "--figure", args.figure]
            cmd += [k for k, flag in (("--plots", args.plots), ("--appendix", args.appendix)) if flag]
            return subprocess.call(cmd, cwd=ROOT)
        if not (args.execute or args.check or args.prepare or args.plots):
            for panel in panels:
                print(f"{panel}  {PANELS[panel]}  [{RESOURCES.get(panel, 'authored example, no inference')}]")
            print(
                "Plan only. Use --prepare for public inputs, --check for prerequisites, --execute for fresh inference."
            )
            return 0
        plots = None
        if args.plots or args.check:
            plots = module("fresh_plots", ROOT / "plotting/plot_run.py")
            if not (args.execute or args.check):
                plots.render(plot_input(args, panels), panels, appendix=args.figure == "s1")
                return 0
        ctx = Context(args, panels)
        if args.prepare:
            from .resources import prepare

            prepare(ctx)
            return 0
        jobs = validate(ctx, plots)
        if args.execute and jobs:
            os.umask(0o077)
            execute(ctx, jobs)
            if args.plots:
                plots.render(ctx.run, panels, appendix=args.figure == "s1")
        elif args.check:
            print("Local inputs checked. No paid or GPU inference performed.")
        return 0
    except (
        Stop,
        OSError,
        KeyError,
        ValueError,
        ImportError,
        subprocess.CalledProcessError,
        AssertionError,
        RuntimeError,
    ) as err:
        print("Stopped:", err, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Keep the same --run-id to resume.", file=sys.stderr)
        return 130

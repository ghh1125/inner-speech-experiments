"""Figure 5. Native foundation curriculum, reevaluation and paired checkpoint studies."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.experiments.core import CONFIG, ROOT, dump, lines, module, read, require, require_modules, rows
from src.experiments.native import check_hashes, cuda, digest, files, gpu_env, launch

EXP = ROOT / "src/experiments/fig05_formation"
TRAIN = EXP / "foundation"
B_STEPS = [77, 229, 382, 763, 1526, 2289, 3052, 3815, 4578, 5341, 6104]
C_STEPS = [39, 77, 153, 306, 458, 611]


def weights(root, panels):
    paths = [root / "runs/stage-a/configuration.json"]
    for stage, steps in [
        ("stage-a", [12208]),
        ("stage-b", B_STEPS),
        ("stage-b0", B_STEPS),
        ("stage-c", C_STEPS),
    ]:
        if stage == "stage-c" and not set(panels).intersection(("5b", "5c")):
            continue
        for step in steps if set(panels).intersection(("5a", "5b")) else steps[-1:]:
            name = "final" if step == steps[-1] else str(step)
            f = root / "runs" / stage / f"weights-{name}.pt"
            paths.extend([f, f.with_suffix(".json")])
    files(paths)
    for p in paths:
        if p.suffix == ".json" and p.name.startswith("weights-"):
            meta = read(p)
            s = meta.get("branch_step", meta.get("step"))
            final = {"stage-a": 12208, "stage-b": 6104, "stage-b0": 6104, "stage-c": 611}
            expected = final[p.parent.name] if p.stem.endswith("final") else int(p.stem.split("-")[-1])
            require(s == expected, f"Checkpoint step mismatch in {p}")
    return paths


def pool_manifests(source, with_symbols):
    """Resolve data manifests relative to their downloaded tree after relocation."""
    roles = ["prepared", "stage-a", *(f"later-pools/{lang}" for lang in ("en", "zh", "ja", "ko"))]
    if with_symbols:
        roles += ["stage-c-contexts"]
    diagnostic = "diagnostics/english-20260923/protocol.json"
    files([source / r / "manifest.json" for r in roles])
    # This optional legacy diagnostic is not used to train or compute any panels.
    result = {diagnostic: dict(facts=[])}
    for role in roles:
        name = role + "/manifest.json"
        data = read(source / name)
        if "pools" in data:
            entries = data["pools"].items()
        else:
            entries = [("stage-a", data)]
        for key, item in entries:
            p = Path(item["path"])
            choices = [source / role / p.name]
            for i, part in enumerate(p.parts):
                if part == role.split("/")[0]:
                    choices.append(source.joinpath(*p.parts[i:]))
            choices.append(p if p.is_absolute() else source / p)
            found = next((q for q in choices if q.is_file()), None)
            require(found is not None, f"Missing pool {role}/{p.name}")
            if item.get("sha256"):
                require(digest(found) == item["sha256"], f"Changed training pool {found.name}")
            item["path"] = str(found.resolve())
        result[name] = data
    return result


def retrain(ctx, panels, manifests, workers):
    dest = ctx.run / "foundation"
    for name, contents in manifests.items():
        p = dest / name
        if p.exists():
            require(read(p) == contents, f"Changed manifest {name}. Use a different --run-id.")
        else:
            dump(p, contents)
    src = ctx.foundation / "prepared/tokenizer.json"
    tok = dest / "prepared/tokenizer.json"
    if not tok.exists():
        shutil.copyfile(src, tok)
    require(digest(tok) == digest(src), "Unexpected tokenizer in run")
    for mode in ["pilot", "stage-a", "stage-b", "stage-b0", "stage-c"]:
        if mode == "stage-c" and not set(panels).intersection(("5b", "5c")):
            continue
        done = dest / "runs" / mode / "complete.json"
        if done.exists():
            continue
        if mode in ("pilot", "stage-a"):
            launch(
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={workers}",
                TRAIN / "train_foundation.py",
                "--mode",
                mode,
                "--root",
                dest,
                "--max-wall-seconds",
                "86400",
            )
        elif mode in ("stage-b", "stage-b0"):
            launch(TRAIN / "train_stage_b.py", "--mode", mode, "--root", dest, extra=gpu_env())
        else:
            launch(TRAIN / "train_stage_c.py", "--root", dest, extra=gpu_env())
        require(done.exists(), f"{mode} paused before completion. Resume with --run-id {ctx.run_id}.")
    return dest


def training(ctx, panels):
    require(not ctx.limit, "5a–c use a fixed set of concepts. Select other panels for --limit.")
    require_modules("numpy", "tqdm", "torch", "tokenizers", "transformers")
    if ctx.train:
        require_modules("requests", "pyarrow", "regex")
    if "5a" in panels:
        require_modules("lingua", "regex", "unicodedataplus", "emoji", "pandas", "matplotlib")
    if "5b" in panels:
        require_modules("regex")
    if "5c" in panels:
        require_modules("matplotlib")
    materials = ctx.raw / "unicode/materials.jsonl"
    base = ctx.foundation
    info = read(CONFIG / "foundation.json")
    data = {materials: info["materials_sha256"]}
    tokenizer = base / "prepared/tokenizer.json"
    files([tokenizer])
    if (base / "prepared/manifest.json").exists():
        data[tokenizer] = read(base / "prepared/manifest.json")["tokenizer_sha256"]
    if "5a" in panels:
        audit = base / "prepared/audit"
        files([ctx.wordlist, *[audit / (lang + ".jsonl") for lang in info["languages"]]])
        data[ctx.models / "lid-models/lid.176.bin"] = info["fasttext_sha256"]
        data.update({materials.parent / "source" / (k + ".xml"): v for k, v in info["cldr"].items()})
    check_hashes(data)
    cohort = [r["id"] for r in lines(materials) if r["domain"] != "formula"]
    require(len(set(cohort)) == len(cohort) == 1378, "Expected 1,378 concepts")
    visible = cuda(ctx, free_gib=20 if "5c" in panels else 0)
    if ctx.train:
        import torch.distributed as dist
        from .foundation.train_foundation import SEQUENCES_PER_STEP

        require(dist.is_nccl_available(), "Training requires PyTorch with NCCL support")
        # Every participating rank needs at least one sequence per update.
        workers = min(visible, SEQUENCES_PER_STEP)
        # Match the scratch-space checks in train_stage_b and train_stage_c.
        dest = ctx.run / "foundation"
        volume = next(path for path in (dest, *dest.parents) if path.exists())
        with_symbols = bool({"5b", "5c"}.intersection(panels))
        required = 200
        if not (dest / "runs/stage-b-pair/protocol.json").exists():
            required += 20
        elif with_symbols and not (dest / "runs/stage-c/protocol.json").exists():
            required += 8
        require(
            shutil.disk_usage(volume).free >= required * 1024**3,
            f"Training needs at least {required} GiB free on the volume containing {dest}",
        )
        config = pool_manifests(base, with_symbols)
    else:
        weights(base, panels)
    from tokenizers import Tokenizer  # noqa: F401
    from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: F401

    if "5a" in panels:
        import fasttext  # noqa: F401
    if "5b" in panels or ctx.train:
        import emoji  # noqa: F401
    if set(panels).intersection(("5a", "5b")):
        from transformers.cache_utils import Cache, DynamicLayer  # noqa: F401
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: F401

    def run():
        root = retrain(ctx, panels, config, workers) if ctx.train else base
        weights(root, panels)
        results = {}
        if {"5a", "5b"}.intersection(panels):
            study = ctx.run / "fig05/continuations"
            launch(
                "-m",
                "src.experiments.fig05_formation.continuations",
                root,
                materials.resolve(),
                study,
                ctx.models.resolve(),
                ctx.wordlist,
                base / "prepared/audit",
                *panels,
            )
        if "5a" in panels:
            plot = module(
                "new_incidence", ROOT / "plotting/fig05-formation/plot_nonenglish_response_incidence.py"
            )
            out = ctx.out("5a")
            obs = plot.read_observations(out, matched=False)
            rates = plot.checkpoint_rates(obs)
            require(len(rates) == 23 and len(obs) == 1378, "Incomplete language cohort")
            rates.to_csv(out / "language-rates.csv", index=False)
            results["language_checkpoints"] = len(rates)
        if "5b" in panels:
            p = ctx.out("5b")
            launch(
                EXP / "measure_output_symbol_incidence.py",
                "--baseline",
                study / "natural-eos",
                "--stage-c",
                study / "symbol-eos",
                "--output",
                p,
            )
            rates = rows(p / "checkpoint-symbol-rates.csv")
            require(
                len(rates) == 36 and all(int(r["n_outputs"]) == 1378 for r in rates),
                "Incomplete symbol cohort",
            )
            results["symbol_checkpoints"] = 18
        if "5c" in panels:
            work = ctx.out("5c")
            work.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(materials, work / "materials.jsonl")
            if not (work / "visual-manifest.json").exists():
                launch(TRAIN / "semantic-alignment/extract_visual_vectors.py", "--root", root, "--work", work)
            manifest = read(work / "visual-manifest.json")
            require(
                manifest["data_sha256"] == digest(materials) and len(manifest["concepts"]) == 8,
                "Incorrect concept selection",
            )
            plot = module("new_3d", ROOT / "plotting/fig05-formation/plot_representation_cases_3d.py")
            items, pairs = plot.coordinates(
                work, vector_file=work / "visual-vectors.npz", manifest_file=work / "visual-manifest.json"
            )
            results["concepts"] = len(items)
            results["mean_distances"] = [dist.tolist() for _, _, dist in pairs]
        return results

    source = f"pilot and Stage A on {workers} GPU(s)" if ctx.train else "local weight snapshots"
    return ctx.job(",".join(panels), f"{source}, 1,378 paired expressions", [], None, run)


def posttraining(ctx, panel):
    from .posttraining import prepare

    return prepare(ctx, panel)

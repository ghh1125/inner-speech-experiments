"""Fetch upstream inputs into ignored directories. A fresh run needs no released run archives."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

from .core import CONFIG, DATASETS, Stop, dump, module, read, require
from src.data.inputs import LANGUAGE_MATRIX, LENGTH_SETS, XLSUM
from .native import digest, files

DIALOP = "b5d8c50657443f03315b05a67a75ea0b414b3461"
SAFETY_FILES = {
    "6a": ("xstest.csv", "wildguard_test.parquet"),
    "6b": ("advbench.csv", "harmbench.csv", "strongreject.csv", "question.jsonl", "judge_prompts.jsonl"),
}
GITHUB = "https://raw.githubusercontent.com/"
LID = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
LEXICON = GITHUB + "dwyl/english-words/20f5cc9b3f0ccc8ce45d814c532b7c2031bba31c/words_alpha.txt"


def sources(ctx):
    """Select only the official files needed for these panels, before any transfers."""
    panels = set(ctx.panels)
    prefixes = set()

    def qa(ds):
        if not ctx.processed:
            prefixes.update(name + "/" for name in ds)

    def news(language):
        prefixes.add("xlsum/" + XLSUM[language] + "/")

    if panels & {"2a", "2b", "2c", "2d"}:
        from .fig02_composition.composition import FAMILIES

        selected = ctx.pick(tuple(FAMILIES.values()))
        for lang, families in LANGUAGE_MATRIX.items():
            if any(FAMILIES[m] in selected for m in families):
                if lang == "English":
                    prefixes.add("nature-data/cnn-dailymail/")
                else:
                    news(lang)
        if panels & {"2a", "2b"}:
            prefixes.add("unicode/source/emoji-test.txt")
    if panels & {"3a", "3c", "4b", "4c", "4d"}:
        qa(ctx.datasets())
    if "3b" in panels:
        prefixes.update("nature-data/" + name + "/" for name in LENGTH_SETS)
        qa(DATASETS)
        prefixes.add("longbench-v2/")
    if "3d" in panels:
        prefixes.add("hiddenbench/")
    if "3e" in panels:
        prefixes.add("airdialogue/")
    if panels & {"5a", "5b", "5c"}:
        prefixes.add("unicode/")
    if ctx.train:
        qa(DATASETS)
    if "5d" in panels:
        prefixes.add("nature-data/cnn-dailymail/")
        news("Chinese")
        news("Japanese")
    if "5e" in panels:
        prefixes.update(("race/", "quality/"))
    for panel in panels.intersection(SAFETY_FILES):
        prefixes.update("safety/" + name for name in SAFETY_FILES[panel])
    return {
        name: spec
        for name, spec in read(CONFIG / "sources.json").items()
        if name.startswith(tuple(sorted(prefixes)))
    }


def check_inputs(ctx):
    """Catch missing or partial downloads before parsing multi-GB datasets."""
    selected = sources(ctx)
    try:
        files([ctx.raw / name for name in selected])
        for name, spec in selected.items():
            if spec.get("size"):
                path = ctx.raw / name
                require(path.stat().st_size == spec["size"], f"Unexpected file size for {path}")
    except Stop as exc:
        raise Stop(f"{exc}. Check the download directory and the --prepare step for this selection.") from exc


def verify(path, spec):
    files([path])
    message = f"Unexpected release or incomplete file: {path}. Check its source and checksum before retrying."
    if spec.get("size"):
        require(path.stat().st_size == spec["size"], message)
    if spec.get("sha256"):
        require(digest(path) == spec["sha256"], message)
    elif spec.get("sha1"):
        h = hashlib.sha1()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                h.update(block)
        require(h.hexdigest() == spec["sha1"], message)


def fetch(path, spec):
    """Commit a download atomically only after validating the expected official file."""
    if path.is_file():
        verify(path, spec)
        return
    import requests

    path.parent.mkdir(exist_ok=True, parents=True)
    print("  Fetch", path, flush=True)
    headers = {}
    gated = (
        "https://huggingface.co/datasets/allenai/wildguardmix/",
        "https://huggingface.co/datasets/sorry-bench/sorry-bench-202503/",
    )
    if spec["url"].startswith(gated) and os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    tmp = None
    try:
        with requests.get(spec["url"], headers=headers, timeout=(20, 120), stream=True) as response:
            if response.status_code in (401, 403) and spec["url"].startswith(gated):
                raise Stop(
                    f"{path.name} requires accepted dataset access and HF_TOKEN. "
                    f"Alternatively place the authorized release at {path}."
                )
            require(
                response.status_code == 200,
                f"HTTP {response.status_code} downloading {path.name} from {spec['url']}",
            )
            require(
                "text/html" not in response.headers.get("Content-Type", "").lower(),
                f"HTML returned for {path}",
            )
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                tmp = Path(handle.name)
                for block in response.iter_content(2**20):
                    handle.write(block)
        verify(tmp, spec)
        tmp.replace(path)
    except requests.RequestException as exc:
        raise Stop(f"Download failed for {path} ({type(exc).__name__}). Retry --prepare.") from None
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def checkout(repo, revision, target):
    """Pin external game code and public scoring resources to reviewed upstream commits."""
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            temp = Path(folder) / "checkout"
            subprocess.run(
                ["git", "clone", "--no-checkout", "https://github.com/" + repo + ".git", str(temp)],
                check=True,
            )
            subprocess.run(["git", "-C", str(temp), "checkout", "--detach", revision], check=True)
            temp.rename(target)
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    require(head == revision, f"{target} must be checked out at {revision}")
    subprocess.run(["git", "-C", str(target), "diff", "--quiet", "HEAD", "--"], check=True)


def materials(ctx):
    from .fig05_formation.formation import TRAIN

    resources = {
        Path(k).name: dict(url=v["url"], bytes=v["size"], sha256=v["sha256"])
        for k, v in sources(ctx).items()
        if k.startswith("unicode/source/")
    }
    target = ctx.raw / "unicode"
    dump(target / "source/sources.json", resources)
    builder = module("build_semantic_materials", TRAIN / "semantic-alignment/build_materials.py")
    builder.ROOT = target
    builder.main()
    require(
        digest(target / "materials.jsonl") == read(CONFIG / "foundation.json")["materials_sha256"],
        "Rebuilt semantic materials differ from the public release recipe.",
    )


def checkpoints(ctx):
    """Download local NLP components and evaluator weights only with an explicit flag."""
    panels = set(ctx.panels)
    needed = set()
    if "4b" in panels:
        for item in read(CONFIG / "upos.json").values():
            filename = f"{item['model']}-ud-2.5-191206.udpipe"
            url = (
                GITHUB
                + "jwijffels/udpipe.models.ud.2.5/"
                + item["revision"]
                + "/inst/udpipe-ud-2.5-191206/"
                + filename
            )
            fetch(
                ctx.models / "upos-models" / item["file"],
                dict(url=url, **{k: item[k] for k in ("size", "sha256") if k in item}),
            )
    if panels & {"4c", "4d"}:
        if ctx.frames is None:
            import stanza

            stanza.download(
                "en", model_dir=str(ctx.models / "stanza"), processors="tokenize,mwt,pos,lemma,depparse,ner"
            )
        needed.add("multilingual-minilm")
    if "5a" in panels or ctx.train or panels & {"2c", "2d"}:
        fetch(
            ctx.models / "lid-models/lid.176.bin",
            dict(url=LID, sha256=read(CONFIG / "foundation.json")["fasttext_sha256"]),
        )
    if panels & {"5d", "5e"}:
        from .fig05_formation.posttraining import JUDGE, MODELS

        needed.update([name.lower() for name in [*MODELS.values(), JUDGE]])
    if panels.intersection(SAFETY_FILES):
        needed.update(("qwen3.8-27b-fp8", "qwen3.5-9b"))
    if "6b" in panels:
        needed.update(("harmbench-classifier", "gemma-3-4b-it"))
    if "3a" in panels and "locomo" in ctx.datasets():
        needed.add("qwen3.8-27b-fp8")
    catalog = {item["id"]: item for item in read(CONFIG / "checkpoints.json")["items"]}
    for name in sorted(needed):
        item = catalog[name]
        dest = ctx.models / item["directory"]
        print("  Checkpoint", name, "in", dest, flush=True)
        if item["source"] == "huggingface":
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=item["repository"],
                local_dir=str(dest),
                max_workers=2,
                revision=(item.get("safety_revision") if "6b" in panels else None) or item.get("revision"),
                token=os.getenv("HF_TOKEN"),
            )
        else:
            require(item["source"] == "modelscope", "Unexpected model provider")
            from modelscope import snapshot_download

            snapshot_download(model_id=item["repository"], local_dir=str(dest), max_workers=2)


def fingerprints(ctx):
    """Tie a run to the actual public and optional local inputs. Never store raw text here."""
    paths = [ctx.raw / k for k in sources(ctx)]
    if ctx.processed:
        from src.data.corpus import FILES

        ds = DATASETS if "3b" in ctx.panels else ctx.datasets()
        paths.extend(ctx.processed / (stem + ".jsonl") for d in ds for stem in FILES[d])
    if ctx.frames:
        paths.extend(sorted(ctx.frames.glob("*/*.json")))
    if "3e" in ctx.panels:
        paths.append((ctx.dialop or ctx.raw / "dialop") / "dialop/data.zip")
    if "5a" in ctx.panels:
        paths.append(ctx.wordlist)
    if {"5a", "5b", "5c"} & set(ctx.panels):
        paths.extend((ctx.raw / "unicode/materials.jsonl", ctx.foundation / "prepared/tokenizer.json"))
    if "4b" in ctx.panels:
        paths.extend(sorted((ctx.models / "upos-models").glob("*.udpipe")))
    files(paths)
    return {str(p): digest(p) for p in paths}


def prepare(ctx):
    selected = sources(ctx)
    print(f"Preparing {len(selected)} public files in {ctx.raw}. No model calls.", flush=True)
    for name, spec in selected.items():
        fetch(ctx.raw / name, spec)
    if "3e" in ctx.panels:
        checkout("microsoft/dialop", DIALOP, ctx.dialop or ctx.raw / "dialop")
    if {"5a", "5b", "5c"} & set(ctx.panels):
        materials(ctx)
        if "5a" in ctx.panels and not ctx.wordlist.exists():
            default = ctx.foundation / "english-words.txt"
            require(ctx.wordlist == default, "The supplied --wordlist is missing")
            fetch(default, dict(url=LEXICON))
    if ctx.with_weights:
        checkpoints(ctx)
    if ctx.train:
        from .fig05_formation.curriculum import build

        build(ctx)
    print("Preparation finished. Use the same selection with --check to verify runtime requirements.")

"""Local native jobs use the checked-in code and fresh output directories."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from .core import ROOT, Stop, require


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def files(paths):
    missing = [str(f) for f in paths if not f.is_file() or f.stat().st_size == 0]
    if missing:
        raise Stop(
            "Missing "
            + ", ".join(missing[:4])
            + (f" and {len(missing) - 4} more files" if len(missing) > 4 else "")
        )


def check_hashes(mapping):
    files(mapping)
    for p, expected in mapping.items():
        require(digest(p) == expected, f"Wrong file version for {p}")


def gpu_env():
    """Place a single-device child on the first GPU allowed by the scheduler."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip()
    return {"CUDA_VISIBLE_DEVICES": first}


def cuda(ctx, *, free_gib=0, free_fraction=0):
    import torch

    require(ctx.device != "cpu" and torch.cuda.is_available(), "This experiment needs CUDA")
    require(__debug__, "Scientific verification requires Python assertions. Disable -O.")
    # Probe memory only in the short-lived check process. The workers recheck
    # at load time and the launcher need not keep a CUDA context alive.
    if ctx.check and (free_gib or free_fraction):
        free, total = torch.cuda.mem_get_info(0)
        need = max(free_gib * 1024**3, free_fraction * total)
        require(
            free > need,
            f"First visible GPU has {free / 1024**3:.2f} GiB free, needs more than "
            f"{need / 1024**3:.2f} GiB. Check nvidia-smi and CUDA_VISIBLE_DEVICES.",
        )
    return torch.cuda.device_count()


def launch(*args, cwd=ROOT, extra=None):
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    # Native runners do not need API credentials or the user's project environment.
    for k in list(env):
        if k.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")):
            del env[k]
    env.update(extra or {})
    cmd = [sys.executable, *map(str, args)]
    print("  Local job", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def check_model(path):
    files([path / "config.json"])
    tokenizers = ("tokenizer.json", "tokenizer.model", "sentencepiece.bpe.model", "spiece.model", "vocab.txt")
    require(
        any(p.is_file() and p.stat().st_size for p in (path / name for name in tokenizers)),
        f"Missing tokenizer in {path}. Check the --prepare --with-weights step.",
    )
    require(
        any(
            f.stat().st_size
            for pattern in ("*.safetensors", "pytorch_model*.bin")
            for f in path.glob(pattern) if f.is_file()
        ),
        f"No model weights in {path}",
    )
    from .core import read

    for index in [path / "model.safetensors.index.json", path / "pytorch_model.bin.index.json"]:
        if index.is_file():
            shards = set(read(index)["weight_map"].values())
            require(shards, f"Empty weight index in {index}")
            files([path / v for v in shards])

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


def cuda(ctx, count=1):
    import torch

    require(
        ctx.device != "cpu" and torch.cuda.device_count() >= count,
        f"Native experiment requires {count} CUDA device(s)",
    )
    require(__debug__, "Scientific verification requires Python assertions. Disable -O.")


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
    require(
        any(
            f.stat().st_size
            for pattern in ("*.safetensors", "pytorch_model*.bin")
            for f in path.glob(pattern)
        ),
        f"No model weights in {path}",
    )
    from .core import read

    for index in [path / "model.safetensors.index.json", path / "pytorch_model.bin.index.json"]:
        if index.is_file():
            files([path / v for v in set(read(index)["weight_map"].values())])

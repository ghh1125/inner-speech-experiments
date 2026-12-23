"""Public corpus preparation for the optional foundation-training run."""

from __future__ import annotations

import shutil
import unicodedata

from src.experiments.core import CONFIG, DATASETS, dump, read, require, sha
from src.data.corpus import corpus
from .formation import TRAIN
from src.experiments.native import check_hashes, launch


def build(ctx):
    root = ctx.foundation
    root.mkdir(exist_ok=True, parents=True)
    require(
        shutil.disk_usage(root).free > 200 * 1024**3,
        "The training corpus builders require over 200 GiB free.",
    )
    lid = ctx.models / "lid-models/lid.176.bin"
    check_hashes({lid: read(CONFIG / "foundation.json")["fasttext_sha256"]})
    (root / "tools").mkdir(exist_ok=True)
    target = root / "tools/lid.176.bin"
    if not target.exists():
        target.symlink_to(lid)
    check_hashes({target: read(CONFIG / "foundation.json")["fasttext_sha256"]})
    # Rebuild exclusion hashes locally from public test texts. No private paired corpus is required.
    texts = {r["source_text"] for ds in DATASETS for r in corpus(ctx.raw, ctx.processed, ds)}
    excluded = dict(
        exact_sha256=sorted(sha(t) for t in texts),
        normalized_sha256=sorted({sha(unicodedata.normalize("NFC", " ".join(t.split()))) for t in texts}),
        rule="Full document exclusion from the selected public QA cohorts",
    )
    manifest = root / "existing-source-exclusions.json"
    if manifest.exists():
        require(read(manifest) == excluded, "Use a new --foundation directory for changed exclusion sets")
    else:
        dump(manifest, excluded)

    def step(name, folder=root, *args):
        launch(TRAIN / (name + ".py"), "--root", folder, *args)

    if not (root / "prepared/manifest.json").exists():
        step("collect_candidates", root / "candidates")
        step("prepare_foundation")
    step("build_stage_a")
    if {"5b", "5c"}.intersection(ctx.panels):
        step("build_later_pools")
        if not (root / "stage-c-contexts/manifest.json").exists():
            step("build_stage_c_contexts")
    else:
        step("build_later_pools", root, "--jobs", "en,zh,ja,ko")

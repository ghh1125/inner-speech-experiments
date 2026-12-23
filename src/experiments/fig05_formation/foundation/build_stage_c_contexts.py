#!/usr/bin/env python3
"""Create no-repeat Stage-C windows with a target form inside each natural context.

The existing emoji and math pools were built at document level.  A fixed-size
training window cut blindly from their flattened token streams can therefore
miss the emoji or formula that caused the document to enter the pool.  This
builder rewrites those public-source documents into fixed 2,049-token windows.
Every window begins with a short natural-language span that contains the target
form, then fills the remaining space with non-overlapping natural text from the
same frozen source pools.  Each source token is used at most once.
"""

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import emoji
import numpy as np
from tokenizers import Tokenizer

from train_foundation import BATCH_TOKENS, SEQ
from train_stage_b import save, sha, storage_guard


TARGET_STEPS = math.ceil(80_000_000 / BATCH_TOKENS)
WINDOWS_PER_KIND = TARGET_STEPS * 32
WINDOW = SEQ + 1
ANCHOR_MAX = 512
FORMULA = re.compile(r"\\(?:frac|sum|int|sqrt|begin|alpha|beta)\b|\$\$|[∑∫√]|\w\s*[=<>]\s*\w")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def has_target(text, kind):
    return bool(emoji.emoji_list(text)) if kind == "emoji" else bool(FORMULA.search(text))


def target_character_offset(text, kind):
    if kind == "emoji":
        matches = emoji.emoji_list(text)
        return matches[0]["match_start"] if matches else None
    match = FORMULA.search(text)
    return match.start() if match else None


def anchor_span(tokenizer, ids, kind):
    """Return a <=512-token span that is verified to retain the source target."""
    text = tokenizer.decode(ids.tolist())
    offset = target_character_offset(text, kind)
    if offset is None:
        return None
    approximate = len(tokenizer.encode(text[:offset]).ids)
    candidates = [approximate] + [max(0, approximate + delta) for delta in range(-16, 17) if delta]
    for centre in candidates:
        start = max(0, min(centre - ANCHOR_MAX // 2, max(0, len(ids) - ANCHOR_MAX)))
        end = min(len(ids), start + ANCHOR_MAX)
        span = ids[start:end]
        if len(span) and has_target(tokenizer.decode(span.tolist()), kind):
            return int(start), int(end)
    return None


def source_specs(root):
    emoji_sources = []
    for manifest_path in sorted((root / "later-pools").glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("train_ready"):
            continue
        for key, item in manifest.get("pools", {}).items():
            if key.startswith("emoji_"):
                emoji_sources.append((key, item, manifest_path.parent / f"{key}.sources.jsonl"))
    formula_manifest = json.loads((root / "later-pools" / "math_en" / "manifest.json").read_text(encoding="utf-8"))
    if not formula_manifest.get("train_ready"):
        raise RuntimeError("math_en is not train-ready")
    return {
        "emoji": emoji_sources,
        "formula": [("math_en", formula_manifest["pools"]["math_en"], root / "later-pools" / "math_en" / "math_en.sources.jsonl")],
    }


def records_for_kind(root, tokenizer, kind, specs):
    records = []
    source_arrays = {}
    for pool_key, item, source_path in specs:
        path = Path(item["path"])
        if not path.exists() or path.stat().st_size != int(item["tokens"]) * 4 or sha(path) != item["sha256"]:
            raise RuntimeError(f"Corrupt source pool: {pool_key}")
        source_arrays[pool_key] = np.memmap(path, dtype="<u4", mode="r")
        with source_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                offset, length = int(row["token_offset"]), int(row["token_length"])
                ids = np.asarray(source_arrays[pool_key][offset:offset + length], dtype=np.uint32)
                if len(ids) and int(ids[-1]) == 2:
                    ids = ids[:-1]
                if not len(ids):
                    continue
                span = anchor_span(tokenizer, ids, kind)
                if span is None:
                    raise RuntimeError(f"{kind} target missing after tokenization: {row['text_sha256']}")
                start, end = span
                records.append({
                    "pool": pool_key,
                    "offset": offset,
                    "length": length,
                    "anchor_start": start,
                    "anchor_end": end,
                    "text_sha256": row["text_sha256"],
                })
    records.sort(key=lambda row: digest(f"stage-c-anchor-260924:{row['text_sha256']}"))
    return records, source_arrays


def write_windows(root, tokenizer, kind, specs, destination):
    records, arrays = records_for_kind(root, tokenizer, kind, specs)
    if len(records) < WINDOWS_PER_KIND:
        raise RuntimeError(f"{kind} has {len(records)} target documents; requires {WINDOWS_PER_KIND}")
    anchors = records[:WINDOWS_PER_KIND]
    anchor_by_document = {(row["pool"], row["offset"]): row for row in anchors}

    # All unselected content and the non-anchor parts of selected documents are
    # available as filler.  Ordering is deterministic, and no source range can
    # enter both an anchor and the filler stream.
    filler = []
    for row in records:
        document = (row["pool"], row["offset"])
        selected = anchor_by_document.get(document)
        raw_length = row["length"]
        if selected is None:
            filler.append((row["pool"], row["offset"], raw_length))
        else:
            if selected["anchor_start"]:
                filler.append((row["pool"], row["offset"], selected["anchor_start"]))
            tail = raw_length - selected["anchor_end"]
            if tail:
                filler.append((row["pool"], row["offset"] + selected["anchor_end"], tail))
    filler.sort(key=lambda item: digest(f"stage-c-filler-260924:{item[0]}:{item[1]}:{item[2]}"))
    filler_index, filler_offset = 0, 0
    output_path = destination / f"{kind}.windows.bin"
    temporary = output_path.with_suffix(".bin.tmp")
    audit_path = destination / f"{kind}.audit.jsonl"
    written, raw_source_tokens, audits = 0, 0, []

    def take_filler(count):
        nonlocal filler_index, filler_offset, raw_source_tokens
        pieces = []
        while count:
            if filler_index >= len(filler):
                raise RuntimeError(f"{kind} source tokens exhausted while filling context windows")
            pool, start, length = filler[filler_index]
            available = length - filler_offset
            use = min(count, available)
            array = arrays[pool]
            pieces.append(np.asarray(array[start + filler_offset:start + filler_offset + use], dtype=np.uint32))
            raw_source_tokens += use
            filler_offset += use
            count -= use
            if filler_offset == length:
                filler_index += 1
                filler_offset = 0
        return pieces

    with temporary.open("wb") as binary, audit_path.open("w", encoding="utf-8") as audit:
        for ordinal, row in enumerate(anchors):
            array = arrays[row["pool"]]
            anchor = np.asarray(array[row["offset"] + row["anchor_start"]:row["offset"] + row["anchor_end"]], dtype=np.uint32)
            anchor_text = tokenizer.decode(anchor.tolist())
            if not has_target(anchor_text, kind):
                raise RuntimeError(f"{kind} anchor verification failed")
            pieces = [anchor]
            raw_source_tokens += len(anchor)
            used = len(anchor)
            # An explicit EOS separates the target-bearing local context from
            # unrelated filler fragments.  It is a tokenizer special token, not
            # an authored mixed-expression example.
            if used < WINDOW:
                pieces.append(np.asarray([2], dtype=np.uint32))
                used += 1
            pieces.extend(take_filler(WINDOW - used))
            window = np.concatenate(pieces)
            if len(window) != WINDOW:
                raise RuntimeError("Window length mismatch")
            binary.write(window.astype("<u4", copy=False).tobytes())
            written += 1
            if len(audits) < 100:
                record = {
                    "ordinal": ordinal,
                    "source_pool": row["pool"],
                    "text_sha256": row["text_sha256"],
                    "anchor_tokens": int(len(anchor)),
                    "anchor_has_target": True,
                    "window_token_count": WINDOW,
                }
                audits.append(record)
                audit.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output_path)
    return {
        "path": str(output_path),
        "sha256": sha(output_path),
        "windows": written,
        "input_tokens": written * SEQ,
        "stored_tokens": written * WINDOW,
        "raw_source_tokens_used": raw_source_tokens,
        "target_context": f"Each window begins with <= {ANCHOR_MAX} target-containing natural-language tokens.",
        "audit": str(audit_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    destination = root / "stage-c-contexts"
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("train_ready"):
            print(json.dumps({"state": "ready", "pools": manifest["pools"]}, ensure_ascii=False), flush=True)
            return
        raise RuntimeError("Existing Stage-C context manifest is not ready; inspect it before rebuilding")
    destination.mkdir(parents=True, exist_ok=True)
    storage_guard(root, 2 * 1024**3)
    prep = json.loads((root / "prepared" / "manifest.json").read_text(encoding="utf-8"))
    tokenizer_path = root / "prepared" / "tokenizer.json"
    if sha(tokenizer_path) != prep["tokenizer_sha256"]:
        raise RuntimeError("Frozen tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    specs = source_specs(root)
    pools = {}
    for kind in ("emoji", "formula"):
        pools[kind] = write_windows(root, tokenizer, kind, specs[kind], destination)
        print(json.dumps({"kind": kind, **pools[kind]}, ensure_ascii=False), flush=True)
    if any(item["windows"] != WINDOWS_PER_KIND for item in pools.values()):
        raise RuntimeError("Context pool count mismatch")
    manifest = {
        "version": "stage-c-target-contexts-v1",
        "state": "ready",
        "train_ready": True,
        "tokenizer_sha256": prep["tokenizer_sha256"],
        "window_tokens": WINDOW,
        "input_tokens_per_window": SEQ,
        "windows_per_kind": WINDOWS_PER_KIND,
        "target_steps": TARGET_STEPS,
        "pools": pools,
        "source_note": "Emoji and formula source documents are natural text. Each stored window starts with verified target-bearing local context and uses no repeated source-token range.",
        "formula_note": "math_en is the ready formula/symbol source. math_zh is excluded because its pool preparation did not complete.",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save(manifest_path, manifest)
    print(json.dumps({"state": "ready", "pools": pools}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

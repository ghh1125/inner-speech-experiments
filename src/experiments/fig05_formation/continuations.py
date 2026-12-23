"""Worker process for the two full-response studies in Figure 5."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from src.experiments.core import CONFIG, ROOT, dump, lines, read, require
from .formation import EXP
from src.experiments.native import digest


def loop_review(tokenizer, evidence):
    """Validate each new sample independently, without assigning historical labels."""

    def review(rows):
        changed = False
        for row in rows:
            if row["stopped_eos"] or row["n_tokens"] < 29146 or row.get("stop_reason") == "repetition":
                continue
            ids = row["generated_token_ids"][-1536:]
            blocks = [ids[i : i + 512] for i in range(0, 1536, 512)]
            if not all(
                len(set(x)) <= 7 and tokenizer.decode(x, skip_special_tokens=True).strip() for x in blocks
            ):
                continue
            details = [evidence(x, tokenizer) for x in blocks]
            if not all(x["quote_share_nonspace"] >= 0.98 for x in details):
                continue
            row["stop_reason"] = "repetition"
            row["stop_review"] = {
                k: row[k]
                for k in (
                    "branch",
                    "additional_tokens",
                    "concept_id",
                    "n_tokens",
                    "stopped_eos",
                    "stop_reason",
                )
            }
            row["stop_review"].update(
                last_three_512_token_blocks_oldest_first=details,
                decoded_tail_180_characters=row["generated_text"][-180:],
            )
            changed = True
        return changed

    return review


def labels(study, materials, tokenizer, root, models, wordlist, audit):
    import analyze_nature_context_languages  # noqa: F401 - preload checked-in dependency
    import detect_nonenglish_in_output as detector
    import label_natural_eos_outputs as label
    from generate_full_concept_responses import read_jsonl

    target = study.parent / "5a"
    (target / "labels").mkdir(exist_ok=True, parents=True)
    classifier = detector.Detector(
        models / "lid-models/lid.176.bin", wordlist, materials.parent / "source", audit
    )
    ids = {r["id"] for r in lines(materials) if r["domain"] != "formula"}
    source = study / "natural-eos"
    shards = sorted(source.glob("*.jsonl.gz"))
    require(len(shards) == 23, "Missing language checkpoints")
    entries = {}
    for p in shards:
        for r in read_jsonl(p):
            if not r["stopped_eos"]:
                entries[(r["branch"], r["additional_tokens"], r["concept_id"])] = r["stop_review"]
        dest = target / "labels" / p.name.replace(".jsonl.gz", ".csv.gz")
        label.classify_checkpoint(p, dest, tokenizer, classifier, ids, partial=dest, repetitions=entries)
    info = read(CONFIG / "foundation.json")
    info.update(
        wordlist_sha256=digest(wordlist),
        tokenizer_sha256=digest(root / "prepared/tokenizer.json"),
        language_reference_sha256={f.name: digest(f) for f in audit.glob("*.jsonl")},
        detector_sha256=digest(EXP / "detect_nonenglish_in_output.py"),
        stop_rule="Automated recheck of three 512-token quote blocks after 29,146 tokens. "
        "Original decisions were reviewed manually.",
    )
    dump(target / "repetition-stops.json", dict(rows=list(entries.values()), rule=info["stop_rule"]))
    label.final_summary(SimpleNamespace(input=target), {p.name for p in shards}, info, entries)


def run(root, materials, study, models, wordlist, audit, panels):
    sys.path[:0] = [str(EXP), str(ROOT / "src/experiments/shared")]
    import generate_concept_continuations as prefix
    import generate_natural_eos as natural
    from finalize_repeated_continuations import evidence
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "prepared/tokenizer.json"))
    review = loop_review(tok, evidence)
    prefix.run(root, materials, study / "prefixes", 160, 0, 1)
    natural.run(root, materials, study / "prefixes", study / "natural-eos", 384, 0, 1, review_rows=review)
    if "5a" in panels:
        labels(study, materials, tok, root, models, wordlist, audit)
    if "5b" in panels:
        from generate_symbol_training_responses import symbol_checkpoints

        prefix.checkpoint_order = natural.checkpoint_order = symbol_checkpoints
        prefix.run(root, materials, study / "symbol-prefixes", 160, 0, 1)
        natural.run(
            root, materials, study / "symbol-prefixes", study / "symbol-eos", 384, 0, 1, review_rows=review
        )
        require(
            len(list((study / "symbol-eos").glob("symbol-*.jsonl.gz"))) == 6, "Missing symbol checkpoints"
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:7]), sys.argv[7:])

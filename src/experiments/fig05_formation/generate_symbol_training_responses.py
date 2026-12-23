"""Generate full responses to the panel-a prompts after symbol and emoji training."""

import argparse
import json
from pathlib import Path

import generate_concept_continuations as prefix_sampler
import generate_natural_eos as response_sampler


def symbol_checkpoints(root):
    stage = root / "runs" / "stage-c"
    steps = (39, 77, 153, 306, 458, 611)
    return [
        ("symbol", 800063488 + step * 131072,
         stage / ("weights-final.pt" if step == 611 else f"weights-{step}.pt"))
        for step in steps
    ]


def apply_stop_decisions(rows, decisions_file):
    if not decisions_file.is_file():
        return False
    decisions = {(d['additional_tokens'], d['concept_id']): d
                 for d in json.loads(decisions_file.read_text())}
    changed = False
    for row in rows:
        if row['stopped_eos'] or row.get('stop_reason') in ('repetition', 'both_forms_observed'):
            continue
        matched = decisions.get((row['additional_tokens'], row['concept_id']))
        if matched:
            reason = matched['stop_reason']
            assert reason in ('repetition', 'both_forms_observed')
            assert 2 not in row['generated_token_ids']
            row['stop_reason'] = reason
            row['stop_review'] = matched
            changed = True
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=384)
    args = parser.parse_args()
    assert 0 <= args.slot < args.workers
    materials = args.root / "analysis" / "semantic-alignment" / "materials.jsonl"
    prefixes = args.out / "prefixes"
    prefix_sampler.checkpoint_order = symbol_checkpoints
    response_sampler.checkpoint_order = symbol_checkpoints
    prefix_sampler.run(args.root, materials, prefixes, 160, args.slot, args.workers)
    response_sampler.run(args.root, materials, prefixes, args.out / "natural-eos",
                         args.batch_size, args.slot, args.workers,
                         review_rows=lambda rows: apply_stop_decisions(rows, args.out / "stop-decisions.json"))


if __name__ == "__main__":
    main()

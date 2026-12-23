"""Rebuild panels 3d and 3e from final ballots and individual dialogue metrics."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from run_hiddenbench import ROOT, QWEN, load_plan

DATA = ROOT / "results/fig03-utility"
ARMS = ("NL", "IS")


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def teams(path, model):
    if path.is_dir():
        for p in sorted(path.glob(f"*_{model}_*.json")):
            yield json.loads(p.read_text())
    else:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)


def hiddenbench(source, model=QWEN):
    plan = load_plan()
    grouped = defaultdict(dict)
    for row in teams(source, model):
        n, case, arm = row["agents"], row["case"], row["arm"]
        spec = plan["tasks"][case]["task"]
        if row["model"] != model or arm not in ARMS or n not in plan["team_sizes"]:
            raise ValueError("Unexpected team in the fixed experiment")
        if case in grouped[n, arm]:
            raise ValueError(f"Duplicate team {case}/{arm}/{n}")
        votes, tokens = row["seat_votes"], row["final_input_tokens"]
        if (len(votes) != n or len(tokens) != n or any(type(x) is not int or x <= 0 for x in tokens)
                or set(votes) - set(spec["possible_answers"]) or row["correct_answer"] != spec["correct_answer"]):
            raise ValueError(f"Incomplete team or incorrect key for {case}/{arm}/{n}")
        right = votes.count(spec["correct_answer"])
        passed = int(2 * right > n)
        if (right, passed) != (row["correct_seats"], row["team_correct"]):
            raise ValueError("Recorded vote counts disagree with the ballots")
        grouped[n, arm][case] = (passed, sum(tokens))
    output = []
    for n in plan["team_sizes"]:
        for arm in ARMS:
            if grouped[n, arm].keys() != plan["tasks"].keys():
                raise ValueError(f"Incomplete pairing at {n} seats, {arm}")
            correct, totals = zip(*grouped[n, arm].values())
            output.append(dict(model=model, dataset="HiddenBench", agents=n, condition=arm,
                               paired_tasks=len(correct), team_correct=sum(correct),
                               team_accuracy_pct=100 * sum(correct) / len(correct),
                               mean_final_input_tokens_per_team=mean(totals)))
    return output


def cross_model(rows):
    results = []
    expected = (("AirDialogue", 99, 2, 2), ("DialOp Mediation", 30, 3, 1))
    if len(rows) != sum(n * rotations * 2 for _, n, _, rotations in expected):
        raise ValueError("Unexpected episode count")
    for name, n, agents, rotations in expected:
        previous = None
        for arm in ARMS:
            group = [r for r in rows if r["dataset"] == name and r["condition"] == arm]
            pairs = {(r["scenario"], r["role_order"]) for r in group}
            if (len(group) != n * rotations or len(pairs) != len(group)
                    or len({a for a, _ in pairs}) != n
                    or any(sum(a == x for a, _ in pairs) != rotations for x, _ in pairs)
                    or (previous is not None and pairs != previous)):
                raise ValueError(f"Unpaired or duplicate episodes for {name}")
            previous = pairs
            def avg(k):
                return mean(float(r[k]) for r in group)
            if not all(float(r["success"]) in (0, 1) for r in group):
                raise ValueError("Nonbinary dialogue outcome")
            success = 100 * avg("success")
            results.append(dict(dataset=name, condition=arm, paired_scenarios=n, agents=agents,
                                success_pct=success, failure_pct=100-success, actions=avg("actions"),
                                input_tokens=avg("input_tokens"), output_tokens=avg("output_tokens"),
                                call_seconds=avg("call_seconds"), data_sent_kbit=avg("wire_bits")/1000))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/calculations/fig03")
    parser.add_argument("--teams", type=Path, help="Use completed JSON team files from a new HiddenBench run")
    args = parser.parse_args()
    source = args.teams or DATA / "hiddenbench/teams.jsonl.gz"
    write(args.output / f"hiddenbench-{QWEN}.csv", hiddenbench(source))
    # Each retained AirDialogue scenario has both role orders and both conditions.
    with (DATA / "cross-model/dialogues.csv").open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    write(args.output / "cross-model.csv", cross_model(records))


if __name__ == "__main__":
    main()

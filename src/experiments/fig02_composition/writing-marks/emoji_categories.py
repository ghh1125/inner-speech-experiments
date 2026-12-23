"""Pool Figure 2c emoji occurrences by visual type across the eight-model cohort.

Pass --emoji-test the Unicode 16.0 file from
https://www.unicode.org/Public/emoji/16.0/emoji-test.txt.
The input counts come from count.py and already combine presentation variants.
"""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[4]
PLOTS = REPO / "build/plots"
MODELS = {"GPT", "Gemini", "DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao"}
UNICODE_SHA256 = "24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697"
GROUP_LABELS = {
    "Flags": "Flags",
    "Smileys & Emotion": "Expressions & gestures",
    "People & Body": "People & body",
    "Animals & Nature": "Nature & weather",
    "Travel & Places": "Places & transport",
    "Objects": "Objects & tools",
    "Activities": "Sports & leisure",
    "Food & Drink": "Food & dining",
    "Symbols": "Arrows, signs & shapes",
}

# Cross-group pictograms with explicit warning, stop, rescue or check/cross designs.
# Ordinary skulls stay in Unicode's smileys group. Crossbones denote the hazard sign.
WARNING_CHECK_MARKS = set("☠🛑🚨🆘☑✔✅❌❎")


def category(mark, group, subgroup):
    if subgroup == "warning" or mark in WARNING_CHECK_MARKS:
        return "Warnings & checks"
    if subgroup.startswith("hand") or subgroup == "person-gesture":
        return "Expressions & gestures"
    if subgroup == "sky & weather":
        return "Nature & weather"
    if subgroup == "time" or mark == "🧳":
        return "Objects & tools"
    if mark in {"🚦", "🚥"}:
        return "Arrows, signs & shapes"
    return GROUP_LABELS[group]


def emoji_metadata(path):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != UNICODE_SHA256:
        raise ValueError("The emoji reference must be the pinned Unicode 16.0 emoji-test.txt.")
    lookup = {}
    for line in contents.decode("utf-8").splitlines():
        if line.startswith("# group: "):
            group = line.removeprefix("# group: ")
        elif line.startswith("# subgroup: "):
            subgroup = line.removeprefix("# subgroup: ")
        elif line and not line.startswith("#"):
            codepoints, tail = line.split(";", 1)
            status, description = tail.split("#", 1)
            if status.strip() != "fully-qualified":
                continue
            mark = "".join(chr(int(s, 16)) for s in codepoints.split()).replace("\ufe0f", "")
            name = description.strip().split(maxsplit=2)[2]
            lookup[mark] = (name, group, subgroup)
    return lookup


def pool_counts(directory):
    counts = Counter()
    group_totals = Counter()
    with (directory / "counts.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["category"] == "Emoji":
                count = int(row["count"])
                counts[row["mark"]] += count
                group_totals[row["input_language"], row["model"]] += count

    with (directory / "emoji-concentration.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = list(csv.DictReader(f))
    expected = {(r["input_language"], r["model"]): int(r["emoji_events"]) for r in groups}
    if {r["model"] for r in groups} != MODELS or len(expected) != 36:
        raise ValueError("Expected all 36 language/model groups across eight models.")
    if sum(int(r["n"]) for r in groups) != 7097 or dict(group_totals) != expected:
        raise ValueError("Emoji counts disagree with the Figure 2 cohort summary.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emoji-test", type=Path, required=True)
    parser.add_argument("--counts-dir", type=Path, default=PLOTS / "fig02b-writing-marks")
    parser.add_argument("--output", type=Path, default=PLOTS / "fig02-mark-categories/emoji-items.csv")
    args = parser.parse_args()

    metadata = emoji_metadata(args.emoji_test)
    counts = pool_counts(args.counts_dir)
    rows = []
    totals = Counter()
    for mark, count in counts.items():
        name, group, subgroup = metadata[mark]
        label = category(mark, group, subgroup)
        rows.append(dict(category=label, mark=mark, count=count, name=name,
                         unicode_group=group, unicode_subgroup=subgroup))
        totals[label] += count
    rows.sort(key=lambda r: (-totals[r["category"]], r["category"], -r["count"], r["mark"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for label, count in totals.most_common():
        print(f"{label:24s} {count:6,d}  {100 * count / sum(counts.values()):5.2f}%")


if __name__ == "__main__":
    main()

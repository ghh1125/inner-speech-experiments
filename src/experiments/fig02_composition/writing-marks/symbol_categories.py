"""Pool the complete Figure 2 symbol-frequency tables by literal written form.

Run after count.py --combined-symbols --exclude-punctuation. That inventory
already merges width variants and contains counted Markdown/code structures.
Other distinct inventory spellings stay distinct in the output CSV.
"""

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


PLOTS = Path(__file__).resolve().parents[4] / "build/plots"
DEFAULT_SOURCE = PLOTS / "fig02c-keep-double-asterisk"
DEFAULT_OUTPUT = PLOTS / "fig02-mark-categories/symbol-items.csv"
MODELS = {"Gemini", "GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao"}
FORMATTING_GROUPS = {"Markdown formatting", "List markers", "Code spans, blocks & operators"}

# Labels describe conventional glyphs, not the writer's intent at each use.
LITERAL_GROUPS = {
    "Arrows": "-> <- => --> ==> <-> <=>".split(),
    "Comparisons & relations": (
        "= > < == === <= >= != !== ~= ≠ ≈ ≥ ≤ ≡ ≫ ∝ ≪ ∥ ⟂ ≒ ≙ ∼ ≅ ≻ ≔ ≧ "
        "≃ ≋ ≍ ≉ ≢ ≳ ∤ ∣ ≜ ∻ ∽ ≦ ≰ ≱ ≶ ≺ ≮"
    ).split(),
    "Arithmetic & calculus": (
        "+ × − ⊕ ± ⊘ √ ⁺ ∑ ⁻ ⊗ ⊙ ∂ ⊖ ÷ ∆ ∫ ✖ ⨯ ✕ ∇ ⋅ ∘ ⨂ ⨉ +/- ∙ ⁄ ₊ ₋ ∏ ⊚ ∞"
    ).split(),
    "Logic & sets": (
        "∈ ∧ ¬ ∀ ∵ ∅ ∨ ∉ ∃ ⊂ ⊥ ⊃ ∴ ∄ ∩ ∪ ∋ ⊨ ⊢ ∎ ⊆ ⊣ ⊄ ⋈ ⊇ ⨝ ⊳ ⊤ ⊬ ⊅ ∄ ⋃ ⋂ "
        "∌ ⊒ ⋐ ⟝"
    ).split(),
    "Currency & percentages": ["%", "‰", "‱", "㌦"],
    "Tilde, bar & ampersand": ["~", "|", "&"],
    "Code spans, blocks & operators": [
        "Inline code", "Code block", "%=", ">>", "++", "<<", "||", "+=", ":=", "//", "/=", ">>>",
    ],
    "Markdown formatting": ["**", "_", "__", "~~"],
}
GROUP = {s: category for category, marks in LITERAL_GROUPS.items() for s in marks}
if len(GROUP) != sum(map(len, LITERAL_GROUPS.values())):
    raise ValueError("Overlapping symbol categories")


def category_for(mark):
    # Use the same category for presentation variants while retaining their
    # original inventory entries and counts. Do not fold glyph lookalikes.
    base = mark.replace("\ufe0e", "").replace("\ufe0f", "")
    if base in GROUP:
        return GROUP[base]
    if re.fullmatch(r"#{1,6}|-{3,}|_{3,}", base):
        return "Markdown formatting"
    if re.fullmatch(r"[0-9]{1,9}[.)、]|[①-⑳•‣◦]", base):
        return "List markers"
    if len(base) == 1:
        name = unicodedata.name(base, "")
        if "ARROW" in name or "HARPOON" in name:
            return "Arrows"
        if unicodedata.category(base) == "Sc":
            return "Currency & percentages"
    return "Other symbols"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pooled_symbols(source):
    expected = read_rows(source / "model-totals.csv")
    if len(expected) != len(MODELS) or {r["model"] for r in expected} != MODELS:
        raise ValueError("The model totals must cover the eight Figure 2 models")
    counts = defaultdict(dict)
    for row in read_rows(source / "symbol-frequencies.csv"):
        model, mark = row["model"], row["symbol"]
        if row["scope"] != "symbols_code_markup" or mark == "-" or ("*" in mark and mark != "**"):
            raise ValueError(f"Unexpected scope or excluded symbol in {model}: {mark!r}")
        if model not in MODELS or mark in counts[model]:
            raise ValueError(f"Unexpected or duplicate model/mark pair: {model}, {mark!r}")
        counts[model][mark] = int(row["total_occurrences"])

    pooled = Counter()
    for row in expected:
        items = counts[row["model"]]
        if (len(items), sum(items.values())) != (int(row["distinct_items"]), int(row["total_occurrences"])):
            raise ValueError(f"Incomplete inventory for {row['model']}")
        pooled.update(items)
    if "**" not in pooled:
        raise ValueError("Missing retained Markdown bold delimiter")
    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    groups = defaultdict(dict)
    for mark, count in pooled_symbols(args.source).items():
        groups[category_for(mark)][mark] = count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("category", "mark", "count", "broad_category"))
        for category in sorted(groups, key=lambda cat: (-sum(groups[cat].values()), cat)):
            items = sorted(groups[category].items(), key=lambda kv: (-kv[1], kv[0]))
            broad_category = "Formatting, lists & code" if category in FORMATTING_GROUPS else category
            for mark, count in items:
                writer.writerow((category, mark, count, broad_category))
            print(f"{category}: {sum(groups[category].values()):,} ({len(items)} forms); {items[:5]}")


if __name__ == "__main__":
    main()

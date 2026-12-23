"""Render panels 2a–d from one completed run, independently of the published tables."""

from collections import Counter, defaultdict
from pathlib import Path

from src.data.inputs import LANGUAGE_MATRIX
from src.experiments.core import module, read, require, rows
from src.experiments.fig02_composition.composition import FAMILIES

HERE = Path(__file__).resolve().parent
SHARES = HERE / "fig2a-stacked-composition"
marks = module("fig02_categories", HERE / "writing-marks/category_panels.py")
language = module("fig02_languages", SHARES / "plot_mirrored_language_preferences.py")
notation = module("fig02_notation", SHARES / "plot_compact_symbol_emoji.py")


def check_plotting():
    """Check the emoji font before submitting any paid requests."""
    marks.emoji_font()


def inventory(path, labels):
    items = defaultdict(Counter)
    allowed = {label for label, _ in labels.values()}
    for row in rows(path):
        label, mark, n = row["category"], row["mark"], int(row["count"])
        require(label in allowed and mark and n > 0, f"Invalid inventory entry in {path}")
        items[label][mark] += n
    counts = {key: sum(group.values()) for key, group in items.items()}
    # Select only observed examples. Small runs can have empty categories or no marks.
    display = {}
    for label, candidates in labels.values():
        if label in items:
            examples = [s for s in candidates if s.replace("\ufe0f", "") in items[label]]
            display[label] = label, examples
    return display, counts


def measurements(data, models, summary):
    expected = {
        (lang, family) for lang, families in LANGUAGE_MATRIX.items() for family in families
        if not models or FAMILIES[family] in models
    }
    counts, values = {}, {}
    totals, languages = Counter(), Counter()
    for row in rows(data / "2c/language-preference.csv"):
        pair = row["input_language"], row["model_family"]
        n = int(row["valid_outputs"])
        require(pair in expected and pair not in counts and n > 0, f"Invalid group {pair}")
        counts[pair] = n
        totals[pair[1]] += n
        languages[pair[1]] += 1
        for key, metric in (("english", language.ENGLISH), ("input_language", language.RETAINED)):
            value = float(row[f"{key}_character_share_pct"])
            require(0 <= value <= 100, f"Invalid share for {pair}")
            values[(*pair, metric)] = value
    require(counts.keys() == expected and len(counts) == summary["cells"]
            and sum(counts.values()) == summary["messages"], "Figure 2c disagrees with the completed run")
    by_model = {}
    for row in rows(data / "2d/notation-by-model.csv"):
        model = row["model"]
        require(model in totals and model not in by_model and int(row["outputs"]) == totals[model]
                and int(row["input_languages"]) == languages[model], f"Inconsistent 2c/2d counts for {model}")
        require(all(0 <= float(row[k]) <= 100 for k in ("symbols_pct", "emoji_pct")),
                f"Invalid notation share for {model}")
        by_model[model] = row
    require(by_model.keys() == totals.keys(), "Missing Figure 2d model")
    return values, counts, [by_model[m] for m in FAMILIES if m in by_model]


def render(run):
    require((run / "status.json").is_file(), f"No completed experiment at {run}")
    status = read(run / "status.json")
    summary = status.get("completed", {}).get("2a,2b,2c,2d")
    require(status["status"] == "complete" and summary, "Finish panels 2a–d before plotting this run.")
    data, out = run / "fig02", run / "plots"
    values, counts, models = measurements(data, read(run / "run.json")["models"], summary)
    emoji, emoji_counts = inventory(data / "2a/emoji-items.csv", marks.EMOJI)
    symbols, symbol_counts = inventory(data / "2b/symbol-items.csv", marks.SYMBOL)
    marks.save_panels([
        ("a", "Emoji categories", emoji, emoji_counts, marks.FILLS[1], marks.emoji_icons(emoji)),
        ("b", "Symbol categories", symbols, symbol_counts, marks.model_color("MiniMax")[0], None),
    ], out / "fig02ab")
    language.render(values, counts, out / "fig02c", fresh=True)
    notation.draw(models, out / "fig02d")
    print(f"Figure 2 from {sum(counts.values()):,} outputs. Model–language groups {len(counts)}. Plots in {out}")

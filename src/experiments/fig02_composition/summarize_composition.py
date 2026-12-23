"""Reproduce Figure 2 from the saved mark inventory and original character profiles."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/fig02-composition"
OUT = ROOT / "build/calculations/fig02"
FAMILIES = ("Gemini", "GPT", "DeepSeek", "Qwen", "GLM", "MiniMax", "Hunyuan", "Doubao")
LANGUAGES = ("English", "Chinese", "Japanese", "Spanish", "Arabic", "French")
SYMBOLS = ("Math symbols", "Currency symbols", "Modifier symbols", "Unicode symbols (So)", "Letter symbols")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def categories():
    rename = {"People & body": "People & body parts", "Other symbols": "Other signs & units",
              "Comparisons & relations": "Equality & comparison"}
    rows = []
    for panel, name, total, groups in [("a", "emoji", 30345, 11), ("b", "symbol", 142745, 8)]:
        counts = Counter()
        for row in read(DATA / f"writing-marks/{name}-items.csv"):
            category = row.get("broad_category") or row["category"]
            if category == "Expressions & gestures":
                category = ("Hearts & comic symbols" if row["unicode_subgroup"] in {"heart", "emotion"}
                            else "Faces & gestures")
            counts[rename.get(category, category)] += int(row["count"])
        if sum(counts.values()) != total or len(counts) != groups:
            raise ValueError(f"Unexpected {name} inventory")
        for category, n in counts.most_common():
            rows.append(dict(panel=panel, category=category, occurrences=n, share_pct=round(n * 100 / total, 4)))
    return rows


def profile_rows():
    """Read one unrounded character-percentage profile per measured model and language."""
    for row in read(DATA / "character-profiles.csv"):
        lang, family = row["language"], row["model_family"]
        n = int(row["n"])
        if lang not in LANGUAGES or family not in FAMILIES or n < 1:
            raise ValueError(f"Unexpected profile for {lang}/{family}")
        yield lang, family, n, row


def profiles():
    by_cell = {}
    for language, family, n, row in profile_rows():
        key = language, family
        if key in by_cell:
            raise ValueError(f"Duplicate cell {key}")

        def share(k):
            return float(row[k])

        by_cell[key] = (n, share("English"), share(language), sum(map(share, SYMBOLS)), share("Emoji"))
    if len(by_cell) != 36 or sum(x[0] for x in by_cell.values()) != 7097:
        raise ValueError("Unexpected experiment coverage")
    pairs, long_format, aggregates = [], [], []
    cells = defaultdict(list)
    for lang in LANGUAGES:
        for model in FAMILIES:
            if (lang, model) not in by_cell:
                continue  # Missing combinations are not zero observations.
            n, en, same, sym, emoji = by_cell[lang, model]
            key = dict(input_language=lang, model_family=model, valid_outputs=n)
            pairs.append(dict(**key, english_character_share_pct=round(en, 10),
                              input_language_character_share_pct=round(same, 10)))
            for metric, value in (("English in the output", en), ("Input language in the output", same)):
                long_format.append(dict(**key, metric=metric, mean_document_share_pct=round(value, 10)))
            cells[model].append((n, sym, emoji))
    for model in FAMILIES:
        group = cells[model]
        n = sum(row[0] for row in group)
        aggregates.append(dict(model=model, outputs=n, input_languages=len(group),
                               symbols_pct=sum(k*s for k, s, _ in group)/n,
                               emoji_pct=sum(k*e for k, _, e in group)/n))
    return pairs, long_format, aggregates


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write("category-shares.csv", categories())
    pairs, long_format, aggregates = profiles()
    write("language-preference.csv", pairs)
    write("language-long.csv", long_format)
    write("notation-by-model.csv", aggregates)

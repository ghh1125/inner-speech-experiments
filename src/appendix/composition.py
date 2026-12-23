"""Rebuild the single Figure S1 table from the Figure 2 character profiles."""

from math import fsum, isclose, isfinite

from src.experiments.core import ROOT, module, table

OUTPUT = ROOT / "build/calculations/appendix/figure-s1.csv"
LANGUAGES = ("English", "Chinese", "Japanese", "Spanish", "Arabic", "French")
FORMS = (
    "Numbers",
    "Punctuation",
    "Math symbols",
    "Currency symbols",
    "Modifier symbols",
    "Unicode symbols (So)",
    "Emoji",
    "Code",
    "Math expressions",
    "Dataset placeholders",
    "URLs",
    "Letter symbols",
)
CATEGORIES = (*LANGUAGES, "Other languages", *FORMS)
VERSIONS = {
    "Gemini": "3.8 Flash",
    "GPT": "5.6 Luna",
    "DeepSeek": "V4.1 Flash",
    "GLM": "5.3 Flash",
    "MiniMax": "M3",
    "Hunyuan": "HY4",
    "Doubao": "Seed 2.1 Pro",
}
METADATA = {"language", "model_family", "model", "n", "retained_length_percent"}


def compact_shares(shares):
    """Combine other languages before rounding. Unassigned characters stay in the denominator."""
    if not all(0 <= v <= 100 for v in shares.values()) or not isclose(
        fsum(shares.values()), 100, abs_tol=1e-7
    ):
        raise ValueError("Character shares must be percentages summing to 100")
    other = shares.keys() - set(LANGUAGES) - set(FORMS) - {"Unassigned"}
    values = {name: shares.get(name, 0.0) for name in CATEGORIES}
    values["Other languages"] = fsum(shares[k] for k in other)
    return {"assigned_pct": 100 - shares.get("Unassigned", 0.0), **values}


def published_rows():
    fig2 = module("fig02_summary", ROOT / "src/experiments/fig02_composition/summarize_composition.py")
    read = fig2.read
    reference = list(read(fig2.DATA / "language-preference.csv"))
    groups = {}
    for lang, family, n, row in fig2.profile_rows():
        key = (lang, family)
        if key in groups or n <= 0:
            raise ValueError(f"Duplicate or empty profile for {key}")
        model = row["model"]
        ratio = float(row["retained_length_percent"])
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Invalid byte ratio for {key}")
        shares = {k: float(v) for k, v in row.items() if k not in METADATA}
        if family == "Qwen":
            version = "Flash-Next" if model.endswith("Next") else "Flash"
        else:
            version = VERSIONS[family]
        groups[key] = dict(
            input_language=lang,
            dataset="CNN/DailyMail" if lang == "English" else "XL-Sum",
            model_family=family,
            source_model=model,
            model_label="Qwen3.8" if family == "Qwen" else family,
            version=version,
            n=n,
            bytes_retained_pct=ratio,
            **compact_shares(shares),
        )

    keys = [(r["input_language"], r["model_family"]) for r in reference]
    if len(keys) != 36 or len(groups) != 36 or set(keys) != groups.keys():
        raise ValueError("Figure S1 must cover the 36 observed model–language pairs in Figure 2c")
    if sum(r["n"] for r in groups.values()) != 7097:
        raise ValueError("Figure S1 requires the same 7,097 outputs as Figure 2c")
    for key, ref in zip(keys, reference):
        item = groups[key]
        for name, field in [
            ("English", "english_character_share_pct"),
            (key[0], "input_language_character_share_pct"),
        ]:
            if int(ref["valid_outputs"]) != item["n"] or not isclose(
                item[name], float(ref[field]), rel_tol=0, abs_tol=1e-8
            ):
                raise ValueError(f"Figure S1 disagrees with Figure 2c for {key}")
    return [
        groups[lang, family] for lang in LANGUAGES for family in fig2.FAMILIES if (lang, family) in groups
    ]


if __name__ == "__main__":
    rows = published_rows()
    table(OUTPUT, rows)
    print(f"Figure S1 verified against Figure 2c. {len(rows)} pairs and 7,097 outputs.")

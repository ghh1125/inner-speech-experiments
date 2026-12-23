"""Figure 2. Language shares and the composition of generated messages."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from functools import lru_cache

from src.appendix.composition import compact_shares
from src.data.inputs import LANGUAGE_MATRIX, long_texts, xlsum
from src.experiments.core import ROOT, first, module, require, table
from src.generation.encode import encode

COMPOSITION = ROOT / "src/experiments/fig02_composition"
MARKS = COMPOSITION / "writing-marks"
SHARED = ROOT / "src/experiments/shared"
FAMILIES = dict(
    Gemini="gemini",
    GPT="luna",
    DeepSeek="deepseek",
    Qwen="qwen",
    GLM="glm",
    MiniMax="minimax",
    Hunyuan="hunyuan",
    Doubao="doubao",
)
LANGUAGES = ("English", "Chinese", "Japanese", "Spanish", "Arabic", "French")
ENGLISH = "long-above-mean-200-seed20260910-v1"
LABELS = ("Math symbols", "Currency symbols", "Modifier symbols", "Unicode symbols (So)", "Letter symbols")
UNICODE = "unicode/source/emoji-test.txt"


def language_inputs(ctx):
    docs = {}
    selected = ctx.pick(tuple(FAMILIES.values()))
    for lang, families in LANGUAGE_MATRIX.items():
        for family in families:
            if FAMILIES[family] in selected:
                docs[lang, family] = (
                    long_texts(ctx.raw, "cnn-dailymail") if lang == "English" else xlsum(ctx.raw, lang)
                )
    return docs


@lru_cache(maxsize=1)
def mark_rules():
    import emoji
    import regex
    import unicodedataplus as ud
    from markdown_it import MarkdownIt

    symbols = module("symbols", MARKS / "combined_symbols.py")
    symbol_groups = module("symbol_categories", MARKS / "symbol_categories.py")
    emoji_groups = module("emoji_categories", MARKS / "emoji_categories.py")
    base = module("analyze_nature_composition", SHARED / "analyze_nature_composition.py")
    base.regex, base.ud, base.emoji = regex, ud, emoji
    md = MarkdownIt("commonmark").enable("strikethrough")

    def classify(g):
        kind, _, visible = base.grapheme_info(g)
        return visible, kind

    return symbols, symbol_groups, emoji_groups, md, classify


def categories(text, metadata):
    symbols, symgroups, emgroups, markdown, classify = mark_rules()
    events, n_emoji = symbols.tally(text, classify, markdown, exclude_punctuation=True)
    renames = {
        "People & body": "People & body parts",
        "Other symbols": "Other signs & units",
        "Comparisons & relations": "Equality & comparison",
    }
    counts = Counter()
    for (mark, _), count in events.items():
        if mark == "-" or ("*" in mark and mark != "**"):
            continue
        cat = symgroups.category_for(mark)
        if cat in symgroups.FORMATTING_GROUPS:
            cat = "Formatting, lists & code"
        counts["symbol", renames.get(cat, cat), mark] += count
    for m in symbols.CLUSTERS.finditer(text):
        g = m.group()
        if classify(g)[1] != "Emoji":
            continue
        mark = g.replace("\ufe0f", "")
        require(mark in metadata, f"Unknown emoji in pinned Unicode 16 table: {mark!r}")
        _, group, subgroup = metadata[mark]
        cat = emgroups.category(mark, group, subgroup)
        if cat == "Expressions & gestures":
            cat = "Hearts & comic symbols" if subgroup in {"heart", "emotion"} else "Faces & gestures"
        counts["emoji", renames.get(cat, cat), mark] += 1
    require(sum(v for (k, _, _), v in counts.items() if k == "emoji") == n_emoji, "Emoji mismatch")
    return counts


def language_detector(models):
    import hashlib

    folder = models / "lid-models"
    lid = folder / "lid.176.bin"
    require(lid.is_file(), f"Missing {lid}. See the rerun guide for fastText model preparation.")
    require(
        hashlib.sha256(lid.read_bytes()).hexdigest()
        == "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e",
        "Unexpected fastText language model",
    )
    module("analyze_nature_ab", SHARED / "analyze_nature_ab.py")
    detector = module("analyze_nature_context_languages", SHARED / "analyze_nature_context_languages.py")
    detector.init(models)
    return detector


def composition(ctx, panels):
    docs = language_inputs(ctx)
    allowed = ctx.pick(tuple(FAMILIES.values()))
    cells = {
        (lang, fam): first(sorted(docs[lang, fam].items()), ctx.limit)
        for lang in LANGUAGES
        for fam, model in FAMILIES.items()
        if model in allowed and (lang, fam) in docs
    }
    total = sum(map(len, cells.values()))
    need_counts = bool({"2a", "2b"} & set(panels))
    need_shares = bool({"2c", "2d"} & set(panels))
    rules = mark_rules()
    emoji_meta = rules[2].emoji_metadata(ctx.raw / UNICODE) if need_counts else {}
    detector = language_detector(ctx.models) if need_shares else None

    def run():
        counts = Counter()
        by_model = defaultdict(list)
        pairs = []
        appendix = []
        for (lang, family), items in cells.items():
            group = []
            share_sums = Counter()
            byte_ratios = []
            for uid, text in items:
                msg = encode(ctx.client, FAMILIES[family], text, 16384)
                if need_counts:
                    counts.update(categories(msg, emoji_meta))
                if need_shares:
                    profile = detector.analyze(msg, text)
                    n = profile["visible_graphemes"]
                    require(n, f"Empty message {family} {uid}")
                    c = Counter(profile["counts"])
                    if "2c" in panels:
                        # S1 averages per-output shares, giving each document equal weight.
                        share_sums.update({k: 100 * v / n for k, v in c.items()})
                        byte_ratios.append(100 * len(msg.encode("utf-8")) / len(text.encode("utf-8")))
                    group.append((100 * c["English"] / n, 100 * c[lang] / n))
                    by_model[family].append((100 * sum(c[k] for k in LABELS) / n, 100 * c["Emoji"] / n))
            if byte_ratios:
                name = ctx.name(FAMILIES[family])
                label, _, version = name.partition("-" if name.startswith("Qwen") else " ")
                appendix.append(
                    dict(
                        input_language=lang,
                        dataset="CNN/DailyMail" if lang == "English" else "XL-Sum",
                        model_family=family,
                        source_model=name,
                        model_label=label,
                        version=version,
                        n=len(group),
                        bytes_retained_pct=statistics.fmean(byte_ratios),
                        **compact_shares({k: total / len(group) for k, total in share_sums.items()}),
                    )
                )
            if group:
                en, same = map(statistics.fmean, zip(*group))
                pairs.append(
                    dict(
                        input_language=lang,
                        model_family=family,
                        valid_outputs=len(group),
                        english_character_share_pct=en,
                        input_language_character_share_pct=same,
                    )
                )
        if "2c" in panels:
            table(ctx.out("2c") / "language-preference.csv", pairs)
            table(ctx.out("2c") / "figure-s1.csv", appendix)
        if "2d" in panels:
            summary = []
            for key, group in by_model.items():
                symbol, emoji = map(statistics.fmean, zip(*group))
                summary.append(
                    dict(
                        model=key,
                        outputs=len(group),
                        input_languages=sum(k[1] == key for k in cells),
                        symbols_pct=symbol,
                        emoji_pct=emoji,
                    )
                )
            table(ctx.out("2d") / "notation-by-model.csv", summary)
        for p, kind in (("2a", "emoji"), ("2b", "symbol")):
            if p not in panels:
                continue
            details, inventory = [], Counter()
            for (k, cat, mark), n in counts.most_common():
                if k == kind:
                    details.append(dict(category=cat, mark=mark, count=n))
                    inventory[cat] += n
            table(ctx.out(p) / f"{kind}-items.csv", details, ["category", "mark", "count"])
            table(
                ctx.out(p) / "category-shares.csv",
                [
                    dict(category=k, occurrences=v, share_pct=100 * v / inventory.total())
                    for k, v in inventory.most_common()
                ],
                ["category", "occurrences", "share_pct"],
            )
        return dict(cells=len(cells), messages=total)

    return ctx.job(",".join(panels), f"{total:,} articles in {len(cells)} cells", allowed, total, run)

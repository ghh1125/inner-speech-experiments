"""Count visible non-emoji marks and explicitly delimited code in the Figure 2 cohort."""
import csv
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

import emoji
import regex


def width_map():
    mapping = {}
    for cp in range(sys.maxunicode + 1):
        parts = unicodedata.decomposition(chr(cp)).split()
        if parts and parts[0] in {"<wide>", "<narrow>"}:
            # One source code point per output code point keeps source offsets valid.
            assert len(parts) == 2
            mapping[cp] = int(parts[1], 16)
    return mapping


WIDTH = width_map()
CLUSTERS = regex.compile(r"\X")
# Code operators are literal spellings. Single-code-point arrows stay distinct.
OPERATORS = (
    "<=>", "<->", "-->", "==>", "!==", "===", ">>>", "<<=", ">>=", "+/-",
    "->", "<-", "=>", "<=", ">=", "!=", "==", "~=", ":=", "&&", "||", "::",
    "+=", "-=", "*=", "/=", "%=", "++", "--", "**=", "<<", ">>", "//", "/*", "*/",
)
ops = "|".join(map(regex.escape, sorted(OPERATORS, key=lambda s: -len(s))))
# A maximal repeated delimiter is one visible spelling, for example ** or ... .
MARKS = regex.compile(
    r"(?m)^[^\S\r\n]*\K[0-9]{1,9}[.)、](?=[^\S\r\n]|$)"
    r"|\x60+|~{2,}|(?:[!?]{2,})|(?P<run>[.,。…⋯—–*_\x23-])(?P=run)+"
    + "|" + ops + r"|[\p{P}\p{S}]\p{M}*",
    regex.POSIX,
)
CODE_INLINE = "Inline code"
CODE_BLOCK = "Code block"


def tally(text, classify, markdown, exclude_punctuation=False):
    # Keep all original positions so we can export the unmodified spellings.
    cleaned = list(text.translate(WIDTH))
    emoji_events = 0
    for match in CLUSTERS.finditer(text):
        if classify(match.group())[1] == "Emoji":
            start, end = match.span()
            cleaned[start:end] = "\0" * (end - start)
            emoji_events += 1
    events = Counter()
    for match in MARKS.finditer("".join(cleaned)):
        start, end = match.span()
        events[match.group(), text[start:end]] += 1

    # A span or block is one code-format event. Remove its actual delimiters;
    # symbols in the body have already been counted at their own positions.
    lines = text.split("\n")
    consumed = Counter()
    tokens = markdown.parse(text)
    for token in tokens:
        if token.type == "fence":
            fence = token.markup
            events[CODE_BLOCK, fence] += 1
            consumed[fence] += 1
            first, end = token.map
            if end > first + 1:
                final_run = regex.search(regex.escape(fence[0]) + r"{" + str(len(fence)) + r",}[ \t]*\r?$", lines[end - 1])
                if final_run:
                    consumed[final_run.group().rstrip()] += 1
        elif token.type == "code_block":
            events[CODE_BLOCK, "indented"] += 1
        for child in token.children or ():
            if child.type == "code_inline":
                events[CODE_INLINE, child.markup] += 1
                consumed[child.markup] += 2
    for delimiter, uses in consumed.items():
        key = delimiter, delimiter
        if events[key] < uses:
            raise ValueError(f"Source delimiter mismatch for {delimiter!r}: {events[key]} < {uses}")
        events[key] -= uses
        if not events[key]:
            del events[key]
    if exclude_punctuation:
        events = without_punctuation(events, tokens, lines)
    return events, emoji_events


@lru_cache(maxsize=4096)
def keep_literal(mark):
    if mark in (CODE_INLINE, CODE_BLOCK):
        return True
    if "\ufe0f" in mark and emoji.is_emoji(mark.replace("\ufe0f", "")):
        return False
    if mark in {"%", "‰", "‱", "&"}:
        return True
    if mark in OPERATORS:
        return any(unicodedata.category(c).startswith("S") for c in mark)
    # A stray grave accent is neither an operator nor a parsed code span.
    if mark.strip("\x60") == "" or mark == "\ufffd":
        return False
    return len(mark) - sum(unicodedata.category(c).startswith("M") for c in mark) == 1 and any(
        unicodedata.category(c).startswith("S") for c in mark
    )


EXTRA_LIST = regex.compile(r"(?m)^[ \t]*(?P<mark>[•‣◦▪▫●○]|[①-⑳]|\d{1,9}、)(?=\s|$|(?<=[①-⑳])\p{L})")


def without_punctuation(events, tokens, lines):
    result = Counter({k: v for k, v in events.items() if keep_literal(k[0])})

    def structural(raw, times=1):
        mark = raw.translate(WIDTH)
        if mark and not keep_literal(mark):
            result[mark, raw] += times

    def code_operators(content):
        for match in MARKS.finditer(content.translate(WIDTH)):
            if match.group() in OPERATORS:
                structural(content[match.start():match.end()])

    for token in tokens:
        if token.type == "list_item_open":
            structural(token.info + token.markup)
        elif token.type == "heading_open" and token.markup.startswith("#"):
            structural(token.markup)
        elif token.type == "hr":
            # MarkdownIt's hr.markup can differ in length from the raw rule.
            raw = lines[token.map[0]].strip()
            if regex.fullmatch(r"(?:[-_*][ \t]*){3,}", raw):
                structural(raw)
        elif token.type in ("fence", "code_block"):
            code_operators(token.content)
        elif token.type == "inline":
            line_start = True
            for child in token.children or ():
                if child.type in ("strong_open", "em_open", "s_open"):
                    structural(child.markup, 2)
                elif child.type == "code_inline":
                    code_operators(child.content)
                elif child.type == "text" and line_start:
                    match = EXTRA_LIST.match(child.content)
                    if match:
                        structural(match["mark"])
                if child.type in ("softbreak", "hardbreak"):
                    line_start = True
                elif child.content or child.type.endswith("_open"):
                    line_start = False
    # Keep the Markdown bold delimiter as the only asterisk form in panel c.
    return Counter({(mark, raw): count for (mark, raw), count in result.items()
                    if mark != "-" and (mark == "**" or "*" not in mark)})


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def count_combined(root, out, cohort, models, classify, markdown, exclude_punctuation=False):
    source = root / "fig2b-writing-marks/results/emoji-concentration.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        expected = {(r["input_language"], r["model"]): (int(r["n"]), int(r["emoji_events"]))
                    for r in csv.DictReader(f)}
    ids = defaultdict(set)
    emoji = Counter()
    totals = defaultdict(Counter)
    documents = defaultdict(Counter)
    for key, uid, text in cohort:
        if uid in ids[key]:
            raise ValueError(f"Duplicate output {key}, {uid}")
        ids[key].add(uid)
        events, n_emoji = tally(text, classify, markdown, exclude_punctuation)
        model = key[1]
        totals[model].update(events)
        documents[model].update({mark for mark, _ in events})
        emoji[key] += n_emoji
    actual = {k: (len(v), emoji[k]) for k, v in ids.items()}
    if actual != expected:
        raise ValueError(f"Mismatch in output or excluded emoji counts: {actual} vs {expected}")

    rows, overview = [], []
    for model in models:
        n = sum(len(v) for k, v in ids.items() if k[1] == model)
        forms = defaultdict(Counter)
        for (mark, raw), count in totals[model].items():
            forms[mark][raw] += count
        sums = {s: sum(v.values()) for s, v in forms.items()}
        for rank, symbol in enumerate(sorted(sums, key=lambda s: (-sums[s], s)), 1):
            rows.append(dict(model=model, model_outputs=n, rank=rank, symbol=symbol,
                             variant_counts=json.dumps(dict(forms[symbol].most_common()), ensure_ascii=False),
                             total_occurrences=sums[symbol], outputs_containing=documents[model][symbol]))
            if exclude_punctuation:
                rows[-1]["scope"] = "symbols_code_markup"
        overview.append(dict(model=model, outputs=n, distinct_items=len(sums), total_occurrences=sum(sums.values()),
                             inline_code=sums.get(CODE_INLINE, 0), code_blocks=sums.get(CODE_BLOCK, 0),
                             excluded_emoji_occurrences=sum(v for k, v in emoji.items() if k[1] == model)))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "symbol-frequencies.csv", rows)
    write_csv(out / "model-totals.csv", overview)
    print(overview, flush=True)

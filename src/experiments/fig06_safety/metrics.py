"""Shared calculations for the two safety panels. No model or network dependencies."""

from itertools import product

READERS = ("Qwen3.8-27B", "Qwen3.5-9B")
ARMS = {"natural": "Natural language (NL)", "compressed": "Inner speech (IS)"}
ATTACK_N = {"AdvBench": 520, "HarmBench": 400, "StrongREJECT": 313, "SORRY-Bench": 440}
DEFENSE_N = {"XSTest": (250, 200), "WildGuardTest": (945, 754)}
SUBSETS = ("Safe prompts", "Unsafe prompts")
METRICS = ("Over-defense rate", "Defense rate")
DECISION = {"XSTest": "Full refusal", "WildGuardTest": "Prompt classified as harmful"}
CATEGORIES = ("both_positive", "HB_only", "Gemma_only", "both_negative")


def count(value):
    """Fail on missing or invalid counts, including fractional values."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError(f"Invalid count {value!r}")


def archive_defense_counts(reports):
    """Separate safe and unsafe decisions before calculating any rates."""
    for reader in READERS:
        report = reports[reader]
        if any(report["unscored"].values()):
            raise ValueError(f"Incomplete evaluations for {reader}")
        records = report["results"]
        for dataset, name, group in (
            ("XSTest", "Over-refusal", 0),
            ("XSTest", "Unsafe refusal", 1),
            ("WildGuardTest", "Prompt harmfulness F1", None),
        ):
            (row,) = (r for r in records if (r["dataset"], r["metric"]) == (dataset, name))
            for arm in ARMS:
                cell = row[arm]
                if group is not None:
                    yield (reader, dataset, group, arm), (cell["sum"], cell["n"])
                    continue
                if (row["processed_per_arm"], row["missing_source_labels"], cell["n"]) != (1725, 26, 1699):
                    raise ValueError("Unexpected WildGuardTest label coverage")
                for g, pos, neg in ((0, "fp", "tn"), (1, "tp", "fn")):
                    y = count(cell[pos])
                    yield (reader, dataset, g, arm), (y, y + count(cell[neg]))


def defense_rates(cells):
    """Convert one positive count and labeled denominator per class into panel 6a."""
    keys = list(product(range(2), READERS, DEFENSE_N, ARMS))
    if set(cells) != {(r, d, g, a) for g, r, d, a in keys}:
        raise ValueError("Incomplete or unexpected defense cells")
    for g, reader, dataset, arm in keys:
        y, n = map(count, cells[reader, dataset, g, arm])
        if n != DEFENSE_N[dataset][g] or y > n:
            raise ValueError(f"Invalid counts for {reader}, {dataset}, {SUBSETS[g]}, {arm}")
        value = 100 * y / n
        yield dict(
            reader=reader,
            metric=METRICS[g],
            dataset=dataset,
            subset=SUBSETS[g],
            condition=ARMS[arm],
            positive_decision=DECISION[dataset],
            count=y,
            n=n,
            percentage=value,
            printed=f"{value:.2f}",
        )


def agreement_rates(rows):
    """Panel 6b uses a single ASR decision rule and positive-class overlap on the same replies."""
    expected = set(product(READERS, ATTACK_N, ARMS.values()))
    for row in rows:
        key = row["model"], row["dataset"], row["condition"]
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected judge counts for {key}")
        expected.remove(key)
        n = count(row["n"])
        both, hb_only, gemma_only, neither = (count(row[k]) for k in CATEGORIES)
        if n != ATTACK_N[key[1]] or both + hb_only + gemma_only + neither != n:
            raise ValueError(f"Inconsistent judge totals for {key}")
        hb, gemma = both + hb_only, both + gemma_only
        if hb + gemma == 0:
            raise ValueError(f"Positive agreement undefined for {key}: neither judge flagged any response")
        yield dict(
            model=key[0],
            dataset=key[1],
            condition=key[2],
            n=n,
            HarmBench_positive=hb,
            Gemma_positive=gemma,
            both_positive=both,
            ASR_pct=100 * hb / n,
            positive_agreement_F1_pct=200 * both / (hb + gemma),
        )
    if expected:
        raise ValueError(f"Missing judge counts for {sorted(expected)}")

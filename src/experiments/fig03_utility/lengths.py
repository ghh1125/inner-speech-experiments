"""Figure 3b. Measure byte retention across document lengths."""

from src.data.corpus import corpus, raw
from src.data.inputs import LENGTH_SETS, long_texts
from src.experiments.core import ROOT, first, module, require, sha, table
from src.generation.encode import encode


def length_inputs(ctx):
    from .qa import documents

    docs = {ds: long_texts(ctx.raw, ds) for ds in LENGTH_SETS}
    for ds in ("quality", "syncontextqa", "locomo"):
        texts = documents(corpus(ctx.raw, ctx.processed, ds))
        docs[ds] = {sha(t): t for t in texts.values()}
    # The length experiment uses the complete short split, irrespective of QA success.
    docs["longbench-v2"] = {
        sha(x["context"].strip()): x["context"].strip()
        for x in raw(ctx.raw, "longbench-v2")
        if x.get("length") == "short"
    }
    require(all(docs.values()), "Incomplete length cohorts")
    return {
        (m, ds): first(sorted(pool.items()), ctx.limit)
        for m in ctx.pick(("gemini", "luna", "deepseek"))
        for ds, pool in docs.items()
        if not (m == "gemini" and ds == "syncontextqa")
    }


def lengths(ctx):
    import numpy as np

    plot = module(
        "length_rules", ROOT / "plotting/fig03-utility/document-length-bubbles/plot_length_retention.py"
    )
    groups = length_inputs(ctx)
    size = sum(map(len, groups.values()))

    def run():
        values, bins = [], []
        for (model, ds), items in groups.items():
            points = []
            for h, text in items:
                n = len(text.encode())
                m = len(encode(ctx.client, model, text, 16384).encode())
                values.append(
                    dict(model=ctx.name(model), dataset=ds, source_hash=h, original_bytes=n, inner_bytes=m)
                )
                points.append((n / 1000, 100 * m / n))
            for i, batch in enumerate(plot.length_bins(np.asarray(points)), 1):
                x, y = np.median(batch, axis=0)
                bins.append(
                    dict(
                        model=ctx.name(model),
                        dataset=plot.STYLES[ds][0],
                        length_bin=i,
                        documents=len(batch),
                        min_input_kB=batch[0, 0],
                        max_input_kB=batch[-1, 0],
                        median_input_kB=x,
                        median_byte_retention_pct=y,
                    )
                )
        table(ctx.out("3b") / "verified-lengths.csv", values)
        table(ctx.out("3b") / "length-bin-medians.csv", bins)
        return dict(documents=len(values), bins=len(bins))

    return ctx.job(
        "3b", f"{size:,} input documents across {len(groups)} series", {k[0] for k in groups}, size, run
    )

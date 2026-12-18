"""Create descriptive tables and PNG figures for the corpus build."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from explore_news import PRICE_COLUMNS, normalize


RAW_COLOR = "#386887"
SAMPLE_COLOR = "#b44e2f"


def summarize(frame):
    stocks = frame.stock.value_counts()
    quantiles = frame.body_words.quantile([.05, .25, .50, .75, .95])
    anchors = frame.exact_trading_date
    r0 = (frame.ts_0 / frame["ts_-1"] - 1).where(frame["ts_-1"].gt(0))
    prices = frame[PRICE_COLUMNS]
    return {
        "rows": len(frame), "stocks": int(stocks.size), "top_5_stock_share": float(stocks.head(5).sum() / len(frame)),
        "max_stock_rows": int(stocks.max()), "anchor_start": str(anchors.min().date()),
        "anchor_end": str(anchors.max().date()), "anchor_days": int(anchors.nunique()),
        "stock_days": int(frame.groupby(["stock", "exact_trading_date"]).ngroups),
        "unique_body_hashes": int(frame.loc[frame.body_sha256.ne(""), "body_sha256"].nunique()),
        "null_source_cells": int(frame[["date", "trading_date", "exact_trading_date", *PRICE_COLUMNS]].isna().sum().sum()),
        "blank_titles": int(frame.title.eq("").sum()), "blank_bodies": int(frame.content.eq("").sum()),
        "invalid_price_cells": int((~np.isfinite(prices) | prices.le(0)).sum().sum()),
        "body_words_p05": float(quantiles.loc[.05]), "body_words_p25": float(quantiles.loc[.25]),
        "body_words_median": float(quantiles.loc[.5]), "body_words_p75": float(quantiles.loc[.75]),
        "body_words_p95": float(quantiles.loc[.95]), "body_words_lt50": int(frame.body_words.lt(50).sum()),
        "rows_abs_h0_gt_20pct": int(r0.abs().gt(.20).sum()),
    }


def counts_by(frame, name, column):
    table = frame.groupby(column, sort=True).size().rename("rows").reset_index()
    table.insert(0, "population", name)
    table["share"] = table.rows / len(frame)
    return table


def save(fig, destination, name):
    fig.savefig(destination / name, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def volume_figure(raw, sample, destination):
    left = raw.exact_trading_date.dt.year.value_counts().sort_index()
    right = sample.exact_trading_date.dt.year.value_counts().reindex(left.index, fill_value=0)
    fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(9.4, 5.6), layout="constrained")
    ax0.bar(left.index, left, color=RAW_COLOR, width=.76)
    ax0.set(title="Original news–stock rows by event year", ylabel="Rows")
    groups = sample.groupby([sample.exact_trading_date.dt.year.rename("year"), "split"]).size().unstack(fill_value=0)
    bottom = right * 0
    for name, color in [("fit", SAMPLE_COLOR), ("validation", "#d38c39"), ("test", "#278171")]:
        height = groups[name].reindex(left.index, fill_value=0)
        ax1.bar(left.index, height, bottom=bottom, color=color, width=.76, label=name.capitalize())
        bottom = bottom + height
    ax1.legend(frameon=False, ncols=3)
    ax1.set(title="Frozen articles by event year and split", ylabel="Articles", xlabel="Event year")
    ax1.set_xticks(left.index, [str(y) for y in left.index], rotation=35, ha="right")
    for ax in (ax0, ax1):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
    save(fig, destination, "01_event_year.png")


def stocks_figure(raw, sample, destination):
    base = raw.stock.value_counts(normalize=True).head(10).sort_values()
    after = sample.stock.value_counts(normalize=True).reindex(base.index, fill_value=0)
    y = np.arange(len(base))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    ax.barh(y + .18, base, height=.32, color=RAW_COLOR, label="Original rows")
    ax.barh(y - .18, after, height=.32, color=SAMPLE_COLOR, label="Frozen articles")
    ax.axvline(.03, color="#555555", linewidth=1, linestyle="--", label="3% cap")
    ax.set(yticks=y, yticklabels=base.index, xlabel="Share of population", title="Ten most frequent tickers in the original data")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.23)
    ax.set_axisbelow(True)
    save(fig, destination, "02_stock_concentration.png")


def length_figure(raw, sample, destination):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.4, 4.0), layout="constrained")
    series = [
        [(raw.loc[raw.source_split.eq("train"), "body_words"], "Original train", RAW_COLOR),
         (sample.loc[sample.split.eq("fit"), "body_words"], "Frozen fit", SAMPLE_COLOR),
         (sample.loc[sample.split.eq("validation"), "body_words"], "Frozen validation", "#d38c39")],
        [(raw.loc[raw.source_split.eq("test"), "body_words"], "Original test", RAW_COLOR),
         (sample.loc[sample.split.eq("test"), "body_words"], "Frozen test", "#278171")],
    ]
    for ax, heading, populations in zip(axes, ("Training and validation", "Test"), series, strict=True):
        for values, label, color in populations:
            counts = values.clip(lower=1).value_counts().sort_index()
            ax.step(counts.index, counts.cumsum() / counts.sum(), where="post", linewidth=2, label=label, color=color)
        ax.axvline(50, color="#555555", linestyle="--", linewidth=1, label="50 words")
        ax.set(xscale="log", xlabel="Body words (log scale)", title=heading)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    axes[0].set_ylabel("Cumulative share")
    fig.suptitle("Body length before and after sampling", fontsize=13)
    save(fig, destination, "03_body_length.png")


def write_reports(root, raw, candidates, sample, quotas, waterfall, metadata):
    output = root / "outputs"
    figures = output / "figures"
    figures.mkdir(parents=True)
    populations = {"raw_all": raw, "candidate_all": candidates, "sample_all": sample}
    populations.update({f"raw_{s}": group for s, group in raw.groupby("source_split", sort=False)})
    for label, table in (("candidate", candidates), ("sample", sample)):
        populations.update({f"{label}_{s}": group for s, group in table.groupby("split", sort=False)})
    stats = {label: summarize(frame) for label, frame in populations.items()}
    fitted = set(sample.loc[sample.split.eq("fit"), "stock"])
    test = sample[sample.split.eq("test")]
    metadata["sample_multi_stock_articles"] = int(sample.associated_stock_count.gt(1).sum())
    metadata["sample_test_rows_on_unseen_representative_stocks"] = int((~test.stock.isin(fitted)).sum())
    metadata["sample_test_unseen_representative_stocks"] = sorted(set(test.stock) - fitted)
    metadata["sample_unique_title_keys_by_split_pair"] = {
        f"{a}__{b}": len(set(sample.loc[sample.split.eq(a), "title"].map(normalize))
                         & set(sample.loc[sample.split.eq(b), "title"].map(normalize)))
        for a, b in (("fit", "validation"), ("fit", "test"), ("validation", "test"))
    }
    (output / "summary.json").write_text(json.dumps({**metadata, "populations": stats}, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    pd.DataFrame.from_dict(stats, orient="index").rename_axis("population").to_csv(
        output / "descriptive_statistics.csv", float_format="%.8f", lineterminator="\n")
    stages = pd.DataFrame(waterfall).astype({"story_groups": "Int64"})
    stages.to_csv(output / "filter_counts.csv", index=False, lineterminator="\n")
    quotas.to_csv(output / "quarter_quotas.csv", index=False, lineterminator="\n")
    for column, filename in (("stock", "stock_counts.csv"), ("year", "annual_counts.csv")):
        tables = [counts_by(frame.assign(year=frame.exact_trading_date.dt.year), label, column)
                  for label, frame in populations.items()]
        pd.concat(tables, ignore_index=True).to_csv(output / filename, index=False, float_format="%.8f", lineterminator="\n")
    volume_figure(raw, sample, figures)
    stocks_figure(raw, sample, figures)
    length_figure(raw, sample, figures)

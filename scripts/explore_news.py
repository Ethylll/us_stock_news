"""Profile the two Parquet splits and assess sampling feasibility without exporting rows."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow


PRICE_COLUMNS = [f"ts_{day}" for day in range(-30, 16)]
PRIMARY_PRICES = ["ts_-1", "ts_0", "ts_1", "ts_5"]
CUTOFF = pd.Timestamp("2021-12-31")
VALIDATION_START = pd.Timestamp("2021-07-01")
RECENT_START = pd.Timestamp("2018-01-01")
BUDGETS = {"fit": 1500, "validation": 300, "test": 600}


def normalize(value):
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def distribution(values):
    values = pd.Series(values).dropna()
    if values.empty:
        return {}
    return {str(p): round(float(values.quantile(p)), 4) for p in (0, .01, .05, .25, .5, .75, .95, .99, 1)}


def frequencies(values):
    return values.value_counts(dropna=False).sort_index().to_dict()


def duplicate_stats(frame, columns):
    counts = frame.groupby(columns, dropna=False, sort=False).size()
    repeated = counts[counts.gt(1)]
    return dict(groups=int(repeated.size), rows=int(repeated.sum()),
                excess=int((repeated - 1).sum()), largest=int(counts.max()) if len(counts) else 0)


def read_split(root, split):
    path, = root.glob(f"{split}-*.parquet")
    parquet = pq.ParquetFile(path)
    meta = dict(rows=parquet.metadata.num_rows, columns=parquet.metadata.num_columns,
                schema={field.name: str(field.type) for field in parquet.schema_arrow})
    df = parquet.read().to_pandas()
    nulls = df.isna().sum().to_dict()
    meta["nulls"] = nulls
    meta["exact_raw_duplicate_excess"] = int(df.duplicated().sum())
    for column in ("date", "trading_date", "exact_trading_date"):
        df[column] = pd.to_datetime(df[column])
    df["title_key"] = df.pop("title").map(normalize)
    body = df.pop("content").map(normalize)
    df["body_chars"] = body.str.len()
    df["body_words"] = body.map(lambda value: len(value.split()))
    df["body_key"] = body.map(lambda value: hashlib.sha256(value.encode()).hexdigest() if value else "")
    df["month"] = df.exact_trading_date.dt.strftime("%Y-%m")
    df["split"] = split
    prices = df[PRICE_COLUMNS]
    finite = np.isfinite(prices)
    valid = finite & prices.gt(0)
    meta["price_infinite"] = int((~finite & prices.notna()).sum().sum())
    meta["price_zero"] = int(prices.eq(0).sum().sum())
    meta["price_negative"] = int(prices.lt(0).sum().sum())
    meta["invalid_price_rows"] = int((~valid.all(axis=1)).sum())
    meta["invalid_prices_per_row"] = frequencies((~valid).sum(axis=1))
    meta["price_zero_by_offset"] = {col: int(value) for col, value in prices.eq(0).sum().items() if value}
    df["main_prices"] = valid[PRIMARY_PRICES].all(axis=1)
    df["full_prices"] = valid.all(axis=1)
    for horizon in (0, 1, 5, 15):
        df[f"r{horizon}"] = (prices[f"ts_{horizon}"] / prices["ts_-1"] - 1).where(
            valid[f"ts_{horizon}"] & valid["ts_-1"])
    return df, meta


def profile(df):
    stocks = df.stock.value_counts()
    stock_day = df.groupby(["stock", "exact_trading_date"], dropna=False, sort=False).size()
    anchor_prices = df.groupby(["stock", "exact_trading_date"], dropna=False, sort=False)[PRICE_COLUMNS].nunique()
    nonempty = df[df.body_key.ne("")]
    body_groups = nonempty.groupby("body_key", sort=False)
    days = df.exact_trading_date
    publish = df.date
    nominal = df.trading_date
    returns = {f"r{h}": {"quantiles": distribution(df[f"r{h}"]),
                          "abs_gt_20pct": int(df[f"r{h}"].abs().gt(.2).sum()),
                          "abs_gt_50pct": int(df[f"r{h}"].abs().gt(.5).sum())}
               for h in (0, 1, 5, 15)}
    return {
        "rows": len(df), "stocks": int(stocks.size), "top_stocks": stocks.head(20).to_dict(),
        "stock_frequency": distribution(stocks), "top_1_5_10_share": [round(stocks.head(n).sum() / len(df), 4) for n in (1, 5, 10)],
        "stock_frequency_bands": {str(n): int(stocks.ge(n).sum()) for n in (2, 5, 10, 20, 50, 100, 500)},
        "published_range": [str(publish.min().date()), str(publish.max().date())],
        "anchor_range": [str(days.min().date()), str(days.max().date())],
        "publication_years": frequencies(publish.dt.year),
        "anchor_years": frequencies(days.dt.year), "anchor_months": frequencies(df.month),
        "active_publication_dates": int(publish.nunique()), "active_anchor_dates": int(days.nunique()),
        "rows_per_anchor_date": distribution(days.value_counts()),
        "top_anchor_dates": {str(day.date()): int(n) for day, n in days.value_counts().head(10).items()},
        "publication_weekday": frequencies(publish.dt.day_name()), "anchor_weekday": frequencies(days.dt.day_name()),
        "nominal_minus_publication_days": frequencies((nominal - publish).dt.days),
        "anchor_minus_publication_days": frequencies((days - publish).dt.days),
        "anchor_minus_nominal_days": frequencies((days - nominal).dt.days),
        "blank_stock": int(df.stock.fillna("").str.strip().eq("").sum()),
        "blank_title": int(df.title_key.eq("").sum()), "blank_body": int(df.body_key.eq("").sum()),
        "body_chars": distribution(df.body_chars), "body_words": distribution(df.body_words),
        "body_shorter_than_words": {str(n): int(df.body_words.lt(n).sum()) for n in (20, 30, 50, 100)},
        "stock_day": dict(groups=int(stock_day.size), repeated_groups=int(stock_day.gt(1).sum()),
                          repeated_rows=int(stock_day[stock_day.gt(1)].sum()), max=int(stock_day.max()),
                          conflicting_price_groups=int(anchor_prices.gt(1).any(axis=1).sum())),
        "duplicates": {
            "stock_date_title_body": duplicate_stats(df, ["stock", "date", "title_key", "body_key"]),
            "stock_anchor_body": duplicate_stats(nonempty, ["stock", "exact_trading_date", "body_key"]),
            "body": duplicate_stats(nonempty, ["body_key"]),
            "title": duplicate_stats(df[df.title_key.ne("")], ["title_key"]),
            "body_multiple_stocks": int(body_groups.stock.nunique().gt(1).sum()),
            "body_multiple_publication_dates": int(body_groups.date.nunique().gt(1).sum()),
            "date_title_body": duplicate_stats(nonempty, ["date", "title_key", "body_key"]),
        },
        "valid_primary_price_rows": int(df.main_prices.sum()), "valid_full_price_rows": int(df.full_prices.sum()),
        "returns_from_ts_minus_1": returns,
    }


def cross_split(train, test, columns):
    a = train.groupby(columns, dropna=False, sort=False).size().rename("train")
    b = test.groupby(columns, dropna=False, sort=False).size().rename("test")
    overlap = a.to_frame().join(b, how="inner")
    return dict(groups=len(overlap), train_rows=int(overlap.train.sum()), test_rows=int(overlap.test.sum()))


def quarter_quotas(stories_per_quarter, target):
    target = int(target)
    counts = stories_per_quarter.sort_index()
    whole, remainders = (counts * target) // counts.sum(), (counts * target) % counts.sum()
    for quarter in remainders.sort_values(ascending=False, kind="stable").head(target - int(whole.sum())).index:
        whole.loc[quarter] += 1
    return whole


def quota_capacity(edges, quotas, stock_cap):
    """Compute only the feasible count with article, stock-day, stock and quarter constraints."""
    sources, destinations, capacity = [], [], []
    nodes = {("source",): 0, ("sink",): 1}

    def add_edge(source, destination, limit):
        sources.append(nodes.setdefault(source, len(nodes)))
        destinations.append(nodes.setdefault(destination, len(nodes)))
        capacity.append(int(limit))

    for quarter, quota in quotas.items():
        add_edge(("source",), ("quarter", quarter), quota)
    for quarter, body in edges[["quarter", "body_key"]].drop_duplicates().itertuples(index=False, name=None):
        add_edge(("quarter", quarter), ("body", body), 1)
    for body, stock, day in edges[["body_key", "stock", "exact_trading_date"]].itertuples(index=False, name=None):
        add_edge(("body", body), ("stock_day", stock, day), 1)
    for stock, day in edges[["stock", "exact_trading_date"]].drop_duplicates().itertuples(index=False, name=None):
        add_edge(("stock_day", stock, day), ("stock", stock), 1)
    for stock in edges.stock.unique():
        add_edge(("stock", stock), ("sink",), stock_cap)
    graph = coo_matrix((capacity, (sources, destinations)), shape=(len(nodes), len(nodes)), dtype=np.int64)
    return int(maximum_flow(graph.tocsr(), 0, 1).flow_value)


def date_windows(df, horizons):
    sessions = pd.DatetimeIndex(df.exact_trading_date.dropna().unique()).sort_values()
    return {
        h: {
            name: sessions[sessions < boundary][-h:]
            for name, boundary in (("fit", VALIDATION_START), ("validation", CUTOFF + pd.Timedelta(days=1)))
        }
        for h in horizons
    }


def candidate_stages(df, purged_dates, min_words):
    df = df[df.main_prices & df.body_words.ge(min_words) & df.title_key.ne("") & df.stock.ne("")].copy()
    df["stage"] = np.where(df.split.eq("test"), "test",
                           np.where(df.exact_trading_date.lt(VALIDATION_START), "fit", "validation"))
    df["earliest_anchor"] = df.groupby("body_key").exact_trading_date.transform("min")
    df = df[df.exact_trading_date.eq(df.earliest_anchor)]
    df = df.drop_duplicates(["body_key", "stock", "exact_trading_date"])
    df["quarter"] = df.exact_trading_date.dt.to_period("Q").astype(str)
    return {stage: part[~part.exact_trading_date.isin(purged_dates.get(stage, []))]
            for stage, part in df.groupby("stage", sort=False)}


def sampling_summary(edges, target, cap):
    stories = edges.drop_duplicates("body_key")
    stocks_per_story = edges.groupby("body_key").stock.transform("size")
    fractional_counts = (1 / stocks_per_story).groupby(edges.stock).sum().sort_values(ascending=False)
    quarters = stories.quarter.value_counts().sort_index()
    quotas = quarter_quotas(quarters, target)
    bins = pd.cut(stories.body_words, [0, 50, 100, 200, 400, np.inf], right=False)
    return {
        "eligible_edges": len(edges), "unique_bodies": len(stories),
        "bodies_with_multiple_stocks": int((stocks_per_story.gt(1)).groupby(edges.body_key).any().sum()),
        "unique_stock_days": len(edges[["stock", "exact_trading_date"]].drop_duplicates()),
        "stocks": edges.stock.nunique(), "quarters": len(quotas),
        "top_5_equal_article_weight_stocks": fractional_counts.head(5).index.tolist(),
        "top_5_equal_article_weight_share": round(float(fractional_counts.head(5).sum() / len(stories)), 4),
        "body_words": distribution(stories.body_words),
        "body_length_bin_shares": {str(k): round(float(v), 4) for k, v in bins.value_counts(normalize=True).sort_index().items()},
        "quarter_candidates": quarters.to_dict(), "quarter_quotas": quotas.to_dict(),
        "stock_cap": cap, "feasible_count_with_quotas_and_cap": quota_capacity(edges, quotas, cap),
    }


def sampling_analysis(df):
    windows = date_windows(df, (5, 15))
    stages = candidate_stages(df, windows[5], 50)
    recent = {stage: part[part.exact_trading_date.ge(RECENT_START)] for stage, part in stages.items()}
    top20 = (recent["fit"][["stock", "exact_trading_date"]].drop_duplicates().groupby("stock").size()
             .sort_values(ascending=False, kind="stable").head(20).index.tolist())
    alternatives = {}
    for stage, target in BUDGETS.items():
        alternatives[stage] = {
            "A_full_history_natural_stocks": sampling_summary(stages[stage], target, target),
            "B_recent_with_stock_cap": sampling_summary(recent[stage], target, 3 * target // 100),
            "C_recent_top20_fit_stocks": sampling_summary(recent[stage][recent[stage].stock.isin(top20)], target, target),
        }
    thresholds = {}
    for threshold in (30, 50, 100):
        parts = candidate_stages(df, windows[5], threshold)
        thresholds[threshold] = {
            stage: len(part[part.exact_trading_date.ge(RECENT_START)].drop_duplicates("body_key"))
            for stage, part in parts.items()
        }
    return {
        "alternatives": alternatives, "top20_from_recent_fit": top20,
        "threshold_sensitivity_recent_unique_bodies": thresholds,
        "purge": {h: {stage: {"first": str(days[0].date()), "last": str(days[-1].date()),
                              "raw_rows": int(df.exact_trading_date.isin(days).sum())}
                      for stage, days in stages_by_h.items()} for h, stages_by_h in windows.items()},
    }


def price_alignment(df):
    sessions = pd.DatetimeIndex(df.exact_trading_date.dropna().unique()).sort_values()
    next_session = sessions.searchsorted(df.date, side="right")
    same_as_first_observed = sessions.take(next_session).to_numpy() == df.exact_trading_date.to_numpy()
    stock_days = df.drop_duplicates(["stock", "exact_trading_date"]).sort_values(["stock", "exact_trading_date"])
    consecutive = stock_days.stock.eq(stock_days.stock.shift()) & (np.diff(
        sessions.get_indexer(stock_days.exact_trading_date), prepend=-2) == 1)
    current = stock_days.loc[consecutive, PRICE_COLUMNS[:-1]].to_numpy()
    previous = stock_days[PRICE_COLUMNS[1:]].shift().loc[consecutive].to_numpy()
    agrees = np.isclose(current, previous, rtol=1e-9, atol=1e-10)
    stock_day_returns = stock_days.r0.abs()
    return {
        "anchor_not_first_observed_market_session_after_publication": int((~same_as_first_observed).sum()),
        "consecutive_observed_same_stock_pairs": int(consecutive.sum()),
        "consecutive_pairs_disagreeing_in_any_of_45_prices": int((~agrees.all(axis=1)).sum()),
        "stock_days_abs_r0_gt_20pct": int(stock_day_returns.gt(.2).sum()),
        "stock_days_abs_r0_gt_50pct": int(stock_day_returns.gt(.5).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    parser.add_argument("--output", type=Path, help="Write the aggregate JSON to this path")
    args = parser.parse_args()
    train, train_meta = read_split(args.root, "train")
    test, test_meta = read_split(args.root, "test")
    all_rows = pd.concat([train, test], ignore_index=True)
    overlapping_stocks = set(train.stock.dropna()) & set(test.stock.dropna())
    results = {
        "metadata": {"train": train_meta, "test": test_meta},
        "profiles": {"train": profile(train), "test": profile(test), "all": profile(all_rows)},
        "price_alignment": price_alignment(all_rows),
        "sampling": sampling_analysis(all_rows),
        "original_split_checks": {
            "train_rows_after_cutoff": int(train.exact_trading_date.gt(CUTOFF).sum()),
            "test_rows_on_or_before_cutoff": int(test.exact_trading_date.le(CUTOFF).sum()),
            "test_published_on_or_before_cutoff": int(test.date.le(CUTOFF).sum()),
            "overlapping_stocks": len(overlapping_stocks),
            "train_exclusive_stocks": len(set(train.stock.dropna()) - overlapping_stocks),
            "test_exclusive_stocks": len(set(test.stock.dropna()) - overlapping_stocks),
            "test_exclusive_stock_counts": test.loc[~test.stock.isin(overlapping_stocks), "stock"].value_counts().to_dict(),
            "test_rows_on_test_exclusive_stocks": int((~test.stock.isin(overlapping_stocks)).sum()),
            "overlapping_publication_dates": len(set(train.date) & set(test.date)),
            "body_overlap": cross_split(train[train.body_key.ne("")], test[test.body_key.ne("")], ["body_key"]),
            "title_overlap": cross_split(train[train.title_key.ne("")], test[test.title_key.ne("")], ["title_key"]),
            "title_body_overlap": cross_split(train[train.body_key.ne("")], test[test.body_key.ne("")], ["title_key", "body_key"]),
        },
    }
    payload = json.dumps(results, indent=2, ensure_ascii=True, default=int) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

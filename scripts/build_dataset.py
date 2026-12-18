"""Build the frozen news corpus and its provenance from the original Parquet files."""

import argparse
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from dataset_reporting import write_reports
from explore_news import BUDGETS, CUTOFF, PRICE_COLUMNS, PRIMARY_PRICES, RECENT_START, VALIDATION_START, normalize, quarter_quotas


PROJECT = Path(__file__).resolve().parents[1]
SEED = 20261218
MIN_WORDS = 50
HORIZONS = (0, 1, 5)
MAX_HORIZON = max(HORIZONS)
STOCK_CAPS = {stage: count * 3 // 100 for stage, count in BUDGETS.items()}
NEAR_DAYS = 7
NEAR_RATIO = 0.985
NUMERIC_TOKEN = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*%?")
INVISIBLE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f\u200b\ufeff]")
DATE_COLUMNS = ["date", "trading_date", "exact_trading_date"]
SOURCE_COLUMNS = ["date", "stock", "title", "content", *DATE_COLUMNS[1:], *PRICE_COLUMNS]
PROVENANCE_COLUMNS = ["article_id", "body_sha256", "split", "quarter", "stock", *DATE_COLUMNS,
                      "source_split", "source_row", "body_words"]
RETURN_COLUMNS = [f"return_h{h}" for h in HORIZONS]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def clean_text(value):
    return " ".join(INVISIBLE.sub("", unicodedata.normalize("NFC", value)).split())


def load_raw(root):
    frames, sources = [], {}
    for split in ("train", "test"):
        path = root / f"{split}-00000-of-00001.parquet"
        table = pq.read_table(path)
        if set(table.column_names) != set(SOURCE_COLUMNS):
            raise ValueError(f"Unexpected raw fields in {path.name}")
        frame = table.to_pandas()
        frame[DATE_COLUMNS] = frame[DATE_COLUMNS].apply(lambda values: pd.to_datetime(values).astype("datetime64[ns]"))
        on_train_side = frame.exact_trading_date.le(CUTOFF)
        if frame.exact_trading_date.isna().any() or on_train_side.ne(split == "train").any():
            raise ValueError(f"Invalid source split boundary in {path.name}")
        frame["source_split"] = split
        frame["source_row"] = np.arange(len(frame))
        sources[split] = {"filename": path.name, "rows": len(frame), "sha256": file_digest(path)}
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), sources


def prepare_text(raw):
    frame = raw.copy(deep=False)
    for column in ("title", "content"):
        frame[column] = raw[column].fillna("").map(clean_text)
    frame["title_key"] = frame.title.map(normalize)
    frame["content_key"] = frame.content.map(normalize)
    frame["body_words"] = frame.content_key.str.split().str.len()
    frame["body_sha256"] = frame.content_key.map(lambda value: sha256(value.encode()) if value else "")
    frame["stock"] = frame.stock.fillna("").str.strip()
    return frame


def group_near_duplicates(frame):
    """Merge only close, same-title variants with matching numeric tokens."""
    variants = (frame[["title_key", "date", "body_sha256", "content_key"]]
                .drop_duplicates(["title_key", "date", "body_sha256"])
                .sort_values(["title_key", "date", "body_sha256"]))
    repeated_titles = variants.title_key.duplicated(keep=False)
    parents = {}
    matches = []
    compared = 0

    def representative(key):
        while key in parents:
            key = parents[key]
        return key

    for _, title_group in variants[repeated_titles].groupby("title_key", sort=False):
        rows = list(title_group.itertuples(index=False, name=None))
        for i, (_, date_a, hash_a, body_a) in enumerate(rows):
            for j in range(i + 1, len(rows)):
                _, date_b, hash_b, body_b = rows[j]
                distance = (date_b - date_a).days
                if distance > NEAR_DAYS:
                    break
                if hash_a == hash_b or NUMERIC_TOKEN.findall(body_a) != NUMERIC_TOKEN.findall(body_b):
                    continue
                matcher = SequenceMatcher(None, body_a, body_b, autojunk=False)
                if matcher.real_quick_ratio() < NEAR_RATIO or matcher.quick_ratio() < NEAR_RATIO:
                    continue
                compared += 1
                similarity = matcher.ratio()
                if similarity >= NEAR_RATIO:
                    earlier, later = sorted((representative(hash_a), representative(hash_b)))
                    if earlier != later:
                        parents[later] = earlier
                    matches.append((hash_a, hash_b, date_a, date_b, distance, similarity))
    audit = pd.DataFrame(matches, columns=["body_a", "body_b", "date_a", "date_b", "calendar_days", "similarity"])
    return frame.body_sha256.map(representative), audit, compared


def candidate_pool(raw, prepared):
    waterfall = []

    def record(name, frame):
        bodies = frame.body_sha256.ne("")
        waterfall.append({"stage": name, "rows": len(frame), "unique_bodies": int(frame.loc[bodies, "body_sha256"].nunique()),
                          "story_groups": int(frame.article_id.nunique()) if "article_id" in frame else None,
                          "decrease_rows": waterfall[-1]["rows"] - len(frame) if waterfall else 0})

    record("raw", prepared)
    has_text = prepared.title_key.ne("") & prepared.body_sha256.ne("") & prepared.stock.ne("")
    valid_dates = (prepared[DATE_COLUMNS].notna().all(axis=1)
                   & prepared.trading_date.eq(prepared.date + pd.Timedelta(days=1))
                   & prepared.exact_trading_date.ge(prepared.trading_date))
    frame = prepared[has_text & valid_dates]
    record("required_text_stock_and_dates", frame)
    frame = frame[frame.body_words.ge(MIN_WORDS)]
    record("minimum_body_length", frame)
    prices = frame[PRIMARY_PRICES]
    frame = frame[(np.isfinite(prices) & prices.gt(0)).all(axis=1)].copy(deep=False)
    record("finite_positive_primary_prices", frame)

    frame["article_id"], near_audit, compared = group_near_duplicates(frame)
    earliest = frame.groupby("article_id").exact_trading_date.transform("min")
    frame = frame[frame.exact_trading_date.eq(earliest)]
    record("earliest_anchor_in_story_group", frame)
    frame = (frame.sort_values(["date", "source_split", "source_row"], kind="stable")
             .drop_duplicates(["article_id", "stock", "exact_trading_date"]))
    record("unique_story_stock_day_link", frame)
    frame = frame[frame.exact_trading_date.ge(RECENT_START)].copy(deep=False)
    record("study_period_from_2018", frame)
    sessions = pd.DatetimeIndex(raw.exact_trading_date.unique()).sort_values()
    purge = {
        "fit": sessions[sessions < VALIDATION_START][-MAX_HORIZON:],
        "validation": sessions[sessions <= CUTOFF][-MAX_HORIZON:],
    }
    excluded = purge["fit"].union(purge["validation"])
    frame = frame[~frame.exact_trading_date.isin(excluded)].copy(deep=False)
    record("five_session_boundary_gaps", frame)
    frame["split"] = np.where(frame.source_split.eq("test"), "test",
                              np.where(frame.exact_trading_date.lt(VALIDATION_START), "fit", "validation"))
    frame["quarter"] = frame.exact_trading_date.dt.to_period("Q").astype(str)
    return frame, waterfall, near_audit, compared, sessions, purge


def draw_stage(frame, target, stock_cap, rng):
    """Use randomly ordered graph nodes to draw a quota-feasible set of links."""
    articles = frame[["quarter", "article_id"]].drop_duplicates().sort_values(["quarter", "article_id"])
    counts = articles.quarter.value_counts().sort_index()
    quotas = quarter_quotas(counts, target)
    days = frame[["stock", "exact_trading_date"]].drop_duplicates().sort_values(["stock", "exact_trading_date"])
    stocks = sorted(frame.stock.unique())
    nodes = {("source",): 0, ("sink",): 1}
    rows, cols, capacities = [], [], []

    def number(key):
        return nodes.setdefault(key, len(nodes))

    def add_edge(start, end, limit):
        rows.append(number(start))
        cols.append(number(end))
        capacities.append(int(limit))

    for quarter, count in quotas.items():
        add_edge(("source",), ("quarter", quarter), count)
    for quarter, article in articles.iloc[rng.permutation(len(articles))].itertuples(index=False, name=None):
        add_edge(("quarter", quarter), ("article", article), 1)
    for stock, day in days.iloc[rng.permutation(len(days))].itertuples(index=False, name=None):
        number(("stock_day", stock, day))
    for i in rng.permutation(len(stocks)):
        add_edge(("stock", stocks[i]), ("sink",), stock_cap)
    for stock, day in days.itertuples(index=False, name=None):
        add_edge(("stock_day", stock, day), ("stock", stock), 1)

    link_start = len(rows)
    for article, stock, day in frame[["article_id", "stock", "exact_trading_date"]].itertuples(index=False, name=None):
        add_edge(("article", article), ("stock_day", stock, day), 1)
    graph = coo_matrix((capacities, (rows, cols)), shape=(len(nodes), len(nodes)), dtype=np.int64).tocsr()
    result = maximum_flow(graph, 0, 1)
    if result.flow_value != target:
        raise ValueError(f"Only {result.flow_value} of {target} requested articles fit the constraints")
    chosen = np.asarray(result.flow[rows[link_start:], cols[link_start:]]).ravel() == 1
    return frame.iloc[chosen], quotas, counts


def add_market_fields(frame):
    frame = frame.copy(deep=False)
    for h in HORIZONS:
        frame[f"return_h{h}"] = frame[f"ts_{h}"] / frame["ts_-1"] - 1
    frame["flag_abs_h0_gt_20pct"] = frame.return_h0.abs().gt(.20)
    return frame


def freeze_sample(candidates):
    rngs = np.random.SeedSequence(SEED).spawn(len(BUDGETS))
    sampled, quota_tables = [], []
    for (stage, target), seed in zip(BUDGETS.items(), rngs, strict=True):
        part = candidates[candidates.split.eq(stage)]
        picked, quotas, counts = draw_stage(part, target, STOCK_CAPS[stage], np.random.default_rng(seed))
        quota_tables.append(pd.DataFrame({"split": stage, "quarter": quotas.index,
                                          "eligible_story_groups": counts.values, "quota": quotas.values,
                                          "sampled": picked.quarter.value_counts().reindex(quotas.index, fill_value=0).values}))
        sampled.append(picked)
    sample = pd.concat(sampled).sort_values(["exact_trading_date", "stock", "article_id"]).reset_index(drop=True)
    links = candidates[candidates.article_id.isin(sample.article_id)]
    links = add_market_fields(links).sort_values(["exact_trading_date", "article_id", "stock"]).reset_index(drop=True)
    seen = links.groupby("article_id").stock.agg(lambda values: "|".join(sorted(values)))
    sample["associated_stocks"] = sample.article_id.map(seen)
    sample["associated_stock_count"] = sample.associated_stocks.str.count(r"\|") + 1
    sample["model_text"] = sample.title + "\n\n" + sample.content
    sample = add_market_fields(sample)
    position = pd.MultiIndex.from_frame(sample[["article_id", "stock"]])
    links["is_representative"] = pd.MultiIndex.from_frame(links[["article_id", "stock"]]).isin(position)
    sample_fields = [*PROVENANCE_COLUMNS, "title", "content", "model_text", "associated_stocks",
                     "associated_stock_count", *PRICE_COLUMNS, *RETURN_COLUMNS, "flag_abs_h0_gt_20pct"]
    link_fields = [*PROVENANCE_COLUMNS, "is_representative", *PRICE_COLUMNS, *RETURN_COLUMNS, "flag_abs_h0_gt_20pct"]
    return sample[sample_fields], links[link_fields], pd.concat(quota_tables, ignore_index=True)


def validate(sample, links, quotas, sessions, purge):
    checks = {
        "total_and_split_counts": sample.split.value_counts().to_dict() == BUDGETS,
        "exact_quarter_quotas": bool(quotas.quota.eq(quotas.sampled).all()),
        "unique_article_group_and_body": sample.article_id.is_unique and sample.body_sha256.is_unique,
        "unique_representative_stock_day": not sample.duplicated(["stock", "exact_trading_date"]).any(),
        "stock_caps": all(sample[sample.split.eq(stage)].stock.value_counts().max() <= cap
                          for stage, cap in STOCK_CAPS.items()),
        "nonempty_text_and_minimum_words": bool(sample.title.ne("").all() and sample.content.ne("").all()
                                                and sample.body_words.ge(MIN_WORDS).all()),
        "no_null_values": not sample.isna().any().any(),
        "finite_positive_primary_prices": bool((np.isfinite(sample[PRIMARY_PRICES]) & sample[PRIMARY_PRICES].gt(0)).all().all()),
        "matches_return_definition": all(sample[f"return_h{h}"].eq(sample[f"ts_{h}"] / sample["ts_-1"] - 1).all()
                                         for h in HORIZONS),
        "reversible_article_links": bool(links.groupby("article_id").is_representative.sum().eq(1).all()
                                         and links.groupby("article_id").size().sort_index().equals(
                                             sample.set_index("article_id").associated_stock_count.sort_index())
                                         and len(links[links.is_representative]) == len(sample)),
    }
    dates = {stage: sample.loc[sample.split.eq(stage), "exact_trading_date"] for stage in BUDGETS}
    checks["valid_temporal_splits"] = bool(dates["fit"].ge(RECENT_START).all()
                                          and dates["fit"].lt(VALIDATION_START).all()
                                          and dates["validation"].between(VALIDATION_START, CUTOFF).all()
                                          and dates["test"].gt(CUTOFF).all()
                                          and sample.source_split.eq(np.where(sample.split.eq("test"), "test", "train")).all())
    checks["empty_boundary_gaps"] = all(not dates[stage].isin(days).any() for stage, days in purge.items())
    checks["h5_label_ends_before_next_split"] = all(
        sessions.get_indexer(dates[stage]).max() + MAX_HORIZON < sessions.searchsorted(next_start)
        for stage, next_start in (("fit", VALIDATION_START), ("validation", CUTOFF + pd.Timedelta(days=1)))
    )
    invalid = [name for name, ok in checks.items() if not ok]
    if invalid:
        raise ValueError(f"Dataset quality checks failed: {', '.join(invalid)}")
    return {name: bool(ok) for name, ok in checks.items()}


def verify_artifacts(root):
    manifest = root / "outputs" / "sha256_manifest.json"
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    invalid = [name for name, digest in expected.items()
               if not (root / name).is_file() or file_digest(root / name) != digest]
    if invalid:
        raise ValueError(f"Missing or changed build outputs: {', '.join(invalid)}")
    print(f"Verified SHA-256 for {len(expected)} build outputs.")


def publish_artifact(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    sibling = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with source.open("rb") as incoming, sibling.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        sibling.replace(destination)
    finally:
        sibling.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data" / "raw")
    parser.add_argument("--output-root", type=Path, default=PROJECT)
    parser.add_argument("--verify-only", action="store_true", help="Check hashes for the existing build outputs")
    args = parser.parse_args()
    if args.verify_only:
        verify_artifacts(args.output_root)
        return
    raw, sources = load_raw(args.raw_dir)
    prepared = prepare_text(raw)
    candidates, waterfall, near_audit, compared, sessions, purge = candidate_pool(raw, prepared)
    sample, links, quotas = freeze_sample(candidates)
    checks = validate(sample, links, quotas, sessions, purge)
    waterfall.append({"stage": "frozen_sample", "rows": len(sample), "unique_bodies": sample.body_sha256.nunique(),
                      "story_groups": sample.article_id.nunique(), "decrease_rows": len(candidates) - len(sample)})
    metadata = {
        "source_files": sources, "seed": SEED, "target_counts": BUDGETS, "stock_caps": STOCK_CAPS,
        "minimum_body_words": MIN_WORDS, "return_horizons": HORIZONS, "recent_start": str(RECENT_START.date()),
        "validation_start": str(VALIDATION_START.date()), "original_cutoff": str(CUTOFF.date()),
        "purged_sessions": {stage: [str(date.date()) for date in days] for stage, days in purge.items()},
        "near_duplicate_review": {"maximum_calendar_days": NEAR_DAYS, "minimum_similarity": NEAR_RATIO,
                                  "pairs_scored": compared, "matched_pairs": len(near_audit)},
        "text_cleanup_changed_rows": {col: int(raw[col].ne(prepared[col]).sum()) for col in ("title", "content")},
        "checks": checks,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=args.output_root) as directory:
        staging = Path(directory)
        processed = staging / "data" / "processed"
        intermediate = staging / "data" / "intermediate"
        processed.mkdir(parents=True)
        intermediate.mkdir(parents=True)
        primary = processed / "news_sample.parquet"
        sample.to_parquet(primary, engine="pyarrow", index=False, compression="zstd")
        links.to_parquet(processed / "sample_stock_links.parquet", engine="pyarrow", index=False, compression="zstd")
        candidates[PROVENANCE_COLUMNS].to_parquet(intermediate / "eligible_links.parquet", engine="pyarrow",
                                                 index=False, compression="zstd")
        near_audit.to_csv(intermediate / "near_duplicate_matches.csv", index=False, float_format="%.8f", lineterminator="\n")
        readback = pd.read_parquet(primary, engine="pyarrow")
        pd.testing.assert_frame_equal(readback, sample)
        write_reports(staging, prepared, candidates, sample, quotas, waterfall, metadata)
        files = sorted(path for path in staging.rglob("*") if path.is_file())
        manifest = staging / "outputs" / "sha256_manifest.json"
        digests = {f.relative_to(staging).as_posix(): file_digest(f) for f in files}
        manifest.write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8", newline="\n")
        for source in [*files, manifest]:
            destination = args.output_root / source.relative_to(staging)
            publish_artifact(source, destination)
    print(f"Built {len(sample):,} articles ({', '.join(f'{s}={n}' for s, n in BUDGETS.items())}).")
    print(f"Validated {len(checks)} checks and read back the primary Parquet.")
    verify_artifacts(args.output_root)
    print(args.output_root / "outputs" / "sha256_manifest.json")


if __name__ == "__main__":
    main()

"""B1/B2 offline text features and unsupervised diagnostics, no price or label input."""
import argparse
import hashlib
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import MiniBatchDictionaryLearning, PCA, sparse_encode
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from check_b_inputs import ROOT, HASHES, REVISION, _check_snapshot, _check_alignment

LOCAL = ROOT / "outputs/research/local"
SEEDS = [20261218, 20261219, 20261220]
EPS = 1e-6
LIMIT = 128
FIELDS = ["article_id", "split", "exact_trading_date", "quarter", "body_words", "model_text", "title"]
SAMPLE = ROOT / "data/processed/news_sample.parquet"
MANIFEST = ROOT / "outputs/sha256_manifest.json"
PATTERN = r"(?u)<\w+>|\$?[+−-]?\d+(?:[.,]\d+)*%?|\w+(?:['’]\w+)?"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample():
    hashes = json.loads(MANIFEST.read_text())
    for file in [SAMPLE, ROOT / "outputs/summary.json"]:
        if digest(file) != hashes[file.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Frozen input changed: {file}")
    data = pd.read_parquet(SAMPLE, columns=FIELDS)
    info = json.loads((ROOT / "outputs/summary.json").read_text())
    if data.isna().any().any() or not data.article_id.is_unique or (
        data.split.value_counts().to_dict() != {"fit": 1500, "validation": 300, "test": 600}
    ):
        raise ValueError("Invalid frozen rows")
    for left, right in [("fit", "validation"), ("validation", "test")]:
        gap = list(map(pd.Timestamp, info["purged_sessions"][left]))
        last = pd.Timestamp(data.loc[data.split == left, "exact_trading_date"].max())
        first = pd.Timestamp(data.loc[data.split == right, "exact_trading_date"].min())
        if len(set(gap)) != 5 or gap != sorted(gap) or not last < gap[0] <= gap[-1] < first:
            raise ValueError("Frozen purge record inconsistent with sample")
    return data


def prefixes(tokenizer, texts):
    # Re-tokenize the visible characters so TF-IDF and MiniLM see exactly the same text.
    visible, lengths = [], []
    for text in texts:
        raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        offsets = raw.offset_mapping
        lengths.append(len(offsets) + 2)
        if len(offsets) > LIMIT - 2:
            end = LIMIT - 2
            while end:
                prefix = text[:offsets[end - 1][1]]
                if len(tokenizer(prefix).input_ids) <= LIMIT:
                    break
                end -= 1
            if not end:
                raise ValueError("No valid prefix")
            text = prefix
        visible.append(text)
    return visible, np.asarray(lengths)


def encode(model, tokenizer, texts):
    import torch
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            batch = tokenizer(texts[i:i + 32], padding=True, return_tensors="pt")
            if batch.input_ids.shape[1] > LIMIT:
                raise ValueError("Over budget")
            mask = batch.attention_mask.unsqueeze(-1)
            hidden = model(**batch).last_hidden_state
            vectors.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1)).numpy())
    result = np.vstack(vectors)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5)
    return result


def encoder(path):
    import torch
    from transformers import AutoTokenizer, AutoModel
    _check_snapshot(path)
    torch.manual_seed(SEEDS[0])
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected two special tokens")
    model = AutoModel.from_pretrained(path, local_files_only=True, weights_only=True).eval()
    return model, tokenizer


def inputs(snapshot, out, data):
    model, tokenizer = encoder(snapshot)
    rows = []
    dev = data.split != "test"
    for mode, col in [("main", "model_text"), ("title", "title")]:
        visible, lengths = prefixes(tokenizer, data[col])
        for split in ["fit", "validation", "test"]:
            sizes = lengths[data.split == split]
            rows.append(dict(mode=mode, split=split, n=len(sizes), median=np.median(sizes),
                             p95=np.percentile(sizes, 95), truncated=int((sizes > LIMIT).sum()),
                             rate=(sizes > LIMIT).mean()))
        # Test contributes only to the pre-specified aggregate token diagnostics.
        texts = np.asarray(visible, dtype=object)[dev].tolist()
        ids = data.article_id[dev].to_numpy(dtype=str)
        vectors = encode(model, tokenizer, texts)
        np.savez_compressed(out / f"{mode}_embeddings.npz", ids=ids, vectors=vectors)
        print(mode, vectors.shape, flush=True)
        if mode == "main":
            main_texts = texts
    pd.DataFrame(rows).to_csv(out / "token_summary.csv", index=False)
    return main_texts


def rms(x):
    sq = x.multiply(x).sum() if sparse.issparse(x) else np.square(x).sum()
    value = float(np.sqrt(sq / x.shape[0]))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Degenerate feature block")
    return value


def project(vectors, fit):
    pca = PCA(n_components=64, whiten=False, svd_solver="full").fit(vectors[fit].astype(float))
    coords = (vectors - pca.mean_) @ pca.components_.T
    scale = rms(coords[fit])
    return coords / scale, dict(mean=pca.mean_, axes=pca.components_, scale=scale)


def decode(x, d, penalty):
    return sparse_encode(x, d, algorithm="lasso_cd", alpha=penalty, max_iter=1000)


def learn(x, fit, k, penalty, seed):
    learner = MiniBatchDictionaryLearning(
        n_components=k, alpha=penalty, max_iter=200, batch_size=64, fit_algorithm="cd",
        transform_algorithm="lasso_cd", transform_alpha=penalty, random_state=seed)
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        learner.fit(x[fit])
        d = learner.components_
        z = decode(x, d, penalty)
    val = ~fit
    nnz = (np.abs(z[val]) > EPS).sum(axis=1)
    row = dict(k=k, penalty=penalty, seed=seed, epochs=learner.n_iter_, steps=learner.n_steps_,
               stopped_early=learner.n_steps_ < 200 * (fit.sum() // 64),
               warnings=len(logs), active=int((np.abs(z[val]) > EPS).any(axis=0).sum()),
               coverage=(nnz > 0).mean(), median=np.median(nnz), mean=nnz.mean(),
               error=np.linalg.norm(x[val] - z[val] @ d) / np.linalg.norm(x[val]))
    return row, d, z


def choose(grid):
    eligible = grid[(grid.coverage >= .8) & grid["median"].between(2, 6)]
    if eligible.empty:
        return grid.sort_values(["error", "k", "penalty"], ascending=[True, True, False]).index[0], True
    near = eligible[eligible.error <= eligible.error.min() * 1.01]
    return near.sort_values(["k", "penalty"], ascending=[True, False]).index[0], False


def search(x, fit, out):
    runs = [learn(x, fit, k, a, SEEDS[0]) for k in [12, 24, 36] for a in [.02, .05, .10]]
    grid = pd.DataFrame([r[0] for r in runs])
    index, exploratory = choose(grid)
    grid["selected"] = grid.index == index
    grid["exploratory"] = exploratory
    grid.to_csv(out / "dictionary_search.csv", index=False)
    print(grid.to_string(index=False), flush=True)
    return runs[index]


def match(ref, other):
    cos = normalize(ref) @ normalize(other).T
    i, j = linear_sum_assignment(-np.abs(cos))
    signs = np.where(cos[i, j] < 0, -1, 1)
    return j, signs, cos[i, j] * signs


def representative(scores, mask, sign):
    ids = np.flatnonzero(mask & (sign * scores > EPS))
    return ids[np.argsort(-sign * scores[ids], kind="stable")[:5]]


def coherence(emb, indices):
    if len(indices) < 2:
        return np.nan
    group = emb[indices]
    return float((group @ group.T)[np.triu_indices(len(group), 1)].mean())


def matched_groups(indices, bins, val, rng):
    # Sample without replacement within each body-length stratum.
    draws = []
    for b, count in zip(*np.unique(bins[indices], return_counts=True)):
        pool = np.flatnonzero(val & (bins == b))
        draws.append([rng.choice(pool, count, replace=False) for _ in range(100)])
    return np.hstack(draws) if draws else []


def catalog(data, fit, emb, x, z, tf, terms, stability, out):
    rng = np.random.default_rng(SEEDS[0])
    bins = np.digitize(data.body_words, [100, 200, 400])
    articles = data.article_id.to_numpy()
    rows, review, keys = [], [], []
    baseline = np.asarray(tf[fit].mean(axis=0)).ravel()
    groups = rng.permutation(4 * z.shape[1])
    for j in range(z.shape[1]):
        for sign in [1, -1]:
            poles = [representative(block[:, j], ~fit, sign) for block in [z, x]]
            n = min(map(len, poles))
            for method, block, chosen in zip(["dictionary", "pca"], [z, x], poles):
                train = representative(block[:, j], fit, sign)
                chosen = chosen[:n]
                tag = f"G{groups[len(keys)]:03d}"
                keys.append(dict(group=tag, method=method, factor=j+1, sign=sign))
                review.extend(dict(group=tag, article_id=articles[i]) for i in chosen)
                if len(train):
                    weights = np.asarray(tf[train].mean(axis=0)).ravel() - baseline
                    words = " / ".join(terms[weights.argsort()[::-1][:6]])
                else:
                    words = ""
                random = matched_groups(chosen, bins, ~fit, rng)
                rows.append(dict(**keys[-1], fit_ids=" ".join(articles[train]), terms=words,
                                 fit_loadings=" ".join(map(str, block[train, j])),
                                 validation_ids=" ".join(articles[chosen]), n=n, low_support=n<5,
                                 activation=(sign * block[~fit, j] > EPS).mean(),
                                 cosine=coherence(emb, chosen),
                                 random_cosine=np.mean([coherence(emb, r) for r in random]) if n>=2 else np.nan,
                                 stability=stability[j] if method=="dictionary" else np.nan))
    pd.DataFrame(rows).to_csv(out / "factor_catalog.csv", index=False)
    pd.DataFrame(review).assign(rating="", reason="").sort_values("group", kind="stable").to_csv(out / "blind_review.csv", index=False)


def vectorizer(vocabulary=None):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000,
                           token_pattern=PATTERN, vocabulary=vocabulary)


def save_blocks(out, mode, x, z, d, row, state, fit, ids):
    k = d.shape[0]
    pca_scale, z_scale = rms(x[fit, :k]), rms(z[fit])
    np.savez_compressed(out / f"{mode}_frozen.npz", **state, d=d, penalty=row["penalty"],
                        pca_scale=pca_scale, z_scale=z_scale)
    np.savez_compressed(out / f"{mode}_blocks.npz", ids=ids, pca=x[:, :k]/pca_scale,
                        z=z/z_scale, raw_z=z)


def transform_frozen(out, mode, vectors, texts=None):
    """Apply saved B transforms to normalized embeddings, with optional visible main prefixes."""
    with np.load(out / f"{mode}_frozen.npz") as f:
        x = (vectors - f["mean"]) @ f["axes"].T / f["scale"]
        z = decode(x, f["d"], float(f["penalty"]))
        blocks = dict(pca=x[:, :len(f["d"])] / f["pca_scale"], z=z/f["z_scale"], raw_z=z)
    if texts is not None:
        if mode != "main" or len(texts) != len(vectors):
            raise ValueError("Expected matching main prefixes")
        with np.load(out / "tfidf_frozen.npz") as f:
            tf = vectorizer(f["terms"].tolist())
            tf.idf_ = f["idf"]
            blocks["tfidf"] = tf.transform(texts) / f["scale"]
    return blocks


def fit_dev(data, texts, out):
    if set(data.split) != {"fit", "validation"} or len(texts) != len(data):
        raise ValueError("Only aligned fit and validation allowed")
    fit = (data.split == "fit").to_numpy()
    ids = data.article_id.to_numpy(dtype=str)
    tf = vectorizer().fit([s for s, keep in zip(texts, fit) if keep])
    matrix = tf.transform(texts)
    scale = rms(matrix[fit])
    terms = tf.get_feature_names_out().astype(str)
    np.savez_compressed(out / "tfidf_frozen.npz", terms=terms, idf=tf.idf_, scale=scale)
    sparse.save_npz(out / "tfidf.npz", matrix / scale)
    data[["article_id", "split"]].to_csv(out / "block_order.csv", index=False)
    stability_rows, runs = [], []
    for mode in ["main", "title"]:
        with np.load(out / f"{mode}_embeddings.npz") as cache:
            _check_alignment(pd.Index(ids), pd.Index(cache["ids"]))
            emb = cache["vectors"]
        x, state = project(emb, fit)
        if mode == "main":
            row, d, z = search(x, fit, out)
            k, penalty = row["k"], row["penalty"]
            sims = []
            for seed in SEEDS[1:]:
                record, other, codes = learn(x, fit, k, penalty, seed)
                runs.append(dict(mode=mode, **record))
                order, signs, cosine = match(d, other)
                sims.append(cosine)
                for j, target in enumerate(order):
                    stability_rows.append(dict(seed=seed, factor=j+1, matched=target+1,
                                               sign=signs[j], cosine=cosine[j],
                                               activation=(np.abs(codes[~fit,target]) > EPS).mean()))
            pd.DataFrame(stability_rows).to_csv(out / "stability.csv", index=False)
            catalog(data, fit, emb, x, z, matrix, terms, np.mean(sims, axis=0), out)
            quarter = pd.DataFrame(np.abs(z)>EPS, columns=[f"D{i+1}" for i in range(k)])
            quarter.groupby(data.quarter.to_numpy()).mean().rename_axis("quarter").to_csv(out / "quarter.csv")
        else:
            row, d, z = learn(x, fit, k, penalty, SEEDS[0])
        runs.append(dict(mode=mode, **row))
        save_blocks(out, mode, x, z, d, row, state, fit, ids)
        # Verify exported transforms without refitting, including the sparse vocabulary.
        check = transform_frozen(out, mode, emb, texts if mode == "main" else None)
        with np.load(out / f"{mode}_blocks.npz") as saved:
            _check_alignment(pd.Index(ids), pd.Index(saved["ids"]))
            for key in ["pca", "z", "raw_z"]:
                np.testing.assert_allclose(check[key], saved[key], atol=1e-8)
                if key != "raw_z":
                    np.testing.assert_allclose(rms(saved[key][fit]), 1)
        if mode == "main":
            diff = check["tfidf"] - sparse.load_npz(out / "tfidf.npz")
            np.testing.assert_allclose(diff.data, 0, atol=1e-10)
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)


def diagnostics(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = pd.read_csv(out / "dictionary_search.csv")
    lengths = pd.read_csv(out / "token_summary.csv")
    catalog_df = pd.read_csv(out / "factor_catalog.csv")
    daily = pd.read_csv(out / "quarter.csv", index_col=0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    (ax, bx), (cx, dx) = axes
    positions = np.arange(3)
    for mode, shift, color in [("main", -.18, "#236b80"), ("title", .18, "#d98c42")]:
        vals = lengths[lengths["mode"] == mode]
        bars = ax.bar(positions + shift, vals.rate * 100, .36, color=color, label=mode)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(xticks=positions, xticklabels=vals.split, ylim=(0, 115), title="Truncated at 128 tokens")
    ax.legend(loc="center left")
    bx.axvspan(2, 6, color="#ebf4ef")
    for k, part in grid.groupby("k"):
        bx.plot(part["median"], part.error, "o-", label=f"K = {k}")
    best = grid[grid.selected]
    bx.scatter(best["median"], best.error, s=130, facecolors="none", edgecolors="black")
    bx.set(xlabel="Median active coefficients", ylabel="Relative error", title="Validation dictionary search")
    bx.legend()
    diag = catalog_df.query("method == 'dictionary'").groupby("factor").stability.mean()
    cx.bar(diag.index, diag, color="#236b80")
    cx.set(xticks=diag.index, ylim=(0, 1), title="Mean matched absolute cosine across seeds")
    im = dx.imshow(daily.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    dx.set(xticks=np.arange(0, len(daily), 3), xticklabels=daily.index[::3],
           yticks=np.arange(len(diag)), yticklabels=daily.columns,
           title="Quarterly activation · fit and validation")
    dx.tick_params(axis="x", labelrotation=30)
    fig.colorbar(im, ax=dx)
    fig.savefig(out / "diagnostics.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Local historical MiniLM directory")
    parser.add_argument("--out", type=Path, default=LOCAL / "b")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(LOCAL.resolve()) or (out.exists() and any(out.iterdir())):
        parser.error("Choose an empty directory under outputs/research/local/")
    data = sample()
    out.mkdir(parents=True, exist_ok=True)
    texts = inputs(args.snapshot, out, data)
    with threadpool_limits(limits=1):
        fit_dev(data[data.split != "test"], texts, out)
    diagnostics(out)
    config = dict(revision=REVISION, snapshot=HASHES, seeds=SEEDS, limit=LIMIT, eps=EPS,
                  pattern=PATTERN, features=["model_text", "title"], columns=FIELDS,
                  code={p.name: digest(p) for p in [Path(__file__), ROOT / "scripts/check_b_inputs.py"]})
    metadata = dict(stage="fit-validation", config=config, sample=digest(SAMPLE),
                    config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    manifest=digest(MANIFEST), python=platform.python_version(), cpu=platform.machine(),
                    packages={p: version(p) for p in ["torch", "transformers", "tokenizers", "scikit-learn",
                                                      "numpy", "pandas", "scipy", "pyarrow", "matplotlib"]},
                    artifacts={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Frozen block reload checks passed. Results: {out}")


if __name__ == "__main__":
    main()

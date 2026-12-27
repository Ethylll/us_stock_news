"""B1 read-only preflight. No labels, fitting, downloads or article-level exports."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVISION = "7ee129e36ef975f203e09fd4de0bcb0345352a20"
# sentence-transformers/paraphrase-MiniLM-L6-v2, historical candidate only
HASHES = {
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "config.json": "aed58fca2ba858ac31c042053f99deff1717ca0e7430335d316d58b2d13a046b",
    "pytorch_model.bin": "5d716de760acbdc09e79a11e718c5606e0812b6aeb76c6664cba876d174e3ecd",
    "sentence_bert_config.json": "70f4448f31320443fe3557cacea5abf2dcc4915dda8c80646bec9f3bb0aa5a1f",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b",
    "tokenizer_config.json": "7406d3f0ac421aeede5f48241a9ea781784d939fcd8026d88c44b03aa601e86b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def _check_sample():
    columns = ["article_id", "body_sha256", "stock", "exact_trading_date",
               "split", "title", "content", "model_text"]
    df = pd.read_parquet(ROOT / "data/processed/news_sample.parquet", columns=columns)
    if df.isna().any().any() or df["split"].value_counts().to_dict() != {
        "fit": 1500, "validation": 300, "test": 600
    }:
        raise ValueError("Missing input or unexpected split counts")
    for key in ["article_id", "body_sha256", ["stock", "exact_trading_date"]]:
        if df.duplicated(key).any():
            raise ValueError(f"Duplicate {key}")
    if not df.model_text.eq(df.title + "\n\n" + df.content).all():
        raise ValueError("Unexpected model_text composition")
    dates = df.groupby("split").exact_trading_date.agg(["size", "nunique", "min", "max"])
    dates = dates.loc[["fit", "validation", "test"]]
    if not (dates["max"].iloc[:-1].to_numpy() < dates["min"].iloc[1:].to_numpy()).all():
        raise ValueError("Overlapping anchor dates")
    print(dates, "\nSample OK. This preflight checks date order only.")


def _check_alignment(expected, actual):
    if actual.hasnans or not actual.is_unique or not expected.equals(actual):
        raise ValueError("Missing, duplicate or out-of-order article IDs")


def _synthetic_checks():
    ids = pd.Index(["a", "b", "c"])
    _check_alignment(ids, ids.copy())
    for invalid in [ids[:-1], ids[::-1], ids.take([0, 1, 1])]:
        try:
            _check_alignment(ids, invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid synthetic IDs accepted")
    print("Synthetic alignment OK (ordered, missing, reversed, duplicate)")


def _check_snapshot(root):
    for name, expected in HASHES.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Snapshot mismatch: {name}")
    print(f"{REVISION}: {len(HASHES)} files verified")


def _check_cpu(root):
    import json

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(20261218)
    limit = json.loads((root / "sentence_bert_config.json").read_text())["max_seq_length"]
    pooling = json.loads((root / "1_Pooling/config.json").read_text())
    if limit != 128 or not pooling["pooling_mode_mean_tokens"]:
        raise ValueError("Unexpected sequence limit or pooling")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    texts = ["<ABC> did not lose $5.20 or 3%.", "news " * 126, "news " * 127]
    batch = tokenizer(texts, padding=True, truncation=True, max_length=limit,
                      return_offsets_mapping=True, return_tensors="pt")
    offsets = batch.pop("offset_mapping")
    for text, spans, mask, ids in zip(texts, offsets, batch.attention_mask, batch.input_ids):
        prefix = text[:int(spans[:, 1].max())]
        if tokenizer(prefix).input_ids != ids[mask.bool()].tolist():
            raise ValueError("Synthetic prefix does not round-trip")
    if not torch.equal(batch.input_ids[1], batch.input_ids[2]):
        raise ValueError("Unexpected truncation at 128 tokens")
    model = AutoModel.from_pretrained(root, local_files_only=True, weights_only=True).eval()
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
        if vectors.shape != (3, 384):
            raise ValueError("Unexpected encoder output")
        torch.testing.assert_close(vectors.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(vectors[1], vectors[2])
    print("Synthetic CPU check OK: 128 tokens, masked mean, 3 x 384 unit vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Local MiniLM candidate directory")
    parser.add_argument("--cpu", action="store_true", help="Run synthetic MiniLM inference")
    args = parser.parse_args()
    if args.cpu and not args.snapshot:
        parser.error("--cpu requires --snapshot")
    _synthetic_checks()
    _check_sample()
    if args.snapshot:
        _check_snapshot(args.snapshot)
        if args.cpu:
            _check_cpu(args.snapshot)

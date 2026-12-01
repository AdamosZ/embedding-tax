"""Run every model on every language pairing, write results/.

python -m embedding_tax.run                 # all models
python -m embedding_tax.run --models me5-small,bge-m3
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_belebele
from .measure import bootstrap_ci, paired_diff, per_query, ranks
from .models import BY_KEY, REGISTRY, Model

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
OUT = ROOT / "results"
PAIRS = [("en", "en"), ("fr", "fr"), ("en", "fr"), ("fr", "en")]  # (question lang, passage lang)
MAX_SEQ = 512


def bm25_scores(queries: list[str], passages: list[str]) -> np.ndarray:
    from rank_bm25 import BM25Okapi

    tok = lambda s: re.findall(r"\w+", s.lower())
    bm = BM25Okapi([tok(p) for p in passages])
    return np.vstack([bm.get_scores(tok(q)) for q in queries])


def embed_all(m: Model, data) -> dict[str, np.ndarray]:
    path = CACHE / f"{m.key}.npz"
    if path.exists():
        return dict(np.load(path))
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(m.hf_id, device="cpu", **m.kwargs)
    model.max_seq_length = min(MAX_SEQ, model.max_seq_length or MAX_SEQ) if m.key != "qwen3-0.6b" else MAX_SEQ
    enc = lambda texts: model.encode(texts, batch_size=16, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
    out = {}
    for lang in ("en", "fr"):
        out[f"p_{lang}"] = enc([m.passage_prefix + p for p in data.passages[lang]])
        out[f"q_{lang}"] = enc([m.query_prefix + q for q in data.questions[lang]])
    out["max_seq"] = np.array(model.max_seq_length)
    CACHE.mkdir(exist_ok=True)
    np.savez(path, **out)
    return out


def score_model(m: Model, data) -> dict[tuple[str, str], np.ndarray]:
    """Return per-question gold ranks for each (question lang, passage lang)."""
    if m.hf_id == "bm25":
        return {(q, p): ranks(bm25_scores(data.questions[q], data.passages[p]), data.gold) for q, p in PAIRS}
    e = embed_all(m, data)
    return {(q, p): ranks(e[f"q_{q}"] @ e[f"p_{p}"].T, data.gold) for q, p in PAIRS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(m.key for m in REGISTRY))
    args = ap.parse_args()
    keys = args.models.split(",")

    data = load_belebele()
    print(f"{len(data.passages['en'])} passages, {len(data.gold)} questions")
    OUT.mkdir(exist_ok=True)

    rows, perq = [], []
    for key in keys:
        m = BY_KEY[key]
        t0 = time.time()
        rk = score_model(m, data)
        metrics = {pair: per_query(r) for pair, r in rk.items()}
        for (q, p), mt in metrics.items():
            for name, x in mt.items():
                mean, lo, hi = bootstrap_ci(x)
                rows.append({"model": key, "label": m.label, "group": m.group, "pair": f"{q}->{p}",
                             "metric": name, "value": mean, "ci_lo": lo, "ci_hi": hi})
            perq.append(pd.DataFrame({"model": key, "pair": f"{q}->{p}", "qid": np.arange(len(data.gold)),
                                      "rank": rk[(q, p)]}))
        # The tax: French-only search vs English-only search, and cross-lingual vs English, same questions.
        for name in ("hit1", "hit5", "mrr10"):
            for tag, a, b in [("tax_fr_vs_en", ("fr", "fr"), ("en", "en")),
                              ("tax_cross_en_q_fr_docs", ("en", "fr"), ("en", "en"))]:
                d, lo, hi = paired_diff(metrics[a][name], metrics[b][name])
                rows.append({"model": key, "label": m.label, "group": m.group, "pair": tag,
                             "metric": name, "value": d, "ci_lo": lo, "ci_hi": hi})
        h = {f"{q}->{p}": metrics[(q, p)]["hit1"].mean() for q, p in PAIRS}
        print(f"{key:14s} hit@1 " + "  ".join(f"{k} {v:.3f}" for k, v in h.items()) + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    old = OUT / "results.csv"
    if old.exists() and set(keys) != {m.key for m in REGISTRY}:   # partial run: merge
        prev = pd.read_csv(old)
        res = pd.concat([prev[~prev.model.isin(keys)], res], ignore_index=True)
    res.to_csv(old, index=False, float_format="%.4f")
    pq = pd.concat(perq, ignore_index=True)
    pq_path = OUT / "per_question_ranks.csv.gz"
    if pq_path.exists() and set(keys) != {m.key for m in REGISTRY}:
        prev = pd.read_csv(pq_path)
        pq = pd.concat([prev[~prev.model.isin(keys)], pq], ignore_index=True)
    pq.to_csv(pq_path, index=False)

    from .chart import chart
    chart(res, OUT / "chart.png")


if __name__ == "__main__":
    main()

"""Runs every experiment in the README and writes results/results.json.

    python prep.py && python run_all.py && python viz.py
"""
import json
import os
import time

import numpy as np

from rerank import Ranker
from tower import (Data, embed, heldout_auc, like_rate_scores, metrics, popularity_scores, tower_scores,
                   train, train_pointwise, val_recall)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
CFG = dict(epochs=16, dropout=0.4, temp=0.1)        # best validation recall in tune.py


def short(m):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"config": CFG, "labels": {}}
    emb = {}
    for label in ("naive", "debiased"):
        d = Data(label)
        r = {"train_positives": int(len(d.pos_u)), "train_rows": int(len(d.u)),
             "test_users": int(len(d.test_users)), "test_videos": int(len(d.test_items)),
             "popularity": short(metrics(popularity_scores(d), d, label)),
             "like_rate": short(metrics(like_rate_scores(d), d, label))}
        # the same two baselines on the usual logged-data protocol (one score per video, same for every user)
        ones = np.ones((d.n_users, 1))
        r["popularity"]["val_recall@50"] = round(val_recall(ones, d.item_pos[:, None], d), 4)
        rate = (d.item_pos + 5 * d.y.mean()) / (d.item_imp + 5)
        r["like_rate"]["val_recall@50"] = round(val_recall(ones, rate[:, None], d), 4)
        print(f"\n=== label: {label} ===\npopularity   {r['popularity']}\nlike rate    {r['like_rate']}")
        other = "debiased" if label == "naive" else "naive"
        for name, kw in [("two_tower_no_logq", dict(logq=False)), ("two_tower_logq", dict()),
                         ("two_tower_logq_hard_negatives", dict(hard_negs=True))]:
            t0 = time.time()
            m = train(d, verbose=False, **CFG, **kw)
            U, V = embed(m, d)
            r[name] = short(metrics(tower_scores(U, V, d), d, label))
            r[name]["val_recall@50"] = round(m.best_val, 4)
            r[name]["train_seconds"] = round(time.time() - t0)
            r[name]["heldout_auc"] = round(heldout_auc(U, V, d), 4)
            # what does a model trained on this label look like when judged by the other one?
            r[name]["judged_by_" + other] = short(metrics(tower_scores(U, V, d), d, other))
            emb[(label, name)] = (U, V)
            print(f"{name:30s} {r[name]}", flush=True)

        t0 = time.time()
        U, V = train_pointwise(d, verbose=False)
        name = "two_tower_pointwise"
        r[name] = short(metrics(tower_scores(U, V, d), d, label))
        r[name]["heldout_auc"] = round(heldout_auc(U, V, d), 4)
        r[name]["val_recall@50"] = round(val_recall(U, V, d), 4)
        r[name]["train_seconds"] = round(time.time() - t0)
        r[name]["judged_by_" + other] = short(metrics(tower_scores(U, V, d), d, other))
        print(f"{name:30s} {r[name]}", flush=True)

        # stage 2 re-ranks the exposure-aware retriever's top 200
        best = name
        tw = tower_scores(U, V, d)
        rk = Ranker(d, U, V).fit()
        rr = rk.rerank(tw)
        r["rerank"] = {"retrieval_model": best, "features": rk.importances()}
        for k in (10, 50):
            r["rerank"][f"tower_top{k}"] = short(metrics(tw, d, label, k))
            r["rerank"][f"reranked_top{k}"] = short(metrics(rr, d, label, k))
            r["rerank"][f"popularity_top{k}"] = short(metrics(popularity_scores(d), d, label, k))
        print("rerank      ", json.dumps(r["rerank"], indent=1))
        np.savez(os.path.join(OUT, f"embeddings_{label}.npz"), U=U, V=V)
        res["labels"][label] = r
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

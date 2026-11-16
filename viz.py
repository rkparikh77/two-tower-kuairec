"""Figures for the README: embedding map, duration bias, and the results chart."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from prep import CATEGORY_EN

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
PALETTE = ["#4269d0", "#efb118", "#ff725c", "#6cc5b0", "#3ca951", "#ff8ab7", "#a463f2", "#97bbf5", "#9c6b4e", "#9498a0"]


def embedding_map(label="debiased"):
    z = np.load(os.path.join(HERE, "data", "kuairec.npz"))
    V = np.load(os.path.join(OUT, f"embeddings_{label}.npz"))["V"][:, :64]      # drop the bias dimension
    cat = z["item_top_cat"]
    top = [c for c in pd.Series(cat[cat >= 0]).value_counts().index if c in CATEGORY_EN and c != 34][:10]
    keep = np.isin(cat, top)
    xy = TSNE(n_components=2, perplexity=40, init="pca", random_state=0, metric="cosine").fit_transform(V[keep])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.8))
    for c, col in zip(top, PALETTE):
        m = cat[keep] == c
        ax.scatter(xy[m, 0], xy[m, 1], s=5, color=col, alpha=0.7, label=CATEGORY_EN[c], linewidths=0)
    ax.legend(markerscale=3, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(-0.02, 1.0), ncol=1)
    ax.set_title("colored by category", fontsize=11, loc="left")
    sec = z["item_dur"][keep] / 1000
    sc = ax2.scatter(xy[:, 0], xy[:, 1], s=5, c=np.log10(sec), cmap="viridis", alpha=0.8, linewidths=0)
    cb = fig.colorbar(sc, ax=ax2, fraction=0.035, pad=0.02, ticks=np.log10([5, 10, 20, 60]))
    cb.ax.set_yticklabels(["5s", "10s", "20s", "60s"]); cb.outline.set_visible(False)
    ax2.set_title("the same map, colored by video length", fontsize=11, loc="left")
    for x in (ax, ax2):
        x.set_xticks([]); x.set_yticks([])
        for sp in x.spines.values():
            sp.set_visible(False)
    fig.suptitle("Video embeddings from the item tower (t-SNE)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "embedding_map.png"), dpi=150)

    # is the clustering real? same-category rate among each video's 10 nearest neighbours vs chance
    Vk = V[keep] / np.linalg.norm(V[keep], axis=1, keepdims=True)
    S = Vk @ Vk.T
    np.fill_diagonal(S, -1)
    nn = np.argpartition(-S, 10, axis=1)[:, :10]
    c = cat[keep]
    same = (c[nn] == c[:, None]).mean()
    chance = sum((c == k).mean() ** 2 for k in top)
    b = z["item_dur_bucket"][keep]
    same_len = (b[nn] == b[:, None]).mean()
    chance_len = sum((b == k).mean() ** 2 for k in np.unique(b))
    return {"neighbour_same_category": round(float(same), 3), "chance": round(float(chance), 3),
            "neighbour_same_length_bucket": round(float(same_len), 3), "chance_length_bucket": round(float(chance_len), 3)}


def duration_bias():
    t = pd.read_csv(os.path.join(HERE, "data", "like_rate_by_duration.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(t))
    ax.bar(x - 0.2, 100 * t.naive, 0.4, color="#ff725c", label='naive: "watched it twice"')
    ax.bar(x + 0.2, 100 * t.debiased, 0.4, color="#4269d0", label="debiased: top slice for that length")
    ax.set_xticks(x[::2]); ax.set_xticklabels([f"{s:.0f}s" for s in t.seconds[::2]])
    ax.set_xlabel("video length (20 equal-size buckets)"); ax.set_ylabel("% of views counted as liked")
    ax.set_title("The naive label mostly measures how short a video is", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "duration_bias.png"), dpi=160)


def results_chart():
    """Every model scored two ways: on logged data (the usual protocol) and on the fully observed users."""
    r = json.load(open(os.path.join(OUT, "results.json")))["labels"]
    rows = [("popularity", "most-liked videos"), ("like_rate", "highest like rate"),
            ("two_tower_no_logq", "two-tower, no logQ"), ("two_tower_logq", "two-tower + logQ"),
            ("two_tower_logq_hard_negatives", "two-tower + logQ + skips"),
            ("two_tower_pointwise", "two-tower, every impression")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, label in zip(axes, ("naive", "debiased")):
        logged = [100 * r[label][k]["val_recall@50"] for k, _ in rows]
        truth = [100 * r[label][k]["recall@50"] for k, _ in rows]
        ax.barh(y + 0.19, logged, 0.36, color="#9498a0", label="logged data (held-out likes)")
        ax.barh(y - 0.19, truth, 0.36, color="#4269d0", label="fully observed users")
        for yy, v in zip(y + 0.19, logged):
            ax.text(v + 0.3, yy, f"{v:.1f}", va="center", fontsize=8, color="#555")
        for yy, v in zip(y - 0.19, truth):
            ax.text(v + 0.3, yy, f"{v:.1f}", va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in rows])
        ax.set_xlabel("Recall@50 (%)")
        ax.set_title(f'"{label}" label', fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max(logged + truth) * 1.12)
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("The usual offline metric and the ground truth rank the models in opposite order", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recall.png"), dpi=160)


if __name__ == "__main__":
    duration_bias()
    results_chart()
    stats = embedding_map()
    json.dump(stats, open(os.path.join(OUT, "embedding_stats.json"), "w"), indent=2)
    print(stats)

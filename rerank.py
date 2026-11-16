"""Stage 2: re-rank the two-tower's top 200 with a model that sees more.

The towers never look at a user and a video together; all they can do is a dot
product. The ranker gets cross features (how does *this* user respond to *this*
category and *this* video length?) plus the tower score itself.

It trains on the 15% of watch records that the towers never saw, so the tower
score it learns from is an honest out-of-sample score. KuaiRec also gives it
something most datasets can't: real negatives. Every training row is a video
the user was actually shown, labeled liked or not.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from tower import Data

FEATURES = ["tower_score", "item_log_likes", "item_like_rate", "item_log_impressions", "item_seconds",
            "user_like_rate", "user_log_impressions", "user_x_category_like_rate", "user_x_length_like_rate"]


class Ranker:
    def __init__(self, d: Data, U: np.ndarray, V: np.ndarray, prior: float = 20.0):
        self.d, self.U, self.V = d, U, V
        z = d.z
        y = d.y.astype(np.float64)
        base = y.mean()
        u_imp = np.bincount(d.u, minlength=d.n_users)
        u_pos = np.bincount(d.u, weights=y, minlength=d.n_users)
        self.user_rate = (u_pos + prior * base) / (u_imp + prior)
        self.user_imp = np.log1p(u_imp)
        self.item_rate = (d.item_pos + prior * base) / (d.item_imp + prior)
        self.cat = np.where(z["item_top_cat"] < 0, 0, z["item_top_cat"] + 1)
        self.dur = z["item_dur_bucket"]
        self.seconds = z["item_dur"] / 1000

        def cross(col, n):                       # smoothed like-rate per (user, bucket), shrunk toward the user's own rate
            k = d.u * n + col[d.i]
            imp = np.bincount(k, minlength=d.n_users * n).reshape(d.n_users, n)
            pos = np.bincount(k, weights=y, minlength=d.n_users * n).reshape(d.n_users, n)
            return (pos + prior * self.user_rate[:, None]) / (imp + prior)

        self.u_cat = cross(self.cat, int(self.cat.max()) + 1)
        self.u_dur = cross(self.dur, int(self.dur.max()) + 1)

    def features(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        d = self.d
        return np.stack([
            (self.U[u] * self.V[i]).sum(1), np.log1p(d.item_pos[i]), self.item_rate[i], np.log1p(d.item_imp[i]),
            self.seconds[i], self.user_rate[u], self.user_imp[u], self.u_cat[u, self.cat[i]], self.u_dur[u, self.dur[i]],
        ], 1).astype(np.float32)

    def fit(self, max_rows: int = 1_200_000, seed: int = 0):
        d = self.d
        idx = np.random.default_rng(seed).permutation(len(d.hu))[:max_rows]
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                                    l2_regularization=1.0, random_state=seed)
        self.model.fit(self.features(d.hu[idx], d.hi[idx]), d.hy[idx])
        return self

    def rerank(self, tower: np.ndarray, top_n: int = 200) -> np.ndarray:
        """tower: (test_users, test_items) scores. Returns scores where only the tower's top_n survive, re-scored."""
        d = self.d
        s = np.where(d.seen, tower, -np.inf)
        cand = np.argpartition(-s, top_n, axis=1)[:, :top_n]
        u = np.repeat(d.test_users, top_n)
        i = d.test_items[cand.reshape(-1)]
        p = self.model.predict_proba(self.features(u, i))[:, 1].reshape(cand.shape)
        out = np.full_like(tower, -np.inf, dtype=np.float64)
        np.put_along_axis(out, cand, p, 1)
        return out

    def importances(self, n: int = 200_000, seed: int = 1) -> dict:
        from sklearn.inspection import permutation_importance
        d = self.d
        idx = np.random.default_rng(seed).permutation(len(d.hu))[-n:]
        r = permutation_importance(self.model, self.features(d.hu[idx], d.hi[idx]), d.hy[idx], n_repeats=3,
                                   scoring="average_precision", random_state=seed)
        return dict(sorted(zip(FEATURES, r.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))

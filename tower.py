"""Two-tower retrieval model, in-batch softmax with logQ correction, and its evaluation."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
DIM = 64


class Data:
    """Loads prep.py output and fixes the train / ranker-holdout split."""

    def __init__(self, label: str, holdout: float = 0.15, seed: int = 0):
        z = np.load(os.path.join(HERE, "data", "kuairec.npz"))
        self.z, self.label = z, label
        self.n_users, self.n_items = len(z["user_feats"]), len(z["item_dur"])
        rng = np.random.default_rng(seed)
        self.held = rng.random(len(z["big_user_id"])) < holdout       # rows kept away from the towers (stage 2 trains on them)
        tr = ~self.held
        self.u, self.i = z["big_user_id"][tr].astype(np.int64), z["big_video_id"][tr].astype(np.int64)
        self.y, self.skip = z[f"big_{label}"][tr], z["big_skip"][tr]
        self.pos_u, self.pos_i = self.u[self.y], self.i[self.y]
        self.item_pos = np.bincount(self.pos_i, minlength=self.n_items).astype(np.float64)
        self.item_imp = np.bincount(self.i, minlength=self.n_items).astype(np.float64)
        self.hu, self.hi = z["big_user_id"][self.held].astype(np.int64), z["big_video_id"][self.held].astype(np.int64)
        self.hy = z[f"big_{label}"][self.held]
        # validation users: rank every video they were not shown in training, look for their held-out likes
        self.val_users = rng.choice(self.n_users, 2000, replace=False)
        vmask = np.isin(self.u, self.val_users)
        self.val_seen = (self.u[vmask], self.i[vmask])
        hm = np.isin(self.hu, self.val_users) & self.hy
        self.val_pos = (self.hu[hm], self.hi[hm])
        # test: fully observed users x items
        self.test_users = np.unique(z["small_user_id"]).astype(np.int64)
        self.test_items = np.unique(z["small_video_id"]).astype(np.int64)
        ui = {u: k for k, u in enumerate(self.test_users)}
        ii = {v: k for k, v in enumerate(self.test_items)}
        r = np.fromiter((ui[x] for x in z["small_user_id"]), np.int64, len(z["small_user_id"]))
        c = np.fromiter((ii[x] for x in z["small_video_id"]), np.int64, len(z["small_video_id"]))
        self.rel, self.seen = {}, np.zeros((len(self.test_users), len(self.test_items)), bool)
        self.seen[r, c] = True
        for lab in ("naive", "debiased"):
            m = np.zeros_like(self.seen)
            m[r, c] = z[f"small_{lab}"]
            self.rel[lab] = m


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, o))


class TwoTower(nn.Module):
    def __init__(self, d: Data, use_duration: bool = True, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        z = d.z
        self.register_buffer("user_feats", torch.from_numpy(z["user_feats"]))
        self.register_buffer("item_cats", torch.from_numpy(z["item_cats"]))
        self.register_buffer("item_dur", torch.from_numpy(z["item_dur_bucket"]))
        self.use_duration = use_duration
        self.u_id = nn.Embedding(d.n_users, DIM)
        self.u_feat = nn.ModuleList(nn.Embedding(int(c), 8) for c in z["user_card"])
        self.u_mlp = mlp(DIM + 8 * len(self.u_feat), DIM)
        self.i_id = nn.Embedding(d.n_items, DIM)
        self.i_cat = nn.Linear(self.item_cats.shape[1], 32, bias=False)
        self.i_dur = nn.Embedding(int(self.item_dur.max()) + 1, 16)
        self.i_mlp = mlp(DIM + 32 + 16, DIM)
        for e in (self.u_id, self.i_id):
            nn.init.normal_(e.weight, std=0.05)

    def user(self, u):
        f = self.user_feats[u]
        x = torch.cat([self.drop(self.u_id(u))] + [e(f[:, k]) for k, e in enumerate(self.u_feat)], 1)
        return F.normalize(self.u_mlp(x), dim=-1)

    def item(self, i):
        cats = self.item_cats[i]
        cats = self.i_cat(cats / cats.sum(1, keepdim=True).clamp_min(1))
        dur = self.i_dur(self.item_dur[i]) * (1.0 if self.use_duration else 0.0)
        return F.normalize(self.i_mlp(torch.cat([self.drop(self.i_id(i)), cats, dur], 1)), dim=-1)


def train(d: Data, logq: bool = True, hard_negs: bool = False, epochs: int = 12, bs: int = 4096,
          lr: float = 2e-3, temp: float = 0.07, use_duration: bool = True, seed: int = 0, verbose: bool = True,
          dropout: float = 0.0, wd: float = 1e-5):
    """Trains with early stopping: the epoch with the best validation Recall@50 is the one returned."""
    torch.manual_seed(seed)
    m = TwoTower(d, use_duration, dropout).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    best, best_state = -1.0, None
    pu, pi = torch.from_numpy(d.pos_u).to(dev), torch.from_numpy(d.pos_i).to(dev)
    steps = epochs * (len(pu) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    # logQ: how often each video shows up as a positive, i.e. as an in-batch negative for everyone else
    log_q = torch.log(torch.from_numpy((d.item_pos + 1) / (d.item_pos.sum() + d.n_items)).float()).to(dev)

    if hard_negs:                                   # each user's real skips, as a padded lookup table
        su, si = d.u[d.skip], d.i[d.skip]
        order = np.argsort(su, kind="stable")
        su, si = su[order], si[order]
        counts = np.bincount(su, minlength=d.n_users)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        skip_items = torch.from_numpy(si).to(dev)
        skip_start, skip_count = torch.from_numpy(starts).to(dev), torch.from_numpy(counts).to(dev)

    t0, step = time.time(), 0
    for ep in range(epochs):
        perm = torch.randperm(len(pu), device=dev)
        tot = 0.0
        for b in range(len(pu) // bs):
            idx = perm[b * bs:(b + 1) * bs]
            u, i = pu[idx], pi[idx]
            U, V = m.user(u), m.item(i)
            logits = U @ V.T / temp
            if logq:
                logits = logits - log_q[i][None, :]
            # the same video elsewhere in the batch is not a negative
            dup = (i[:, None] == i[None, :]) & ~torch.eye(bs, dtype=torch.bool, device=dev)
            logits = logits.masked_fill(dup, -1e9)
            if hard_negs:
                has = skip_count[u] > 0
                off = (torch.rand(bs, device=dev) * skip_count[u].clamp_min(1)).long()
                neg = skip_items[(skip_start[u] + off).clamp_max(len(skip_items) - 1)]
                hn = (U * m.item(neg)).sum(1, keepdim=True) / temp
                logits = torch.cat([logits, hn.masked_fill(~has[:, None], -1e9)], 1)
            loss = F.cross_entropy(logits, torch.arange(bs, device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        val = val_recall(*embed(m, d), d)
        if val > best:
            best, best_state = val, {k: v.detach().clone() for k, v in m.state_dict().items()}
        if verbose:
            print(f"  epoch {ep+1:2d}/{epochs} loss {tot/(len(pu)//bs):.4f} val recall@50 {val:.4f} ({time.time()-t0:.0f}s)", flush=True)
        m.train()
    m.load_state_dict(best_state)
    m.best_val = best
    return m


def train_pointwise(d: Data, epochs: int = 3, bs: int = 8192, lr: float = 2e-3, dropout: float = 0.2,
                    scale: float = 10.0, seed: int = 0, verbose: bool = True):
    """Exposure-aware training. Instead of "which liked video is this user's", the question is
    "this user was shown this video: did they like it?", asked for every impression, liked or not.

    score = scale * (user . video) + video_bias. The bias is folded into the embeddings as one
    extra dimension, so retrieval is still a plain dot product. Returns (U, V) ready to use."""
    torch.manual_seed(seed)
    m = TwoTower(d, True, dropout).to(dev)
    i_bias, u_bias = nn.Embedding(d.n_items, 1).to(dev), nn.Embedding(d.n_users, 1).to(dev)
    nn.init.zeros_(i_bias.weight); nn.init.zeros_(u_bias.weight)
    opt = torch.optim.AdamW([*m.parameters(), *i_bias.parameters(), *u_bias.parameters()], lr=lr, weight_decay=1e-5)
    u, i = torch.from_numpy(d.u).to(dev), torch.from_numpy(d.i).to(dev)
    y = torch.from_numpy(d.y).float().to(dev)
    n = len(u) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * n, pct_start=0.1)
    prior = float(np.log(d.y.mean() / (1 - d.y.mean())))
    t0 = time.time()
    for ep in range(epochs):
        perm, tot = torch.randperm(len(u), device=dev), 0.0
        for b in range(n):
            idx = perm[b * bs:(b + 1) * bs]
            logit = (m.user(u[idx]) * m.item(i[idx])).sum(1) * scale + i_bias(i[idx])[:, 0] + u_bias(u[idx])[:, 0] + prior
            loss = F.binary_cross_entropy_with_logits(logit, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if verbose:
            print(f"  epoch {ep+1}/{epochs} log-loss {tot/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
    U, V = embed(m, d)
    U = np.concatenate([U * scale, np.ones((len(U), 1), np.float32)], 1)
    V = np.concatenate([V, i_bias.weight.detach().cpu().numpy()], 1)
    return U, V


def heldout_auc(U, V, d: Data, n: int = 500_000) -> float:
    """Can the scores tell liked from not-liked among impressions the model never trained on?"""
    from sklearn.metrics import roc_auc_score
    idx = np.random.default_rng(0).permutation(len(d.hu))[:n]
    return float(roc_auc_score(d.hy[idx], (U[d.hu[idx]] * V[d.hi[idx]]).sum(1)))


def like_rate_scores(d: Data, prior: float = 5.0):
    """Non-personalized, but exposure-aware: of the people shown this video, what share liked it?"""
    rate = (d.item_pos + prior * d.y.mean()) / (d.item_imp + prior)
    return np.tile(rate[d.test_items], (len(d.test_users), 1))


@torch.no_grad()
def embed(m: TwoTower, d: Data):
    m.eval()
    U = m.user(torch.arange(d.n_users, device=dev)).cpu().numpy()
    V = m.item(torch.arange(d.n_items, device=dev)).cpu().numpy()
    return U, V


def metrics(scores: np.ndarray, d: Data, label: str, k: int = 50) -> dict:
    """scores: (n_test_users, n_test_items). Ranks every fully-observed video for every test user."""
    rel = d.rel[label]
    s = np.where(d.seen, scores, -np.inf)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1), 1)
    hits = np.take_along_axis(rel, top, 1)
    n_rel = rel.sum(1)
    ok = n_rel > 0
    disc = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.array([disc[:min(n, k)].sum() for n in n_rel[ok]])
    dur = d.z["item_dur"][d.test_items] / 1000
    pop_rank = np.argsort(np.argsort(-d.item_pos[d.test_items]))          # 0 = most liked video in training
    return {
        f"recall@{k}": float((hits[ok].sum(1) / n_rel[ok]).mean()),
        f"precision@{k}": float(hits[ok].mean()),
        f"ndcg@{k}": float(((hits[ok] * disc).sum(1) / ideal).mean()),
        "median_seconds_recommended": float(np.median(dur[top])),
        "share_of_catalog_recommended": float(len(np.unique(top)) / len(d.test_items)),
        "share_from_top100_popular": float((pop_rank[top] < 100).mean()),
        "users": int(ok.sum()),
    }


def val_recall(U, V, d: Data, k: int = 50) -> float:
    """Model selection metric. Uses only big-matrix rows, never the test matrix."""
    row = np.full(d.n_users, -1)
    row[d.val_users] = np.arange(len(d.val_users))
    S = U[d.val_users] @ V.T
    S[row[d.val_seen[0]], d.val_seen[1]] = -np.inf
    top = np.argpartition(-S, k, axis=1)[:, :k]
    rel = np.zeros(S.shape, bool)
    rel[row[d.val_pos[0]], d.val_pos[1]] = True
    n = rel.sum(1)
    return float((np.take_along_axis(rel, top, 1).sum(1)[n > 0] / n[n > 0]).mean())


def tower_scores(U, V, d: Data):
    return U[d.test_users] @ V[d.test_items].T


def popularity_scores(d: Data):
    return np.tile(d.item_pos[d.test_items], (len(d.test_users), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["naive", "debiased"], default="naive")
    ap.add_argument("--no-logq", action="store_true")
    ap.add_argument("--hard-negs", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    d = Data(a.label)
    print(f"{len(d.pos_u):,} positives ({a.label}), {len(d.test_users)} test users x {len(d.test_items)} videos, device {dev}")
    print("popularity:", json.dumps(metrics(popularity_scores(d), d, a.label)))
    m = train(d, logq=not a.no_logq, hard_negs=a.hard_negs, epochs=a.epochs, temp=a.temp, lr=a.lr)
    U, V = embed(m, d)
    print("two-tower: ", json.dumps(metrics(tower_scores(U, V, d), d, a.label)))

"""Turn the raw KuaiRec tables into compact arrays.

    python prep.py --raw /path/to/kuairec     # folder with the parquet mirror (see README)

Train = "big matrix": 12.5M watch records, 7,176 users x 10,728 videos.
Test  = "small matrix": 1,411 users who were shown almost every one of 3,327
        videos (99.6% dense), so for these users we know what they would have
        liked even among videos a recommender never showed them.

Two definitions of "liked":
  naive     watch_ratio >= 2 (watched it twice). Simple, but a 4-second clip
            loops twice by accident and a 60-second video almost never does.
  debiased  watch_ratio is in the top slice *for videos of that length*.
            The cut-off per length bucket is chosen so the overall like rate
            matches the naive label, which keeps the two directly comparable.
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_DUR_BUCKETS = 20
USER_CATS = ["user_active_degree", "is_live_streamer", "is_video_author", "follow_user_num_range",
             "fans_user_num_range", "friend_user_num_range", "register_days_range"] + [f"onehot_feat{i}" for i in range(18)]
CATEGORY_EN = {28: "news & daily life", 5: "fashion", 34: "other", 8: "looks", 19: "relationships", 12: "food",
               6: "celebrities", 1: "dance", 11: "lifestyle", 33: "selfies", 9: "comedy", 25: "parenting",
               7: "sports", 15: "art", 20: "anime", 13: "farming", 17: "pets", 26: "photography", 2: "music",
               16: "health", 31: "fitness", 4: "makeup", 32: "short drama", 10: "travel", 18: "cars", 3: "gaming"}


def load_inter(raw, name):
    cols = ["user_id", "video_id", "video_duration", "timestamp", "watch_ratio"]
    d = pd.read_parquet(os.path.join(raw, name, "train", "0000.parquet"), columns=cols)
    d = d.apply(pd.to_numeric, errors="coerce")
    d["timestamp"] = d["timestamp"].fillna(0)
    return d.dropna().reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "..", "ml-data", "kuairec"))
    a = ap.parse_args()
    big, small = load_inter(a.raw, "interactions_big"), load_inter(a.raw, "interactions_small")
    n_users, n_items = int(big.user_id.max()) + 1, int(big.video_id.max()) + 1

    # a user can meet the same video several times in the big matrix: keep the best watch
    big = big.sort_values("watch_ratio").drop_duplicates(["user_id", "video_id"], keep="last")
    key = lambda d: d.user_id.astype(np.int64) * n_items + d.video_id.astype(np.int64)
    assert not np.isin(key(small), key(big)).any(), "test pairs leaked into training"

    # video length buckets (equal-frequency over training rows) and per-bucket like thresholds
    edges = np.quantile(big.video_duration, np.linspace(0, 1, N_DUR_BUCKETS + 1)[1:-1])
    for d in (big, small):
        d["dur_bucket"] = np.searchsorted(edges, d.video_duration)
    naive_rate = float((big.watch_ratio >= 2).mean())
    thr = big.groupby("dur_bucket").watch_ratio.quantile(1 - naive_rate).reindex(range(N_DUR_BUCKETS)).values
    for d in (big, small):
        d["naive"] = d.watch_ratio >= 2
        d["debiased"] = d.watch_ratio >= thr[d.dur_bucket]
        # a clear "no": gave up in the bottom 30% for that length. Used as real hard negatives.
    skip_thr = big.groupby("dur_bucket").watch_ratio.quantile(0.30).reindex(range(N_DUR_BUCKETS)).values
    big["skip"] = big.watch_ratio <= skip_thr[big.dur_bucket]

    # item features
    item_dur = big.groupby("video_id").video_duration.first().reindex(range(n_items)).fillna(big.video_duration.median())
    cats = pd.read_parquet(os.path.join(a.raw, "item_categories", "train", "0000.parquet"))
    cats["video_id"] = pd.to_numeric(cats.video_id)
    feats = cats.set_index("video_id").feat.map(lambda s: list(ast.literal_eval(s)) if isinstance(s, str) else list(s))
    n_cats = max(max(f) for f in feats if len(f)) + 1
    item_cats = np.zeros((n_items, n_cats), dtype=np.float32)
    for vid, f in feats.items():
        if vid < n_items:
            item_cats[vid, f] = 1
    cap = pd.read_parquet(os.path.join(a.raw, "item_caption_category", "train", "0000.parquet"),
                          columns=["video_id", "first_level_category_id"]).apply(pd.to_numeric, errors="coerce")
    item_top_cat = cap.set_index("video_id").first_level_category_id.reindex(range(n_items)).fillna(-1).astype(int).values

    # user features -> integer codes
    users = pd.read_parquet(os.path.join(a.raw, "users", "train", "0000.parquet"))
    users["user_id"] = pd.to_numeric(users.user_id)
    users = users.set_index("user_id").reindex(range(n_users))
    user_feats = np.stack([pd.factorize(users[c].astype(str))[0] for c in USER_CATS], 1).astype(np.int64)
    user_card = user_feats.max(0) + 1

    out = os.path.join(HERE, "data")
    os.makedirs(out, exist_ok=True)
    pack = lambda d, extra: {k: d[k].values.astype(t) for k, t in
                             [("user_id", np.int32), ("video_id", np.int32), ("watch_ratio", np.float32),
                              ("dur_bucket", np.int8), ("naive", bool), ("debiased", bool)] + extra}
    np.savez(os.path.join(out, "kuairec.npz"),
             **{"big_" + k: v for k, v in pack(big, [("skip", bool), ("timestamp", np.float64)]).items()},
             **{"small_" + k: v for k, v in pack(small, []).items()},
             item_dur=item_dur.values.astype(np.float32), item_dur_bucket=np.searchsorted(edges, item_dur.values).astype(np.int64),
             item_cats=item_cats, item_top_cat=item_top_cat, user_feats=user_feats, user_card=user_card,
             dur_edges=edges, like_thr=thr)
    print(f"users {n_users}, videos {n_items}, train rows {len(big):,}, test rows {len(small):,}")
    print(f"like rate  naive: train {big.naive.mean():.3f} test {small.naive.mean():.3f}   "
          f"debiased: train {big.debiased.mean():.3f} test {small.debiased.mean():.3f}")
    tab = big.groupby("dur_bucket").agg(seconds=("video_duration", lambda x: x.median() / 1000),
                                        naive=("naive", "mean"), debiased=("debiased", "mean")).round(3)
    tab.to_csv(os.path.join(out, "like_rate_by_duration.csv"))
    print(tab.to_string())


if __name__ == "__main__":
    main()

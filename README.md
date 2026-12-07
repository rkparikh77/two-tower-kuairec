# two-tower-kuairec: Two-Tower Neural Retrieval for Video Recommendation on KuaiRec

**A deep learning recommender system (dual-encoder candidate retrieval with in-batch softmax and logQ correction) trained on 10.3M real short-video interactions and evaluated against fully observed ground-truth user preferences.**

A two-tower video recommender trained on 10.3M real watch records from a short-video app (KuaiRec), checked against users whose taste is fully known.

![Each model scored on logged data and on fully observed users](results/recall.png)

The best model reaches **27.5% Recall@50** on fully observed users, against 23.3% for recommending the most-liked videos. Getting there meant finding out that the standard recipe (in-batch softmax with logQ correction) wins on the usual offline metric and only ties popularity on the ground truth.

## Highlights

- **27.5% Recall@50** on fully observed users vs 23.3% for a popularity baseline.
- **Offline evaluation pitfall, measured:** the standard logged-data metric ranks the candidate models in nearly reverse order of the ground truth.
- **Analysis:** watch-ratio labels driven by video length, learned embedding structure, and a stage-2 re-ranker that did not help (reported).

## What makes this dataset different

Most recommender datasets only record what people were shown. You never learn whether a user would have liked a video the app did not show them, so every offline metric is biased toward whatever the old recommender chose.

KuaiRec has a test set without that problem: 1,411 users who were shown almost every one of 3,327 videos (99.6% of the pairs are filled in). For those users the full answer key exists. So each model here is scored twice:

- **Logged data**: hold out 15% of the training log, rank every video the user has not seen, count how many held-out likes land in the top 50. This is the protocol most papers and tutorials use.
- **Fully observed users**: rank all 3,327 videos for each test user, count how many of the videos they actually liked land in the top 50.

## Results

"Liked" means the user watched the video at least twice through (watch ratio of 2 or more). Recall@50, higher is better.

| Model | Logged data | Fully observed users | Median length of recommended videos |
|---|---|---|---|
| Most-liked videos (popularity) | 15.8% | 23.3% | 4.9 s |
| Highest like rate (likes / times shown) | 6.8% | 27.3% | 4.5 s |
| Two-tower, in-batch softmax, no logQ | 3.3% | 25.9% | 4.6 s |
| Two-tower + logQ | 30.0% | 23.3% | 5.2 s |
| Two-tower + logQ + real skips as negatives | **30.1%** | 23.7% | 5.2 s |
| **Two-tower trained on every impression** | 4.9% | **27.5%** | 4.5 s |

What this shows:

1. **logQ does what it is meant to do, on logged data.** Without it, in-batch negatives push popular videos down and recall is 3.3%. With it, 30.0%. That is a 9x difference from one line of code.
2. **On the ground truth, that same model only ties popularity** (23.3% for both). The logged-data metric rewards predicting what the old recommender chose to show. The fully observed test does not care what was shown.
3. **The two metrics rank the models in nearly opposite order.** If I had only had logged data, I would have shipped the model that is second-worst on the truth.
4. **Training on every impression fixes it.** KuaiRec records the videos a user was shown and did not like, which most datasets lack. A two-tower trained to answer "this user was shown this video, did they like it?" over all 8.8M impressions gets 27.5%. It is still a dot product, so retrieval is unchanged.

## The label is mostly video length

![Like rate by video length under both labels](results/duration_bias.png)

Under "watched it twice", 35% of views of 5-second clips count as likes, and 0.4% of views of 60-second videos. A short clip loops twice before you can scroll. This is why every model above recommends videos about 5 seconds long, and why a baseline with no personalization at all (highest like rate, 27.3%) is within 0.2 points of the best model: there is very little personal taste left in this label to learn.

So I built a second label. **Debiased** means the watch ratio is in the top slice *for videos of that length*, with the cut-off set so the overall like rate matches the naive label (8.2%). Every length bucket now has the same like rate.

| Model, debiased label | Logged data | Fully observed users |
|---|---|---|
| Most-liked videos | 10.7% | 5.2% |
| Highest like rate | 0.2% | 7.7% |
| Two-tower + logQ | **20.2%** | 6.3% |
| **Two-tower trained on every impression** | 3.4% | **8.7%** |

This task is much harder (nobody gets above 9%), but the same pattern holds, and here personalization matters more: the impression-trained tower beats the best non-personal baseline by 13% relative (8.7 vs 7.7), and popularity by 66%.

## What the embeddings learned

![t-SNE of item embeddings, colored by category and by length](results/embedding_map.png)

The tutorial suggests coloring the 2-D map by category and looking for clusters. There are clusters, but they are not categories. They are video lengths: 98.7% of each video's 10 nearest neighbours fall in the same length bucket (6% by chance), against 34.8% in the same category (12% by chance). Part of this is by construction, since the item tower is given a length-bucket feature. It still shows what the model found most useful for predicting watch time.

## A stage-2 re-ranker that did not help

The tutorial's stretch goal is a second model that re-ranks the top 200 with more information. I trained a gradient-boosted ranker on the 15% of impressions the towers never saw, with the tower score plus cross features (this user's like rate for this category, and for this video length).

It changed nothing: Recall@50 went from 27.48% to 27.46% on the naive label and from 8.72% to 8.66% on the debiased one. Precision@10 moved from 66.7% to 67.0%. The tower score carries almost all the signal the extra features have. I am leaving the code in (`rerank.py`) because the negative result is real, and a ranker with richer features (video content, session context) would be the next thing to try.

## How it works

- **User tower**: user id embedding plus 25 categorical profile features, through a small MLP, to 64 numbers.
- **Item tower**: video id embedding, category tags, and a length bucket, through a small MLP, to 64 numbers.
- **Softmax variants** (`tower.train`): each user is paired with a video they liked and trained to score it above the other videos in the batch (batch 4,096, temperature 0.1). logQ correction subtracts the log of each video's frequency from its logit during training. Early stopping uses logged-data recall.
- **Impression variant** (`tower.train_pointwise`): binary cross-entropy on every impression, liked or not. The per-video bias is folded into the embedding as a 65th dimension so serving is still one dot product.

## Run it

```bash
pip install -r requirements.txt
hf download valeriol29/KuaiRec --repo-type dataset --local-dir kuairec    # ~620 MB parquet mirror
python prep.py --raw kuairec
python run_all.py          # ~25 minutes on an Apple-silicon laptop
python viz.py
```

`python tower.py --label naive` trains and scores a single model. `tune.py` is the small sweep used to pick the softmax hyperparameters.

## Caveats

- **One seed.** Differences of a few tenths of a point (27.3 vs 27.5, or the two logQ rows) are within what a different seed could change. The large gaps (3.3 vs 30.0, 23.3 vs 27.5) are not.
- **The softmax models are selected by logged-data recall**, which is the standard choice and is exactly the thing this project shows to be misleading. The no-logQ row in particular is an early-stopped model; in an earlier, longer run without early stopping it scored 5% on the fully observed users.
- **The impression-trained model uses a fixed 3 epochs**, with no model selection on the test users.
- **The fully observed users are not a random sample** of the app's users, and the 3,327 videos are a subset of the 10,728 in the log. Results describe this test set.
- The debiased label is my construction. It removes length bias by definition; whether it tracks real enjoyment better is an assumption.
- I use a Hugging Face parquet mirror of KuaiRec because the official host was unreachable from my machine. The mirror stores every column as text; `prep.py` converts them.

## Files

| File | What it does |
|---|---|
| `prep.py` | Raw tables to arrays, both labels, per-length thresholds |
| `tower.py` | The model, both training modes, both evaluation protocols |
| `rerank.py` | Stage-2 gradient-boosted ranker |
| `run_all.py` | Every number in this README, written to `results/results.json` |
| `viz.py` | The three figures |

## Resume line

Built a two-tower recommender in PyTorch on 10.3M real short-video interactions (KuaiRec), reaching 27.5% Recall@50 on fully observed users versus 23.3% for a popularity baseline, and showed that the standard logged-data metric ranked the candidate models in nearly the reverse order of the ground truth.

## References

- [KuaiRec: A Fully-observed Dataset for Recommender Systems](https://arxiv.org/abs/2202.10842) (Gao et al., 2022). Dataset license: CC BY-SA 4.0.
- [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) (Yi et al., 2019), the logQ correction.

Project idea from Volkan's "5 ML Projects I'd Build If I Was Actually Cracked".

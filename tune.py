"""Small hyperparameter sweep. Configs are ranked by validation recall (big-matrix holdout);
the test numbers are printed only for reference and are not used to choose."""
import sys

from tower import Data, embed, metrics, tower_scores, train

GRID = [dict(epochs=6), dict(epochs=10, dropout=0.2), dict(epochs=10, dropout=0.2, temp=0.1),
        dict(epochs=10, dropout=0.3, temp=0.15), dict(epochs=10, dropout=0.2, temp=0.1, wd=1e-3),
        dict(epochs=16, dropout=0.4, temp=0.1)]

if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "naive"
    d = Data(label)
    for kw in GRID:
        m = train(d, verbose=False, **kw)
        t = metrics(tower_scores(*embed(m, d), d), d, label)
        print(f"val {m.best_val:.4f}  test recall@50 {t['recall@50']:.4f} ndcg {t['ndcg@50']:.4f}  {kw}", flush=True)

"""Per-coordinate diagnostics for the naive Bayes results.

Usage: python nb_diagnostics.py OUT_DIR DATA_ROOT

For BioSequence2Vec (k = 3, t = 1000, p = 2^31 - 1) and the exact 3-mer spectrum, computed on the
training part of every duplicate-aware split used in the paper, the script reports
  eta2       fraction of the variance of a single coordinate explained by the class (one-way
             ANOVA), as the median and the 90th percentile over coordinates; this measures how much
             class information a classifier that looks at one coordinate at a time can use;
  abs_corr   mean absolute within-class Pearson correlation between pairs of coordinates (over at
             most 400 randomly chosen non-constant coordinates); Gaussian naive Bayes assumes zero.
Results are averaged over the splits and written to OUT_DIR/final/nb_diagnostics.csv.
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev  # noqa: E402

O, D = sys.argv[1], sys.argv[2]
REPS = {"BioSequence2Vec": "bs2v_k3_t1000_p2147483647", "Spectrum": "spectrum_k3"}
ARGS = type("Args", (), {"out": O})  # rev.load_X reads the output directory from .out
rows = []
for ds in rev.DATASETS:
    _, y = rev.load_raw(D, ds)
    for name, rep in REPS.items():
        X = rev.load_X(ARGS, ds, rep)
        X = X.toarray() if hasattr(X, "toarray") else X
        for seed in range(10):
            sp = json.load(open(os.path.join(O, "splits", ds, "grouped", f"seed{seed}.json")))
            Xt, yt = X[sp["train"]].astype(np.float64), y[sp["train"]]
            keep = Xt.std(axis=0) > 0
            Xt = Xt[:, keep]
            classes = np.unique(yt)
            mu = np.vstack([Xt[yt == c].mean(axis=0) for c in classes])
            resid = Xt - mu[np.searchsorted(classes, yt)]
            total = ((Xt - Xt.mean(axis=0)) ** 2).sum(axis=0)
            eta2 = 1 - (resid ** 2).sum(axis=0) / total
            rng = np.random.default_rng(seed)
            cols = rng.choice(Xt.shape[1], size=min(400, Xt.shape[1]), replace=False)
            R = resid[:, cols]
            R = R[:, R.std(axis=0) > 0]
            C = np.corrcoef(R, rowvar=False)
            off = np.abs(C[~np.eye(len(C), dtype=bool)])
            rows.append({"dataset": ds, "embedding": name, "seed": seed, "n_coord": int(keep.sum()),
                         "eta2_median": float(np.median(eta2)), "eta2_q90": float(np.quantile(eta2, 0.9)),
                         "eta2_max": float(eta2.max()), "abs_corr_mean": float(np.nanmean(off))})
df = pd.DataFrame(rows)
out = df.groupby(["dataset", "embedding"]).agg(["mean", "std"]).drop(columns="seed")
out.columns = [f"{a}_{b}" for a, b in out.columns]
out.round(4).to_csv(os.path.join(O, "final", "nb_diagnostics.csv"))
print(out.round(3).to_string())

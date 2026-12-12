"""Recompute the reported results from the released run-level records.

Usage: python verify.py RECORDS_DIR [OUT_DIR]

RECORDS_DIR is the directory written by export_records.py. The script
  1. checks every prediction file against its split: the test indices equal the test indices of
     the split, and the true labels equal the dataset labels at those rows;
  2. checks that no sequence group (identical sequences) occurs in more than one partition of a
     duplicate-aware split, and reports the classes present in each partition;
  3. recomputes every metric of every run from its predictions and compares it with runs.csv
     (to 1e-9); ROC AUC is recomputed from the float64 scores (*_scores64.npz) where they are
     provided and otherwise from the float32 scores in the prediction file (to 1e-4);
  4. checks that accuracy equals weighted recall in every run;
  5. recomputes from the predictions the summaries behind the tables and figures: mean, standard
     deviation and number of splits per dataset, split scheme, embedding and classifier
     (summary.csv), the corrected resampled t-tests with Holm adjustment (ttests.csv), the k/t
     ablation over the five ablation splits with p = 2^31 - 1 (ablation.csv), the effect of
     duplicates (duplication.csv), and SVM convergence (svm_convergence.csv).
It exits with a non-zero status if any check fails.
"""
import json, math, os, sys
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev  # noqa: E402

R = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "recomputed")
os.makedirs(OUT, exist_ok=True)
METRICS = ["acc", "prec_w", "rec_w", "f1_w", "prec_m", "rec_m", "f1_m", "auc"]
REF = "bs2v_k3_t1000_p2147483647"
PRIOR = {"string_kernel", "autoencoder", "wdgrl"}
ABLATION_SEEDS = range(5)
fail = []

runs = pd.read_csv(os.path.join(R, "runs.csv"))
labels = {ds: pd.read_csv(os.path.join(R, "labels", f"{ds}.csv")) for ds in runs.dataset.unique()}
splits = {}

def split(ds, scheme, seed):
    k = (ds, scheme, seed)
    if k not in splits:
        with open(os.path.join(R, "splits", ds, scheme, f"seed{seed}.json")) as fh:
            splits[k] = {p: np.asarray(v) for p, v in json.load(fh).items()}
    return splits[k]

# 2. partitions of the duplicate-aware splits
cover = []
for ds, lab in labels.items():
    y, g = lab["label"].astype(str).to_numpy(), lab["group"].to_numpy()
    for seed in sorted(runs[(runs.dataset == ds) & (runs.scheme == "grouped")].seed.unique()):
        sp = split(ds, "grouped", seed)
        allidx = np.concatenate([sp["train"], sp["val"], sp["test"]])
        if len(allidx) != len(y) or len(np.unique(allidx)) != len(y):
            fail.append(f"{ds} grouped seed{seed}: partitions do not cover every row exactly once")
        seen = {}
        for p in ("train", "val", "test"):
            for grp in set(g[sp[p]]):
                seen.setdefault(grp, set()).add(p)
        n_split = sum(len(v) > 1 for v in seen.values())
        if n_split:
            fail.append(f"{ds} grouped seed{seed}: {n_split} sequence groups in more than one partition")
        cover.append({"dataset": ds, "seed": seed, **{f"classes_{p}": len(set(y[sp[p]])) for p in ("train", "val", "test")},
                      **{f"n_{p}": len(sp[p]) for p in ("train", "val", "test")}})
pd.DataFrame(cover).to_csv(os.path.join(OUT, "split_coverage.csv"), index=False)

# 1, 3, 4. per-run checks and recomputed metrics
rec = []
for r in runs.itertuples():
    z = np.load(os.path.join(R, r.pred_file), allow_pickle=True)
    sp = split(r.dataset, r.scheme, r.seed)
    y = labels[r.dataset]["label"].astype(str).to_numpy()
    if not np.array_equal(np.sort(z["test_idx"]), np.sort(sp["test"])):
        fail.append(f"{r.pred_file}: test indices differ from the split")
    if not np.array_equal(z["y_true"].astype(str), y[z["test_idx"]]):
        fail.append(f"{r.pred_file}: true labels differ from the dataset labels")
    s64 = os.path.join(R, r.pred_file.replace("_pred.npz", "_scores64.npz"))
    if os.path.exists(s64):
        z64 = np.load(s64, allow_pickle=True)
        if not np.array_equal(z64["test_idx"], z["test_idx"]) or not np.array_equal(z64["classes"], z["classes"]):
            fail.append(f"{s64}: test indices or classes differ from the prediction file")
        scores, auc_tol = z64["scores"], 1e-9
    else:
        scores, auc_tol = z["scores"].astype(np.float64), 1e-4
    m = rev.metrics(z["y_true"], z["y_pred"], scores, z["classes"])
    for k in METRICS:
        a, b = m[k], getattr(r, k)
        tol = auc_tol if k == "auc" else 1e-9
        if not (math.isnan(a) and math.isnan(b)) and abs(a - b) > tol:
            fail.append(f"{r.pred_file}: {k} recomputed {a:.12f} vs recorded {b:.12f}")
    if abs(m["acc"] - m["rec_w"]) > 1e-12:
        fail.append(f"{r.pred_file}: accuracy {m['acc']} differs from weighted recall {m['rec_w']}")
    rec.append({"dataset": r.dataset, "scheme": r.scheme, "rep": r.rep, "seed": r.seed,
                "classifier": r.classifier, **m, "train_seconds": r.train_seconds,
                "converged": r.converged, "n_train": r.n_train, "n_test": r.n_test})
df = pd.DataFrame(rec)
print(f"runs checked: {len(df)}")

# 5. summaries
g = df.groupby(["dataset", "scheme", "rep", "classifier"])
summ = g[METRICS + ["train_seconds"]].agg(["mean", "std", "count"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.reset_index().to_csv(os.path.join(OUT, "summary.csv"), index=False)

def nb_ttest(a, b, n_train, n_test):
    """Nadeau and Bengio (2003) corrected resampled t-test on paired per-split scores."""
    d = np.asarray(a) - np.asarray(b)
    k, var = len(d), d.var(ddof=1)
    if var == 0:
        return float("nan"), 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / math.sqrt((1.0 / k + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))

tt = []
main = df[df.scheme == "grouped"]
for (ds, c), sub in main.groupby(["dataset", "classifier"]):
    ref = sub[sub.rep == REF].set_index("seed")
    if ref.empty:
        continue
    for rep, other in sub.groupby("rep"):
        if rep == REF or not (rep.startswith(("spectrum_k3", "cs_", "fh_k3_t1000", "spaced", "pwm2vec", "plm_",
                                              "bs2v_k3_t1000_p4999")) or rep in PRIOR):
            continue
        o = other.set_index("seed")
        seeds = sorted(set(ref.index) & set(o.index))
        if len(seeds) < 3:
            continue
        for m in ["f1_m", "acc"]:
            t, p = nb_ttest(ref.loc[seeds, m], o.loc[seeds, m], ref.n_train.iloc[0], ref.n_test.iloc[0])
            tt.append({"dataset": ds, "classifier": c, "metric": m, "other": rep, "n_seeds": len(seeds),
                       "mean_ref": ref.loc[seeds, m].mean(), "mean_other": o.loc[seeds, m].mean(), "t": t, "p": p})
tt = pd.DataFrame(tt)
tt["p_holm"] = np.nan
for _, idx in tt.groupby(["dataset", "metric"]).groups.items():
    ps = tt.loc[idx, "p"].to_numpy()
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    tt.loc[idx, "p_holm"] = adj
tt.to_csv(os.path.join(OUT, "ttests.csv"), index=False)
f1 = tt[tt.metric == "f1_m"]
sig = f1[f1.p_holm < 0.05]
print(f"macro F1 comparisons: {len(f1)}; better: {int((sig.mean_ref > sig.mean_other).sum())}; "
      f"worse: {int((sig.mean_ref < sig.mean_other).sum())}; not significant: {len(f1) - len(sig)}")

a = df[(df.scheme == "grouped") & df.classifier.isin(["RF", "LR"]) & df.rep.str.match(r"^(bs2v|fh|spectrum)_k\d")].copy()
a["family"] = a.rep.str.extract(r"^([a-z0-9]+)_")[0]
a["k"] = a.rep.str.extract(r"_k(\d)")[0].astype(int)
a["t"] = pd.to_numeric(a.rep.str.extract(r"_t(\d+)")[0], errors="coerce")
a["p"] = pd.to_numeric(a.rep.str.extract(r"_p(\d+)")[0], errors="coerce")
a = a[((a.family != "bs2v") | (a.p == rev.P_LARGE)) & a.seed.isin(ABLATION_SEEDS)]
abl = a.groupby(["dataset", "family", "k", "t", "classifier"], dropna=False).f1_m.agg(["mean", "std", "count"])
abl.reset_index().to_csv(os.path.join(OUT, "ablation.csv"), index=False)
if (abl["count"] != len(ABLATION_SEEDS)).any():
    fail.append("ablation cells without exactly five splits")

dup = df[df.rep.isin([REF, "spectrum_k3", "fh_k3_t1000"])].groupby(["dataset", "rep", "classifier", "scheme"]).f1_m.agg(["mean", "std", "count"])
dup.reset_index().to_csv(os.path.join(OUT, "duplication.csv"), index=False)
svm = df[df.classifier == "SVM"].assign(converged=lambda x: x.converged.astype(str).eq("True"))
svm = svm.groupby(["dataset", "scheme", "rep"]).converged.agg(["sum", "count"])
svm.reset_index().to_csv(os.path.join(OUT, "svm_convergence.csv"), index=False)
print(f"SVM converged in {int(svm['sum'].sum())} of {int(svm['count'].sum())} fits")

with open(os.path.join(OUT, "checks.txt"), "w") as fh:
    fh.write("\n".join(fail) + "\n" if fail else "all checks passed\n")
print(f"checks failed: {len(fail)}" if fail else "all checks passed")
for line in fail[:20]:
    print("  " + line)
print("wrote", OUT)
sys.exit(1 if fail else 0)

"""Merge per-run results, check them, and build summary tables and significance tests.

Usage: python aggregate.py OUT_DIR [EXTRA_RUNS_DIR ...]
Reads OUT_DIR/runs (and any extra runs directories, e.g. results copied from a second machine),
and writes OUT_DIR/final/{runs.csv, summary.csv, ttests.csv, duplication.csv, ablation.csv,
embed_cost.csv, kernel.csv, svm_convergence.csv, checks.txt}.
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(sys.argv[1])
EXTRA = [Path(p) for p in sys.argv[2:]]
FIN = OUT / "final"
FIN.mkdir(exist_ok=True)
SVM_ITER = 500
METRICS = ["acc", "prec_w", "rec_w", "f1_w", "prec_m", "rec_m", "f1_m", "auc"]
PRIOR = {"string_kernel", "autoencoder", "wdgrl"}
checks = []


def note(msg):
    checks.append(msg)
    print(msg)


# ------------------------------------------------------------------ load and merge
rows = {}
sources = defaultdict(int)
for root in [OUT / "runs"] + EXTRA:
    for f in glob.glob(str(root / "*" / "*" / "*" / "seed*" / "*.json")):
        name = os.path.basename(f)
        if "_iter" in name or name.endswith("_pred.json"):
            continue  # set-aside results from earlier SVM settings
        d = json.load(open(f))
        if "skipped" in d:
            continue
        c = d.get("classifier")
        if c == "SVM" and d.get("rep") not in PRIOR and d.get("svm_max_iter") != SVM_ITER:
            continue
        key = (d["dataset"], d["scheme"], d["rep"], int(d["seed"]), c)
        if key in rows:
            old = rows[key]
            diff = max(abs(old[m] - d[m]) for m in METRICS if m in d and not math.isnan(d[m]))
            if diff > 1e-9:
                note(f"WARN duplicate result differs by {diff:.2e}: {key}")
            continue
        d["_source"] = str(root)
        rows[key] = d
        sources[str(root)] += 1
df = pd.DataFrame(rows.values())
note(f"results loaded: {len(df)}  by source: {dict(sources)}")
df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(FIN / "runs.csv", index=False)

# ------------------------------------------------------------------ completeness
expected = []
for line in sorted(glob.glob(str(OUT / "p2_main_*.txt")) + [str(OUT / "p3_random.txt")]):
    if line.endswith("_rev.txt"):
        continue
    for l in open(line):
        m = l.split("#done:")[-1].strip().split("/runs/")[-1].split("/")
        if len(m) == 5:
            expected.append((m[0], m[1], m[2], int(m[3][4:]), m[4].replace(".json", "")))
for l in open(OUT / "p4_prior_rev.txt"):
    parts = l.split()
    ds = parts[parts.index("--dataset") + 1]
    s = int(parts[parts.index("--seed") + 1])
    r = parts[parts.index("--prior_reps") + 1]
    for c in ["SVM", "NB", "MLP", "KNN", "RF", "LR", "DT"]:
        expected.append((ds, "grouped", r, s, c))
for l in open(OUT / "t6_abl_clf.txt"):
    m = l.split("#done:")[-1].strip().split("/runs/")[-1].split("/")
    for c in ["RF", "LR"]:
        expected.append((m[0], m[1], m[2], int(m[3][4:]), c))
expected = set(expected)
have = set(rows)
missing = sorted(expected - have)
note(f"expected results: {len(expected)}  present: {len(expected & have)}  missing: {len(missing)}")
for k in missing[:30]:
    note(f"  MISSING {k}")

# ------------------------------------------------------------------ consistency checks
bad_acc = df[(df["acc"] - df["rec_w"]).abs() > 1e-9]
note(f"accuracy == weighted recall: {len(df) - len(bad_acc)}/{len(df)} rows agree")
for _, r in bad_acc.head(10).iterrows():
    note(f"  acc!=rec_w {r['dataset']} {r['rep']} {r['classifier']} s{r['seed']}: {r['acc']:.6f} vs {r['rec_w']:.6f}")
for m in METRICS:
    out_of_range = df[(df[m] < 0) | (df[m] > 1)]
    if len(out_of_range):
        note(f"  {m} outside [0,1] in {len(out_of_range)} rows")

# ------------------------------------------------------------------ summary table
g = df.groupby(["dataset", "scheme", "rep", "classifier"])
summ = g[METRICS + ["train_seconds", "tuning_seconds", "predict_seconds"]].agg(["mean", "std", "count"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
# an SD is impossible if it exceeds sqrt(mean*(1-mean)*n/(n-1)) for a metric in [0, 1]
for m in METRICS:
    mu, sd, n = summ[f"{m}_mean"], summ[f"{m}_std"], summ[f"{m}_count"]
    bound = np.sqrt(mu * (1 - mu) * n / np.maximum(n - 1, 1))
    nbad = int((sd > bound + 1e-12).sum())
    if nbad:
        note(f"  impossible SD for {m}: {nbad} cells")
note("SD bound check done")
summ.round(6).to_csv(FIN / "summary.csv", index=False)

# ------------------------------------------------------------------ corrected resampled t-test
REF = "bs2v_k3_t1000_p2147483647"


def nb_ttest(a, b, n_train, n_test):
    """Nadeau and Bengio (2003) corrected resampled t-test on paired per-split scores."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / math.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


tt = []
main = df[df["scheme"] == "grouped"]
for (ds, c), sub in main.groupby(["dataset", "classifier"]):
    ref = sub[sub["rep"] == REF].set_index("seed")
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
            t, p = nb_ttest(ref.loc[seeds, m], o.loc[seeds, m], ref["n_train"].iloc[0], ref["n_test"].iloc[0])
            tt.append({"dataset": ds, "classifier": c, "metric": m, "other": rep, "n_seeds": len(seeds),
                       "mean_ref": ref.loc[seeds, m].mean(), "mean_other": o.loc[seeds, m].mean(), "t": t, "p": p})
tt = pd.DataFrame(tt)
if len(tt):
    # Holm-Bonferroni within each dataset and metric
    tt["p_holm"] = np.nan
    for _, idx in tt.groupby(["dataset", "metric"]).groups.items():
        ps = tt.loc[idx, "p"].values
        order = np.argsort(ps)
        m = len(ps)
        adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * ps[i]))
            adj[i] = run
        tt.loc[idx, "p_holm"] = adj
    tt.round(6).to_csv(FIN / "ttests.csv", index=False)
    note(f"t-tests: {len(tt)} comparisons, {int((tt['p_holm'] < 0.05).sum())} significant after Holm (alpha 0.05)")

# ------------------------------------------------------------------ duplication effect (grouped vs random)
dup = []
for (ds, rep, c), sub in df[df["rep"].isin([REF, "spectrum_k3", "fh_k3_t1000"])].groupby(["dataset", "rep", "classifier"]):
    a = sub[sub["scheme"] == "grouped"]["f1_m"]
    b = sub[sub["scheme"] == "random"]["f1_m"]
    if len(a) and len(b):
        dup.append({"dataset": ds, "rep": rep, "classifier": c, "f1_m_grouped": a.mean(), "sd_grouped": a.std(),
                    "f1_m_random": b.mean(), "sd_random": b.std(), "gap": b.mean() - a.mean()})
pd.DataFrame(dup).round(6).to_csv(FIN / "duplication.csv", index=False)

# ------------------------------------------------------------------ ablation over k and t
abl = df[(df["scheme"] == "grouped") & df["classifier"].isin(["RF", "LR"]) &
         df["rep"].str.match(r"^(bs2v|fh|spectrum)_k\d")].copy()
abl["family"] = abl["rep"].str.extract(r"^([a-z0-9]+)_")[0]
abl["k"] = abl["rep"].str.extract(r"_k(\d)")[0].astype(int)
abl["t"] = pd.to_numeric(abl["rep"].str.extract(r"_t(\d+)")[0], errors="coerce")
abl.groupby(["dataset", "family", "k", "t", "classifier"], dropna=False)["f1_m"].agg(["mean", "std", "count"]) \
   .reset_index().round(6).to_csv(FIN / "ablation.csv", index=False)

# ------------------------------------------------------------------ embedding cost, kernel error, SVM convergence
cost = []
for f in glob.glob(str(OUT / "emb" / "*" / "*" / "meta.json")):
    d = json.load(open(f))
    cost.append({"dataset": Path(f).parts[-3], "rep": d.get("rep"), "shape": str(d.get("shape")),
                 "sparse": d.get("sparse"), "embed_seconds": d.get("embed_seconds"),
                 "peak_rss_mb": d.get("peak_rss_mb"), "stored_mb": d.get("stored_mb")})
pd.DataFrame(cost).sort_values(["dataset", "rep"]).to_csv(FIN / "embed_cost.csv", index=False)
kern = []
for f in glob.glob(str(OUT / "kernel" / "*.json")) + glob.glob(str(OUT / "kernel_p4999" / "kernel" / "*.json")):
    kern += json.load(open(f))
pd.DataFrame(kern).round(6).to_csv(FIN / "kernel.csv", index=False)
if kern:
    k = pd.DataFrame(kern)
    note(f"kernel check: {len(k)} settings; max fraction of pairs above the Chebyshev bound = "
         f"{k['frac_exceeding_eps'].max():.4f} (Chebyshev allows 0.2)")
svm = df[(df["classifier"] == "SVM") & ~df["rep"].isin(PRIOR)]
if "converged" in svm:
    conv = svm.groupby(["dataset", "scheme", "rep"])["converged"].agg(["sum", "count"]).reset_index()
    conv.to_csv(FIN / "svm_convergence.csv", index=False)
    note(f"SVM (max_iter={SVM_ITER}): selected fit converged in {int(svm['converged'].sum())}/{len(svm)} runs")

open(FIN / "checks.txt", "w").write("\n".join(checks) + "\n")
print("wrote", FIN)

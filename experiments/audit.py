"""Audit of the revision results requested in the second review round.

Usage: python audit.py OUT_DIR DATA_ROOT
(a) Recomputes the k/t ablation summary from final/runs.csv using only p = 2^31 - 1 for
    BioSequence2Vec and only the five ablation splits (seeds 0-4), and compares it with the
    pooled summary written by aggregate.py (final/ablation_fixed.csv).
(b) Reports class coverage of the duplicate-aware splits: classes present in each partition,
    the partition of every sequence of the classes with at most two sequences (T = train,
    V = validation, E = test), and whether identical sequences with different labels stay
    in one partition.
(c) Reports the size of the per-run prediction files behind final/runs.csv.
"""
import glob, json, os, sys
from collections import Counter
import numpy as np, pandas as pd
O = sys.argv[1]; D = sys.argv[2]
df = pd.read_csv(f"{O}/final/runs.csv")
# (a) ablation: p = 2^31-1 only, seeds 0-4 only
a = df[(df.scheme == "grouped") & df.classifier.isin(["RF", "LR"]) & df.rep.str.match(r"^(bs2v|fh|spectrum)_k\d")].copy()
a["fam"] = a.rep.str.extract(r"^([a-z0-9]+)_")[0]
a["k"] = a.rep.str.extract(r"_k(\d)")[0].astype(int)
a["t"] = pd.to_numeric(a.rep.str.extract(r"_t(\d+)")[0], errors="coerce").fillna(0).astype(int)
a["p"] = pd.to_numeric(a.rep.str.extract(r"_p(\d+)")[0], errors="coerce").fillna(0).astype(int)
key = ["dataset", "fam", "k", "t", "classifier"]
old = a.groupby(key).f1_m.agg(["mean", "count"])
b = a[((a.fam != "bs2v") | (a.p == 2147483647)) & (a.seed < 5)]
new = b.groupby(key).f1_m.agg(["mean", "count"])
m = old.join(new, lsuffix="_old", rsuffix="_new")
m["d"] = (m.mean_new.round(3) - m.mean_old.round(3)).round(3)
m.round(4).to_csv(f"{O}/final/ablation_fixed.csv")
print("ablation cells", len(m), "count_new", sorted(m.count_new.unique()), "changed@3dp", int((m.d != 0).sum()))
print(m[m.d != 0].round(3).to_string())
# (b) class coverage of grouped splits
for ds in ["spike7k", "coronavirus_host", "human_dna"]:
    s = pd.read_csv(f"{D}/processed/{ds}/sequences.csv"); y = s.label.astype(str).to_numpy()
    cc = Counter(y); rare = sorted(c for c, n in cc.items() if n <= 2)
    cov = []; rp = {c: [] for c in rare}
    for sd in range(10):
        sp = json.load(open(f"{O}/splits/{ds}/grouped/seed{sd}.json"))
        cov.append([len(set(y[sp[q]])) for q in ("train", "val", "test")])
        for c in rare:
            rp[c].append("".join("TVE"[i] for i, q in enumerate(("train", "val", "test")) for j in sp[q] if y[j] == c))
    cov = np.array(cov)
    print(ds, "classes", len(cc), "train/val/test min-max", cov.min(0).tolist(), cov.max(0).tolist())
    for c in rare:
        print("  rare", c, cc[c], " ".join(rp[c]))
    # mixed-label duplicate groups stay in one partition?
    g = s.groupby("sequence").label.nunique(); mixed = set(g[g > 1].index)
    sp = json.load(open(f"{O}/splits/{ds}/grouped/seed0.json"))
    part = {}
    for i, q in enumerate(("train", "val", "test")):
        for j in sp[q]: part.setdefault(s.sequence[j], set()).add(i)
    print("  mixed groups", len(mixed), "split across partitions", sum(len(part[q]) > 1 for q in mixed))
# (c) size of predictions used
used = df.assign(f=O + "/runs/" + df.dataset + "/" + df.scheme + "/" + df.rep + "/seed" + df.seed.astype(str) + "/" + df.classifier + "_pred.npz")
ex = used.f.map(os.path.exists)
print("runs", len(df), "pred in runs/", int(ex.sum()), "MB", round(sum(os.path.getsize(f) for f in used.f[ex]) / 2**20, 1))

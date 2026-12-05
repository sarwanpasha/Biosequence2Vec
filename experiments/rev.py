"""Experiments for the BioSequence2Vec journal revision.

Subcommands
-----------
prepare   dataset report (alphabet, lengths, class counts, duplicates) and splits
embed     compute one representation for one dataset, with time and peak memory
classify  tune and evaluate seven classifiers on one representation / split / seed
kernel    empirical kernel-approximation error of BioSequence2Vec
tasks     write task lists for the parallel runner
run       execute a task list in parallel, skipping finished tasks

All outputs go under --out (default: ./rev_out). Every classification run stores
its test predictions, so every reported number can be recomputed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

AA20 = "ACDEFGHIKLMNPQRSTVWY"
DNA4 = "ACGT"
P_LARGE = 2147483647  # Mersenne prime 2^31 - 1
DATASETS = ["spike7k", "coronavirus_host", "human_dna"]
ALPHABET = {"spike7k": "protein", "coronavirus_host": "protein", "human_dna": "dna"}


# --------------------------------------------------------------------------- io
def out_dir(a) -> Path:
    p = Path(a.out)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_raw(data_root, ds):
    import pandas as pd
    df = pd.read_csv(Path(data_root) / "processed" / ds / "sequences.csv")
    return df["sequence"].astype(str).tolist(), df["label"].astype(str).to_numpy()


def clean(seqs, kind):
    """Upper-case, drop gap/stop symbols, map non-standard letters to X (protein) or N (DNA)."""
    letters = AA20 if kind == "protein" else DNA4
    unk = "X" if kind == "protein" else "N"
    keep = set(letters)
    out, n_drop, n_unk = [], 0, 0
    for s in seqs:
        s = s.upper()
        t = []
        for c in s:
            if c in keep:
                t.append(c)
            elif c in "-*. \t\r\n":
                n_drop += 1
            else:
                t.append(unk)
                n_unk += 1
        out.append("".join(t))
    return out, letters + unk, {"removed_gap_or_stop": n_drop, "mapped_to_" + unk: n_unk}


def load(a, ds):
    seqs, y = load_raw(a.data_root, ds)
    seqs, alphabet, _ = clean(seqs, ALPHABET[ds])
    return seqs, y, alphabet


# ------------------------------------------------------------------ k-mer codes
def seq_codes(s, alphabet):
    m = {c: i for i, c in enumerate(alphabet)}
    return np.fromiter((m[c] for c in s), dtype=np.int64, count=len(s))


def kmer_codes(s, k, alphabet):
    c = seq_codes(s, alphabet)
    if len(c) < k:
        return np.empty(0, dtype=np.int64)
    w = np.lib.stride_tricks.sliding_window_view(c, k)
    return w @ (len(alphabet) ** np.arange(k - 1, -1, -1, dtype=np.int64))


def count_matrix(seqs, k, alphabet):
    """Sparse N x U k-mer count matrix and the U distinct codes (columns)."""
    from scipy import sparse
    rows, cols, vals = [], [], []
    per = []
    for i, s in enumerate(seqs):
        u, cnt = np.unique(kmer_codes(s, k, alphabet), return_counts=True)
        per.append((u, cnt))
    vocab = np.unique(np.concatenate([u for u, _ in per])) if per else np.empty(0, np.int64)
    for i, (u, cnt) in enumerate(per):
        rows.append(np.full(len(u), i, dtype=np.int64))
        cols.append(np.searchsorted(vocab, u))
        vals.append(cnt.astype(np.float64))
    M = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(seqs), len(vocab)))
    return M, vocab


# ------------------------------------------------------------ representations
def poly_hash(keys, coef, p):
    """(a0 + a1 x + a2 x^2 + a3 x^3) mod p for each row of coef (t x 4) and each key."""
    x = (keys % p).astype(np.int64)[None, :]
    g = coef[:, 3:4] * x % p                       # every product stays below p^2 < 2^63
    g = (g + coef[:, 2:3]) % p * x % p
    g = (g + coef[:, 1:2]) % p * x % p
    return (g + coef[:, 0:1]) % p


def bs2v(seqs, alphabet, k=3, t=1000, p=P_LARGE, seed=0, chunk=20000):
    """BioSequence2Vec: x_hat_i = t^{-1/2} sum_j h_i(alpha_j), with 4-wise polynomial hashing.

    Hash values are computed once per distinct k-mer and reused for every
    sequence; this gives exactly the output of Algorithm 1.
    """
    if p > 3037000499:
        raise ValueError("p too large for int64 Horner evaluation")
    M, vocab = count_matrix(seqs, k, alphabet)
    rng = np.random.default_rng(seed)
    coef = rng.integers(0, p, size=(t, 4), dtype=np.int64)
    X = np.zeros((len(seqs), t), dtype=np.float64)
    for s0 in range(0, len(vocab), chunk):
        g = poly_hash(vocab[s0:s0 + chunk], coef, p)
        S = (2 * (g & 1) - 1).astype(np.float32)          # t x chunk signs
        X += np.asarray(M[:, s0:s0 + chunk] @ S.T)
    return X / np.sqrt(t)


def count_sketch(seqs, alphabet, k=3, t=1000, p=P_LARGE, seed=0):
    """Count Sketch / signed feature hashing with the same polynomial family:
    each k-mer goes to one bucket (2-wise hash) with a 4-wise random sign."""
    M, vocab = count_matrix(seqs, k, alphabet)
    rng = np.random.default_rng(seed)
    cb = rng.integers(0, p, size=(1, 4), dtype=np.int64)
    cb[:, 2:] = 0                                        # degree-1 polynomial for the bucket
    cs = rng.integers(0, p, size=(1, 4), dtype=np.int64)
    bucket = (poly_hash(vocab, cb, p)[0] % t).astype(np.int64)
    sign = (2 * (poly_hash(vocab, cs, p)[0] & 1) - 1).astype(np.float64)
    from scipy import sparse
    P = sparse.csr_matrix((sign, (np.arange(len(vocab)), bucket)), shape=(len(vocab), t))
    return np.asarray((M @ P).todense())


def feature_hasher(seqs, alphabet, k=3, t=1000):
    """scikit-learn FeatureHasher (MurmurHash3, alternate signs) on k-mer counts."""
    from sklearn.feature_extraction import FeatureHasher
    fh = FeatureHasher(n_features=t, input_type="dict", alternate_sign=True)
    docs = (Counter(s[j:j + k] for j in range(len(s) - k + 1)) for s in seqs)
    return fh.transform(docs).toarray()


def spaced_kmers(seqs, alphabet, g=9, k=4):
    """Spaced (gapped) k-mers: every length-g window contributes C(g, k) k-mers, one per
    choice of k retained positions; features are counts of the retained k letters
    (dimension at most |alphabet|^k)."""
    from scipy import sparse
    masks = np.array(list(itertools.combinations(range(g), k)), dtype=np.int64)
    pw = len(alphabet) ** np.arange(k - 1, -1, -1, dtype=np.int64)
    per = []
    for s in seqs:
        c = seq_codes(s, alphabet)
        if len(c) < g:
            per.append((np.empty(0, np.int64), np.empty(0, np.int64)))
            continue
        w = np.lib.stride_tricks.sliding_window_view(c, g)           # (n-g+1, g)
        codes = w[:, masks] @ pw
        per.append(np.unique(codes.ravel(), return_counts=True))
    vocab = np.unique(np.concatenate([u for u, _ in per]))
    rows = np.concatenate([np.full(len(u), i) for i, (u, _) in enumerate(per)])
    cols = np.concatenate([np.searchsorted(vocab, u) for u, _ in per])
    vals = np.concatenate([c for _, c in per]).astype(np.float64)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(seqs), len(vocab)))


def pwm2vec(seqs, alphabet, k=9, pseudo=0.1):
    """PWM2Vec (Ali et al., Biology 2022): per-sequence PWM from its own k-mers,
    log2 odds vs uniform background, k-mer scores in sequence order, zero-padded."""
    A = len(alphabet)
    vecs = []
    for s in seqs:
        c = seq_codes(s, alphabet)
        if len(c) < k:
            vecs.append(np.zeros(0))
            continue
        w = np.lib.stride_tricks.sliding_window_view(c, k)
        cnt = np.zeros((A, k))
        for j in range(k):
            cnt[:, j] = np.bincount(w[:, j], minlength=A)
        freq = (cnt + pseudo) / (cnt + pseudo).sum(axis=0, keepdims=True)
        pwm = np.log2(freq / (1.0 / (A - 1)))
        vecs.append(pwm[w, np.arange(k)[None, :]].sum(axis=1))
    L = max(len(v) for v in vecs)
    X = np.zeros((len(seqs), L))
    for i, v in enumerate(vecs):
        X[i, :len(v)] = v
    return X


REPS = {
    # name: (function, kwargs builder)
    "bs2v": "BioSequence2Vec, k, t, p",
    "spectrum": "exact k-mer spectrum (Spike2Vec), sparse",
    "cs": "Count Sketch with polynomial hashing, k, t",
    "fh": "scikit-learn FeatureHasher, k, t",
    "spaced": "gapped k-mers g=9, k=4, sparse",
    "pwm2vec": "PWM2Vec k=9, zero-padded",
    "plm": "precomputed pretrained-model embedding (--plm name)",
}


def rep_name(a):
    if a.rep in ("bs2v", "cs", "fh"):
        n = f"{a.rep}_k{a.k}_t{a.t}"
        if a.rep in ("bs2v", "cs"):
            n += f"_p{a.p}"
        return n
    if a.rep == "spectrum":
        return f"spectrum_k{a.k}"
    if a.rep == "plm":
        return f"plm_{a.plm}"
    return a.rep


def cmd_embed(a):
    ds = a.dataset
    name = rep_name(a)
    dst = out_dir(a) / "emb" / ds / name
    if (dst / "meta.json").exists() and not a.force:
        print("exists", dst)
        return
    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    seqs, y, alphabet = load(a, ds)
    t0 = time.perf_counter()
    if a.rep == "bs2v":
        X = bs2v(seqs, alphabet, k=a.k, t=a.t, p=a.p, seed=a.seed)
    elif a.rep == "cs":
        X = count_sketch(seqs, alphabet, k=a.k, t=a.t, p=a.p, seed=a.seed)
    elif a.rep == "fh":
        X = feature_hasher(seqs, alphabet, k=a.k, t=a.t)
    elif a.rep == "spectrum":
        X, _ = count_matrix(seqs, a.k, alphabet)
    elif a.rep == "spaced":
        X = spaced_kmers(seqs, alphabet)
    elif a.rep == "pwm2vec":
        X = pwm2vec(seqs, alphabet)
    elif a.rep == "plm":
        X = np.load(Path(a.data_root) / "emb" / ds / f"{a.plm}.npy").astype(np.float64)
        if X.shape[0] != len(seqs) or not np.isfinite(X).all():
            raise ValueError(f"bad PLM embedding {X.shape} vs {len(seqs)}")
    else:
        raise ValueError(a.rep)
    secs = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dst.mkdir(parents=True, exist_ok=True)
    from scipy import sparse
    if sparse.issparse(X):
        sparse.save_npz(dst / "X.npz", X.tocsr())
        nbytes = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
    else:
        np.save(dst / "X.npy", X.astype(np.float32))
        nbytes = X.astype(np.float32).nbytes
    meta = {"dataset": ds, "rep": name, "shape": list(X.shape), "sparse": bool(sparse.issparse(X)),
            "embed_seconds": secs if a.rep != "plm" else None,
            "peak_rss_mb": peak / 1024.0, "baseline_rss_mb": base_rss / 1024.0,
            "stored_mb": nbytes / 2**20, "args": vars(a), "host": os.uname().nodename,
            "threads": os.environ.get("OMP_NUM_THREADS")}
    if a.rep == "plm":
        tj = Path(a.data_root) / "emb" / ds
        meta["timing_files"] = {f.name: read_json(f) for f in tj.glob(f"{a.plm}_timing*.json")}
    write_json(dst / "meta.json", meta)
    print(json.dumps({k: meta[k] for k in ("rep", "shape", "embed_seconds", "peak_rss_mb")}))


def load_X(a, ds, name):
    from scipy import sparse
    d = out_dir(a) / "emb" / ds / name
    if (d / "X.npz").exists():
        return sparse.load_npz(d / "X.npz").tocsr()
    return np.load(d / "X.npy").astype(np.float64)


# --------------------------------------------------------------------- splits
def grouped_split(y, groups, seed, fracs=(0.6, 0.1, 0.3)):
    """Stratified split into train/val/test that keeps each group in one partition.
    Groups are assigned greedily (largest first, random tie order) to the partition
    whose per-class count is furthest below its target."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(uniq_g))
    sizes = np.bincount(inv)
    order = order[np.argsort(-sizes[order], kind="stable")]
    members = [[] for _ in uniq_g]
    for i, g in enumerate(inv):
        members[g].append(i)
    tot = {c: (y == c).sum() for c in classes}
    have = np.zeros((3, len(classes)))
    cidx = {c: j for j, c in enumerate(classes)}
    target = np.array([[f * tot[c] for c in classes] for f in fracs])
    part = np.empty(len(y), dtype=int)
    for g in order:
        idx = members[g]
        lab = Counter(y[idx])
        deficit = []
        for p_ in range(3):
            d = sum(target[p_, cidx[c]] - have[p_, cidx[c]] for c in lab) / max(1, len(idx))
            deficit.append(d + 1e-9 * rng.random())
        p_ = int(np.argmax(deficit))
        part[idx] = p_
        for c, n in lab.items():
            have[p_, cidx[c]] += n
    return {"train": np.where(part == 0)[0], "val": np.where(part == 1)[0], "test": np.where(part == 2)[0]}


def random_split(y, seed, fracs=(0.6, 0.1, 0.3)):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    vc = Counter(y)
    strat = y if min(vc.values()) >= 3 else None
    tr, te = train_test_split(idx, test_size=fracs[2], random_state=seed, stratify=strat)
    strat2 = y[tr] if strat is not None else None
    tr, va = train_test_split(tr, test_size=fracs[1] / (fracs[0] + fracs[1]), random_state=seed,
                              stratify=strat2)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def overlap_stats(seqs, sp):
    tr = set(seqs[i] for i in sp["train"])
    te_dup = sum(1 for i in sp["test"] if seqs[i] in tr)
    va_dup = sum(1 for i in sp["val"] if seqs[i] in tr)
    return {"test_with_identical_train_seq": te_dup, "val_with_identical_train_seq": va_dup,
            "n_train": len(sp["train"]), "n_val": len(sp["val"]), "n_test": len(sp["test"])}


def cmd_prepare(a):
    o = out_dir(a)
    for ds in DATASETS:
        raw, y = load_raw(a.data_root, ds)
        seqs, alphabet, cl = clean(raw, ALPHABET[ds])
        lens = np.array([len(s) for s in seqs])
        cnt = Counter(seqs)
        rep = {"dataset": ds, "n": len(seqs), "alphabet": alphabet, "cleaning": cl,
               "raw_symbols": dict(Counter("".join(raw).upper()).most_common()),
               "length": {"min": int(lens.min()), "max": int(lens.max()), "mean": float(lens.mean()),
                          "median": float(np.median(lens)), "n_lt_50": int((lens < 50).sum())},
               "class_counts": dict(Counter(y).most_common()),
               "n_distinct_sequences": len(cnt),
               "n_sequences_with_copies": sum(1 for v in cnt.values() if v > 1),
               "n_records_in_duplicate_groups": sum(v for v in cnt.values() if v > 1),
               "duplicate_groups_with_mixed_labels": 0}
        lab_by_seq = {}
        for s, l in zip(seqs, y):
            lab_by_seq.setdefault(s, set()).add(l)
        rep["duplicate_groups_with_mixed_labels"] = sum(1 for v in lab_by_seq.values() if len(v) > 1)
        groups = np.array([hashlib.md5(s.encode()).hexdigest() for s in seqs])
        rep["splits"] = {}
        for scheme in ("grouped", "random"):
            for seed in range(a.n_seeds):
                sp = grouped_split(y, groups, seed) if scheme == "grouped" else random_split(y, seed)
                write_json(o / "splits" / ds / scheme / f"seed{seed}.json", sp)
                st = overlap_stats(seqs, sp)
                st["test_classes_missing"] = sorted(set(y) - set(y[sp["test"]]))
                st["train_classes_missing"] = sorted(set(y) - set(y[sp["train"]]))
                rep["splits"][f"{scheme}_seed{seed}"] = st
        write_json(o / "reports" / f"{ds}.json", rep)
        print(ds, {k: rep[k] for k in ("n", "n_distinct_sequences", "n_records_in_duplicate_groups")},
              rep["splits"]["grouped_seed0"], rep["splits"]["random_seed0"])


class SparseGaussianNB:
    """Gaussian naive Bayes computed directly on a sparse matrix.

    Gives the same model as sklearn.naive_bayes.GaussianNB (same priors, per-class means and
    variances, and var_smoothing rule) without converting the input to a dense array, so it
    can be used for embeddings with very many features."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        from scipy import sparse
        X = sparse.csr_matrix(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, d = X.shape
        mean_all = np.asarray(X.mean(axis=0)).ravel()
        var_all = np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean_all ** 2
        self.epsilon_ = self.var_smoothing * max(var_all.max(), 0.0)
        th, va, pr = [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            m = np.asarray(Xc.mean(axis=0)).ravel()
            v = np.asarray(Xc.multiply(Xc).mean(axis=0)).ravel() - m ** 2
            th.append(m)
            va.append(np.maximum(v, 0.0) + self.epsilon_)
            pr.append(Xc.shape[0] / n)
        self.theta_, self.var_, self.class_prior_ = np.array(th), np.array(va), np.array(pr)
        return self

    def _jll(self, X):
        from scipy import sparse
        X = sparse.csr_matrix(X, dtype=np.float64)
        inv = 1.0 / self.var_                                   # classes x d
        quad = np.asarray(X.multiply(X) @ inv.T)                # sum x^2 / var
        cross = np.asarray(X @ (self.theta_ * inv).T)            # sum x * mean / var
        const = (np.log(self.class_prior_) - 0.5 * np.sum(np.log(2.0 * np.pi * self.var_), axis=1)
                 - 0.5 * np.sum(self.theta_ ** 2 * inv, axis=1))
        return const[None, :] - 0.5 * quad + cross

    def predict(self, X):
        return self.classes_[np.argmax(self._jll(X), axis=1)]

    def predict_proba(self, X):
        j = self._jll(X)
        j -= j.max(axis=1, keepdims=True)
        p = np.exp(j)
        return p / p.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------- classifiers
GRIDS = {
    "SVM": {"C": [0.01, 0.1, 1, 10]},
    "NB": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "MLP": {"hidden_layer_sizes": [(256,), (512, 256)], "alpha": [1e-4, 1e-2]},
    "KNN": {"n_neighbors": [1, 3, 5, 9], "weights": ["uniform", "distance"]},
    "RF": {"max_features": ["sqrt", 0.1], "min_samples_leaf": [1, 2]},
    "LR": {"C": [0.01, 0.1, 1, 10]},
    "DT": {"max_depth": [None, 20, 50], "min_samples_leaf": [1, 5]},
    "LR_raw": {"C": [1.0]},   # diagnostic: default LR without feature scaling
}
SCALED = {"SVM", "MLP", "KNN", "LR"}
SVM_MAX_ITER = 500  # iteration cap for LinearSVC; convergence is recorded per fit


def make(name, params, seed, sparse_in, n_jobs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    if name == "SVM":
        m = LinearSVC(C=params["C"], max_iter=SVM_MAX_ITER, random_state=seed)
    elif name == "NB":
        m = SparseGaussianNB(**params) if sparse_in else GaussianNB(**params)
    elif name == "MLP":
        m = MLPClassifier(max_iter=300, early_stopping=True, random_state=seed, **params)
    elif name == "KNN":
        m = KNeighborsClassifier(n_jobs=n_jobs, **params)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs, **params)
    elif name == "LR":
        m = LogisticRegression(C=params["C"], max_iter=3000)
    elif name == "LR_raw":
        m = LogisticRegression()  # scikit-learn defaults (lbfgs, max_iter=100), no scaling
    elif name == "DT":
        m = DecisionTreeClassifier(random_state=seed, **params)
    else:
        raise ValueError(name)
    if name in SCALED:
        m = make_pipeline(StandardScaler(with_mean=not sparse_in), m)
    return m


def class_scores(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    d = model.decision_function(X)
    return np.c_[-d, d] if d.ndim == 1 else d


def metrics(y_true, y_pred, scores, classes):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    out = {"acc": accuracy_score(y_true, y_pred),
           "prec_w": precision_score(y_true, y_pred, average="weighted", zero_division=0),
           "rec_w": recall_score(y_true, y_pred, average="weighted", zero_division=0),
           "f1_w": f1_score(y_true, y_pred, average="weighted", zero_division=0),
           "prec_m": precision_score(y_true, y_pred, average="macro", zero_division=0),
           "rec_m": recall_score(y_true, y_pred, average="macro", zero_division=0),
           "f1_m": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    aucs = []
    for j, c in enumerate(classes):
        pos = y_true == c
        if pos.any() and (~pos).any():
            aucs.append(roc_auc_score(pos.astype(int), scores[:, j]))
    out["auc"] = float(np.mean(aucs)) if aucs else float("nan")
    return out


def _fit_eval(c, params, seed, sparse_in, n_jobs, Xtr, ytr, Xva, yva):
    """Fit one grid point and score it on the validation split (runs in a worker process)."""
    from sklearn.metrics import f1_score
    from threadpoolctl import threadpool_limits
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with threadpool_limits(limits=n_jobs), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make(c, params, seed, sparse_in, n_jobs)
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        ft = time.perf_counter() - t0
        f1 = f1_score(yva, m.predict(Xva), average="macro", zero_division=0)
    converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return f1, params, m, ft, converged


def run_clfs(a, ds, name, scheme, seed, Xtr, ytr, Xva, yva, Xte, yte, test_idx, extra=None):
    from scipy import sparse
    from sklearn.metrics import f1_score
    dst = out_dir(a) / "runs" / ds / scheme / name / f"seed{seed}"
    is_sp = sparse.issparse(Xtr)
    dim = Xtr.shape[1]
    for c in a.classifiers.split(","):
        if (dst / f"{c}.json").exists() and not a.force:
            continue
        nb_sparse = c == "NB" and is_sp and dim > 50000  # too wide to densify: exact sparse equivalent
        if c == "NB" and is_sp and not nb_sparse:
            Xtr_, Xva_, Xte_ = Xtr.toarray(), Xva.toarray(), Xte.toarray()
        else:
            Xtr_, Xva_, Xte_ = Xtr, Xva, Xte
        grid = dict(GRIDS[c])
        if c == "MLP" and dim > 20000:
            grid = {"hidden_layer_sizes": [(256,)], "alpha": [1e-4, 1e-2]}
        keys = list(grid)
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        gj = max(1, min(a.grid_jobs, len(combos)))
        inner = a.n_jobs if gj == 1 else 1
        if gj == 1:
            fits = [_fit_eval(c, p, seed, is_sp and (c != "NB" or nb_sparse), inner, Xtr_, ytr, Xva_, yva)
                    for p in combos]
        else:
            from joblib import Parallel, delayed
            fits = Parallel(n_jobs=gj, backend="loky")(
                delayed(_fit_eval)(c, p, seed, is_sp and (c != "NB" or nb_sparse), inner, Xtr_, ytr, Xva_, yva)
                for p in combos)
        tune_t = float(sum(f[3] for f in fits))
        best = None
        for f in fits:  # same tie-breaking as a sequential loop: first best in grid order wins
            if best is None or f[0] > best[0]:
                best = f
        f1v, params, m, fit_t, conv = best
        t0 = time.perf_counter()
        pred = m.predict(Xte_)
        sc = class_scores(m, Xte_)
        pred_t = time.perf_counter() - t0
        classes = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        res = metrics(yte, pred, sc, classes)
        res.update({"dataset": ds, "rep": name, "scheme": scheme, "seed": seed, "classifier": c,
                    "params": str(params), "val_f1_m": f1v, "train_seconds": fit_t,
                    "tuning_seconds": tune_t, "predict_seconds": pred_t,
                    "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "dim": dim,
                    "host": os.uname().nodename, "grid": str(grid), "converged": bool(conv),
                    "grid_not_converged": int(sum(not f[4] for f in fits)),
                    "svm_max_iter": SVM_MAX_ITER if c == "SVM" else None})
        if extra:
            res.update(extra)
        dst.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst / f"{c}_pred.npz", test_idx=test_idx, y_true=yte, y_pred=pred,
                            scores=sc.astype(np.float32), classes=classes)
        write_json(dst / f"{c}.json", res)
        print(f"{ds} {scheme} {name} s{seed} {c} acc={res['acc']:.4f} f1m={res['f1_m']:.4f} "
              f"train={fit_t:.2f}s", flush=True)


def get_split(a, ds, scheme, seed):
    return {k: np.asarray(v) for k, v in
            read_json(out_dir(a) / "splits" / ds / scheme / f"seed{seed}.json").items()}


def cmd_classify(a):
    ds, name, scheme, seed = a.dataset, a.repname, a.scheme, a.seed
    dst = out_dir(a) / "runs" / ds / scheme / name / f"seed{seed}"
    if all((dst / f"{c}.json").exists() for c in a.classifiers.split(",")) and not a.force:
        print("done", dst)
        return
    seqs, y, _ = load(a, ds)
    sp = get_split(a, ds, scheme, seed)
    X = load_X(a, ds, name)
    run_clfs(a, ds, name, scheme, seed, X[sp["train"]], y[sp["train"]], X[sp["val"]], y[sp["val"]],
             X[sp["test"]], y[sp["test"]], sp["test"])


def cmd_prior(a):
    """String kernel (kernel PCA), autoencoder and WDGRL, which are fitted on each split.
    Uses the reference implementations in prior_baselines.py (directory given by --prior_src)."""
    sys.path.insert(0, a.prior_src)
    import prior_baselines as PB
    ds, scheme, seed = a.dataset, a.scheme, a.seed
    raw, y = load_raw(a.data_root, ds)
    sp = get_split(a, ds, scheme, seed)
    alph = ALPHABET[ds]
    ytr, yva, yte = y[sp["train"]], y[sp["val"]], y[sp["test"]]
    used = np.concatenate([sp["train"], sp["val"], sp["test"]])
    Lmax = max(len(raw[i]) for i in used)
    for rep in a.prior_reps.split(","):
        dst = out_dir(a) / "runs" / ds / scheme / rep / f"seed{seed}"
        if all((dst / f"{c}.json").exists() for c in a.classifiers.split(",")) and not a.force:
            continue
        t0 = time.perf_counter()
        info = ""
        if rep == "string_kernel":
            Ztr, Zva, Zte = PB.string_kernel_kpca(raw, sp, alph, k=3, n_components=a.kpca)
        else:
            O = [PB.one_hot(raw, sp[k], alph, Lmax) for k in ("train", "val", "test")]
            if rep == "autoencoder":
                Ztr, Zva, Zte, info = PB.autoencoder(O[0], O[1], O[2], seed)
            elif rep == "wdgrl":
                Ztr, Zva, Zte, info = PB.wdgrl(O[0], ytr, O[1], O[1], O[2], seed)
            else:
                raise ValueError(rep)
            del O
        emb_t = time.perf_counter() - t0
        run_clfs(a, ds, rep, scheme, seed, np.asarray(Ztr), ytr, np.asarray(Zva), yva, np.asarray(Zte),
                 yte, sp["test"], {"embed_seconds_incl_fit": emb_t, "note": str(info)[:300],
                                   "padded_length": Lmax})
        (dst / "svm500.flag").write_text(f"svm_max_iter={SVM_MAX_ITER}\n")


# --------------------------------------------------------- kernel error check
def cmd_kernel(a):
    ds = a.dataset
    seqs, y, alphabet = load(a, ds)
    rng = np.random.default_rng(a.seed)
    pairs = rng.integers(0, len(seqs), size=(a.pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    rows = []
    for k in [int(v) for v in a.ks.split(",")]:
        M, _ = count_matrix(seqs, k, alphabet)
        nrm = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        pairs = pairs[(nrm[pairs[:, 0]] > 0) & (nrm[pairs[:, 1]] > 0)]
        exact = np.asarray(M[pairs[:, 0]].multiply(M[pairs[:, 1]]).sum(axis=1)).ravel()
        cos = exact / (nrm[pairs[:, 0]] * nrm[pairs[:, 1]])
        for p in [int(v) for v in a.ps.split(",")]:
            for t in [int(v) for v in a.ts.split(",")]:
                errs = []
                for rep_seed in range(a.reps):
                    X = bs2v(seqs, alphabet, k=k, t=t, p=p, seed=1000 + rep_seed)
                    est = np.einsum("ij,ij->i", X[pairs[:, 0]], X[pairs[:, 1]])
                    errs.append(np.abs(est - exact) / (nrm[pairs[:, 0]] * nrm[pairs[:, 1]]))
                e = np.concatenate(errs)
                row = {"dataset": ds, "k": k, "p": p, "t": t, "s": len(alphabet) ** k,
                       "pairs": len(pairs), "reps": a.reps, "mean_rel_err": float(e.mean()),
                       "median": float(np.median(e)), "q80": float(np.quantile(e, 0.8)),
                       "q95": float(np.quantile(e, 0.95)), "max": float(e.max()),
                       "chebyshev_eps_delta0.2": float(np.sqrt(2.0 / (t * 0.2))),
                       "frac_exceeding_eps": float((e > np.sqrt(2.0 / (t * 0.2))).mean()),
                       "mean_true_cosine": float(cos.mean())}
                rows.append(row)
                print(json.dumps(row), flush=True)
    write_json(out_dir(a) / "kernel" / f"{ds}.json", rows)


# ------------------------------------------------------------- task runner
def cmd_run(a):
    """Run shell commands from a task file (one per line) with N parallel workers.
    A task is skipped if its marker file (after '#done:') exists."""
    from concurrent.futures import ThreadPoolExecutor
    lines = [l.strip() for l in open(a.taskfile) if l.strip() and not l.startswith("//")]
    logd = Path(a.taskfile).with_suffix(".logs")
    logd.mkdir(exist_ok=True)

    def work(item):
        i, line = item
        cmd, _, marker = line.partition("#done:")
        marker = marker.strip()
        if marker and Path(marker).exists():
            return i, 0, "skip"
        t0 = time.time()
        with open(logd / f"{i:05d}.log", "w") as fh:
            fh.write(cmd + "\n")
            fh.flush()
            r = subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT)
        return i, r.returncode, f"{time.time() - t0:.0f}s"

    n_ok = n_fail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, rc, msg in ex.map(work, list(enumerate(lines))):
            if rc == 0:
                n_ok += 1
            else:
                n_fail += 1
            print(f"[{time.strftime('%H:%M:%S')}] task {i} rc={rc} {msg} ok={n_ok} fail={n_fail}/{len(lines)}",
                  flush=True)
    print("ALL DONE", n_ok, n_fail, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "embed", "classify", "prior", "kernel", "run"])
    ap.add_argument("--data_root", default=os.environ.get("BS2V_DATA", "data"))
    ap.add_argument("--out", default="rev_out")
    ap.add_argument("--dataset", default="spike7k")
    ap.add_argument("--rep", default="bs2v")
    ap.add_argument("--repname", default="")
    ap.add_argument("--plm", default="esm2_650m")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--t", type=int, default=1000)
    ap.add_argument("--p", type=int, default=P_LARGE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scheme", default="grouped")
    ap.add_argument("--classifiers", default="SVM,NB,MLP,KNN,RF,LR,DT")
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--grid_jobs", type=int, default=4, help="grid points fitted in parallel")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ks", default="3,4,5,6,7")
    ap.add_argument("--ts", default="50,100,250,500,1000,2000")
    ap.add_argument("--ps", default=str(P_LARGE))
    ap.add_argument("--taskfile", default="")
    ap.add_argument("--prior_src", default=os.environ.get("BS2V_PRIOR_SRC", ""))
    ap.add_argument("--prior_reps", default="string_kernel,autoencoder,wdgrl")
    ap.add_argument("--kpca", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "embed": cmd_embed, "classify": cmd_classify, "prior": cmd_prior, "kernel": cmd_kernel,
     "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()

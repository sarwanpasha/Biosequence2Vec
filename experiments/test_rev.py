"""Tests of the experiment code in rev.py.

Usage: python test_rev.py   (or: python -m pytest test_rev.py)
Each test is independent of the datasets and runs in a few seconds.
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev  # noqa: E402

RNG = np.random.default_rng(12345)
PROT = rev.AA20 + "X"


def random_seqs(n, lo, hi, alphabet=PROT):
    return ["".join(RNG.choice(list(alphabet), size=RNG.integers(lo, hi))) for _ in range(n)]


def test_clean():
    s, alph, info = rev.clean(["ac-d*eB"], "protein")
    assert s == ["ACDEX"] and alph == rev.AA20 + "X" and info == {"removed_gap_or_stop": 2, "mapped_to_X": 1}
    s, alph, info = rev.clean(["acgtu-n"], "dna")
    assert s == ["ACGTNN"] and alph == rev.DNA4 + "N" and info == {"removed_gap_or_stop": 1, "mapped_to_N": 2}


def test_poly_hash_matches_exact_integer_arithmetic():
    p = rev.P_LARGE
    coef = RNG.integers(0, p, size=(50, 4), dtype=np.int64)
    keys = RNG.integers(0, 21 ** 7, size=200, dtype=np.int64)
    got = rev.poly_hash(keys, coef, p)
    for i in range(coef.shape[0]):
        a = [int(c) for c in coef[i]]
        for j, x in enumerate(keys):
            x = int(x) % p
            assert got[i, j] == (a[0] + a[1] * x + a[2] * x ** 2 + a[3] * x ** 3) % p


def test_bs2v_equals_algorithm_1():
    """The vectorized embedding equals a direct implementation of Algorithm 1."""
    seqs = random_seqs(20, 5, 60)
    k, t, p, seed = 3, 64, rev.P_LARGE, 7
    X = rev.bs2v(seqs, PROT, k=k, t=t, p=p, seed=seed)
    coef = np.random.default_rng(seed).integers(0, p, size=(t, 4), dtype=np.int64)
    m = {c: i for i, c in enumerate(PROT)}
    for i, s in enumerate(seqs):
        ref = np.zeros(t)
        for j in range(len(s) - k + 1):
            code = 0
            for c in s[j:j + k]:
                code = code * len(PROT) + m[c]
            x = code % p
            for r in range(t):
                a = [int(v) for v in coef[r]]
                h = (a[0] + a[1] * x + a[2] * x ** 2 + a[3] * x ** 3) % p
                ref[r] += 1 if h & 1 else -1
        assert np.allclose(X[i], ref / np.sqrt(t), atol=1e-5)


def test_inner_product_is_unbiased_and_variance_shrinks():
    seqs = random_seqs(2, 300, 301)
    M, _ = rev.count_matrix(seqs, 3, PROT)
    exact = float(M[0].multiply(M[1]).sum())
    norm = float(np.sqrt(M[0].multiply(M[0]).sum() * M[1].multiply(M[1]).sum()))
    errs = {}
    for t in (50, 800):
        est = [float(np.dot(*rev.bs2v(seqs, PROT, k=3, t=t, seed=s))) for s in range(200)]
        errs[t] = (np.mean(est) - exact) / norm, np.std(est) / norm
    assert abs(errs[800][0]) < 0.01                  # mean error close to zero
    assert errs[800][1] < errs[50][1] / 2.5          # SD falls roughly as 1/sqrt(t)
    assert errs[50][1] < np.sqrt(2 / 50)             # within the variance bound of Theorem 2


def test_signs_are_balanced_and_four_wise_uncorrelated():
    p = rev.P_LARGE
    coef = np.random.default_rng(3).integers(0, p, size=(40000, 4), dtype=np.int64)
    keys = np.array([11, 12, 9000, 123456], dtype=np.int64)
    S = (2 * (rev.poly_hash(keys, coef, p) & 1) - 1).astype(float)
    assert np.abs(S.mean(axis=0)).max() < 0.02
    for r in (2, 3, 4):
        for c in itertools.combinations(range(4), r):
            assert abs(S[:, list(c)].prod(axis=1).mean()) < 0.02


def test_folding_when_p_is_smaller_than_s():
    """With p < s, k-mers whose codes agree modulo p get the same sign in every coordinate."""
    p = 4999
    coef = RNG.integers(0, p, size=(100, 4), dtype=np.int64)
    a, b = np.array([17]), np.array([17 + p])
    assert np.array_equal(rev.poly_hash(a, coef, p) & 1, rev.poly_hash(b, coef, p) & 1)


def test_sparse_naive_bayes_equals_scikit_learn():
    from scipy import sparse
    from sklearn.naive_bayes import GaussianNB
    X = sparse.random(300, 500, density=0.05, random_state=1, format="csr") * 10
    y = RNG.integers(0, 4, size=300)
    for vs in (1e-9, 1e-3):
        a = rev.SparseGaussianNB(var_smoothing=vs).fit(X, y)
        b = GaussianNB(var_smoothing=vs).fit(X.toarray(), y)
        assert np.array_equal(a.predict(X), b.predict(X.toarray()))
        assert np.allclose(a.predict_proba(X), b.predict_proba(X.toarray()), atol=1e-8)


def test_grouped_split_keeps_groups_together():
    n = 3000
    groups = RNG.integers(0, 1200, size=n)
    y = np.array([f"c{g % 7}" for g in groups])
    y[RNG.choice(n, 30, replace=False)] = "mixed"           # some groups get mixed labels
    for seed in range(3):
        sp = rev.grouped_split(y, groups, seed)
        allidx = np.concatenate([sp["train"], sp["val"], sp["test"]])
        assert np.array_equal(np.sort(allidx), np.arange(n))
        part = np.empty(n, int)
        for i, q in enumerate(("train", "val", "test")):
            part[sp[q]] = i
        for g in np.unique(groups):
            assert len(set(part[groups == g])) == 1
        for q, f in zip(("train", "val", "test"), (0.6, 0.1, 0.3)):
            assert abs(len(sp[q]) / n - f) < 0.03


def test_metrics_definitions():
    y = RNG.choice(list("abcde"), size=500)
    pred = np.where(RNG.random(500) < 0.6, y, RNG.choice(list("abcdef"), size=500))
    scores = RNG.random((500, 5))
    m = rev.metrics(y, pred, scores, np.array(list("abcde")))
    assert abs(m["acc"] - m["rec_w"]) < 1e-12                       # accuracy equals weighted recall
    assert m["f1_w"] <= (m["prec_w"] + m["rec_w"]) / 2 + 1e-12     # bound used by the reviewers
    assert all(0 <= v <= 1 for v in m.values())


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, repr(e))
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    sys.exit(1 if failed else 0)

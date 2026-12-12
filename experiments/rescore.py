"""Store full-precision class scores for runs whose ROC AUC cannot be recomputed from the
float32 scores saved by rev.py.

Usage: python rescore.py OUT_DIR DATA_ROOT CHECKS_FILE [EXTRA_RUNS_DIR ...]

rev.py computes every metric from float64 class scores and then stores the scores as float32.
For very confident classifiers (naive Bayes in particular) many probabilities round to exactly
0 or 1 in float32, which creates ties and changes the ROC AUC recomputed from the stored file.
For every run listed with an AUC mismatch in CHECKS_FILE (written by verify.py), this script
refits the classifier on the same split with the hyperparameters recorded for the run, checks
that its test predictions are identical to the stored predictions and that all recomputed
metrics equal the recorded ones, and writes the float64 scores to <classifier>_scores64.npz in
the run directory. Recorded results are not changed. A summary is written to
OUT_DIR/final/rescore.csv. Runs whose recorded fit takes longer than MAX_FIT_SECONDS (environment
variable, default 1800) are not refitted and are listed as such; runs that already have float64
scores are skipped.
"""
import ast, json, os, re, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev  # noqa: E402

O, D, CHECKS = sys.argv[1], sys.argv[2], sys.argv[3]
roots = [os.path.join(O, "runs")] + sys.argv[4:]
ARGS = type("Args", (), {"out": O, "data_root": D, "kpca": 500,
                         "prior_src": os.environ.get("BS2V_PRIOR_SRC", "")})
pat = re.compile(r"predictions/([^/]+)/([^/]+)/([^/]+)/seed(\d+)/([A-Za-z_]+)_pred\.npz: auc")
todo = sorted({m.groups() for m in map(pat.match, open(CHECKS)) if m})
runs = pd.read_csv(os.path.join(O, "final", "runs.csv")).set_index(["dataset", "scheme", "rep", "seed", "classifier"])
print("runs to rescore:", len(todo), flush=True)

cache = {}
MAX_FIT_SECONDS = float(os.environ.get("MAX_FIT_SECONDS", 1800))  # longer fits are not repeated

def features(ds, scheme, rep, seed):
    """Train/validation/test features exactly as rev.py built them for this run."""
    sp = rev.get_split(ARGS, ds, scheme, seed)
    if rep in ("string_kernel", "autoencoder", "wdgrl"):
        sys.path.insert(0, ARGS.prior_src)
        import prior_baselines as PB
        raw, _ = rev.load_raw(D, ds)
        alph = rev.ALPHABET[ds]
        if rep == "string_kernel":
            Z = PB.string_kernel_kpca(raw, sp, alph, k=3, n_components=ARGS.kpca)
        else:
            used = np.concatenate([sp["train"], sp["val"], sp["test"]])
            Lmax = max(len(raw[i]) for i in used)
            Oh = [PB.one_hot(raw, sp[k], alph, Lmax) for k in ("train", "val", "test")]
            _, y = rev.load_raw(D, ds)
            if rep == "autoencoder":
                Z = PB.autoencoder(Oh[0], Oh[1], Oh[2], seed)[:3]
            else:
                Z = PB.wdgrl(Oh[0], y[sp["train"]], Oh[1], Oh[1], Oh[2], seed)[:3]
        return [np.asarray(z) for z in Z], sp
    key = (ds, rep)
    if key not in cache:
        cache.clear()
        cache[key] = rev.load_X(ARGS, ds, rep)
    X = cache[key]
    return [X[sp["train"]], X[sp["val"]], X[sp["test"]]], sp

out = []
for ds, scheme, rep, seed, c in todo:
    seed = int(seed)
    t0 = time.time()
    rec = runs.loc[(ds, scheme, rep, seed, c)]
    rel = os.path.join(ds, scheme, rep, f"seed{seed}")
    d = next(os.path.join(r, rel) for r in roots if os.path.exists(os.path.join(r, rel, f"{c}_pred.npz")))
    base = {"dataset": ds, "scheme": scheme, "rep": rep, "seed": seed, "classifier": c, "auc_recorded": rec["auc"]}
    if os.path.exists(os.path.join(d, f"{c}_scores64.npz")):
        out.append({**base, "saved": True, "note": "float64 scores already stored"})
        continue
    fit_s = rec["train_seconds"] + (rec.get("embed_seconds_incl_fit") or 0 if rep in ("autoencoder", "wdgrl") else 0)
    if fit_s > MAX_FIT_SECONDS:
        out.append({**base, "saved": False, "note": f"not refitted: recorded fit time {fit_s:.0f} s"})
        print(json.dumps(out[-1]), flush=True)
        continue
    z = np.load(os.path.join(d, f"{c}_pred.npz"), allow_pickle=True)
    (Xtr, Xva, Xte), sp = features(ds, scheme, rep, seed)
    _, y = rev.load_raw(D, ds)
    from scipy import sparse
    is_sp = sparse.issparse(Xtr)
    nb_sparse = c == "NB" and is_sp and Xtr.shape[1] > 50000
    if c == "NB" and is_sp and not nb_sparse:
        Xtr, Xte = Xtr.toarray(), Xte.toarray()
    params = ast.literal_eval(rec["params"])
    m = rev.make(c, params, seed, is_sp and (c != "NB" or nb_sparse), 4)
    m.fit(Xtr, y[sp["train"]])
    pred = m.predict(Xte)
    sc = rev.class_scores(m, Xte)
    classes = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
    same_pred = bool(np.array_equal(pred.astype(str), z["y_pred"].astype(str)))
    met = rev.metrics(y[sp["test"]], pred, sc, classes)
    diff = max(abs(met[k] - rec[k]) for k in ("acc", "prec_w", "rec_w", "f1_w", "prec_m", "rec_m", "f1_m", "auc"))
    ok = bool(same_pred and diff < 1e-9)
    if ok:
        np.savez_compressed(os.path.join(d, f"{c}_scores64.npz"), test_idx=sp["test"], scores=sc, classes=classes)
    out.append({**base, "identical_predictions": same_pred, "max_metric_diff": diff,
                "auc_float64": met["auc"], "saved": ok, "seconds": round(time.time() - t0, 1)})
    print(json.dumps(out[-1]), flush=True)
res = pd.DataFrame(out)
res.to_csv(os.path.join(O, "final", "rescore.csv"), index=False)
print("rescored", len(res), "saved", int(res.saved.sum()), "not reproduced", int((~res.saved).sum()))

"""Export the run-level records behind every table and figure of the revised paper.

Usage: python export_records.py OUT_DIR DATA_ROOT RECORDS_DIR [EXTRA_RUNS_DIR ...]

RECORDS_DIR receives
  runs.csv                one row per reported classification run (the rows of final/runs.csv),
                          with the hyperparameters selected on the validation split, all metrics,
                          timings, SVM convergence, and the path of its prediction file
  predictions/            per-run test predictions: test indices, true and predicted labels,
                          class scores, and class order (*_pred.npz, as written by rev.py), and
                          float64 class scores where float32 rounding changes the ROC AUC
                          (*_scores64.npz, written by rescore.py)
  splits/                 train/validation/test indices of every split (row numbers of the
                          dataset files) for the duplicate-aware and the random scheme
  labels/<dataset>.csv    row number, class label, and sequence group (first 16 hex digits of
                          the MD5 of the cleaned sequence; identical sequences share a group)
  embedding_cost.csv      per-embedding computation time and memory recorded by rev.py embed
  bench.jsonl             single-core embedding timing benchmark (three repetitions)
  kernel/                 kernel approximation results
  SHA256SUMS              checksums of all files above
Machine names and file system paths are removed.
"""
import glob, hashlib, json, os, shutil, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev  # noqa: E402

O, D, R = sys.argv[1], sys.argv[2], sys.argv[3]
roots = [os.path.join(O, "runs")] + sys.argv[4:]
os.makedirs(R, exist_ok=True)

df = pd.read_csv(os.path.join(O, "final", "runs.csv"))
hosts = sorted(df["host"].dropna().unique()) if "host" in df else []
if "host" in df:
    df["server"] = df["host"].map({h: f"server{i + 1}" for i, h in enumerate(hosts)})
    df = df.drop(columns=["host"])
paths = []
for r in df.itertuples():
    rel = os.path.join(r.dataset, r.scheme, r.rep, f"seed{r.seed}", f"{r.classifier}_pred.npz")
    src = next((os.path.join(x, rel) for x in roots if os.path.exists(os.path.join(x, rel))), None)
    if src is None:
        sys.exit(f"missing prediction file: {rel}")
    dst = os.path.join(R, "predictions", rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    s64 = src.replace("_pred.npz", "_scores64.npz")
    if os.path.exists(s64):
        shutil.copy2(s64, dst.replace("_pred.npz", "_scores64.npz"))
    paths.append(os.path.join("predictions", rel))
df["pred_file"] = paths
df.to_csv(os.path.join(R, "runs.csv"), index=False)
print("runs", len(df), "prediction files copied", len(paths))

shutil.copytree(os.path.join(O, "splits"), os.path.join(R, "splits"), dirs_exist_ok=True)
os.makedirs(os.path.join(R, "labels"), exist_ok=True)
for ds in rev.DATASETS:
    raw, y = rev.load_raw(D, ds)
    seqs, _, _ = rev.clean(raw, rev.ALPHABET[ds])
    pd.DataFrame({"row": range(len(y)), "label": y,
                  "group": [hashlib.md5(s.encode()).hexdigest()[:16] for s in seqs]}) \
        .to_csv(os.path.join(R, "labels", f"{ds}.csv"), index=False)

keep = ["dataset", "rep", "shape", "sparse", "embed_seconds", "peak_rss_mb", "baseline_rss_mb",
        "stored_mb", "threads"]
cost = []
for f in sorted(glob.glob(os.path.join(O, "emb", "*", "*", "meta.json"))):
    m = json.load(open(f))
    row = {k: m.get(k) for k in keep}
    for name, t in (m.get("timing_files") or {}).items():
        for k, v in t.items():
            if isinstance(v, (int, float, str)) and not str(v).startswith("/"):
                row[f"{name.split('.')[0]}:{k}"] = v
    cost.append(row)
pd.DataFrame(cost).replace({h: f"server{i + 1}" for i, h in enumerate(hosts)}) \
    .to_csv(os.path.join(R, "embedding_cost.csv"), index=False)

bench = os.path.join(O, "final", "bench.jsonl")
if os.path.exists(bench):
    with open(bench) as fi, open(os.path.join(R, "bench.jsonl"), "w") as fo:
        for line in fi:
            if not line.startswith("{"):
                continue  # end-of-run marker
            d = json.loads(line)
            for k in [k for k, v in d.items() if k in ("host", "args", "out", "data_root")
                      or (isinstance(v, str) and v.startswith("/"))]:
                d.pop(k)
            d = {k: {h: f"server{i + 1}" for i, h in enumerate(hosts)}.get(v, v) if isinstance(v, str) else v
                 for k, v in d.items()}
            fo.write(json.dumps(d) + "\n")
os.makedirs(os.path.join(R, "kernel"), exist_ok=True)
for f in glob.glob(os.path.join(O, "kernel", "*.json")):
    shutil.copy2(f, os.path.join(R, "kernel", os.path.basename(f)))
for f in glob.glob(os.path.join(O, "kernel_p4999", "kernel", "*.json")):
    shutil.copy2(f, os.path.join(R, "kernel", "p4999_" + os.path.basename(f)))

with open(os.path.join(R, "SHA256SUMS"), "w") as fh:
    for root, _, files in sorted(os.walk(R)):
        for name in sorted(files):
            p = os.path.join(root, name)
            if name != "SHA256SUMS":
                fh.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, R)}\n")
print("wrote", R)

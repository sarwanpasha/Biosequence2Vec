"""Sequential timing benchmark for the embedding methods (one method per process, one thread).

usage: python bench.py DATASET REP REPEAT >> bench.jsonl
Reports wall time and peak resident memory of the embedding step only (data loading excluded).
"""
import json
import os
import resource
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import rev  # noqa: E402

ds, rep, repeat = sys.argv[1], sys.argv[2], int(sys.argv[3])


class A:
    data_root = os.environ.get("BS2V_DATA", "data")


seqs, y, alphabet = rev.load(A, ds)
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
t0 = time.perf_counter()
if rep == "bs2v":
    X = rev.bs2v(seqs, alphabet, k=3, t=1000, p=rev.P_LARGE, seed=0)
elif rep == "bs2v_p4999":
    X = rev.bs2v(seqs, alphabet, k=3, t=1000, p=4999, seed=0)
elif rep == "cs":
    X = rev.count_sketch(seqs, alphabet, k=3, t=1000, p=rev.P_LARGE, seed=0)
elif rep == "fh":
    X = rev.feature_hasher(seqs, alphabet, k=3, t=1000)
elif rep == "spectrum":
    X, _ = rev.count_matrix(seqs, 3, alphabet)
elif rep == "spaced":
    X = rev.spaced_kmers(seqs, alphabet)
elif rep == "pwm2vec":
    X = rev.pwm2vec(seqs, alphabet)
else:
    raise ValueError(rep)
secs = time.perf_counter() - t0
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
from scipy import sparse  # noqa: E402
nbytes = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) if sparse.issparse(X) else np.asarray(X, np.float32).nbytes
print(json.dumps({"dataset": ds, "rep": rep, "repeat": repeat, "n": len(seqs), "dim": int(X.shape[1]),
                  "seconds": secs, "ms_per_seq": 1000 * secs / len(seqs), "peak_rss_mb": rss1,
                  "rss_after_load_mb": rss0, "stored_mb": nbytes / 2**20, "host": os.uname().nodename}),
      flush=True)

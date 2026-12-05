"""Write task files (one shell command per line) for rev.py's parallel runner.

Usage: python make_tasks.py OUT_DIR [PY] [THREADS]
Each line ends with '#done:<marker>' so finished tasks are skipped on restart.
"""

import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
PY = sys.argv[2] if len(sys.argv) > 2 else "python"
TH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
REV = Path(__file__).resolve().parent / "rev.py"
ENV = f"OMP_NUM_THREADS={TH} OPENBLAS_NUM_THREADS={TH} MKL_NUM_THREADS={TH}"
BASE = f"{ENV} {PY} {REV} --out {OUT} --n_jobs {TH} --grid_jobs 4"
PL = 2147483647
DS = ["spike7k", "coronavirus_host", "human_dna"]
PROT = ["spike7k", "coronavirus_host"]
PLM = {"spike7k": ["esm2_650m", "prott5_xl_u50", "seqvec"],
       "coronavirus_host": ["esm2_650m", "prott5_xl_u50", "seqvec"],
       "human_dna": ["nt_v2_500m"]}
SEEDS = range(10)
ALL7 = "SVM,NB,MLP,KNN,RF,LR,DT"


def emb(ds, rep, name, extra=""):
    return f"{BASE} embed --dataset {ds} --rep {rep} {extra} #done:{OUT}/emb/{ds}/{name}/meta.json"


def clf(ds, name, scheme, seed, clfs=ALL7):
    last = clfs.split(",")[-1]
    return (f"{BASE} classify --dataset {ds} --repname {name} --scheme {scheme} --seed {seed} "
            f"--classifiers {clfs} #done:{OUT}/runs/{ds}/{scheme}/{name}/seed{seed}/{last}.json")


# slowest classifiers first so the long fits start early and the tail is short
ORDER = ["SVM", "MLP", "LR", "KNN", "RF", "LR_raw", "NB", "DT"]


def per_clf(lines):
    """Split multi-classifier classify lines into one task per classifier."""
    out = []
    for line in lines:
        cmd, _, marker = line.partition(" #done:")
        head, _, rest = cmd.partition("--classifiers ")
        clfs = rest.split()[0].split(",")
        mdir = marker.rsplit("/", 1)[0]
        for c in clfs:
            out.append((ORDER.index(c), f"{head}--classifiers {c} #done:{mdir}/{c}.json"))
    return [l for _, l in sorted(out, key=lambda x: x[0])]


main_emb, main_clf, rand_clf, prior, abl_emb, abl_clf, kern = [], [], [], [], [], [], []
for ds in DS:
    reps = [("bs2v", f"bs2v_k3_t1000_p{PL}", ""), ("bs2v", "bs2v_k3_t1000_p4999", "--p 4999"),
            ("spectrum", "spectrum_k3", ""), ("cs", f"cs_k3_t1000_p{PL}", ""),
            ("fh", "fh_k3_t1000", ""), ("spaced", "spaced", ""), ("pwm2vec", "pwm2vec", "")]
    reps += [("plm", f"plm_{m}", f"--plm {m}") for m in PLM[ds]]
    for rep, name, extra in reps:
        main_emb.append(emb(ds, rep, name, extra))
        clfs = ALL7 + (",LR_raw" if rep in ("bs2v", "spectrum") else "")
        for s in SEEDS:
            main_clf.append(clf(ds, name, "grouped", s, clfs))
    for name in [f"bs2v_k3_t1000_p{PL}", "spectrum_k3", "fh_k3_t1000"]:
        for s in SEEDS:
            rand_clf.append(clf(ds, name, "random", s))
    for s in SEEDS:
        prior.append(f"{BASE} prior --dataset {ds} --scheme grouped --seed {s} --classifiers {ALL7} "
                     f"#done:{OUT}/runs/{ds}/grouped/wdgrl/seed{s}/DT.json")
    # ablation over k and t (RF and scaled LR, 5 seeds)
    ts = [16, 32, 64, 50, 100, 250, 500, 1000, 2000]
    for k in [3, 4, 5, 6, 7]:
        name = f"spectrum_k{k}"
        if k != 3:
            abl_emb.append(emb(ds, "spectrum", name, f"--k {k}"))
        for s in range(5):
            abl_clf.append(clf(ds, name, "grouped", s, "RF,LR"))
        for t in ts:
            for rep in ("bs2v", "fh"):
                name = f"{rep}_k{k}_t{t}" + (f"_p{PL}" if rep == "bs2v" else "")
                if not (k == 3 and t == 1000):
                    abl_emb.append(emb(ds, rep, name, f"--k {k} --t {t}"))
                for s in range(5):
                    abl_clf.append(clf(ds, name, "grouped", s, "RF,LR"))
    kern.append(f"{BASE} kernel --dataset {ds} --ks 3,4,5,6,7 --ts {','.join(map(str, ts))} "
                f"--ps {PL} --pairs 3000 --reps 3 #done:{OUT}/kernel/{ds}.json")
    kern.append(f"{BASE} kernel --dataset {ds} --ks 3 --ts {','.join(map(str, ts))} --ps 4999 "
                f"--pairs 3000 --reps 3 --out {OUT}/kernel_p4999 #done:{OUT}/kernel_p4999/kernel/{ds}.json")

OUT.mkdir(parents=True, exist_ok=True)
# fill-in: naive Bayes on spaced k-mers (sparse), protein ablation at t = 16, 32, 64, prior baselines with
# the 500-iteration SVM (convergence recorded)
fill = [clf(ds, "spaced", "grouped", s, "NB").replace("classify", "classify --force", 1) for ds in PROT for s in SEEDS]
for ds in PROT:
    for k in [3, 4, 5, 6, 7]:
        for t in [16, 32, 64]:
            for rep in ("bs2v", "fh"):
                name = f"{rep}_k{k}_t{t}" + (f"_p{PL}" if rep == "bs2v" else "")
                fill.append(emb(ds, rep, name, f"--k {k} --t {t}").split(" #done:")[0] + " && " + " && ".join(
                    clf(ds, name, "grouped", s, "RF,LR").split(" #done:")[0] for s in range(5))
                    + f" #done:{OUT}/runs/{ds}/grouped/{name}/seed4/LR.json")
(OUT / "f1_fill.txt").write_text("\n".join(fill) + "\n")
fp = [f"{BASE} prior --force --dataset {ds} --scheme grouped --seed {s} --prior_reps {r} --classifiers {ALL7} "
      f"#done:{OUT}/runs/{ds}/grouped/{r}/seed{s}/svm500.flag"
      for r in ("autoencoder", "wdgrl", "string_kernel") for ds in DS for s in SEEDS]
(OUT / "f2_prior500.txt").write_text("\n".join(fp) + "\n")
# per-dataset, per-classifier task files for the main and random comparisons
for ds in DS:
    (OUT / f"p2_main_{ds}.txt").write_text("\n".join(per_clf([l for l in main_clf if f"--dataset {ds} " in l])) + "\n")
(OUT / "p3_random.txt").write_text("\n".join(per_clf(rand_clf)) + "\n")
# prior baselines, one task per (dataset, seed, method), in reverse order of t4
pr = [f"{BASE} prior --dataset {ds} --scheme grouped --seed {s} --prior_reps {r} --classifiers {ALL7} "
      f"#done:{OUT}/runs/{ds}/grouped/{r}/seed{s}/DT.json"
      for ds in DS for s in SEEDS for r in ("string_kernel", "autoencoder", "wdgrl")]
(OUT / "p4_prior_rev.txt").write_text("\n".join(pr[::-1]) + "\n")
for fname, lines in [("t1_main_emb", main_emb), ("t2_main_clf", main_clf), ("t3_random_clf", rand_clf),
                     ("t4_prior", prior), ("t5_abl_emb", abl_emb), ("t6_abl_clf", abl_clf),
                     ("t7_kernel", kern)]:
    (OUT / f"{fname}.txt").write_text("\n".join(lines) + "\n")
    print(fname, len(lines))

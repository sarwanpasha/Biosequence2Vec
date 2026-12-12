"""Audit of the result tables of the first submission (Tables 1-3 of the manuscript as first submitted).

Usage: python audit_first_submission.py FIRST_SUBMISSION_TEXT
FIRST_SUBMISSION_TEXT is the output of `pdftotext -layout` on the first-submission PDF. The script
extracts every row of the three result tables and checks each against constraints that hold for any
correct computation over 5 runs:
  impossible_sd   the sample standard deviation of 5 non-negative values cannot exceed sqrt(5) times
                  their mean (allowing 0.005 for rounding of each displayed value);
  acc_ne_recall   support-weighted recall equals accuracy in single-label classification;
  f1_above_bound  with the same class weights, weighted F1 <= (weighted precision + weighted recall)/2
                  (allowing 0.01 for rounding of the displayed values).
It writes first_submission_tables.csv (the extracted values) and first_submission_audit.csv.
"""
import math, re, sys
import pandas as pd

txt = open(sys.argv[1]).read().splitlines()
titles = {"spike7k": "Spike7k Classification", "human_dna": "Human DNA Classification",
          "coronavirus_host": "Coronavirus Host Classification"}
emb_order = ["Spike2Vec", "PWM2Vec", "String Kernel", "WDGRL", "Spaced k-mers", "Auto-Encoder", "SeqVec",
             "ProteinBERT", "BioSequence2Vec"]
row_re = re.compile(r"(SVM|NB|MLP|KNN|RF|LR|DT|—)\s+" + r"([\d.]+)\s+" * 6 + r"([\d.]+)\s*±\s*([\d.]+)")
rows = []
for ds, title in titles.items():
    s = next(i for i, l in enumerate(txt) if l.lstrip().startswith("Table") and title in l)
    found = [m.groups() for m in map(row_re.search, txt[s:s + 90]) if m][:57]
    assert len(found) == 57, (ds, len(found))
    i = 0
    for e in emb_order:
        n = 1 if e == "ProteinBERT" else 7
        for c, acc, p, r, f1w, f1m, auc, t, sd in found[i:i + n]:
            rows.append(dict(dataset=ds, embedding=e, classifier=c, acc=float(acc), prec_w=float(p),
                             rec_w=float(r), f1_w=float(f1w), f1_m=float(f1m), auc=float(auc),
                             time_mean=float(t), time_sd=float(sd)))
        i += n
df = pd.DataFrame(rows)
df.to_csv("first_submission_tables.csv", index=False)
df["impossible_sd"] = df.time_sd > math.sqrt(5) * (df.time_mean + 0.005) + 0.005
df["acc_ne_recall"] = (df.acc - df.rec_w).abs() > 1e-9
df["f1_above_bound"] = df.f1_w > (df.prec_w + df.rec_w) / 2 + 0.01
df["time_cv"] = df.time_sd / df.time_mean
df.to_csv("first_submission_audit.csv", index=False)
print(len(df), "table rows")
for k in ["impossible_sd", "acc_ne_recall", "f1_above_bound"]:
    bad = df[df[k]]
    print(f"\n{k}: {len(bad)}")
    if len(bad):
        print(bad[["dataset", "embedding", "classifier", "acc", "prec_w", "rec_w", "f1_w", "time_mean", "time_sd"]].to_string(index=False))

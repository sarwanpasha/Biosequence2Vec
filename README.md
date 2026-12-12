# Run-level records of the revised experiments

The `records` branch of this repository contains every record needed to recompute the results
reported in the revised manuscript. It is kept on a separate branch so that cloning the package
stays small. To obtain it:

```bash
git clone --branch records --single-branch https://github.com/sarwanpasha/Biosequence2Vec.git bs2v_records
```

## Contents

| Path | Content |
|---|---|
| `runs.csv` | One row for each of the 6,070 classification runs reported in the paper: dataset, split scheme (`grouped` = duplicate-aware, `random`), embedding, split seed, classifier, the hyperparameters selected on the validation split, every metric, training, tuning and prediction time, SVM convergence, and the path of the prediction file. |
| `predictions/` | For every run, `<classifier>_pred.npz` with the test indices, true and predicted labels, class scores (float32) and class order. For runs in which rounding the scores to float32 changes the ROC AUC, `<classifier>_scores64.npz` holds the float64 scores. |
| `splits/` | Train, validation and test indices (row numbers of the dataset files) of the 10 duplicate-aware and 10 random splits of each dataset. |
| `labels/` | For each dataset, the class label of every row and its sequence group (first 16 hexadecimal digits of the MD5 hash of the cleaned sequence; identical sequences share a group). Sequences are not included because the GISAID terms of use do not permit redistribution. |
| `embedding_cost.csv`, `bench.jsonl` | Time and memory of computing each embedding, and the single-core timing benchmark (three repetitions) behind the cost table. |
| `kernel/` | Kernel approximation results for every `k`, `t` and `p`. |
| `recomputed/` | Output of `verify.py` on these records (summary tables, t-tests, ablation, effect of duplicates, SVM convergence, split coverage, and the list of failed checks). |
| `SHA256SUMS` | Checksums of all files. |

## Verification

With the scripts in `experiments/` of the `main` branch:

```bash
python experiments/verify.py bs2v_records
```

checks every prediction file against its split and the dataset labels, checks that no sequence
group appears in more than one partition of a duplicate-aware split, recomputes every metric of
every run from the predictions and compares it with `runs.csv`, checks that accuracy equals
weighted recall in every run, and recomputes all summaries reported in the paper (means and
standard deviations over splits, corrected resampled t-tests with Holm adjustment, the k/t
ablation over the five ablation splits with p = 2^31 - 1, the effect of duplicates, and SVM
convergence). `python experiments/test_rev.py` runs the unit tests of the experiment code.

ROC AUC is recomputed from the float64 scores where they are provided. A small number of runs
could not be refitted to obtain float64 scores, either because the fit is not repeatable bit for
bit (neural network training) or because it takes several hours; these runs are listed in
`rescore.csv`, and their ROC AUC can be checked only from the float32 scores.

"""
Blind baseline (Das et al. stacking classifier) on the team's shared protocol.

Protocol (identical to the MIA scoring in mia_score.py):
  - rows sorted by sample_idx; StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
  - out-of-fold blind score for every sample
  - AUROC and pooled-ROC TPR@1%FPR on all 2,000 samples, averaged over the 3 seeds
  - NEW: calibrated TPR@1%FPR. For test fold k, the 1%-FPR threshold is the 99th
    percentile of the out-of-fold scores of the 800 non-members in the other four folds
    (none of them is in fold k), and it is applied to fold k. True and false positives are
    pooled over the five test folds; the realized FPR is reported next to the TPR.

Examples (run inside Blind-MIA-main):
  python blind_shared_folds.py
  python blind_shared_folds.py --ext_dir matched_jsonl --neg_dir "" --out_dir results_matched

Outputs (in --out_dir):
  blind_shared_extension.csv   per (base, replace, rate): mean/std over seeds
  blind_shared_negctrl.csv     per domain at r = 0, with a 95% bootstrap CI (seed 0)
  blind_shared_oof_scores.csv  per sample: fold, out-of-fold score, text_sha256
                               (text_sha256 is the same key Xuan's MIA scores use)
"""

import argparse
import glob
import hashlib
import os
import re

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold

from domain_mixture import train_classifier

N_SPLITS = 5
FOLD_SEED = 0
FPR_BUDGET = 1.0  # percent
N_BOOT = 1000

NAME_RE = re.compile(r"(?P<base>.+?)__(?P<replace>.+?)__rate(?P<rate>[0-9.]+)__seed(?P<seed>\d+)__data\.jsonl$")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fold_ids(y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=FOLD_SEED)
    folds = np.full(len(y), -1)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[te] = k
    return folds


def oof_scores(texts, y, folds):
    oof = np.zeros(len(y))
    for k in range(N_SPLITS):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        _, _, proba = train_classifier([texts[i] for i in tr], [texts[i] for i in te],
                                       [y[i] for i in tr], [y[i] for i in te], FPR_BUDGET)
        oof[te] = proba
    return oof


def tpr_at_fpr_roc(y, s, budget=FPR_BUDGET):
    fpr, tpr, _ = metrics.roc_curve(y, s)
    return float(np.interp(budget / 100, fpr, tpr))


def calibrated_tpr(y, s, folds, budget=FPR_BUDGET):
    """Threshold from the non-members of the other folds, applied to test fold k; counts pooled."""
    y, s = np.asarray(y), np.asarray(s)
    tp = fn = fp = tn = 0
    for k in range(N_SPLITS):
        cal = (folds != k) & (y == 0)
        thr = np.quantile(s[cal], 1 - budget / 100)
        te = folds == k
        pred = s[te] > thr
        tp += int(np.sum(pred & (y[te] == 1)))
        fn += int(np.sum(~pred & (y[te] == 1)))
        fp += int(np.sum(pred & (y[te] == 0)))
        tn += int(np.sum(~pred & (y[te] == 0)))
    return tp / (tp + fn), fp / (fp + tn)


def bootstrap_ci(y, s, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        vals.append(metrics.roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_folder(folder, kind):
    rows, score_rows = [], []
    files = sorted(glob.glob(os.path.join(folder, "*__data.jsonl"))) if folder else []
    if not files:
        print(f"No data.jsonl files in '{folder}', skipped.")
        return pd.DataFrame(), pd.DataFrame()
    for path in files:
        m = NAME_RE.search(os.path.basename(path))
        if not m:
            continue
        info = m.groupdict()
        d = pd.read_json(path, lines=True).sort_values("sample_idx").reset_index(drop=True)
        texts, y = d["text"].tolist(), d["label"].to_numpy()
        folds = fold_ids(y)
        oof = oof_scores(texts, list(y), folds)
        auc = metrics.roc_auc_score(y, oof)
        tpr_roc = tpr_at_fpr_roc(y, oof)
        tpr_cal, fpr_cal = calibrated_tpr(y, oof, folds)
        row = {"kind": kind, "base": info["base"], "replace": info["replace"],
               "rate": float(info["rate"]), "seed": int(info["seed"]), "auroc": auc,
               "tpr_at_1pct_fpr": tpr_roc, "tpr_cal": tpr_cal, "fpr_cal": fpr_cal}
        if kind == "negctrl" and int(info["seed"]) == 0:
            row["ci_low"], row["ci_high"] = bootstrap_ci(y, oof)
        rows.append(row)
        score_rows.append(pd.DataFrame({"kind": kind, "base": info["base"], "replace": info["replace"],
                                        "rate": float(info["rate"]), "seed": int(info["seed"]),
                                        "sample_idx": d["sample_idx"], "fold": folds, "label": y,
                                        "source": d["source"], "blind_score": oof,
                                        "text_sha256": [sha(t) for t in texts]}))
        print(f"{os.path.basename(path)}  AUROC={auc:.3f}  TPR@1%(ROC)={tpr_roc * 100:.1f}%  "
              f"TPR@1%(calibrated)={tpr_cal * 100:.1f}% at FPR={fpr_cal * 100:.1f}%")
    return pd.DataFrame(rows), pd.concat(score_rows, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ext_dir", default="results_extension")
    p.add_argument("--neg_dir", default="results_negctrl")
    p.add_argument("--out_dir", default="results_shared")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ext, ext_scores = run_folder(args.ext_dir, "extension")
    neg, neg_scores = run_folder(args.neg_dir, "negctrl")

    cols = dict(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                tpr_mean=("tpr_at_1pct_fpr", "mean"), tpr_cal_mean=("tpr_cal", "mean"),
                fpr_cal_mean=("fpr_cal", "mean"))
    if not ext.empty:
        s = ext.groupby(["base", "replace", "rate"]).agg(**cols).reset_index()
        s.round(4).to_csv(os.path.join(args.out_dir, "blind_shared_extension.csv"), index=False)
        print("\nExtension (mean over seeds):")
        print(s.round(3).to_string(index=False))
    if not neg.empty:
        n = neg.groupby("base").agg(**cols, ci_low=("ci_low", "first"), ci_high=("ci_high", "first")).reset_index()
        n.round(4).to_csv(os.path.join(args.out_dir, "blind_shared_negctrl.csv"), index=False)
        print("\nNegative control (mean over seeds; CI from seed 0):")
        print(n.round(3).to_string(index=False))

    scores = [x for x in (ext_scores, neg_scores) if not x.empty]
    if scores:
        pd.concat(scores, ignore_index=True).to_csv(
            os.path.join(args.out_dir, "blind_shared_oof_scores.csv"), index=False)
    print(f"\nSaved results to {args.out_dir}/")


if __name__ == "__main__":
    main()

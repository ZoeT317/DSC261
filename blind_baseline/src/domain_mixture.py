"""
Blind baseline under a controlled domain-mixture shift (DSC 261 project).

For each replacement rate r, a fraction r of the base-domain non-members is
replaced by non-members from another domain. Members are never changed.
  r = 0   -> negative control (members and non-members from the same
             distribution, expected AUROC ~ 0.5)
  r = 1   -> all non-members come from another domain (maximal shift)

The classifier is the bag-of-words 'stack' model from Das et al.
(bag_of_words.py), copied here so it can also return per-sample scores.
Its hyperparameters are FIXED across all rates, so that changes in
performance come from the data, not from re-tuning.

Example (Windows PowerShell, run inside Blind-MIA-main):
  python domain_mixture.py --base "wikipedia_(en)" --replace github
  python domain_mixture.py --base "wikipedia_(en)" --replace arxiv --seeds 0 1 2

Outputs (in results/):
  <base>__<replace>__summary.csv   one row per (rate, seed, split)
  <base>__<replace>__scores.csv    per-sample scores on the test split,
                                   for the evaluation/analysis teammate
  <base>__<replace>__rate<r>__seed<s>__data.jsonl
                                   the exact texts used (sample_idx, label,
                                   source, text), so MIA scores can be
                                   computed on the same samples
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB

from mimir_loader import load_mimir

# Same classifier as the 'stack' model in Das et al.'s bag_of_words.py,
# with the hyperparameters their code uses for temporal_arxiv.
MAX_FEATURES = 62


def train_classifier(X_train, X_test, y_train, y_test, fpr_budget):
    """Fit the bag-of-words stack model; return AUROC, TPR@fpr_budget%, test scores."""
    converter = CountVectorizer(max_features=MAX_FEATURES)
    X_train_vec = pd.DataFrame(converter.fit_transform(X_train).toarray())
    X_test_vec = pd.DataFrame(converter.transform(X_test).toarray())

    estimators = [
        ("random", RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)),
        ("gaussian", GaussianNB()),
        ("multi", MultinomialNB()),
        ("gradient", GradientBoostingClassifier(n_estimators=50, learning_rate=1.0, max_depth=5, random_state=42)),
    ]
    model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(random_state=42))
    model.fit(X_train_vec, y_train)
    proba = model.predict_proba(X_test_vec)[:, 1]

    fpr, tpr, _ = metrics.roc_curve(y_test, proba)
    auc = metrics.auc(fpr, tpr)
    tpr_low = float(np.interp(fpr_budget / 100, fpr, tpr))
    return auc, tpr_low, proba


def word_len(texts):
    return np.array([len(t.split()) for t in texts])


def build_mixture(base_nonmembers, replace_nonmembers, rate, rng):
    """Replace round(rate * n) base non-members with replacement-domain ones."""
    n = len(base_nonmembers)
    k = int(round(rate * n))
    if k > len(replace_nonmembers):
        raise ValueError(f"Need {k} replacement texts but only {len(replace_nonmembers)} available.")
    replace_idx = set(rng.choice(n, size=k, replace=False).tolist())
    donor = rng.choice(len(replace_nonmembers), size=k, replace=False)

    texts, source = [], []
    d = 0
    for i in range(n):
        if i in replace_idx:
            texts.append(replace_nonmembers[donor[d]])
            source.append("replace")
            d += 1
        else:
            texts.append(base_nonmembers[i])
            source.append("base")
    return texts, source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="wikipedia_(en)", help="MIMIR domain for members and base non-members")
    p.add_argument("--replace", default="github", help="MIMIR domain whose non-members are mixed in")
    p.add_argument("--split", default="ngram_13_0.8", help="MIMIR split (same-distribution setting)")
    p.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--splits_per_seed", type=int, default=5, help="random train/test splits per seed")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--fpr_budget", type=float, default=1.0)
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    members, base_nonmembers = load_mimir(args.base, args.split)
    _, replace_nonmembers = load_mimir(args.replace, args.split)

    print(f"members={len(members)}  base non-members={len(base_nonmembers)}  "
          f"replacement non-members={len(replace_nonmembers)}")
    print(f"mean words: members={word_len(members).mean():.1f}  "
          f"base non-members={word_len(base_nonmembers).mean():.1f}  "
          f"replacement non-members={word_len(replace_nonmembers).mean():.1f}")

    summary_rows, score_rows = [], []

    for rate in args.rates:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            nonmembers, source = build_mixture(base_nonmembers, replace_nonmembers, rate, rng)

            X = members + nonmembers
            y = [1] * len(members) + [0] * len(nonmembers)
            src = ["member"] * len(members) + source
            idx = np.arange(len(X))

            # Save the exact samples so the MIA scoring can use the same texts.
            data_tag = f"{args.base}__{args.replace}".replace("(", "").replace(")", "")
            pd.DataFrame({"sample_idx": idx, "label": y, "source": src, "text": X}).to_json(
                os.path.join(args.out_dir, f"{data_tag}__rate{rate:g}__seed{seed}__data.jsonl"),
                orient="records", lines=True, force_ascii=False)

            for s in range(args.splits_per_seed):
                split_seed = seed * 1000 + s
                tr, te = train_test_split(idx, test_size=args.test_size,
                                          stratify=y, random_state=split_seed)
                X_tr = [X[i] for i in tr]
                X_te = [X[i] for i in te]
                y_tr = [y[i] for i in tr]
                y_te = [y[i] for i in te]

                auc, tpr, proba = train_classifier(X_tr, X_te, y_tr, y_te, args.fpr_budget)

                summary_rows.append({"base": args.base, "replace": args.replace, "rate": rate,
                                     "seed": seed, "split": s, "auroc": auc,
                                     f"tpr_at_{args.fpr_budget:g}pct_fpr": tpr})
                for j, i in enumerate(te):
                    score_rows.append({"rate": rate, "seed": seed, "split": s, "sample_idx": int(i),
                                       "label": y[i], "source": src[i], "score": float(proba[j])})

            seed_rows = [r for r in summary_rows if r["rate"] == rate and r["seed"] == seed]
            print(f"rate={rate:.2f} seed={seed}  AUROC={np.mean([r['auroc'] for r in seed_rows]):.3f}")

    tag = f"{args.base}__{args.replace}".replace("(", "").replace(")", "")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(args.out_dir, f"{tag}__summary.csv"), index=False)
    pd.DataFrame(score_rows).to_csv(os.path.join(args.out_dir, f"{tag}__scores.csv"), index=False)

    tpr_col = f"tpr_at_{args.fpr_budget:g}pct_fpr"
    table = summary.groupby("rate")[["auroc", tpr_col]].agg(["mean", "std"])
    print("\nSummary over seeds x splits:")
    print(table.round(3))


if __name__ == "__main__":
    main()
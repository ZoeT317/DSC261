"""
What separates GitHub members from non-members? (negative control, r = 0)

Run inside Blind-MIA-main after blind_shared_folds.py:
  python github_features.py

Prints and saves (in results_github/):
  1. words whose document frequency differs most between members and non-members
     (smoothed log-odds; positive = more common in members)
  2. how often boilerplate keywords (license, copyright, ...) appear in each group
  3. the same, restricted to the members the blind baseline flags confidently
     (score above the 99th percentile of non-member scores = the TPR@1%FPR members)
  4. text length of those confidently flagged members
"""

import glob
import os
import re

import numpy as np
import pandas as pd

DATA_GLOB = "results_negctrl/github__*__rate0__seed0__data.jsonl"
SCORES = "results_shared/blind_shared_oof_scores.csv"
OUT_DIR = "results_github"
KEYWORDS = ["license", "copyright", "licensed", "permission", "warranty", "gnu", "apache",
            "mit", "author", "include", "import", "package", "http", "www"]
TOKEN = re.compile(r"[a-z_][a-z0-9_]+")


def doc_tokens(text):
    return set(TOKEN.findall(text.lower()))


def log_odds(member_sets, nonmember_sets, min_docs=20):
    vocab = {}
    for s in member_sets:
        for w in s:
            vocab.setdefault(w, [0, 0])[0] += 1
    for s in nonmember_sets:
        for w in s:
            vocab.setdefault(w, [0, 0])[1] += 1
    nm, nn = len(member_sets), len(nonmember_sets)
    rows = []
    for w, (a, b) in vocab.items():
        if a + b < min_docs:
            continue
        pa, pb = (a + 0.5) / (nm + 1), (b + 0.5) / (nn + 1)
        rows.append((w, a / nm, b / nn, np.log(pa / (1 - pa)) - np.log(pb / (1 - pb))))
    return pd.DataFrame(rows, columns=["word", "member_doc_freq", "nonmember_doc_freq", "log_odds"])


def keyword_table(groups):
    rows = []
    for kw in KEYWORDS:
        rows.append({"keyword": kw, **{g: np.mean([kw in s for s in sets]) for g, sets in groups.items()}})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        raise SystemExit(f"No file matches {DATA_GLOB}")
    print(f"Using {files[0]}")
    d = pd.read_json(files[0], lines=True).sort_values("sample_idx").reset_index(drop=True)
    d["tokens"] = d["text"].map(doc_tokens)
    d["words"] = d["text"].str.split().str.len()
    mem, non = d[d.label == 1], d[d.label == 0]

    lo = log_odds(list(mem.tokens), list(non.tokens)).sort_values("log_odds")
    lo.to_csv(os.path.join(OUT_DIR, "github_word_log_odds.csv"), index=False)
    print("Most member-indicative words:")
    print(lo.tail(20).iloc[::-1].round(3).to_string(index=False))
    print("\nMost non-member-indicative words:")
    print(lo.head(10).round(3).to_string(index=False))

    groups = {"members": list(mem.tokens), "nonmembers": list(non.tokens)}
    if os.path.exists(SCORES):
        sc = pd.read_csv(SCORES)
        sc = sc[(sc.kind == "negctrl") & (sc.base == "github") & (sc.seed == 0)]
        sc = sc.sort_values("sample_idx").reset_index(drop=True)
        d["blind_score"] = sc["blind_score"].to_numpy()
        thr = np.quantile(d.loc[d.label == 0, "blind_score"], 0.99)
        flagged = d[(d.label == 1) & (d.blind_score > thr)]
        groups["flagged_members"] = list(flagged.tokens)
        print(f"\n{len(flagged)} members ({len(flagged) / len(mem):.1%}) score above the 1%-FPR threshold.")
        print(f"Mean words: flagged members {flagged.words.mean():.1f}, all members {mem.words.mean():.1f}, "
              f"non-members {non.words.mean():.1f}")
        flagged[["sample_idx", "blind_score", "words", "text"]].to_csv(
            os.path.join(OUT_DIR, "github_flagged_members.csv"), index=False)
        lo_f = log_odds(list(flagged.tokens), list(non.tokens), min_docs=5).sort_values("log_odds")
        lo_f.to_csv(os.path.join(OUT_DIR, "github_flagged_log_odds.csv"), index=False)
        print("\nWords most over-represented in flagged members vs. non-members:")
        print(lo_f.tail(15).iloc[::-1].round(3).to_string(index=False))
    else:
        print(f"\n{SCORES} not found: run blind_shared_folds.py first for the flagged-member analysis.")

    kt = keyword_table(groups)
    kt.to_csv(os.path.join(OUT_DIR, "github_keywords.csv"), index=False)
    print("\nShare of texts containing each keyword:")
    print(kt.round(3).to_string(index=False))
    print(f"\nSaved tables to {OUT_DIR}/")


if __name__ == "__main__":
    main()

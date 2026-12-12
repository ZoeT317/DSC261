#!/usr/bin/env python3
"""Target-model membership-inference scoring for the DSC 261 domain-mixture study.

Steps
-----
1. Collect every mixture JSONL (Zoe's `results_extension` + `results_negctrl`,
   optionally April's word-length-matched folder) and de-duplicate texts by SHA-256.
   Each text is tagged with the MIMIR domain it came from.
2. Score each unique text once per model with LOSS (mean token NLL) and
   Min-K% (mean of the lowest K% token log-probs, K=20% by default).
   Scores are cached per model, so the run can be interrupted and resumed.
3. Join scores back onto every mixture file and compute AUROC and TPR@1%FPR,
   both on all 2,000 samples and on 5 stratified folds (same format as the
   blind-baseline summaries), plus an aggregate table by pair / rate.
   The blind bag-of-words baseline is trained/scored on the same folds
   (out-of-fold predictions), so MIA and blind are compared on identical samples.
4. Write per-domain member / non-member loss statistics.

Score convention: higher = "more likely member" for every attack
(loss_score = -loss, mink_score = mean of the lowest-K log-probs).

Example
-------
python scripts/mia_score.py --models EleutherAI/pythia-160m
python scripts/mia_score.py --models EleutherAI/pythia-160m --limit 50   # smoke test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
FILE_RE = re.compile(r"^(?P<base>.+?)__(?P<replace>.+?)__rate(?P<rate>[0-9.]+)__seed(?P<seed>\d+)__data\.jsonl$")
ATTACKS = {"LOSS": "loss_score", "MinK": "mink_score"}


# ----------------------------------------------------------------------------- data
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["EleutherAI/pythia-160m"],
                   help="HF model ids, e.g. EleutherAI/pythia-160m EleutherAI/pythia-2.8b")
    p.add_argument("--revision", default="step143000", help="Pythia checkpoint (final = step143000)")
    p.add_argument("--data-dirs", nargs="+", type=Path,
                   default=[PROJECT / "data/blindline/MIA/results_extension",
                            PROJECT / "data/blindline/MIA/results_negctrl"],
                   help="Folders of <base>__<replace>__rate<r>__seed<s>__data.jsonl files")
    p.add_argument("--out-dir", type=Path, default=PROJECT / "results/mia")
    p.add_argument("--k", type=float, default=0.2, help="Min-K%% fraction (0.2 = 20%%)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048, help="Truncate texts longer than this many tokens")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--dtype", default="auto", help="auto | float32 | float16 | bfloat16")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Smoke test: only score the first N unique texts (evaluation is skipped)")
    p.add_argument("--eval-only", action="store_true", help="Skip scoring, re-use cached scores")
    return p.parse_args()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_mixtures(dirs):
    """Return (files, texts). files: list of dicts with rows; texts: sha -> {text, domain, label}."""
    files, texts = [], {}
    for d in dirs:
        if not d.exists():
            print(f"[warn] missing data dir {d}", file=sys.stderr)
            continue
        for path in sorted(d.glob("*__data.jsonl")):
            m = FILE_RE.match(path.name)
            if not m:
                continue
            meta = m.groupdict()
            rows = []
            for line in path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                h = sha(r["text"])
                domain = meta["replace"] if r["source"] == "replace" else meta["base"]
                prev = texts.get(h)
                if prev and (prev["domain"], prev["label"]) != (domain, int(r["label"])):
                    raise ValueError(f"Text {h[:12]} has conflicting domain/label across files ({path.name})")
                texts[h] = {"text": r["text"], "domain": domain, "label": int(r["label"])}
                rows.append({"sample_idx": int(r["sample_idx"]), "label": int(r["label"]),
                             "source": r["source"], "sha": h})
            files.append({"folder": d.name, "base": meta["base"], "replace": meta["replace"],
                          "rate": float(meta["rate"]), "seed": int(meta["seed"]), "rows": rows})
    return files, texts


# ----------------------------------------------------------------------------- scoring
def pick_device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(name, device):
    import torch
    if name != "auto":
        return getattr(torch, name)
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def score_model(model_id, args, texts, cache_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    done = set()
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as fh:
            done = {r["text_sha256"] for r in csv.DictReader(fh)}
    todo = [h for h in texts if h not in done]
    if args.limit is not None:
        todo = todo[: max(0, args.limit - len(done))]
    print(f"[{model_id}] {len(done)} cached, {len(todo)} to score")
    if not todo:
        return

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tok = AutoTokenizer.from_pretrained(model_id, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=args.revision, dtype=dtype).to(device).eval()
    print(f"[{model_id}@{args.revision}] device={device} dtype={dtype}")

    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_len = min(args.max_length, getattr(model.config, "max_position_embeddings", args.max_length))

    # Sort by length so batches have little padding.
    enc = {h: [bos] + tok(texts[h]["text"], add_special_tokens=False)["input_ids"][: max_len - 1] for h in todo}
    todo.sort(key=lambda h: len(enc[h]))

    new_file = not cache_path.exists() or cache_path.stat().st_size == 0
    fields = ["text_sha256", "domain", "label", "n_tokens", "loss", "loss_score", "mink_score"]
    t0 = time.perf_counter()
    with cache_path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            w.writeheader()
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            L = max(len(enc[h]) for h in batch)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for i, h in enumerate(batch):
                ids[i, : len(enc[h])] = torch.tensor(enc[h])
                mask[i, : len(enc[h])] = 1
            with torch.inference_mode():
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
            logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            tgt = ids[:, 1:].to(device)
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            valid = mask[:, 1:].numpy().astype(bool)
            for i, h in enumerate(batch):
                lp = tok_lp[i][valid[i]]
                k = max(1, int(round(len(lp) * args.k)))
                loss = float(-lp.mean())
                w.writerow({"text_sha256": h, "domain": texts[h]["domain"], "label": texts[h]["label"],
                            "n_tokens": len(lp) + 1, "loss": loss, "loss_score": -loss,
                            "mink_score": float(np.sort(lp)[:k].mean())})
            fh.flush()
            n = start + len(batch)
            if n % (args.batch_size * 50) < args.batch_size or n == len(todo):
                el = time.perf_counter() - t0
                print(f"  {n}/{len(todo)}  {el:.0f}s  (~{el / n * (len(todo) - n):.0f}s left)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- evaluation
def tpr_at_fpr(y, s, target=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def blind_oof_scores(text_list, y, folds):
    """Out-of-fold scores from a bag-of-words classifier that never queries the target model
    (Das et al. style). Each fold is scored by a model trained on the other folds."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    out = np.full(len(y), np.nan)
    text_arr = np.asarray(text_list, dtype=object)
    for k in np.unique(folds):
        te = folds == k
        clf = Pipeline([
            ("vec", CountVectorizer(lowercase=True, ngram_range=(1, 1), min_df=2, max_features=10000)),
            ("lr", LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)),
        ])
        clf.fit(text_arr[~te], y[~te])
        out[te] = clf.predict_proba(text_arr[te])[:, 1]
    return out


def evaluate(model_id, args, files, cache_path, out_dir, texts):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    scores = pd.read_csv(cache_path).drop_duplicates("text_sha256").set_index("text_sha256")
    tag = model_id.split("/")[-1]
    per_sample, per_fold, pooled = [], [], []
    for f in files:
        df = pd.DataFrame(f["rows"]).sort_values("sample_idx").reset_index(drop=True)
        df = df.join(scores[["n_tokens", "loss", "loss_score", "mink_score"]], on="sha")
        if df["loss"].isna().any():
            raise ValueError(f"Missing scores for {f['base']}__{f['replace']} rate {f['rate']} seed {f['seed']}")
        key = {"model": tag, "base": f["base"], "replace": f["replace"], "rate": f["rate"], "seed": f["seed"]}
        y = df["label"].to_numpy()
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.fold_seed)
        df["split"] = -1
        for k, (_, te) in enumerate(skf.split(df, y)):
            df.loc[te, "split"] = k
        df["blind_score"] = blind_oof_scores([texts[h]["text"] for h in df["sha"]], y, df["split"].to_numpy())
        for attack, col in {**ATTACKS, "Blind": "blind_score"}.items():
            s = df[col].to_numpy()
            pooled.append({**key, "attack": attack, "auroc": roc_auc_score(y, s), "tpr_at_1pct_fpr": tpr_at_fpr(y, s)})
            for k in range(args.folds):
                m = (df["split"] == k).to_numpy()
                per_fold.append({**key, "split": k, "attack": attack, "auroc": roc_auc_score(y[m], s[m]),
                                 "tpr_at_1pct_fpr": tpr_at_fpr(y[m], s[m])})
        per_sample.append(df.drop(columns="sha").assign(**key))

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(per_sample).to_csv(out_dir / f"{tag}__sample_scores.csv", index=False)
    pd.DataFrame(per_fold).to_csv(out_dir / f"{tag}__fold_summary.csv", index=False)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(out_dir / f"{tag}__pooled_summary.csv", index=False)

    # Aggregate over the 3 seeds (pooled AUROC per seed -> mean, std, 95% normal CI).
    agg = (pooled.groupby(["model", "base", "replace", "rate", "attack"])
           .agg(auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                tpr1_mean=("tpr_at_1pct_fpr", "mean"), n_seeds=("seed", "nunique")).reset_index())
    agg.to_csv(out_dir / f"{tag}__by_rate.csv", index=False)

    # Per-domain member / non-member loss (unique texts only).
    dom = (scores.groupby(["domain", "label"])["loss"]
           .agg(n="count", mean_loss="mean", median_loss="median", std_loss="std").reset_index())
    dom["label"] = dom["label"].map({1: "member", 0: "nonmember"})
    dom.insert(0, "model", tag)
    dom.to_csv(out_dir / f"{tag}__loss_by_domain.csv", index=False)

    print(f"\n[{tag}] mean pooled AUROC by pair / rate:")
    print(agg.pivot_table(index=["base", "replace", "attack"], columns="rate", values="auroc_mean").round(3).to_string())
    print(f"\n[{tag}] loss by domain:")
    print(dom.round(3).to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    files, texts = load_mixtures(args.data_dirs)
    print(f"Loaded {len(files)} mixture files, {len(texts)} unique texts")
    by_dom = defaultdict(lambda: [0, 0])
    for t in texts.values():
        by_dom[t["domain"]][t["label"]] += 1
    print("Unique texts by domain [nonmember, member]:", dict(by_dom))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        tag = model_id.split("/")[-1]
        cache = args.out_dir / f"{tag}__{args.revision}__text_scores.csv"
        if not args.eval_only:
            score_model(model_id, args, texts, cache)
        if args.limit is not None:
            print("[limit set] skipping evaluation")
            continue
        evaluate(model_id, args, files, cache, args.out_dir, texts)


if __name__ == "__main__":
    main()

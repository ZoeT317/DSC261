# DSC261
# Blind Baseline (DSC 261 – Zhiying Tang)

This folder contains the blind-baseline part of our DSC 261 project *Do Membership Inference Attacks Survive Distribution Shift? A Controlled Study on MIMIR*.

A blind baseline predicts membership from the text alone and never queries the target model. If it performs as well as a membership inference attack (MIA), the attack's score may reflect a distribution shift between members and non-members rather than memorization.

The code builds on the official implementation of Das et al., *Blind Baselines Beat Membership Inference Attacks for Foundation Models* ([ethz-spylab/Blind-MIA](https://github.com/ethz-spylab/Blind-MIA)). The blind classifier is their bag-of-words stacking classifier with their hyperparameters. The scripts in `src/` are new or modified files; place them in a copy of the original repository to run them.

## What is here

```
blind_baseline/
├── src/
│   ├── mimir_loader.py         downloads MIMIR cache files (fixes a Windows path bug in the original loader)
│   ├── domain_mixture.py       builds the negative-control and domain-mixture datasets
│   ├── blind_shared_folds.py   evaluates the blind baseline on the team's shared 5-fold protocol
│   ├── rebuild_matched.py      rebuilds the word-length-matched datasets from April's manifest
│   ├── github_features.py      word-level analysis of the GitHub negative control
│   └── plot_results.py         plots for the random-split runs
├── results/
│   ├── results_shared/         main blind results (shared folds)
│   ├── results_matched/        blind results on the word-length-matched datasets
│   └── results_github/         GitHub feature analysis
└── figures/

data_validation/
├── matched_length_diagnostics.csv
├── matched_sample_manifest.csv
├── original_length_statistics.csv
├── validate_and_match.py
└── validation_checks.csv

mia/
├── mia_score.py
├── pythia-160m__by_rate.csv
├── pythia-160m__fold_summary.csv
└── pythia-160m__loss_by_domain.csv
```

The generated datasets (`*.jsonl`) are not included because of their size. They can be rebuilt with the commands below.

## Data

- Benchmark: MIMIR ([iamgroot42/mimir](https://huggingface.co/datasets/iamgroot42/mimir)), split `ngram_13_0.8`, cached files `cache_100_200_1000_512`.
- Members come from the Pile training split and non-members from the Pile test split, 1,000 of each per domain.
- Target model for the MIAs (scored by Xuan Liu): Pythia-160M at `step143000`. The blind baseline itself never uses the model.

## Setup

```bash
# inside a copy of ethz-spylab/Blind-MIA, with the files from src/ copied in
pip install -r requirements.txt
huggingface-cli login   # MIMIR requires accepting its terms on Hugging Face
```

## How to reproduce

**1. Negative control (r = 0) for all seven domains.** Members and non-members come from the same domain. PowerShell:

```powershell
$domains = "arxiv","dm_mathematics","github","hackernews","pile_cc","pubmed_central","wikipedia_(en)"
foreach ($d in $domains) {
    $r = if ($d -eq "github") { "wikipedia_(en)" } else { "github" }
    python domain_mixture.py --base $d --replace $r --rates 0 --out_dir results_negctrl
}
```

**2. Domain mixture.** Members are fixed, and a fraction r of the base domain's non-members is replaced by non-members of another domain. Four pairs × r ∈ {0, 0.25, 0.5, 0.75, 1} × seeds {0, 1, 2} = 60 datasets.

```bash
python domain_mixture.py --base arxiv          --replace github  --out_dir results_extension
python domain_mixture.py --base arxiv          --replace pile_cc --out_dir results_extension
python domain_mixture.py --base wikipedia_(en) --replace github  --out_dir results_extension
python domain_mixture.py --base wikipedia_(en) --replace pile_cc --out_dir results_extension
```

**3. Blind baseline on the shared folds.** This is the same protocol used for LOSS and Min-K%: rows are sorted by `sample_idx`, split with `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, and every sample is scored out-of-fold.

```bash
python blind_shared_folds.py
```

**4. Word-length-matched sensitivity check.** Copy `matched_sample_manifest.csv` (from April Chen) into the folder first. In PowerShell, pass a placeholder such as `none` to `--neg_dir`.

```bash
python rebuild_matched.py
python blind_shared_folds.py --ext_dir matched_jsonl --neg_dir none --out_dir results_matched
```

**5. GitHub feature analysis.** Run this after step 3.

```bash
python github_features.py
```

## Output files

| File | Content |
|---|---|
| `results_shared/blind_shared_negctrl.csv` | Negative control per domain: AUROC (mean over seeds), 95% bootstrap CI (seed 0), TPR at 1% FPR from the pooled ROC curve (`tpr_mean`), TPR with a held-out threshold (`tpr_cal_mean`), and the realized FPR of that threshold (`fpr_cal_mean`) |
| `results_shared/blind_shared_extension.csv` | The same metrics for every domain pair and replacement rate |
| `results_shared/blind_shared_oof_scores.csv` | Per-sample out-of-fold scores with `fold` and `text_sha256`, used to pair with the MIA scores (not committed if too large) |
| `results_matched/blind_shared_extension.csv` | Same as above, on the word-length-matched datasets |
| `results_github/github_keywords.csv` | Share of texts containing license-related keywords: flagged members, all members, non-members |
| `results_github/github_word_log_odds.csv` | Member vs. non-member log-odds for every word |
| `results_github/github_flagged_log_odds.csv` | The same, for the members the blind baseline flags at 1% FPR vs. non-members |

The held-out threshold is the 99th percentile of the out-of-fold scores of the non-members in the other four folds, applied to the test fold.

## Main results

**Negative control (r = 0).**
- Six of seven domains are at chance: AUROC 0.48–0.52, every 95% CI includes 0.5, and TPR at 1% FPR is 0.3–2.4%.
- GitHub is the exception: AUROC 0.667 [0.643, 0.691], with 19.3% TPR at 1% FPR.

**Domain mixture.**
- Blind AUROC follows 0.5 + r/2 and reaches 0.96–1.00 at r = 1.
- TPR at 1% FPR stays below 7% until r = 1. Partial contamination raises AUROC without enabling confident identification of members.

**Length matching.** On the word-length-matched datasets, AUROC changes by at most 0.013 across all 20 conditions, which is within seed variation. Text length does not drive the effect.

**GitHub.**
- All 193 members flagged at 1% FPR contain a copyright header, compared with 35% of non-members.
- The most member-indicative words come from MIT, BSD, and GPL license text.
- The GitHub signal reflects a content difference between the two splits, not memorization.

## Notes

- Reproduction check: the classifier gives AUROC 75.2 ± 2 on Temporal ArXiv (75.3 reported by Das et al.). The paper's numbers match the code's `2021_06` split, not the `2020_08` split described in the paper.
- Length matching uses word counts (`len(text.split())`), not Pythia tokens. At r = 1 the GitHub pairs keep mean gaps of about 30 (arXiv) and 15 (Wikipedia) words.
- The cached MIMIR texts have no document IDs, so membership labels follow MIMIR's train/test split.
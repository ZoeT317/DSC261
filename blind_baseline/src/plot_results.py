"""
Plot blind-baseline results for the DSC 261 project.

Run inside Blind-MIA-main (same folder as results_negctrl/ and results_extension/):
    python plot_results.py

Outputs (in figures/):
    extension_curves.png   AUROC and TPR@1%FPR vs replacement rate, with the 0.5 + r/2 reference line
    negative_control.png   AUROC per domain at replacement rate 0 (negative control)
    extension_summary.csv  mean and std per (base, replace, rate), for tables in the report
"""

import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

EXT_DIR = "results_extension"
NEG_DIR = "results_negctrl"
OUT_DIR = "figures"

NICE = {"wikipedia_(en)": "Wikipedia", "arxiv": "arXiv", "github": "GitHub",
        "pile_cc": "Pile-CC", "hackernews": "HackerNews", "pubmed_central": "PubMed Central",
        "dm_mathematics": "DM Mathematics"}


def load(folder):
    files = sorted(glob.glob(os.path.join(folder, "*__summary.csv")))
    if not files:
        raise FileNotFoundError(f"No *__summary.csv files in {folder}/")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(df):
    tpr_col = [c for c in df.columns if c.startswith("tpr_at_")][0]
    g = df.groupby(["base", "replace", "rate"]).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        tpr_mean=(tpr_col, "mean"), tpr_std=(tpr_col, "std"),
        n_runs=("auroc", "size")).reset_index()
    return g


def plot_extension(s, path):
    fig, (ax_a, ax_t) = plt.subplots(1, 2, figsize=(11, 4.2))
    rates = sorted(s["rate"].unique())

    # Reference line: perfect detection of injected non-members, chance on the rest.
    ax_a.plot([0, 1], [0.5, 1.0], linestyle="--", color="grey", linewidth=1,
              label="reference 0.5 + r/2")

    for (base, rep), grp in s.groupby(["base", "replace"]):
        grp = grp.sort_values("rate")
        label = f"{NICE.get(base, base)} + {NICE.get(rep, rep)}"
        ax_a.errorbar(grp["rate"], grp["auroc_mean"], yerr=grp["auroc_std"],
                      marker="o", markersize=4, capsize=3, linewidth=1.5, label=label)
        ax_t.errorbar(grp["rate"], grp["tpr_mean"], yerr=grp["tpr_std"],
                      marker="o", markersize=4, capsize=3, linewidth=1.5, label=label)

    for ax in (ax_a, ax_t):
        ax.set_xticks(rates)
        ax.set_xticklabels([f"{int(r * 100)}%" for r in rates])
        ax.set_xlabel("replacement rate r")
        ax.grid(alpha=0.3)

    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.45, 1.02)
    ax_a.set_title("Blind baseline AUROC")
    ax_t.set_ylabel("TPR @ 1% FPR")
    ax_t.set_ylim(-0.02, 1.02)
    ax_t.set_title("Blind baseline TPR @ 1% FPR")
    ax_a.legend(fontsize=8, loc="upper left")

    fig.suptitle("Blind baseline under controlled domain mixture (mean ± 1 std, 3 seeds × 5 splits)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_negative_control(s, path):
    neg = s[s["rate"] == 0].drop_duplicates("base").sort_values("auroc_mean")
    names = [NICE.get(b, b) for b in neg["base"]]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.errorbar(neg["auroc_mean"], range(len(neg)), xerr=neg["auroc_std"],
                fmt="o", capsize=3, color="tab:blue")
    ax.axvline(0.5, linestyle="--", color="grey", linewidth=1, label="chance (0.5)")
    ax.set_yticks(range(len(neg)))
    ax.set_yticklabels(names)
    ax.set_xlabel("blind baseline AUROC (replacement rate 0%)")
    ax.set_title("Negative control: MIMIR ngram_13_0.8 splits", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ext = summarize(load(EXT_DIR))
    ext.round(4).to_csv(os.path.join(OUT_DIR, "extension_summary.csv"), index=False)
    plot_extension(ext, os.path.join(OUT_DIR, "extension_curves.png"))
    print(ext.round(3).to_string(index=False))

    if os.path.isdir(NEG_DIR):
        neg = summarize(load(NEG_DIR))
        plot_negative_control(neg, os.path.join(OUT_DIR, "negative_control.png"))

    print(f"\nSaved figures to {OUT_DIR}/")


if __name__ == "__main__":
    main()
"""Audit Zoe's MIMIR domain mixtures and create a separate word-length-matched sensitivity set.

No existing sample or score is overwritten. Matching uses *word counts*, not Pythia
token counts. Blind/MIA scores must be recomputed on the matched texts.
"""
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "upload" / "blindline(1).zip"
OUT = HERE / "april_validation_delivery"
MATCHED = OUT / "matched_jsonl"
MATCHED.mkdir(parents=True, exist_ok=True)
PATTERN = re.compile(r"(.+?)__(.+?)__rate(0|0\.25|0\.5|0\.75|1)__seed([012])__data\.jsonl$")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean_words=round(float(a.mean()), 3), median_words=float(np.median(a)),
                std_words=round(float(a.std(ddof=0)), 3),
                min_words=int(a.min()), max_words=int(a.max()))


def read_records(zf, name):
    return [json.loads(line) for line in zf.read(name).decode("utf-8").splitlines() if line]


def nearest_indices(target_lengths, candidates, k, rng):
    """Sample target positions; greedily select nearest unused replacement words."""
    order = rng.permutation(len(target_lengths))[:k]
    available = list(range(len(candidates)))
    chosen = {}
    cand_lengths = np.asarray([len(x["text"].split()) for x in candidates])
    for pos in order:
        differences = np.abs(cand_lengths[available] - target_lengths[pos])
        min_difference = differences.min()
        tied = np.flatnonzero(differences == min_difference)
        choice_index = int(rng.choice(tied))
        chosen[int(pos)] = available.pop(choice_index)
    return chosen


def main():
    audits, lengths, matches = [], [], []
    all_domain_samples = {}
    with zipfile.ZipFile(SOURCE) as zf:
        names = [n for n in zf.namelist() if "/results_extension/" in n and n.endswith("_data.jsonl")]
        assert len(names) == 60, f"Expected 60, found {len(names)}"
        parsed = {}
        for name in names:
            m = PATTERN.fullmatch(Path(name).name)
            assert m, name
            base, replacement, rate, seed = m.groups()
            parsed[(base, replacement, float(rate), int(seed))] = name
        assert len(parsed) == 60
        for base, replacement in sorted(set((k[0], k[1]) for k in parsed)):
            baseline = read_records(zf, parsed[(base, replacement, 0., 0)])
            source_members = [x["text"] for x in baseline if x["label"] == 1]
            source_nonmembers = [x["text"] for x in baseline if x["label"] == 0]
            assert len(source_members) == len(source_nonmembers) == 1000
            pool = [x["text"] for x in read_records(zf, parsed[(base, replacement, 1., 0)]) if x["label"] == 0]
            assert len(pool) == 1000
            pool = [{"text": t, "hash": digest(t)} for t in pool]
            assert len({x["hash"] for x in pool}) == 1000
            original_base_hashes = {digest(t) for t in source_nonmembers}
            replacement_hashes = {x["hash"] for x in pool}
            target_lengths = np.asarray([len(t.split()) for t in source_nonmembers])
            for rate in (0., .25, .5, .75, 1.):
                for seed in (0, 1, 2):
                    key = (base, replacement, rate, seed)
                    raw = read_records(zf, parsed[key])
                    mem = [x for x in raw if x["label"] == 1]
                    non = [x for x in raw if x["label"] == 0]
                    expected = int(rate * 1000)
                    valid = len(raw) == 2000 and len(mem) == len(non) == 1000
                    valid &= Counter(x["source"] for x in mem) == Counter({"member": 1000})
                    valid &= sum(x["source"] == "replace" for x in non) == expected
                    valid &= sum(x["source"] == "base" for x in non) == 1000 - expected
                    valid &= [x["text"] for x in mem] == source_members
                    valid &= len({digest(x["text"]) for x in raw}) == 2000
                    valid &= all(digest(x["text"]) in original_base_hashes for x in non if x["source"] == "base")
                    valid &= all(digest(x["text"]) in replacement_hashes for x in non if x["source"] == "replace")
                    audit = dict(base=base, replacement=replacement, rate=rate, seed=seed,
                                 members=len(mem), nonmembers=len(non), replaced=expected,
                                 valid_counts_sources_members_hashes=bool(valid))
                    audits.append(audit)
                    for source in ("member", "base", "replace"):
                        subset = [x["text"] for x in raw if x["source"] == source]
                        if subset:
                            lengths.append(dict(base=base, replacement=replacement,
                                                rate=rate, seed=seed, source=source,
                                                count=len(subset), **stats([len(x.split()) for x in subset])))
                    # New matched sensitivity candidates, not replacements for Zoe's score files.
                    rng = np.random.default_rng(10000 + seed * 100 + int(rate * 100))
                    chosen = nearest_indices(target_lengths, pool, expected, rng)
                    output_rows = []
                    for i, row in enumerate(source_members):
                        output_rows.append(dict(sample_idx=i, label=1, source="member", text=row))
                    for i, row in enumerate(source_nonmembers):
                        if i in chosen:
                            source, text = "replace", pool[chosen[i]]["text"]
                        else:
                            source, text = "base", row
                        output_rows.append(dict(sample_idx=1000+i, label=0, source=source, text=text))
                    assert len({digest(x["text"]) for x in output_rows}) == 2000
                    outname = f"{base}__{replacement}__rate{rate:g}__seed{seed}__data.jsonl"
                    with (MATCHED / outname).open("w", encoding="utf-8") as f:
                        for row in output_rows:
                            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    replaced_lengths = [(target_lengths[i], len(pool[j]["text"].split())) for i,j in chosen.items()]
                    gaps = np.asarray([abs(a-b) for a,b in replaced_lengths]) if replaced_lengths else np.asarray([])
                    matches.append(dict(base=base, replacement=replacement, rate=rate, seed=seed,
                                        replacement_count=expected,
                                        mean_abs_word_gap=round(float(gaps.mean()), 3) if len(gaps) else 0.,
                                        median_abs_word_gap=round(float(np.median(gaps)), 3) if len(gaps) else 0.,
                                        percent_within_10_words=round(float(np.mean(gaps <= 10))*100, 2) if len(gaps) else 100.,
                                        max_abs_word_gap=int(gaps.max()) if len(gaps) else 0))
        # Verify source files from Shulin for the Wikipedia member set.
        original_train = [json.loads(x) for x in (HERE / "upload/wikipedia_train.jsonl").open()]
        original_test = [json.loads(x) for x in (HERE / "upload/wikipedia_test.jsonl").open()]
        wiki_base = read_records(zf, parsed[("wikipedia_en", "github", 0., 0)])
        assert [x["text"] for x in wiki_base if x["label"] == 1] == original_train
        assert [x["text"] for x in wiki_base if x["label"] == 0] == original_test

    assert all(x["valid_counts_sources_members_hashes"] for x in audits)
    pd.DataFrame(audits).to_csv(OUT / "validation_checks.csv", index=False)
    pd.DataFrame(lengths).to_csv(OUT / "original_length_statistics.csv", index=False)
    pd.DataFrame(matches).to_csv(OUT / "matched_length_diagnostics.csv", index=False)
    with zipfile.ZipFile(OUT / "word_length_matched_sensitivity.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as dest:
        for path in sorted(MATCHED.glob("*.jsonl")):
            dest.write(path, arcname=path.name)
    print(f"PASS: {len(audits)} mixture checks, {len(matches)} matched candidate conditions")
    print(pd.DataFrame(matches).groupby(["base", "replacement", "rate"]).mean_abs_word_gap.mean().round(2).to_string())


if __name__ == "__main__":
    main()

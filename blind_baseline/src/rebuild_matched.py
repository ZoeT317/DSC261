"""
Rebuild April's word-length-matched datasets from her manifest, without her zip.

Every text in the matched sets already appears in your own mixture files
(base members and non-members at r = 0, replacement non-members at r = 1), so the
manifest's text_sha256 is enough to look each text up.

Run inside Blind-MIA-main, with matched_sample_manifest.csv copied there:
  python rebuild_matched.py
Output: matched_jsonl/<same file names as yours>, 60 files x 2,000 rows.
"""

import glob
import hashlib
import json
import os

import pandas as pd

MANIFEST = "matched_sample_manifest.csv"
SOURCE_DIRS = ["results_extension", "results_negctrl"]
OUT_DIR = "matched_jsonl"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    lookup = {}
    for d in SOURCE_DIRS:
        for path in glob.glob(os.path.join(d, "*__data.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        text = json.loads(line)["text"]
                        lookup[sha(text)] = text
    print(f"{len(lookup)} unique texts found in your files")

    m = pd.read_csv(MANIFEST)
    missing = set(m["text_sha256"]) - set(lookup)
    if missing:
        raise SystemExit(f"{len(missing)} manifest texts not found in your files; ask April for her zip instead.")

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, g in m.groupby("condition_file"):
        g = g.sort_values("sample_idx")
        assert len(g) == 2000 and g["text_sha256"].nunique() == 2000, name
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            for r in g.itertuples():
                f.write(json.dumps({"sample_idx": int(r.sample_idx), "label": int(r.label),
                                    "source": r.source, "text": lookup[r.text_sha256]},
                                   ensure_ascii=False) + "\n")
    print(f"Wrote {m['condition_file'].nunique()} files to {OUT_DIR}/")


if __name__ == "__main__":
    main()

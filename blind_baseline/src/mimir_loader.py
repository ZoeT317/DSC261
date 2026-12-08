"""
Load MIMIR member / non-member texts directly from the Hugging Face Hub.

Why this file exists:
MIMIR's official loading script (mimir.py) builds download paths with
os.path.join. On Windows that produces backslashes in the URL
(e.g. ...cache_100_200_1000_512\\train\\temporal_arxiv_2020_08.jsonl),
which the Hub answers with 404. Here we build the paths with "/" and
download the .jsonl files ourselves, so no remote code is executed.

File layout on the Hub (same as mimir.py):
    cache_100_200_1000_512/train/<name>[_<split>].jsonl   -> members
    cache_100_200_1000_512/test/<name>[_<split>].jsonl    -> non-members

Examples:
    load_mimir("temporal_arxiv", "2021_06")
    load_mimir("temporal_wiki")                  # split "none"
    load_mimir("wikipedia_(en)", "ngram_13_0.8")
"""

import json

from huggingface_hub import hf_hub_download

REPO_ID = "iamgroot42/mimir"
PARENT_DIR = "cache_100_200_1000_512"


def _read_jsonl(path):
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                texts.append(obj)
            elif isinstance(obj, dict) and "text" in obj:
                texts.append(obj["text"])
            else:
                raise ValueError(f"Unexpected line format in {path}: {type(obj)}")
    return texts


def load_mimir(name, split="none"):
    """Return (members, nonmembers) as two equal-length lists of strings."""
    file_stem = name if split == "none" else f"{name}_{split}"

    member_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=f"{PARENT_DIR}/train/{file_stem}.jsonl",
    )
    nonmember_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=f"{PARENT_DIR}/test/{file_stem}.jsonl",
    )

    members = _read_jsonl(member_path)
    nonmembers = _read_jsonl(nonmember_path)

    # mimir.py pairs the two files line by line with zip(),
    # so it keeps only as many pairs as the shorter file has.
    n = min(len(members), len(nonmembers))
    return members[:n], nonmembers[:n]
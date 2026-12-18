"""Versioned dataset on the Hugging Face Hub (same idea as src/registry.py, for the data).

The dataset repo holds two files:
    stackoverflow_posts.csv   the original data (4,609 questions), never changed
    collected_posts.csv       questions collected since, from the Stack Exchange API (src/collect.py)
Each publication is a tag named after its date (v2026.12.18), so any former version can be downloaded again.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError

from src.collect import COLUMNS
from src.preprocessing import DATA_PATH

DATA_REPO = "emiliebrg01/stackoverflow-questions"
ORIGINAL = "stackoverflow_posts.csv"
COLLECTED = "collected_posts.csv"


def pull_data(out_dir: Path, repo_id: str = DATA_REPO, revision: str = "main") -> Path:
    """Download the latest dataset into `out_dir`; first time (no repo yet): start from the local original data."""
    out_dir = Path(out_dir)
    if out_dir.exists():  # start clean: never reuse a former run's files (e.g. from a dry run)
        shutil.rmtree(out_dir)
    try:
        snapshot_download(repo_id, repo_type="dataset", revision=revision, local_dir=out_dir)
    except RepositoryNotFoundError:
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA_PATH, out_dir / ORIGINAL)
        pd.DataFrame(columns=COLUMNS).to_csv(out_dir / COLLECTED, index=False)
    return out_dir


def list_data_versions(repo_id: str = DATA_REPO) -> list[str]:
    try:
        return sorted(t.name for t in HfApi().list_repo_refs(repo_id, repo_type="dataset").tags)
    except RepositoryNotFoundError:
        return []


def _card(collected: pd.DataFrame, version: str) -> str:
    n_original = pd.read_csv(DATA_PATH)["post_id"].nunique()
    n_collected = collected["post_id"].nunique()
    period = ""
    if n_collected:
        first, last = (
            datetime.fromtimestamp(int(d), timezone.utc).date()
            for d in (collected["creation_date"].min(), collected["creation_date"].max())
        )
        period = f" (asked between {first} and {last})"
    return f"""---
license: cc-by-sa-4.0
language: [en]
task_categories: [text-classification]
tags: [stackoverflow, multi-label]
configs:
  - config_name: original
    data_files: {ORIGINAL}
  - config_name: collected
    data_files: {COLLECTED}
---
# Stack Overflow questions: titles and tags — {version}

Titles of Stack Overflow questions and their tags, to train multi-label tag prediction.
One row per (question, tag) pair: `post_id`, `tag_name`, `tag_position`, `title`.

| File | Questions | Source |
|---|---|---|
| `{ORIGINAL}` | {n_original:,} | original course dataset |
| `{COLLECTED}` | {n_collected:,}{period} | [Stack Exchange API](https://api.stackexchange.com), collected by the project's workflow |

Question `post_id` is at https://stackoverflow.com/q/<post_id>.
Content from [Stack Overflow](https://stackoverflow.com), licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Code: https://github.com/emiliebrg01/stackoverflow-tag-prediction
"""


def push_data(data_dir: Path, repo_id: str = DATA_REPO) -> str:
    """Publish the dataset folder and tag it with today's date. Returns the version."""
    data_dir = Path(data_dir)
    existing = set(list_data_versions(repo_id))
    version = base = datetime.now(timezone.utc).strftime("v%Y.%m.%d")
    n = 2
    while version in existing:  # several publications the same day
        version, n = f"{base}-{n}", n + 1

    collected = pd.read_csv(data_dir / COLLECTED)
    (data_dir / "README.md").write_text(_card(collected, version), encoding="utf-8")
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=data_dir,
        allow_patterns=[ORIGINAL, COLLECTED, "README.md"],
        commit_message=f"Data {version}",
    )
    api.create_tag(repo_id, repo_type="dataset", tag=version, tag_message=f"Data {version}")
    print(f"Data published: https://huggingface.co/datasets/{repo_id}/tree/{version}")
    return version

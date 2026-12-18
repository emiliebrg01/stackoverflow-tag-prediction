"""Model registry: package the trained models into a versioned bundle stored on the Hugging Face Hub.

Each release is a Git tag on the Hub repo (v1.0.0, v1.1.0, ...), so any former
version can be downloaded again from its tag.

Publish:   python -m src.registry push --version v1.0.0
List:      python -m src.registry list
Download:  python -m src.registry pull --version v1.0.0
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
BUNDLE_DIR = MODELS_DIR / "bundle"
HF_REPO = "emiliebrg01/stackoverflow-tagger"
DATA_REPO = "emiliebrg01/stackoverflow-questions"  # dataset, see src/dataset.py
SOURCE_URL = "https://github.com/emiliebrg01/stackoverflow-tag-prediction"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def copy_editable(src: Path, dst: Path, ignore=None) -> Path:
    """Copy a folder, such as a version downloaded from the Hub, so that its files can be changed.

    Files of the Hugging Face cache are read-only on Linux: copy their content only, not their permissions.
    """
    return Path(shutil.copytree(src, dst, ignore=ignore, copy_function=shutil.copyfile))


def build_bundle(version: str, out_dir: Path = BUNDLE_DIR) -> Path:
    """Gather in one folder everything needed to predict with the ensemble."""
    tfidf_path, bert_dir = MODELS_DIR / "tfidf_model.joblib", MODELS_DIR / "bert"
    ens_path = RESULTS_DIR / "ensemble_metrics.json"
    for p in (tfidf_path, bert_dir, ens_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} is missing: train the models first (notebook 02)."
            )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    shutil.copy(tfidf_path, out_dir / "tfidf_model.joblib")
    shutil.copytree(bert_dir, out_dir / "bert")
    shutil.copytree(RESULTS_DIR, out_dir / "metrics")

    ens = json.loads(ens_path.read_text(encoding="utf-8"))
    (out_dir / "ensemble.json").write_text(
        json.dumps(
            {"bert_weight": ens["bert_weight"], "threshold": ens["threshold"]}, indent=2
        ), encoding="utf-8")
    meta = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "test_f1_micro": ens["f1_micro"],
        "test_f1_macro": ens["f1_macro"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        f"# Stack Overflow tag predictor — {version}\n\n"
        "Predicts the tags of a Stack Overflow question from its title (86 tags, multi-label).\n"
        "Ensemble of TF-IDF + logistic regression and fine-tuned `bert-base-uncased`.\n\n"
        f"Test micro F1: **{meta['test_f1_micro']}**, macro F1: **{meta['test_f1_macro']}**\n\n"
        f"Source code: commit `{meta['git_commit']}` of "
        "https://github.com/emiliebrg01/stackoverflow-tag-prediction\n", encoding="utf-8")
    return out_dir


def list_versions(repo_id: str = HF_REPO) -> list[str]:
    """Published versions (tags) of the Hub repo; empty if the repo does not exist yet."""
    try:
        return sorted(t.name for t in HfApi().list_repo_refs(repo_id).tags)
    except RepositoryNotFoundError:
        return []


def push(
    version: str,
    repo_id: str = HF_REPO,
    private: bool = False,
    bundle: Path | None = None,
) -> None:
    """Upload a bundle to the Hub and tag it with `version` (refuses to overwrite a version).

    `bundle` is a ready folder (e.g. the light version from src.compress); by default
    it is built from the models trained locally.
    """
    if version in list_versions(repo_id):
        raise ValueError(
            f"{version} already exists on {repo_id}: choose a new version number."
        )
    bundle = build_bundle(version) if bundle is None else Path(bundle)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    # delete_patterns: files of the previous release that are not in this bundle are removed
    # from "main" (they stay available under their own tag)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=bundle,
        commit_message=f"Release {version}",
        delete_patterns="*",
    )
    api.create_tag(repo_id, tag=version, tag_message=f"Release {version}")
    print(f"Published: https://huggingface.co/{repo_id}/tree/{version}")


def pull(
    version: str = "main", repo_id: str = HF_REPO, local_dir: str | None = None
) -> Path:
    """Download a version (tag) — or the latest with "main" — and return its local folder."""
    return Path(snapshot_download(repo_id, revision=version, local_dir=local_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Versioned model registry on the Hugging Face Hub"
    )
    parser.add_argument("action", choices=["push", "list", "pull"])
    parser.add_argument("--repo", default=HF_REPO)
    parser.add_argument("--version", default="main")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if args.action == "push":
        push(args.version, args.repo, args.private)
    elif args.action == "list":
        print("\n".join(list_versions(args.repo)) or "No version published yet.")
    else:
        print(
            pull(args.version, args.repo, local_dir=f"models/downloaded/{args.version}")
        )

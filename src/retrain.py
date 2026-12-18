"""Retraining workflow: new Stack Overflow questions -> new dataset version -> new TF-IDF -> new model version.

Steps:
1. download the latest dataset version from the Hub and collect the questions asked since;
2. publish the dataset as a new version;
3. retrain TF-IDF on all the data, with the same tags as the model in production (BERT, which
   is not retrained here, must keep the same tags), and tune the ensemble weight again;
4. compare with the model in production on the same test set;
5. publish a new model version only if the ensemble is not worse (or with --force).

The original questions keep their train / validation / test split and the new ones get their
own, so BERT (trained on the original train split) is never evaluated on questions it has seen.

Run:   python -m src.retrain                  # everything (needs a Hugging Face write token)
       python -m src.retrain --no-publish     # dry run: collect, train, compare; publish nothing
Used by the GitHub Actions workflow .github/workflows/retrain.yml (button "Run workflow").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from huggingface_hub import get_token
from sklearn.preprocessing import MultiLabelBinarizer

from src.collect import collect_new
from src.dataset import COLLECTED, ORIGINAL, pull_data, push_data
from src.ensemble import combine, tune_ensemble
from src.metrics import evaluate
from src.preprocessing import load_posts, prepare_dataset, split_train_val_test
from src.registry import MODELS_DIR, _git_commit, copy_editable, list_versions, pull, push
from src.tagger import CARDS_FILE, Tagger
from src.tfidf_model import fit_tfidf

WORK_DIR = MODELS_DIR / "retrain"
MIN_NEW_QUESTIONS = 100  # fewer new usable questions: not worth a new model


def next_version(versions: list[str]) -> str:
    """Next minor version after the highest published one: v1.1.0 -> v1.2.0."""
    parsed = [tuple(map(int, m.groups())) for v in versions if (m := re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", v))]
    major, minor, _ = max(parsed, default=(1, -1, 0))
    return f"v{major}.{minor + 1}.0"


def build_splits(original_csv: Path, collected_csv: Path, labels: list[str]):
    """Train / validation / test sets with all the data, restricted to `labels`.

    Original questions: exactly the split used to train the models in production.
    New questions: split 70 / 15 / 15 separately, then added to each set.
    Returns (train, val, test, mlb, n_new) where n_new = new questions with at least one known tag.
    """
    train, val, test, mlb = prepare_dataset(original_csv)
    if list(mlb.classes_) != labels:
        raise ValueError("The original data no longer gives the tags of the model in production.")

    new = load_posts(collected_csv)
    new = new[~new["post_id"].isin(pd.read_csv(original_csv)["post_id"])]
    known = set(labels)
    new["tags"] = new["tags"].apply(lambda tags: [t for t in tags if t in known])
    new = new[new["tags"].str.len() > 0].reset_index(drop=True)
    if len(new) >= MIN_NEW_QUESTIONS:
        parts = split_train_val_test(new, mlb.transform(new["tags"]))
        train, val, test = (pd.concat([old, add], ignore_index=True) for old, add in zip((train, val, test), parts))
    return train, val, test, mlb, len(new)


def summary_markdown(report: dict) -> str:
    """Report for the GitHub Actions run page."""
    lines = [
        "## Retraining report",
        "",
        f"- New questions collected: **{report['collected']}** "
        f"({report['new_usable']} usable in total, with at least one known tag)",
        f"- Dataset version: **{report.get('data_version') or 'not published'}**",
    ]
    if "comparison" in report:
        lines += ["", "| Test micro F1 | In production | Retrained |", "|---|---|---|"]
        for name, (cur, new) in report["comparison"].items():
            lines.append(f"| {name} | {cur:.4f} | {new:.4f} |")
        lines.append(f"\nTest set: {report['n_test']} questions (original test set + new questions).")
    lines += ["", f"**Decision:** {report['decision']}"]
    return "\n".join(lines) + "\n"


def run(max_questions: int = 5000, publish: bool = True, force: bool = False, model_version: str = "main") -> dict:
    report = {"collected": 0, "new_usable": 0}
    if publish and not get_token():
        raise SystemExit(
            "No Hugging Face token: log in (hf auth login) or set HF_TOKEN, or use --no-publish."
        )

    # 1) Data: latest version + new questions
    data_dir = pull_data(WORK_DIR / "data")
    collected = pd.read_csv(data_dir / COLLECTED)
    new_rows = collect_new(collected, max_questions, key=os.getenv("STACKEXCHANGE_KEY"))
    report["collected"] = int(new_rows["post_id"].nunique())
    print(f"{report['collected']} new questions collected.")
    if report["collected"] == 0:
        report["decision"] = "nothing new to collect: nothing published."
        return report
    collected = pd.concat([collected, new_rows], ignore_index=True)
    collected.to_csv(data_dir / COLLECTED, index=False)

    # 2) Republish the data
    report["data_version"] = push_data(data_dir) if publish else None

    # 3) Same tags and split as the model in production, plus the new questions
    current_dir = pull(model_version)
    current = Tagger(current_dir)
    report["current_version"] = current.version
    train, val, test, mlb, report["new_usable"] = build_splits(
        data_dir / ORIGINAL, data_dir / COLLECTED, current.labels
    )
    if report["new_usable"] < MIN_NEW_QUESTIONS:
        report["decision"] = (
            f"only {report['new_usable']} usable new questions (minimum {MIN_NEW_QUESTIONS}): "
            "model not retrained, the data will be used by the next run."
        )
        return report
    print(f"Train {len(train)} / validation {len(val)} / test {len(test)} questions.")

    # 4) Retrain TF-IDF, tune the ensemble again with the current BERT
    y_val, y_test = mlb.transform(val["tags"]), mlb.transform(test["tags"])
    tfidf, best_c, tfidf_threshold = fit_tfidf(train, val, mlb)
    bert_val, bert_test = current.bert.scores(val["title"].tolist()), current.bert.scores(test["title"].tolist())
    weight, ens_threshold = tune_ensemble(y_val, bert_val, tfidf.predict_proba(val["title"]))
    weight, ens_threshold = round(weight, 2), round(ens_threshold, 2)

    # 5) Both versions on the same test set
    tfidf_test, cur_tfidf_test = tfidf.predict_proba(test["title"]), current.tfidf.predict_proba(test["title"])
    new_ens = evaluate(y_test, combine(bert_test, tfidf_test, weight), ens_threshold)
    cur_ens = evaluate(y_test, combine(bert_test, cur_tfidf_test, current.bert_weight), current.thresholds["ensemble"])
    new_tfidf = evaluate(y_test, tfidf_test, tfidf_threshold)
    cur_tfidf = evaluate(y_test, cur_tfidf_test, current.thresholds["tfidf"])
    report["comparison"] = {
        "Ensemble": (cur_ens["f1_micro"], new_ens["f1_micro"]),
        "TF-IDF": (cur_tfidf["f1_micro"], new_tfidf["f1_micro"]),
    }
    report["n_test"] = len(test)
    better = new_ens["f1_micro"] >= cur_ens["f1_micro"]
    if not (better or force):
        report["decision"] = f"the retrained ensemble is worse than {current.version}: model not published."
        return report
    if not publish:
        report["decision"] = "dry run (--no-publish): model not published."
        return report

    # 6) New model version = production version with the new TF-IDF and ensemble settings
    version = next_version(list_versions())
    bundle = WORK_DIR / "bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    copy_editable(current_dir, bundle, ignore=shutil.ignore_patterns(".cache", ".gitattributes"))
    joblib.dump({"model": tfidf, "mlb": mlb, "threshold": tfidf_threshold}, bundle / "tfidf_model.joblib")
    (bundle / "ensemble.json").write_text(
        json.dumps({"bert_weight": weight, "threshold": ens_threshold}, indent=2), encoding="utf-8"
    )
    retrain_metrics = {
        "previous_version": current.version,
        "data_version": report["data_version"],
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "tfidf": new_tfidf | {"best_C": best_c},
        "ensemble": new_ens | {"bert_weight": weight},
        "previous_on_same_test": {"tfidf": cur_tfidf, "ensemble": cur_ens},
    }
    (bundle / "metrics" / "retrain_metrics.json").write_text(json.dumps(retrain_metrics, indent=2), encoding="utf-8")
    # Card of each model, shown by the API: scores on the same test set and data sizes.
    # BERT is not retrained: it keeps the original train / validation questions.
    original_ids = set(pd.read_csv(data_dir / ORIGINAL)["post_id"])
    sizes = {"val_examples": len(val), "test_examples": len(test), "data_version": report["data_version"]}
    cards = {
        "tfidf": new_tfidf | sizes | {"train_examples": len(train)},
        "ensemble": new_ens | sizes | {"train_examples": len(train)},
        "bert": evaluate(y_test, bert_test, current.thresholds["bert"]) | sizes | {
            "train_examples": int(train["post_id"].isin(original_ids).sum()),
            "val_examples": int(val["post_id"].isin(original_ids).sum()),
            "data_version": current.cards["bert"]["data_version"] or "original",
        },
    }
    (bundle / CARDS_FILE).write_text(json.dumps(cards, indent=2), encoding="utf-8")
    meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    meta |= {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "source_version": current.version,
        "data_version": report["data_version"],
        "retrained": ["tfidf", "ensemble"],
        "test_f1_micro": new_ens["f1_micro"],
        "test_f1_macro": new_ens["f1_macro"],
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (bundle / "README.md").write_text(
        f"# Stack Overflow tag predictor — {version}\n\n"
        "Predicts the tags of a Stack Overflow question from its title (86 tags, multi-label).\n"
        "Ensemble of TF-IDF + logistic regression and fine-tuned `bert-base-uncased` (ONNX int8).\n\n"
        f"TF-IDF retrained on dataset {report['data_version']} "
        f"(https://huggingface.co/datasets/emiliebrg01/stackoverflow-questions); BERT from {current.version}.\n\n"
        f"Test micro F1: **{meta['test_f1_micro']}**, macro F1: **{meta['test_f1_macro']}** "
        f"({len(test)} questions: original test set + new questions). "
        f"{current.version} on the same test set: {cur_ens['f1_micro']}.\n\n"
        f"Source code: commit `{meta['git_commit']}` of "
        "https://github.com/emiliebrg01/stackoverflow-tag-prediction\n",
        encoding="utf-8",
    )
    push(version, bundle=bundle)
    report["model_version"] = version
    report["decision"] = f"model **{version}** published (ensemble not worse than {current.version})."
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect new questions, republish the data, retrain TF-IDF")
    parser.add_argument("--max-questions", type=int, default=5000)
    parser.add_argument("--no-publish", action="store_true", help="publish nothing (dry run)")
    parser.add_argument("--force", action="store_true", help="publish the model even if it is worse")
    args = parser.parse_args()

    report = run(args.max_questions, publish=not args.no_publish, force=args.force)
    text = summary_markdown(report)
    print(text)
    # On GitHub Actions: report on the run page, and outputs for the next steps
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text)
    if outputs := os.getenv("GITHUB_OUTPUT"):
        with open(outputs, "a", encoding="utf-8") as f:
            f.write(f"model_version={report.get('model_version', '')}\n")

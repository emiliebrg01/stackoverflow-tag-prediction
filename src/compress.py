"""Light version of a published model, for a small CPU server (e.g. Render free tier, 512 MB RAM).

BERT is exported to ONNX and quantized to int8: 4x smaller, ~9x faster on CPU, and
the API no longer needs PyTorch. The int8 scores differ slightly from the original
ones, so the BERT threshold and the ensemble weight/threshold are tuned again on
the validation set; the test set is only used for the final scores.

Build and evaluate:  python -m src.compress --source v1.0.0 --version v1.1.0
... and publish:     python -m src.compress --source v1.0.0 --version v1.1.0 --push
(needs torch, onnx and onnxruntime: see requirements.txt)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.ensemble import combine, tune_ensemble
from src.metrics import best_threshold, evaluate
from src.preprocessing import prepare_dataset
from src.registry import HF_REPO, MODELS_DIR, _git_commit, copy_editable, pull, push

LIGHT_DIR = MODELS_DIR / "bundle_light"
BERT_INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


def export_int8(bert_dir: Path, out_path: Path) -> list[str]:
    """Export the fine-tuned BERT to ONNX, quantize it to int8; return its tag order."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(bert_dir)
    model = AutoModelForSequenceClassification.from_pretrained(bert_dir).eval()
    example = tokenizer(["How to center a div?", "Python dict"], padding=True, return_tensors="pt")
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model_fp32.onnx"
        torch.onnx.export(
            model,
            tuple(example[n] for n in BERT_INPUTS),
            str(fp32),
            input_names=BERT_INPUTS,
            output_names=["logits"],
            # any number of titles, any title length
            dynamic_axes={n: {0: "batch", 1: "seq"} for n in BERT_INPUTS} | {"logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(str(fp32), str(out_path), weight_type=QuantType.QInt8)
    return [model.config.id2label[i] for i in range(model.config.num_labels)]


def build_light_bundle(source: str, version: str, out_dir: Path = LIGHT_DIR) -> dict:
    """Light copy of the published `source` version in `out_dir`, tuned and evaluated. Returns test scores."""
    from src.tagger import CARDS_FILE, Tagger  # needs onnxruntime

    src = pull(source)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "bert").mkdir(parents=True)
    # copyfile / copy_editable: files of the Hugging Face cache are read-only on Linux
    shutil.copyfile(src / "tfidf_model.joblib", out_dir / "tfidf_model.joblib")
    copy_editable(src / "metrics", out_dir / "metrics")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / "bert" / f, out_dir / "bert" / f)

    print(f"Exporting BERT of {source} to ONNX int8...")
    labels = export_int8(src / "bert", out_dir / "bert" / "model.onnx")
    bert_cfg = json.loads((src / "bert" / "tagger_config.json").read_text(encoding="utf-8"))
    bert_cfg |= {"labels": labels, "format": "onnx-int8", "source_version": source}
    (out_dir / "bert" / "tagger_config.json").write_text(json.dumps(bert_cfg, indent=2), encoding="utf-8")
    shutil.copyfile(src / "ensemble.json", out_dir / "ensemble.json")
    (out_dir / "metadata.json").write_text(json.dumps({"version": version}), encoding="utf-8")

    # Scores of the light models on validation (tuning) and test (final evaluation)
    tagger = Tagger(out_dir)
    train, val, test, mlb = prepare_dataset()
    y_val, y_test = mlb.transform(val["tags"]), mlb.transform(test["tags"])
    print("Tuning thresholds on validation...")
    bert_val, tfidf_val = tagger.bert.scores(val["title"].tolist()), tagger.tfidf.predict_proba(val["title"])
    bert_cfg["threshold"] = round(best_threshold(y_val, bert_val), 2)
    weight, ens_threshold = tune_ensemble(y_val, bert_val, tfidf_val)
    weight, ens_threshold = round(weight, 2), round(ens_threshold, 2)

    bert_test, tfidf_test = tagger.bert.scores(test["title"].tolist()), tagger.tfidf.predict_proba(test["title"])
    results = {
        "bert_int8": evaluate(y_test, bert_test, bert_cfg["threshold"]),
        "ensemble_int8": evaluate(y_test, combine(bert_test, tfidf_test, weight), ens_threshold)
        | {"bert_weight": weight},
    }

    (out_dir / "bert" / "tagger_config.json").write_text(json.dumps(bert_cfg, indent=2), encoding="utf-8")
    (out_dir / "ensemble.json").write_text(
        json.dumps({"bert_weight": weight, "threshold": ens_threshold}, indent=2), encoding="utf-8")
    (out_dir / "metrics" / "light_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Card of each model, shown by the API: test scores and data sizes
    sizes = {"train_examples": len(train), "val_examples": len(val), "test_examples": len(test),
             "data_version": "original"}
    cards = {
        "tfidf": evaluate(y_test, tfidf_test, tagger.thresholds["tfidf"]) | sizes,
        "bert": results["bert_int8"] | sizes,
        "ensemble": results["ensemble_int8"] | sizes,
    }
    (out_dir / CARDS_FILE).write_text(json.dumps(cards, indent=2), encoding="utf-8")
    ens = results["ensemble_int8"]
    meta = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "source_version": source,
        "bert_format": "onnx-int8",
        "test_f1_micro": ens["f1_micro"],
        "test_f1_macro": ens["f1_macro"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        f"# Stack Overflow tag predictor — {version} (light)\n\n"
        "Predicts the tags of a Stack Overflow question from its title (86 tags, multi-label).\n"
        "Ensemble of TF-IDF + logistic regression and fine-tuned `bert-base-uncased`.\n\n"
        f"Light version of {source}: BERT exported to ONNX and quantized to int8 "
        "(110 MB instead of 438 MB, runs with onnxruntime, no PyTorch needed). "
        "Thresholds tuned again on validation.\n\n"
        f"Test micro F1: **{meta['test_f1_micro']}**, macro F1: **{meta['test_f1_macro']}**\n\n"
        f"Source code: commit `{meta['git_commit']}` of "
        "https://github.com/emiliebrg01/stackoverflow-tag-prediction\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Light (ONNX int8) version of a published model")
    parser.add_argument("--source", default="v1.0.0", help="published version to compress")
    parser.add_argument("--version", required=True, help="number of the new version, e.g. v1.1.0")
    parser.add_argument("--repo", default=HF_REPO)
    parser.add_argument("--push", action="store_true", help="publish it on the Hub")
    args = parser.parse_args()

    results = build_light_bundle(args.source, args.version)
    for name, r in results.items():
        print(f"{name:14s} test F1 micro {r['f1_micro']:.4f}  macro {r['f1_macro']:.4f}")
    if args.push:
        push(args.version, args.repo, bundle=LIGHT_DIR)
    else:
        print(f"Bundle ready in {LIGHT_DIR}. Add --push to publish it as {args.version}.")

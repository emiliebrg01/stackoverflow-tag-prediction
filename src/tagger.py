"""Load a published model version and predict tags with TF-IDF, BERT or their ensemble.

Example:
    tagger = Tagger.from_hub("v1.1.0")
    tagger.predict(["How to center a div with CSS?"])   # -> [[("css", 0.95), ("html", 0.81)]]

BERT is run with onnxruntime when the version contains `bert/model.onnx` (light
versions, from v1.1.0: no torch needed, fits a small CPU server), otherwise with
PyTorch (v1.0.0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

from src.ensemble import combine
from src.metrics import scores_to_labels
from src.registry import pull

MODELS = ("ensemble", "tfidf", "bert")
MODEL_INFO = {  # name shown to users, and what the model does
    "ensemble": ("Ensemble", "Weighted average of TF-IDF and BERT. Best accuracy."),
    "tfidf": ("TF-IDF", "Keywords and character chunks + logistic regression. Fastest."),
    "bert": ("BERT", "Fine-tuned language model that reads the whole sentence."),
}
CARDS_FILE = "metrics/models.json"  # test scores and data sizes of each model of a version
CARD_METRICS = ("f1_micro", "f1_macro", "precision_micro", "recall_micro", "precision_at_1", "threshold")


def _legacy_cards(bundle_dir: Path) -> dict:
    """Cards of versions published before models.json (v1.0.0, v1.1.0): scores only."""
    metrics = bundle_dir / "metrics"
    read = lambda name: json.loads((metrics / name).read_text(encoding="utf-8")) if (metrics / name).exists() else {}
    cards = {m: read(f"{m}_metrics.json") for m in MODELS}
    light = read("light_metrics.json")  # light version: its BERT was evaluated again in int8
    cards["bert"] = light.get("bert_int8", cards["bert"])
    cards["ensemble"] = light.get("ensemble_int8", cards["ensemble"])
    return cards


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class OnnxBert:
    """BERT exported to ONNX (int8): onnxruntime + tokenizers only."""

    backend = "onnx"

    def __init__(self, bert_dir: Path, cfg: dict, batch_size: int = 16):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.labels = cfg["labels"]
        self.batch_size = batch_size  # small batches keep the memory peak low
        self.tokenizer = Tokenizer.from_file(str(bert_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(cfg["max_length"])
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        # BERT_THREADS=1 on a server with a fraction of a CPU (0 = use every core)
        opts.intra_op_num_threads = int(os.getenv("BERT_THREADS", "0"))
        opts.enable_cpu_mem_arena = False  # give memory back after each batch
        self.session = ort.InferenceSession(
            str(bert_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def scores(self, titles: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(titles), self.batch_size):
            enc = self.tokenizer.encode_batch(titles[i : i + self.batch_size])
            feed = {
                "input_ids": [e.ids for e in enc],
                "attention_mask": [e.attention_mask for e in enc],
                "token_type_ids": [e.type_ids for e in enc],
            }
            feed = {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs}
            out.append(_sigmoid(self.session.run(None, feed)[0]))
        return np.concatenate(out)


class TorchBert:
    """Original fine-tuned BERT (PyTorch + transformers)."""

    backend = "torch"

    def __init__(self, bert_dir: Path, cfg: dict, batch_size: int = 64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(bert_dir).eval()
        self.max_length, self.batch_size = cfg["max_length"], batch_size
        id2label = self.model.config.id2label
        self.labels = [id2label[i] for i in range(self.model.config.num_labels)]

    def scores(self, titles: list[str]) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(titles), self.batch_size):
                enc = self.tokenizer(
                    titles[i : i + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                out.append(torch.sigmoid(self.model(**enc).logits).numpy())
        return np.concatenate(out)


def load_bert(bert_dir: str | Path) -> tuple[OnnxBert | TorchBert, dict]:
    """The BERT of a version (ONNX if available, else PyTorch) and its config (threshold, max_length)."""
    bert_dir = Path(bert_dir)
    cfg = json.loads((bert_dir / "tagger_config.json").read_text(encoding="utf-8"))
    bert_cls = OnnxBert if (bert_dir / "model.onnx").exists() else TorchBert
    return bert_cls(bert_dir, cfg), cfg


class Tagger:
    """The three models of one published version (folder downloaded from the Hub)."""

    def __init__(self, bundle_dir: str | Path):
        bundle_dir = Path(bundle_dir)
        self.metadata = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
        self.version = self.metadata["version"]

        tfidf = joblib.load(bundle_dir / "tfidf_model.joblib")
        self.tfidf, self.labels = tfidf["model"], list(tfidf["mlb"].classes_)
        self.bert, bert_cfg = load_bert(bundle_dir / "bert")

        ens = json.loads((bundle_dir / "ensemble.json").read_text(encoding="utf-8"))
        self.bert_weight = ens["bert_weight"]
        self.thresholds = {
            "tfidf": tfidf["threshold"],
            "bert": bert_cfg["threshold"],
            "ensemble": ens["threshold"],
        }

        # Both models must output their scores in the same tag order, otherwise averaging them is meaningless
        if self.bert.labels != self.labels:
            raise ValueError(
                "TF-IDF and BERT do not use the same tags in the same order."
            )
        self.cards = self._load_cards(bundle_dir)

    def _load_cards(self, bundle_dir: Path) -> dict:
        """For each model: name, description, test scores, numbers of examples, size."""
        path = bundle_dir / CARDS_FILE
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else _legacy_cards(bundle_dir)
        bert_dir = bundle_dir / "bert"
        size_mb = {
            "tfidf": (bundle_dir / "tfidf_model.joblib").stat().st_size / 1e6,
            "bert": sum(f.stat().st_size for f in bert_dir.iterdir() if f.is_file()) / 1e6,
        }
        size_mb["ensemble"] = size_mb["tfidf"] + size_mb["bert"]
        cards = {}
        for m in MODELS:
            card = raw.get(m, {})
            cards[m] = {
                "label": MODEL_INFO[m][0],
                "description": MODEL_INFO[m][1],
                **{k: card.get(k) for k in CARD_METRICS},
                "threshold": self.thresholds[m],  # the one actually used
                "train_examples": card.get("train_examples"),
                "val_examples": card.get("val_examples"),
                "test_examples": card.get("test_examples"),
                "data_version": card.get("data_version"),
                "size_mb": round(size_mb[m], 1),
            }
        return cards

    @classmethod
    def from_hub(cls, version: str = "main") -> "Tagger":
        """Download (once, then cached) a version from the Hugging Face Hub and load it."""
        return cls(pull(version))

    def scores(self, titles: list[str], model: str = "ensemble") -> np.ndarray:
        """Probability (0-1) of each tag for each title: array of shape (n_titles, n_tags)."""
        if model == "tfidf":
            return self.tfidf.predict_proba(titles)
        if model == "bert":
            return self.bert.scores(titles)
        if model == "ensemble":
            return combine(
                self.bert.scores(titles),
                self.tfidf.predict_proba(titles),
                self.bert_weight,
            )
        raise ValueError(f"Unknown model '{model}': choose among {MODELS}.")

    def predict(
        self, titles: list[str], model: str = "ensemble", top_k: int | None = None
    ) -> list[list[tuple[str, float]]]:
        """Predicted (tag, score) pairs for each title, most confident first.

        top_k=None: every tag above the model's decision threshold (at least one).
        top_k=N: the N most likely tags, whatever their score.
        """
        titles = list(titles)
        if not titles:
            return []
        scores = self.scores(titles, model)
        if top_k is None:
            picked = [np.flatnonzero(row) for row in scores_to_labels(scores, self.thresholds[model])]
        else:
            picked = np.argsort(-scores, axis=1)[:, :top_k]
        results = []
        for row_scores, idx in zip(scores, picked):
            tags = [(self.labels[j], round(float(row_scores[j]), 3)) for j in idx]
            results.append(sorted(tags, key=lambda x: -x[1]))
        return results

"""Load a published model version and predict tags with TF-IDF, BERT or their ensemble.

Example:
    tagger = Tagger.from_hub("v1.0.0")
    tagger.predict(["How to center a div with CSS?"])   # -> [[("css", 0.95), ("html", 0.81)]]
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.ensemble import combine
from src.metrics import scores_to_labels
from src.registry import pull

MODELS = ("ensemble", "tfidf", "bert")


class Tagger:
    """The three models of one published version (folder downloaded from the Hub)."""

    def __init__(self, bundle_dir: str | Path):
        bundle_dir = Path(bundle_dir)
        self.metadata = json.loads((bundle_dir / "metadata.json").read_text())
        self.version = self.metadata["version"]

        tfidf = joblib.load(bundle_dir / "tfidf_model.joblib")
        self.tfidf, self.labels = tfidf["model"], list(tfidf["mlb"].classes_)

        bert_dir = bundle_dir / "bert"
        self.tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        self.bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).eval()
        bert_cfg = json.loads((bert_dir / "tagger_config.json").read_text())
        self.max_length = bert_cfg["max_length"]

        ens = json.loads((bundle_dir / "ensemble.json").read_text())
        self.bert_weight = ens["bert_weight"]
        self.thresholds = {
            "tfidf": tfidf["threshold"],
            "bert": bert_cfg["threshold"],
            "ensemble": ens["threshold"],
        }

        # Both models must output their scores in the same tag order, otherwise averaging them is meaningless
        bert_labels = [
            self.bert.config.id2label[i] for i in range(self.bert.config.num_labels)
        ]
        if bert_labels != self.labels:
            raise ValueError(
                "TF-IDF and BERT do not use the same tags in the same order."
            )

    @classmethod
    def from_hub(cls, version: str = "main") -> "Tagger":
        """Download (once, then cached) a version from the Hugging Face Hub and load it."""
        return cls(pull(version))

    @torch.no_grad()
    def _bert_scores(self, titles: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(titles), batch_size):
            enc = self.tokenizer(
                titles[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            out.append(torch.sigmoid(self.bert(**enc).logits).numpy())
        return np.concatenate(out)

    def scores(self, titles: list[str], model: str = "ensemble") -> np.ndarray:
        """Probability (0-1) of each tag for each title: array of shape (n_titles, n_tags)."""
        if model == "tfidf":
            return self.tfidf.predict_proba(titles)
        if model == "bert":
            return self._bert_scores(titles)
        if model == "ensemble":
            return combine(
                self._bert_scores(titles),
                self.tfidf.predict_proba(titles),
                self.bert_weight,
            )
        raise ValueError(f"Unknown model '{model}': choose among {MODELS}.")

    def predict(
        self, titles: list[str], model: str = "ensemble"
    ) -> list[list[tuple[str, float]]]:
        """Predicted (tag, score) pairs for each title, most confident first (at least one tag)."""
        titles = list(titles)
        if not titles:
            return []
        scores = self.scores(titles, model)
        preds = scores_to_labels(scores, self.thresholds[model])
        results = []
        for row_scores, row_preds in zip(scores, preds):
            tags = [
                (self.labels[j], round(float(row_scores[j]), 3))
                for j in np.flatnonzero(row_preds)
            ]
            results.append(sorted(tags, key=lambda x: -x[1]))
        return results

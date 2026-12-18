"""Tests of the data collection and retraining workflow (no network): python -m pytest"""
import pandas as pd
import pytest

from src.collect import COLUMNS, SETTLE_DAYS, collect_new, fetch_questions, to_rows
from src.preprocessing import DATA_PATH, prepare_dataset
from src.retrain import MIN_NEW_QUESTIONS, build_splits, next_version


class FakeSession:
    """Stands for requests.Session: returns the given API pages and records the calls."""

    def __init__(self, pages):
        self.pages, self.calls = list(pages), []

    def get(self, url, params, timeout):
        self.calls.append(params)
        page = self.pages.pop(0)
        return type("Response", (), {"json": lambda self: page})()


def question(qid, tags, title="How to use C# &amp; LINQ?", score=0, created=1_000):
    return {"question_id": qid, "tags": tags, "title": title, "score": score, "creation_date": created}


def test_to_rows_one_row_per_tag_unescaped_and_skips_downvoted():
    rows = to_rows([question(1, ["c#", "linq"]), question(2, ["java"], score=-3)])
    assert list(rows.columns) == COLUMNS
    assert rows["tag_name"].tolist() == ["c#", "linq"]
    assert rows["tag_position"].tolist() == [0, 1]
    assert rows["title"].iloc[0] == "How to use C# & LINQ?"


def test_fetch_questions_follows_pages_until_the_end():
    session = FakeSession([
        {"items": [question(1, ["python"])], "has_more": True},
        {"items": [question(2, ["java"])], "has_more": False},
    ])
    rows = fetch_questions(0, 10, session=session)
    assert rows["post_id"].tolist() == [1, 2]
    assert [c["page"] for c in session.calls] == [1, 2]
    assert session.calls[0]["order"] == "asc"


def test_fetch_questions_reports_api_errors():
    session = FakeSession([{"error_id": 502, "error_name": "throttle_violation", "error_message": "too many requests"}])
    with pytest.raises(RuntimeError, match="throttle_violation"):
        fetch_questions(0, 10, session=session)


def test_collect_new_continues_after_the_last_collected_question():
    collected = to_rows([question(1, ["python"], created=500)])
    session = FakeSession([{"items": [question(1, ["python"]), question(2, ["java"])], "has_more": False}])
    now = 100 * 86400
    new = collect_new(collected, now=now, session=session)
    assert session.calls[0]["fromdate"] == 501
    assert session.calls[0]["todate"] == now - SETTLE_DAYS * 86400
    assert new["post_id"].tolist() == [2]  # already collected questions are not added twice


@pytest.mark.parametrize("versions, expected", [
    ([], "v1.0.0"),
    (["v1.0.0", "v1.1.0"], "v1.2.0"),
    (["v1.9.0", "v1.10.0", "v1.2.0"], "v1.11.0"),  # numeric order, not text order
])
def test_next_version(versions, expected):
    assert next_version(versions) == expected


def test_build_splits_keeps_the_original_split_and_adds_new_questions(tmp_path):
    train0, val0, test0, mlb = prepare_dataset(DATA_PATH)
    labels = list(mlb.classes_)
    n_new = MIN_NEW_QUESTIONS + 20
    items = [question(10**8 + i, [labels[i % 5], "some-unknown-tag"], title=f"question {i}") for i in range(n_new)]
    items.append(question(10**9, ["only-unknown-tag"]))  # no known tag: unusable
    collected = tmp_path / "collected.csv"
    to_rows(items).to_csv(collected, index=False)

    train, val, test, mlb2, usable = build_splits(DATA_PATH, collected, labels)

    assert usable == n_new
    assert list(mlb2.classes_) == labels
    for before, after in ((train0, train), (val0, val), (test0, test)):
        assert set(before["post_id"]) <= set(after["post_id"])  # original split unchanged
    assert len(train) + len(val) + len(test) == len(train0) + len(val0) + len(test0) + n_new
    assert "some-unknown-tag" not in set(train["tags"].explode())


def test_build_splits_ignores_too_few_new_questions(tmp_path):
    _, _, _, mlb = prepare_dataset(DATA_PATH)
    collected = tmp_path / "collected.csv"
    to_rows([question(10**8, ["python"])]).to_csv(collected, index=False)
    train, val, test, _, usable = build_splits(DATA_PATH, collected, list(mlb.classes_))
    assert usable == 1
    assert 10**8 not in set(pd.concat([train, val, test])["post_id"])


def test_tagger_top_k_returns_the_most_likely_tags():
    import numpy as np

    from src.tagger import Tagger

    tagger = Tagger.__new__(Tagger)  # no model files: scores are given below
    tagger.labels = ["css", "html", "java", "python"]
    tagger.thresholds = {"tfidf": 0.5}
    tagger.scores = lambda titles, model: np.array([[0.9, 0.6, 0.2, 0.1]])
    assert tagger.predict(["t"], "tfidf") == [[("css", 0.9), ("html", 0.6)]]  # above the threshold
    assert tagger.predict(["t"], "tfidf", top_k=3) == [[("css", 0.9), ("html", 0.6), ("java", 0.2)]]
    assert tagger.predict(["t"], "tfidf", top_k=1) == [[("css", 0.9)]]


def test_downloaded_version_can_be_changed_once_copied(tmp_path):
    """Files of the Hugging Face cache are read-only on Linux: the copy must be writable."""
    import os
    import stat

    from src.registry import copy_editable

    src = tmp_path / "downloaded"
    (src / "bert").mkdir(parents=True)
    for f in (src / "tfidf_model.joblib", src / "bert" / "model.onnx"):
        f.write_text("old")
        os.chmod(f, stat.S_IREAD)  # read-only, like the cache
    copy = copy_editable(src, tmp_path / "bundle")
    (copy / "tfidf_model.joblib").write_text("new")  # failed on GitHub Actions before
    (copy / "bert" / "model.onnx").write_text("new")
    assert (copy / "tfidf_model.joblib").read_text() == "new"
    for f in (src / "tfidf_model.joblib", src / "bert" / "model.onnx"):
        os.chmod(f, stat.S_IWRITE | stat.S_IREAD)  # let pytest clean up

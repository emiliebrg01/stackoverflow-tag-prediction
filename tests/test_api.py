"""API tests with a fake model (no download): python -m pytest"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app


class FakeTagger:
    version = "test"
    metadata = {"version": "test", "test_f1_micro": 0.5}

    def predict(self, titles, model="ensemble"):
        return [
            [("python", 0.9)]
            if "python" in t.lower()
            else [("css", 0.8), ("html", 0.6)]
            for t in titles
        ]


@pytest.fixture
def client():
    app.state.tagger = FakeTagger()
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model").json()
    assert body["version"] == "test"
    assert body["default_model"] == "ensemble"
    assert body["limits"] == {"max_titles": 1000, "max_file_rows": 5000}  # read by the interface


def test_predict_one_title(client):
    r = client.post(
        "/predict", json={"title": "  Python list comprehension  ", "model": "tfidf"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["title"] == "Python list comprehension"  # surrounding spaces removed
    assert body["model"] == "tfidf"
    assert body["tags"] == [{"tag": "python", "score": 0.9}]


@pytest.mark.parametrize(
    "payload", [{"title": ""}, {"title": "   "}, {"title": "ok", "model": "gpt"}, {}]
)
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_batch(client):
    r = client.post("/predict/batch/json", json={"titles": ["Python dict", "Center a div"]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["tags"][0]["tag"] for p in preds] == ["python", "css"]


@pytest.mark.parametrize("titles", [[], ["ok", ""], ["x"] * 1001])
def test_predict_batch_rejects_invalid_input(client, titles):
    assert client.post("/predict/batch/json", json={"titles": titles}).status_code == 422


@pytest.mark.parametrize("sep", [",", ";"])
def test_predict_file(client, sep):
    csv = f"id{sep}title\n1{sep}Python dict\n2{sep}\n3{sep}Center a div\n"
    r = client.post("/predict/batch/csv", files={"file": ("questions.csv", csv, "text/csv")})
    assert r.status_code == 200
    assert 'filename="questions_tagged.csv"' in r.headers["content-disposition"]
    out = pd.read_csv(io.StringIO(r.text), keep_default_na=False)
    assert out["predicted_tags"].tolist() == [
        "python",
        "",
        "css;html",
    ]  # empty title -> no tag
    assert out["predicted_scores"].tolist() == ["0.900", "", "0.800;0.600"]


def test_predict_file_single_column_keeps_commas(client):
    csv = "title\nHow to merge two dicts, in Python?\nCenter a div\n"
    r = client.post("/predict/batch/csv", files={"file": ("q.csv", csv, "text/csv")})
    assert r.status_code == 200
    out = pd.read_csv(io.StringIO(r.text), keep_default_na=False)
    assert out["title"].tolist() == [
        "How to merge two dicts, in Python?",
        "Center a div",
    ]
    assert out["predicted_tags"].tolist() == ["python", "css;html"]


def test_predict_file_excel_encoding(client):
    csv = "title;auteur\nPython dict;Émilie\n".encode(
        "cp1252"
    )  # CSV saved by Excel (French Windows)
    r = client.post("/predict/batch/csv", files={"file": ("q.csv", csv, "text/csv")})
    assert r.status_code == 200
    assert "Émilie" in r.text


def test_predict_file_empty(client):
    r = client.post("/predict/batch/csv", files={"file": ("q.csv", "", "text/csv")})
    assert r.status_code == 400


def test_predict_file_without_title_column(client):
    r = client.post(
        "/predict/batch/csv", files={"file": ("q.csv", "id,text\n1,hello\n", "text/csv")}
    )
    assert r.status_code == 400
    assert "title" in r.json()["detail"]

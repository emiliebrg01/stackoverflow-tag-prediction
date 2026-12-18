"""REST API to predict the tags of Stack Overflow questions.

Run locally:   uvicorn api.main:app --reload
Documentation: http://127.0.0.1:8000/docs

Environment variables:
    MODEL_VERSION   model version to serve: a tag such as v1.1.0, or "main" (latest)
    MAX_TITLES      max titles per /predict/batch/json request (default 1000)
    MAX_FILE_ROWS   max rows per /predict/batch/csv request (default 5000)
Lower the two limits on a small server, where BERT is slow.

Everything the web interface shows (models and their scores, tags, examples, limits)
comes from GET /model.
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from src.registry import DATA_REPO, HF_REPO, ROOT, SOURCE_URL
from src.tagger import MODELS, Tagger

MODEL_VERSION = os.getenv("MODEL_VERSION", "main")
MAX_TOP_K = 10  # largest number of tags a client can ask for
EXAMPLES_PATH = ROOT / "data" / "sample_questions.csv"  # example titles offered by the interface
MAX_TITLES = int(os.getenv("MAX_TITLES", "1000"))  # per /predict/batch/json request
MAX_FILE_ROWS = int(os.getenv("MAX_FILE_ROWS", "5000"))  # per /predict/batch/csv request
MAX_FILE_MB = 5

ModelName = Literal["ensemble", "tfidf", "bert"]
TopK = Annotated[
    int | None,
    Field(
        ge=1,
        le=MAX_TOP_K,
        description="Number of tags to return (the most likely ones). "
        "Empty: every tag above the model's decision threshold.",
    ),
]
Title = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The model is loaded once, at startup (tests inject a fake one beforehand)
    if getattr(app.state, "tagger", None) is None:
        app.state.tagger = Tagger.from_hub(MODEL_VERSION)
    yield


app = FastAPI(
    title="Stack Overflow tag predictor",
    description="Predicts the tags of a Stack Overflow question from its title "
    "(TF-IDF, fine-tuned BERT, or their ensemble).",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Request / response schemas ----------


class Tag(BaseModel):
    tag: str
    score: float = Field(description="Probability between 0 and 1")


class PredictRequest(BaseModel):
    title: Title = Field(examples=["How to center a div with CSS?"])
    model: ModelName = "ensemble"
    top_k: TopK = None


class PredictResponse(BaseModel):
    model: str
    version: str
    title: str
    tags: list[Tag]


class BatchRequest(BaseModel):
    titles: list[Title] = Field(
        min_length=1,
        max_length=MAX_TITLES,
        examples=[["How to center a div with CSS?", "Python list comprehension"]],
    )
    model: ModelName = "ensemble"
    top_k: TopK = None


class Prediction(BaseModel):
    title: str
    tags: list[Tag]


class BatchResponse(BaseModel):
    model: str
    version: str
    predictions: list[Prediction]


def _to_tags(pairs: list[tuple[str, float]]) -> list[Tag]:
    return [Tag(tag=t, score=s) for t, s in pairs]


# ---------- Endpoints ----------


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    """Liveness check."""
    return {"status": "ok"}


def _examples() -> list[str]:
    if not EXAMPLES_PATH.exists():
        return []
    return pd.read_csv(EXAMPLES_PATH)["title"].dropna().astype(str).tolist()


@app.get("/model")
def model_info(request: Request):
    """Everything about the loaded version: each model with its test scores and data sizes,
    the tags it knows, example questions, request limits and links."""
    tagger = request.app.state.tagger
    return {
        "version": tagger.version,
        "created_at": tagger.metadata.get("created_at"),
        "available_models": list(MODELS),
        "default_model": "ensemble",
        "models": tagger.cards,
        "n_tags": len(tagger.labels),  # number of tags the models can predict
        "tags": tagger.labels,
        "examples": _examples(),
        "limits": {
            "max_titles": MAX_TITLES,
            "max_file_rows": MAX_FILE_ROWS,
            "max_top_k": MAX_TOP_K,
        },
        "links": {
            "model": f"https://huggingface.co/{HF_REPO}",
            "dataset": f"https://huggingface.co/datasets/{DATA_REPO}",
            "source": SOURCE_URL,
        },
        "metadata": tagger.metadata,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    """Tags of one question."""
    tagger = request.app.state.tagger
    tags = tagger.predict([body.title], body.model, body.top_k)[0]
    return PredictResponse(
        model=body.model, version=tagger.version, title=body.title, tags=_to_tags(tags)
    )


@app.post("/predict/batch/json", response_model=BatchResponse)
def predict_batch_json(body: BatchRequest, request: Request):
    """Batch prediction, JSON in / JSON out: tags of a list of questions (up to MAX_TITLES, 1,000 by default)."""
    tagger = request.app.state.tagger
    results = tagger.predict(body.titles, body.model, body.top_k)
    return BatchResponse(
        model=body.model,
        version=tagger.version,
        predictions=[
            Prediction(title=t, tags=_to_tags(tags))
            for t, tags in zip(body.titles, results)
        ],
    )


def _read_csv(content: bytes) -> pd.DataFrame:
    """Read a CSV whatever its separator (, or ;) and encoding (UTF-8 or Excel/Windows)."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise HTTPException(400, "Could not decode the file: save it as UTF-8 CSV.")

    # Separator = the one found in the header line; none found -> single-column file,
    # read line by line so that commas inside titles are kept
    header = text.splitlines()[0] if text.strip() else ""
    sep = max([",", ";", "\t"], key=header.count)
    if header.count(sep) == 0:
        sep = "\x1f"  # a character never found in text
    try:
        return pd.read_csv(io.StringIO(text), sep=sep)
    except Exception as exc:
        raise HTTPException(400, f"Could not read the CSV file: {exc}")


@app.post("/predict/batch/csv")
def predict_batch_csv(
    request: Request,
    file: UploadFile = File(description="CSV file with a 'title' column"),
    model: ModelName = Query("ensemble"),
    top_k: Annotated[
        int | None,
        Query(ge=1, le=MAX_TOP_K, description="Number of tags per question (empty: automatic)"),
    ] = None,
):
    """Batch prediction, CSV in / CSV out: tags of every question of a CSV file (column `title`, up to MAX_FILE_ROWS rows, 5,000 by default).

    Returns the same CSV with two extra columns: `predicted_tags` and `predicted_scores` (separated by `;`).
    """
    content = file.file.read()
    if len(content) > MAX_FILE_MB * 1_000_000:
        raise HTTPException(413, f"File too large (max {MAX_FILE_MB} MB).")
    df = _read_csv(content)

    title_col = next((c for c in df.columns if str(c).strip().lower() == "title"), None)
    if title_col is None:
        raise HTTPException(
            400, f"The CSV needs a 'title' column (found: {list(df.columns)})."
        )
    if len(df) > MAX_FILE_ROWS:
        raise HTTPException(413, f"Too many rows ({len(df)}, max {MAX_FILE_ROWS}).")

    titles = df[title_col].fillna("").astype(str).str.strip()
    filled = titles != ""
    results = iter(request.app.state.tagger.predict(titles[filled].tolist(), model, top_k))
    preds = [
        next(results) if keep else [] for keep in filled
    ]  # empty titles get no tag
    df["predicted_tags"] = [";".join(t for t, _ in p) for p in preds]
    df["predicted_scores"] = [";".join(f"{s:.3f}" for _, s in p) for p in preds]

    out_name = f"{Path(file.filename or 'questions').stem}_tagged.csv"
    return StreamingResponse(
        io.StringIO(df.to_csv(index=False)),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )

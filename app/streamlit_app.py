"""Tag-Rex: web interface (Streamlit) for the Stack Overflow tag predictor. It calls the FastAPI service.

Run locally (with the API running):  streamlit run app/streamlit_app.py
The API address is read from the API_URL environment variable (default: local API).
"""

from __future__ import annotations

import html
import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from trex_widget import trex_html

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 300  # seconds: a large file with BERT can take a while on CPU
WAKE_TIMEOUT = 120  # seconds: a free cloud server sleeps when unused and takes ~1 min to wake up
ASSETS = Path(__file__).parent / "assets"
LINKS = {
    "API docs": f"{API_URL}/docs",
    "Model on Hugging Face": "https://huggingface.co/emiliebrg01/stackoverflow-tagger",
    "Source code": "https://github.com/emiliebrg01/stackoverflow-tag-prediction",
}
MODELS = {
    "ensemble": ("Ensemble (recommended)", "Averages TF-IDF and BERT. Best accuracy."),
    "tfidf": ("TF-IDF", "Keyword-based. Fastest, good for large files."),
    "bert": ("BERT", "Deep learning model that reads the whole sentence."),
}
EXAMPLES = [
    "How to center a div with CSS?",
    "Python list comprehension with a dictionary",
    "Why is my SQL query so slow with a JOIN?",
    "NullPointerException in my Android activity",
    "How to parse JSON in C#?",
]
TEMPLATE_CSV = (
    "title\nHow to center a div with CSS?\nWhy is my SQL query so slow with a JOIN?\n"
)
REX_HEIGHT = 340
LOGO = (
    '<svg viewBox="188 18 112 64" aria-hidden="true"><path fill="#fff" d="M194 50 C202 30 234 24 262 28 C280 31 292 38 '
    "294 48 L292 56 L238 62 C224 68 210 70 200 66 C192 62 190 56 194 50 Z M220 62 L290 58 C290 68 280 76 266 76 "
    'L232 78 C224 76 218 70 220 62 Z"/><circle cx="244" cy="40" r="4" fill="#047857"/></svg>'
)


# ---------- API ----------


def call_api(method: str, path: str, **kwargs) -> requests.Response | None:
    """Call the API and show a readable error instead of a crash."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.RequestException:
        st.error(
            f"The prediction service cannot be reached ({API_URL}). Please try again in a moment."
        )
        return None
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"The request was rejected ({r.status_code}): {detail}")
        return None
    return r


@st.cache_data(
    ttl=60,
    show_spinner="Waking up the prediction service… (up to a minute after a quiet period)",
)
def _fetch_model_info() -> dict:
    r = requests.get(f"{API_URL}/model", timeout=WAKE_TIMEOUT)
    r.raise_for_status()
    return r.json()


def model_info() -> dict | None:
    """Model served by the API, or None if it is unreachable (failures are not cached: retried on the next run)."""
    try:
        return _fetch_model_info()
    except (requests.RequestException, ValueError):
        return None


# ---------- HTML pieces ----------


def html_block(markup: str) -> None:
    # Strip indentation and blank lines: Markdown would otherwise render indented HTML as a code block
    st.markdown(
        "\n".join(line.strip() for line in markup.splitlines() if line.strip()),
        unsafe_allow_html=True,
    )


def esc(value) -> str:
    return html.escape(str(value))


def show_rex(slot, mood: str = "idle", tags: list[str] | None = None) -> None:
    with slot:
        components.html(trex_html(F1, VERSION, mood, tags), height=REX_HEIGHT)


def single_result(title: str, model: str, tags: list[dict]) -> None:
    rows = "".join(
        f'<div class="tag-row"><span class="rank">{i:02d}</span><span class="tag">{esc(t["tag"])}</span>'
        f'<div class="bar"><div style="width:{t["score"] * 100:.0f}%"></div></div>'
        f'<span class="pct">{t["score"]:.0%}</span></div>'
        for i, t in enumerate(tags, 1)
    )
    n = len(tags)
    html_block(f"""
<div class="result">
  <div class="result-head">
    <div><div class="result-title">{n} suggested tag{"s" if n > 1 else ""}</div>
    <div class="result-q">for “{esc(title)}”</div></div>
    <div class="result-meta">{esc(MODELS[model][0].split(" (")[0])} model</div>
  </div>
  {rows}
  <div class="note">Confidence = the model's probability that the tag applies to the question.
  Tags below the decision threshold are hidden; at least one tag is always suggested.</div>
</div>""")


def batch_result(df: pd.DataFrame, csv_bytes: bytes, file_name: str) -> None:
    """Summary figures, readable table and download button for several questions."""
    tags = df["predicted_tags"].str.split(";").apply(lambda ts: [t for t in ts if t])
    top = (
        df["predicted_scores"]
        .str.split(";")
        .apply(lambda ss: max((float(s) for s in ss if s), default=None))
    )
    all_tags = tags.explode().dropna()
    html_block(
        '<div class="stats">'
        + "".join(
            f'<div class="stat"><div class="stat-value">{v}</div><div class="stat-label">{k}</div></div>'
            for k, v in {
                "Questions tagged": f"{int((tags.str.len() > 0).sum()):,}",
                "Tags per question": f"{tags.str.len().mean():.1f}",
                "Distinct tags": f"{all_tags.nunique():,}",
            }.items()
        )
        + "</div>"
    )
    view = pd.DataFrame(
        {"Question": df["title"], "Suggested tags": tags, "Top confidence": top}
    )
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "Question": st.column_config.TextColumn(width="large"),
            "Suggested tags": st.column_config.ListColumn(),
            "Top confidence": st.column_config.ProgressColumn(
                min_value=0, max_value=1, format="percent"
            ),
        },
    )
    st.download_button(
        "Download results as CSV",
        csv_bytes,
        file_name=file_name,
        mime="text/csv",
        on_click="ignore",
        icon=":material/download:",
    )


def top_tags(df: pd.DataFrame) -> list[str]:
    return (
        df["predicted_tags"]
        .str.split(";")
        .explode()
        .loc[lambda s: s != ""]
        .value_counts()
        .index[:3]
        .tolist()
    )


# ---------- Callbacks ----------


def ask_single() -> None:
    st.session_state.run_single = True


def use_example() -> None:
    if st.session_state.example:
        st.session_state.title = st.session_state.example
        st.session_state.run_single = True


# ---------- Page ----------

st.set_page_config(
    page_title="Tag-Rex · Stack Overflow tag prediction",
    page_icon="🦖",
    layout="centered",
    initial_sidebar_state="collapsed",
)
html_block(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>")
info = model_info()
meta = info["metadata"] if info else {}
F1 = meta.get("test_f1_micro")
VERSION = info["version"] if info else "offline"
LIMITS = (info or {}).get("limits", {})
MAX_TITLES = LIMITS.get("max_titles", 1000)
MAX_FILE_ROWS = LIMITS.get("max_file_rows", 5000)
model = st.session_state.get(
    "model", "ensemble"
)  # the selector is rendered under the tool

status = (
    f'<span class="status"><span class="dot"></span>Model {esc(VERSION)} · online</span>'
    if info
    else '<span class="status off"><span class="dot"></span>Service offline</span>'
)
html_block(
    f'<div class="topbar"><div class="brand"><span class="brand-mark">{LOGO}</span>Tag-Rex</div>{status}</div>'
)
if info is None:
    html_block(
        '<div class="banner">The prediction service is not reachable right now, so predictions are unavailable. '
        "Running the project locally? Start the API first: <code>uvicorn api.main:app</code></div>"
    )

col_text, col_rex = st.columns([1.15, 1], gap="large", vertical_alignment="center")
with col_text:
    html_block(f"""
<span class="eyebrow">● Stack Overflow tag prediction</span>
<div class="hero-title">Find the right tags for any <span>programming question.</span></div>
<p class="lede">Paste the title of a question: Tag-Rex suggests the most relevant tags among
<b>86 Stack Overflow tags</b> (python, javascript, sql, c#…), each with a confidence score.
You can also tag a whole list or a CSV file at once.</p>
<div class="facts">
  <div><div class="fact-value">86</div><div class="fact-label">tags known</div></div>
  <div><div class="fact-value">{f"{F1:.2f}" if F1 is not None else "—"}</div><div class="fact-label">F1 score (test)</div></div>
  <div><div class="fact-value">{esc(VERSION)}</div><div class="fact-label">model version</div></div>
</div>""")
rex_slot = col_rex.empty()
show_rex(rex_slot, "idle" if info else "sleep")
roar: list[str] | None = None  # tags the T-rex roars once a prediction arrives

html_block(
    '<hr class="hero-rule"><div class="section-title">Try it</div>'
    '<div class="section-sub">One question at a time, or many at once.</div>'
)

tab_one, tab_many = st.tabs(["One question", "Many questions"])

with tab_one:
    col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
    col_input.text_input(
        "Question title",
        key="title",
        on_change=ask_single,
        placeholder="e.g. How to merge two dictionaries in Python?",
    )
    col_btn.button("Predict", type="primary", on_click=ask_single, width="stretch")
    st.pills("Or try an example", EXAMPLES, key="example", on_change=use_example)

    if st.session_state.pop("run_single", False):
        title = st.session_state.get("title", "").strip()
        if not title:
            st.warning("Type a question title first.")
        else:
            with st.spinner("Reading the question…"):
                r = call_api("POST", "/predict", json={"title": title, "model": model})
            if r is not None:
                st.session_state.single = (title, model, r.json()["tags"])
                roar = [t["tag"] for t in st.session_state.single[2]]
    if "single" in st.session_state:
        single_result(*st.session_state.single)

with tab_many:
    source = st.radio(
        "Input",
        ["Paste titles", "Upload a CSV file"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if source == "Paste titles":
        text = st.text_area(
            "Question titles — one per line",
            height=160,
            placeholder="How to center a div with CSS?\nWhy is my SQL query so slow with a JOIN?",
        )
        titles = [t.strip() for t in text.splitlines() if t.strip()]
        if st.button(
            "Predict tags", type="primary", key="go_paste", disabled=not titles
        ):
            if len(titles) > MAX_TITLES:
                st.warning(f"Up to {MAX_TITLES:,} titles at once: remove some lines.")
            else:
                with st.spinner(f"Reading {len(titles)} questions…"):
                    r = call_api(
                        "POST",
                        "/predict/batch/json",
                        json={"titles": titles, "model": model},
                    )
                if r is not None:
                    preds = r.json()["predictions"]
                    df = pd.DataFrame(
                        {
                            "title": [p["title"] for p in preds],
                            "predicted_tags": [
                                ";".join(t["tag"] for t in p["tags"]) for p in preds
                            ],
                            "predicted_scores": [
                                ";".join(f"{t['score']:.3f}" for t in p["tags"])
                                for p in preds
                            ],
                        }
                    )
                    st.session_state.batch = (
                        df,
                        df.to_csv(index=False).encode("utf-8"),
                        "tagged_questions.csv",
                    )
                    roar = top_tags(df)
    else:
        st.caption(
            f"The file needs a column named **title** (one question per row, up to {MAX_FILE_ROWS:,} rows). "
            "Other columns are kept as they are."
        )
        uploaded = st.file_uploader(
            "CSV file", type="csv", label_visibility="collapsed"
        )
        with st.container(horizontal=True):
            go = st.button(
                "Predict tags", type="primary", key="go_file", disabled=uploaded is None
            )
            st.download_button(
                "Download a template",
                TEMPLATE_CSV,
                file_name="template.csv",
                mime="text/csv",
                on_click="ignore",
                icon=":material/description:",
            )
        if go and uploaded is not None:
            with st.spinner(
                "Reading the file… (about a minute for large files with BERT)"
            ):
                r = call_api(
                    "POST",
                    "/predict/batch/csv",
                    params={"model": model},
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                )
            if r is not None:
                df = pd.read_csv(io.StringIO(r.text), keep_default_na=False)
                df = df.rename(
                    columns={
                        c: "title"
                        for c in df.columns
                        if str(c).strip().lower() == "title"
                    }
                )
                st.session_state.batch = (
                    df,
                    r.content,
                    f"{uploaded.name.removesuffix('.csv')}_tagged.csv",
                )
                roar = top_tags(df)
    if "batch" in st.session_state:
        batch_result(*st.session_state.batch)

if roar:
    show_rex(rex_slot, "roar", roar)

with st.expander(f"Model used: {MODELS[model][0]} — change", icon=":material/tune:"):
    st.radio(
        "Prediction model",
        list(MODELS),
        key="model",
        format_func=lambda m: MODELS[m][0],
        captions=[desc for _, desc in MODELS.values()],
    )

html_block("""
<div class="section-label">How it works</div>
<div class="steps">
  <div class="step"><span class="step-num">01</span><div class="step-title">Write a question title</div>
  <div class="step-text">Type it, or pick one of the examples. A title is enough.</div></div>
  <div class="step"><span class="step-num">02</span><div class="step-title">The model reads it</div>
  <div class="step-text">A TF-IDF model and a BERT model score each of the 86 tags.</div></div>
  <div class="step"><span class="step-num">03</span><div class="step-title">Get the suggested tags</div>
  <div class="step-text">Ranked by confidence. The mascot grows as new model versions get a better F1 score.</div></div>
</div>""")

html_block(
    f'<div class="foot"><span>Tag-Rex · EPF “From PoC to Prod” project'
    f"{' · model published ' + esc(str(meta.get('created_at', ''))[:10]) if meta else ''}</span><span>"
    + "".join(f'<a href="{u}" target="_blank">{esc(k)} ↗</a>' for k, u in LINKS.items())
    + "</span></div>"
)

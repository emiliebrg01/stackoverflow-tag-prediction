"""Tag-Rex: web interface (Streamlit) for the Stack Overflow tag predictor. It calls the FastAPI service.

Run locally (with the API running):  streamlit run app/streamlit_app.py
The API address is read from the API_URL environment variable (default: local API).

Every figure shown here (models and their scores, tags, examples, limits, links) comes
from the API (GET /model): nothing about the model is written in this file.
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
REX_HEIGHT = 340
AUTO = "Auto"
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


# ---------- Formatting ----------


def html_block(markup: str) -> None:
    # Strip indentation and blank lines: Markdown would otherwise render indented HTML as a code block
    st.markdown(
        "\n".join(line.strip() for line in markup.splitlines() if line.strip()),
        unsafe_allow_html=True,
    )


def esc(value) -> str:
    return html.escape(str(value))


def num(value, fmt: str = ".3f") -> str:
    """A figure, or a dash when the model version did not record it."""
    return "—" if value is None else format(value, fmt)


# ---------- HTML pieces ----------


def show_rex(slot, mood: str = "idle", tags: list[str] | None = None) -> None:
    with slot:
        components.html(trex_html(F1, VERSION, mood, tags), height=REX_HEIGHT)


def model_card(card: dict) -> None:
    """Scores and data of the chosen model, in the side panel."""
    scores = {
        "F1 micro": card["f1_micro"],
        "F1 macro": card["f1_macro"],
        "Precision": card["precision_micro"],
        "Recall": card["recall_micro"],
        "Top-1 precision": card["precision_at_1"],
        "Threshold": card["threshold"],
    }
    data = {
        "Training questions": num(card["train_examples"], ","),
        "Validation questions": num(card["val_examples"], ","),
        "Test questions": num(card["test_examples"], ","),
        "Size": f"{num(card['size_mb'], ',.1f')} MB",
    }
    if card.get("data_version"):
        data["Data version"] = card["data_version"]
    cells = "".join(
        f'<div class="kpi"><div class="kpi-value">{num(v, ".2f" if k == "Threshold" else ".3f")}</div>'
        f'<div class="kpi-label">{esc(k)}</div></div>'
        for k, v in scores.items()
    )
    rows = "".join(f"<div><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in data.items())
    html_block(f"""
<div class="side-card">
  <div class="side-card-title">{esc(card["label"])} · test scores</div>
  <div class="kpis">{cells}</div>
  <div class="side-card-title">Data</div>
  <div class="facts-list">{rows}</div>
</div>""")


def single_result(title: str, model: str, top_k: int | None, tags: list[dict]) -> None:
    rows = "".join(
        f'<div class="tag-row"><span class="rank">{i:02d}</span><span class="tag">{esc(t["tag"])}</span>'
        f'<div class="bar"><div style="width:{t["score"] * 100:.0f}%"></div></div>'
        f'<span class="pct">{t["score"]:.0%}</span></div>'
        for i, t in enumerate(tags, 1)
    )
    n = len(tags)
    if top_k is None:
        rule = (
            f"Tags below the model's decision threshold ({CARDS[model]['threshold']:.2f}) are hidden; "
            "at least one tag is always suggested."
        )
    else:
        rule = f"The {top_k} most likely tag{'s' if top_k > 1 else ''}, whatever their confidence."
    html_block(f"""
<div class="result">
  <div class="result-head">
    <div><div class="result-title">{n} suggested tag{"s" if n > 1 else ""}</div>
    <div class="result-q">for “{esc(title)}”</div></div>
    <div class="result-meta">{esc(CARDS[model]["label"])} model</div>
  </div>
  {rows}
  <div class="note">Confidence = the model's probability that the tag applies to the question. {esc(rule)}</div>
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


def comparison_table() -> pd.DataFrame:
    """All the models of the version side by side (formatted: a dash when a figure was not recorded)."""
    columns = {
        "F1 micro": ("f1_micro", ".3f"),
        "F1 macro": ("f1_macro", ".3f"),
        "Precision": ("precision_micro", ".3f"),
        "Recall": ("recall_micro", ".3f"),
        "Top-1 precision": ("precision_at_1", ".3f"),
        "Training questions": ("train_examples", ","),
        "Test questions": ("test_examples", ","),
        "Size (MB)": ("size_mb", ",.1f"),
    }
    return pd.DataFrame(
        [{"Model": c["label"]} | {name: num(c[key], fmt) for name, (key, fmt) in columns.items()}
         for c in CARDS.values()]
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
    initial_sidebar_state="expanded",
)
html_block(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>")
info = model_info()
meta = (info or {}).get("metadata", {})
CARDS: dict = (info or {}).get("models", {})
TAGS: list[str] = (info or {}).get("tags", [])
N_TAGS: int | None = (info or {}).get("n_tags")
EXAMPLES: list[str] = (info or {}).get("examples", [])
LIMITS: dict = (info or {}).get("limits", {})
LINKS: dict = (info or {}).get("links", {})
F1 = meta.get("test_f1_micro")
VERSION = info["version"] if info else "offline"

# ----- Side panel: model and number of tags -----
model, top_k = None, None
with st.sidebar:
    html_block('<div class="side-head">Prediction settings</div>')
    if info:
        model = st.radio(
            "Model",
            list(CARDS),
            index=list(CARDS).index(info["default_model"]),
            format_func=lambda m: CARDS[m]["label"],
            captions=[f"F1 {num(c['f1_micro'])} · {c['description']}" for c in CARDS.values()],
            key="model",
        )
        choice = st.select_slider(
            "Number of tags",
            options=[AUTO] + list(range(1, LIMITS["max_top_k"] + 1)),
            key="top_k",
            help="Auto: every tag the model is confident enough about (above its decision threshold). "
            "A number: exactly that many tags, the most likely ones.",
        )
        top_k = None if choice == AUTO else int(choice)
        model_card(CARDS[model])
    else:
        st.caption("Settings will appear once the prediction service is reachable.")

# ----- Top bar and hero -----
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
    tags_text = f"<b>{N_TAGS} Stack Overflow tags</b>" if N_TAGS else "Stack Overflow tags"
    html_block(f"""
<span class="eyebrow">● Stack Overflow tag prediction</span>
<div class="hero-title">Find the right tags for any <span>programming question.</span></div>
<p class="lede">Paste the title of a question: Tag-Rex suggests the most relevant tags among
{tags_text}, each with a confidence score. You can also tag a whole list or a CSV file at once.</p>
<div class="facts">
  <div><div class="fact-value">{N_TAGS or "—"}</div><div class="fact-label">tags known</div></div>
  <div><div class="fact-value">{num(CARDS[model]["f1_micro"], ".2f") if model else "—"}</div>
  <div class="fact-label">F1 score · {esc(CARDS[model]["label"]) if model else "test"}</div></div>
  <div><div class="fact-value">{esc(VERSION)}</div><div class="fact-label">model version</div></div>
</div>""")
rex_slot = col_rex.empty()
show_rex(rex_slot, "idle" if info else "sleep")
roar: list[str] | None = None  # tags the T-rex roars once a prediction arrives

html_block(
    '<hr class="hero-rule"><div class="section-title">Try it</div>'
    '<div class="section-sub">One question at a time, or many at once. '
    "Model and number of tags are set in the left panel.</div>"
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
    col_btn.button("Predict", type="primary", on_click=ask_single, width="stretch", disabled=not info)
    if EXAMPLES:
        st.pills("Or try an example", EXAMPLES, key="example", on_change=use_example)

    if st.session_state.pop("run_single", False) and info:
        title = st.session_state.get("title", "").strip()
        if not title:
            st.warning("Type a question title first.")
        else:
            with st.spinner("Reading the question…"):
                r = call_api("POST", "/predict", json={"title": title, "model": model, "top_k": top_k})
            if r is not None:
                st.session_state.single = (title, model, top_k, r.json()["tags"])
                roar = [t["tag"] for t in st.session_state.single[3]]
    if "single" in st.session_state and info:
        single_result(*st.session_state.single)

with tab_many:
    source = st.radio(
        "Input",
        ["Paste titles", "Upload a CSV file"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if source == "Paste titles":
        max_titles = LIMITS.get("max_titles")
        text = st.text_area(
            f"Question titles — one per line{f', up to {max_titles:,}' if max_titles else ''}",
            height=160,
            placeholder="\n".join(EXAMPLES[:2]),
        )
        titles = [t.strip() for t in text.splitlines() if t.strip()]
        if st.button(
            "Predict tags", type="primary", key="go_paste", disabled=not titles or not info
        ):
            if len(titles) > max_titles:
                st.warning(f"Up to {max_titles:,} titles at once: remove some lines.")
            else:
                with st.spinner(f"Reading {len(titles)} questions…"):
                    r = call_api(
                        "POST",
                        "/predict/batch/json",
                        json={"titles": titles, "model": model, "top_k": top_k},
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
        if info:
            st.caption(
                f"The file needs a column named **title** (one question per row, up to "
                f"{LIMITS['max_file_rows']:,} rows). Other columns are kept as they are."
            )
        uploaded = st.file_uploader(
            "CSV file", type="csv", label_visibility="collapsed"
        )
        with st.container(horizontal=True):
            go = st.button(
                "Predict tags", type="primary", key="go_file", disabled=uploaded is None or not info
            )
            if EXAMPLES:
                st.download_button(
                    "Download a template",
                    pd.DataFrame({"title": EXAMPLES[:3]}).to_csv(index=False),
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
                    params={"model": model, "top_k": top_k},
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

# ----- Models and tags of the version -----
if info:
    html_block(
        '<div class="section-label">The models</div>'
        f'<div class="section-sub">Scores of version {esc(VERSION)} on its test set '
        "(questions never seen during training). Choose the model in the left panel.</div>"
    )
    st.dataframe(comparison_table(), hide_index=True, width="stretch")
    if any(c["train_examples"] is None for c in CARDS.values()):
        st.caption("—: not recorded for this model version (versions published by the retraining workflow have it).")
    with st.expander(f"The {N_TAGS} tags the models know", icon=":material/sell:"):
        html_block('<div class="tag-cloud">' + "".join(f'<span class="tag">{esc(t)}</span>' for t in TAGS) + "</div>")

html_block(f"""
<div class="section-label">How it works</div>
<div class="steps">
  <div class="step"><span class="step-num">01</span><div class="step-title">Write a question title</div>
  <div class="step-text">Type it, or pick one of the examples. A title is enough.</div></div>
  <div class="step"><span class="step-num">02</span><div class="step-title">The model reads it</div>
  <div class="step-text">A TF-IDF model and a BERT model score each of the {N_TAGS or ""} tags.</div></div>
  <div class="step"><span class="step-num">03</span><div class="step-title">Get the suggested tags</div>
  <div class="step-text">Ranked by confidence. The mascot grows as new model versions get a better F1 score.</div></div>
</div>""")

link_names = {"model": "Model on Hugging Face", "dataset": "Dataset", "source": "Source code"}
foot_links = {"API docs": f"{API_URL}/docs"} | {link_names.get(k, k): u for k, u in LINKS.items()}
html_block(
    f'<div class="foot"><span>Tag-Rex · EPF “From PoC to Prod” project'
    f"{' · model published ' + esc(str(info.get('created_at') or '')[:10]) if info else ''}</span><span>"
    + "".join(f'<a href="{esc(u)}" target="_blank">{esc(k)} ↗</a>' for k, u in foot_links.items())
    + "</span></div>"
)

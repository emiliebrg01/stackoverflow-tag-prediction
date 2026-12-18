"""Collect new Stack Overflow questions (title + tags) with the public Stack Exchange API.

The rows have the same format as data/stackoverflow_posts.csv (one row per question/tag
pair), plus the creation date, used to continue the next collection where this one stopped.

Only questions at least SETTLE_DAYS old are collected: by then their tags have been
corrected by the community, and spam has been deleted.
Content from Stack Overflow is licensed CC BY-SA 4.0.
"""

from __future__ import annotations

import html
import time

import pandas as pd
import requests

API_URL = "https://api.stackexchange.com/2.3/questions"
COLUMNS = ["post_id", "tag_name", "tag_position", "title", "creation_date"]
SETTLE_DAYS = 7
PAGE_SIZE = 100  # API maximum


def to_rows(items: list[dict]) -> pd.DataFrame:
    """API questions -> one row per (question, tag). Downvoted questions (often off-topic) are skipped."""
    rows = [
        (q["question_id"], tag, pos, html.unescape(q["title"]), q["creation_date"])
        for q in items
        if q.get("score", 0) >= 0
        for pos, tag in enumerate(q.get("tags", []))
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_questions(
    fromdate: int,
    todate: int,
    max_questions: int = 5000,
    key: str | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Questions created between two Unix timestamps, oldest first, up to `max_questions`.

    `key` (optional, free on stackapps.com) raises the quota from 300 to 10,000 requests a day.
    """
    session = session or requests.Session()
    items, page = [], 1
    while len(items) < max_questions:
        params = {
            "site": "stackoverflow",
            "sort": "creation",
            "order": "asc",  # oldest first: the next run continues after the last one collected
            "fromdate": fromdate,
            "todate": todate,
            "pagesize": PAGE_SIZE,
            "page": page,
        }
        if key:
            params["key"] = key
        data = session.get(API_URL, params=params, timeout=30).json()
        if "error_id" in data:
            raise RuntimeError(
                f"Stack Exchange API error {data['error_id']} ({data.get('error_name')}): "
                f"{data.get('error_message')}"
            )
        items += data.get("items", [])
        if not data.get("has_more"):
            break
        time.sleep(data.get("backoff", 0))  # the API may ask to wait before the next call
        page += 1
    return to_rows(items[:max_questions])


def collect_new(
    collected: pd.DataFrame,
    max_questions: int = 5000,
    key: str | None = None,
    now: float | None = None,
    first_window_days: int = 90,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Questions created after the last one already collected (or during the last
    `first_window_days` days on the first run), and at least SETTLE_DAYS old."""
    todate = int(now if now is not None else time.time()) - SETTLE_DAYS * 86400
    if len(collected):
        fromdate = int(collected["creation_date"].max()) + 1
    else:
        fromdate = todate - first_window_days * 86400
    if fromdate >= todate:
        return pd.DataFrame(columns=COLUMNS)
    new = fetch_questions(fromdate, todate, max_questions, key, session)
    return new[~new["post_id"].isin(collected["post_id"])]

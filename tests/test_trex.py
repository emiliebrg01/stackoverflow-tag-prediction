"""Tests of the mascot growth rule (app/trex_widget.py): python -m pytest"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from trex_widget import STAGES, progress_to_next, stage_of, trex_html  # noqa: E402


@pytest.mark.parametrize("f1, expected", [
    (None, 0), (0.0, 0), (0.39, 0), (0.40, 1), (0.54, 1), (0.583, 2), (0.70, 3), (0.849, 3), (0.85, 4), (1.0, 4),
])
def test_stage_follows_f1_thresholds(f1, expected):
    assert stage_of(f1) == expected


def test_progress_to_next_stage():
    assert progress_to_next(0.55, 2) == pytest.approx(0.0)
    assert progress_to_next(0.625, 2) == pytest.approx(0.5)  # halfway between 0.55 and 0.70
    assert progress_to_next(0.95, len(STAGES) - 1) == 1.0     # final stage


def test_widget_shows_stage_and_roared_tags():
    page = trex_html(0.583, "v1.0.0", "roar", ["css", "<b>"])
    assert "Juvenile" in page and "Stage 3/5" in page
    assert "css · &lt;b&gt;" in page  # tags are escaped


def test_offline_widget_does_not_show_a_stage():
    page = trex_html(None, "offline", "sleep")
    assert "Asleep" in page and "Stage" not in page.split('class="evo"')[1]

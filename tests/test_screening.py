"""Tests for the packaged screening logic."""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from screening import LEAGUE_FACTORS, REVIEW_RULES, rank_board, review_status, screen_score
from screening.synthetic import make_synthetic_candidates

ROOT = Path(__file__).resolve().parents[1]


def _score(domestic, trait, league, age_factor, evidence):
    return screen_score(
        pd.Series([domestic]), pd.Series([trait]), pd.Series([league]),
        pd.Series([age_factor]), pd.Series([evidence]),
    ).iloc[0]


def test_score_formula_by_hand():
    expected = (0.7 * 80 + 0.3 * 60) * 1.0 * 0.95 * 0.8
    assert _score(80, 60, "NPB", 0.95, 0.8) == pytest.approx(expected)


def test_kbo_factor_and_other_codes():
    npb = _score(80, 60, "NPB", 1.0, 1.0)
    assert _score(80, 60, "KBO", 1.0, 1.0) == pytest.approx(npb * 0.9)
    # The release builder gives every non NPB code the 0.9 factor.
    assert _score(80, 60, "OTHER", 1.0, 1.0) == pytest.approx(npb * 0.9)
    assert LEAGUE_FACTORS == {"NPB": 1.0, "KBO": 0.9}


def test_missing_component_scores_zero():
    assert _score(80, float("nan"), "NPB", 1.0, 1.0) == 0


def test_rank_tie_breaks_on_domestic_then_key():
    board = pd.DataFrame(
        {"key": ["b", "a", "c"], "score": [70.0, 70.0, 70.0], "domestic": [80.0, 80.0, 90.0]}
    )
    ranked = rank_board(board)
    assert ranked["key"].tolist() == ["c", "a", "b"]
    assert ranked["rank"].tolist() == [1, 2, 3]


BASE = dict(
    age=28.0, evidence_seasons=3, source_tier_percentile=10.0, trait_gate=True,
    farm_primary_proxy=False, sample_reliability_score=60.0, evidence=0.8, score=70.0,
)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, "Recommended"),
        ({"age": float("nan")}, "Age unverified"),
        ({"age": None}, "Age unverified"),
        ({"age": 35.0}, "Veteran review"),
        ({"age": 34.9}, "Recommended"),
        ({"age": 23.9}, "Prospect watch"),
        ({"evidence_seasons": 2}, "Prospect watch"),
        ({"source_tier_percentile": 30.0}, "Watchlist"),
        ({"trait_gate": False}, "Watchlist"),
        ({"farm_primary_proxy": True}, "Watchlist"),
        ({"sample_reliability_score": 44.9}, "Watchlist"),
        ({"evidence": 0.64}, "Watchlist"),
        ({"score": 59.9}, "Watchlist"),
    ],
)
def test_review_status_boundaries(change, expected):
    assert review_status(**{**BASE, **change}) == expected


def test_rules_match_release_builder_source():
    """Guard against the package drifting from rebuild_v14.py."""
    src = (ROOT / "rebuild_v14.py").read_text()
    assert "(.7*s.domestic+.3*s.trait)*s.league_factor*s.age_factor*s.evidence" in src
    assert "np.where(s.league.eq('NPB'),1,.9)" in src
    r = REVIEW_RULES
    for fragment in [
        f"{r['min_age']}<=t.age<{r['veteran_age']}",
        f"f.evidence_seasons>={r['min_evidence_seasons']}",
        f"f.source_tier_percentile<{r['max_source_tier_percentile']}",
        f"f.sample_reliability_score>={r['min_sample_reliability_score']}",
        "t.evidence>=.65",
        f"t.score>={r['min_screen_score']}",
        "sort_values(['score','domestic','key'],ascending=[False,False,True])",
    ]:
        assert fragment in src, fragment


def test_synthetic_data_is_reproducible_and_invented():
    a = make_synthetic_candidates(n=30, seed=3)
    b = make_synthetic_candidates(n=30, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert a["name"].str.startswith("Synthetic player").all()
    assert set(a["league"]) <= {"NPB", "KBO"}


def test_demo_runs():
    import demo

    board = demo.build_demo_board(n=40, seed=1)
    assert len(board) == 40
    assert board["rank"].tolist() == list(range(1, 41))
    assert board["score"].is_monotonic_decreasing

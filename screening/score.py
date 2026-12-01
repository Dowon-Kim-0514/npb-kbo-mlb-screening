"""Screen score, ranking and review status, as used for the v14 board.

All weights and thresholds here are POLICY choices except the age
factor, which comes from the fitted MLB age curve (EVIDENCE). The age
factor is an input to these functions; the fitted curve itself is not
reproduced here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# POLICY: blend of the domestic screen percentile and the elite-trait score.
BLEND_WEIGHTS = {"domestic": 0.7, "trait": 0.3}

# POLICY: league multipliers.
LEAGUE_FACTORS = {"NPB": 1.0, "KBO": 0.9}

# POLICY: review thresholds, matching rebuild_v14.py.
REVIEW_RULES = {
    "min_age": 24,
    "veteran_age": 35,
    "min_evidence_seasons": 3,
    "max_source_tier_percentile": 30,
    "min_sample_reliability_score": 45,
    "min_evidence_factor": 0.65,
    "min_screen_score": 60,
}


def screen_score(
    domestic: pd.Series,
    trait: pd.Series,
    league: pd.Series,
    age_factor: pd.Series,
    evidence: pd.Series,
) -> pd.Series:
    """Return the screen score.

    score = (0.7 * domestic + 0.3 * trait) * league factor
            * age factor * evidence reliability

    As in the release builder, NPB receives 1.0 and every other league
    code receives the KBO factor. Missing components give a score of 0.
    """
    league_factor = np.where(league.eq("NPB"), LEAGUE_FACTORS["NPB"], LEAGUE_FACTORS["KBO"])
    blended = BLEND_WEIGHTS["domestic"] * domestic + BLEND_WEIGHTS["trait"] * trait
    return (blended * league_factor * age_factor * evidence).fillna(0)


def rank_board(board: pd.DataFrame) -> pd.DataFrame:
    """Sort by score, then domestic percentile, then key, and add a rank."""
    ranked = board.sort_values(
        ["score", "domestic", "key"], ascending=[False, False, True]
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def review_status(
    age: float | None,
    evidence_seasons: int,
    source_tier_percentile: float,
    trait_gate: bool,
    farm_primary_proxy: bool,
    sample_reliability_score: float,
    evidence: float,
    score: float,
) -> str:
    """Return the review status for one candidate.

    Order of checks: unknown age, veteran, prospect, then the full set
    of recommendation conditions. Anyone left is on the watchlist.
    """
    r = REVIEW_RULES
    known = age is not None and not (isinstance(age, float) and math.isnan(age))
    if not known:
        return "Age unverified"
    if age >= r["veteran_age"]:
        return "Veteran review"
    if age < r["min_age"] or evidence_seasons < r["min_evidence_seasons"]:
        return "Prospect watch"
    eligible = (
        r["min_age"] <= age < r["veteran_age"]
        and evidence_seasons >= r["min_evidence_seasons"]
        and source_tier_percentile < r["max_source_tier_percentile"]
        and bool(trait_gate)
        and not bool(farm_primary_proxy)
        and sample_reliability_score >= r["min_sample_reliability_score"]
        and evidence >= r["min_evidence_factor"]
        and score >= r["min_screen_score"]
    )
    return "Recommended" if eligible else "Watchlist"

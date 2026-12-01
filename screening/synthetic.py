"""Synthetic candidates for running the screen without licensed data.

Every value is randomly generated. The players, names and numbers are
invented and say nothing about real NPB or KBO players. The age factor
uses a simple illustrative curve, not the fitted MLB curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def illustrative_age_factor(age: np.ndarray) -> np.ndarray:
    """A smooth placeholder that peaks at 26 and declines slowly.

    It only shapes the demo. It is not the fitted curve used on the
    released board.
    """
    return np.clip(1.0 - 0.0018 * (age - 26.0) ** 2, 0.3, 1.0)


def make_synthetic_candidates(n: int = 60, seed: int = 7) -> pd.DataFrame:
    """Return n synthetic candidates with the columns the screen needs."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(21, 38, n).round(1)
    age[rng.random(n) < 0.05] = np.nan
    frame = pd.DataFrame(
        {
            "key": [f"synthetic-{i:03d}" for i in range(1, n + 1)],
            "name": [f"Synthetic player {i:03d}" for i in range(1, n + 1)],
            "league": rng.choice(["NPB", "KBO"], size=n, p=[0.8, 0.2]),
            "role": rng.choice(["batting", "pitching"], size=n),
            "age": age,
            "domestic": rng.uniform(40, 100, n).round(2),
            "trait": rng.uniform(20, 100, n).round(2),
            "evidence": rng.uniform(0.55, 1.0, n).round(3),
            "evidence_seasons": rng.choice([1, 2, 3], size=n, p=[0.15, 0.15, 0.7]),
            "source_tier_percentile": rng.uniform(0, 60, n).round(1),
            "trait_gate": rng.random(n) < 0.75,
            "farm_primary_proxy": rng.random(n) < 0.1,
            "sample_reliability_score": rng.uniform(30, 95, n).round(1),
        }
    )
    frame["age_factor"] = illustrative_age_factor(frame["age"].fillna(26.0).to_numpy())
    return frame

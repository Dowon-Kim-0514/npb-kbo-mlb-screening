
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Regression checks for first-team cohort inclusion with missing positions."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

import build_acquisition_model_v4 as model


class BattingCohortEligibilityTests(unittest.TestCase):
    def test_unknown_position_is_retained_but_known_pitcher_is_excluded(self):
        raw = pd.DataFrame({
            "player_name": ["Unknown Position", "Known Pitcher", "Small Sample", "Known Batter"],
            "position": [None, " P ", None, "CF"],
            "PA": [150, 150, 49, 50],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batting.csv"
            raw.to_csv(path, index=False)
            actual = model.extract_tiering_features(path, "KBO", "batting", 2025)
        self.assertEqual(set(actual.player_name), {"Unknown Position", "Known Batter"})
        self.assertTrue(actual.cohort_eligible.eq(True).all())

    def test_absent_position_column_does_not_remove_batting_cohort(self):
        raw = pd.DataFrame({"player_name": ["Eligible Batter", "Low Volume"], "PA": [100, 10]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batting.csv"
            raw.to_csv(path, index=False)
            actual = model.extract_tiering_features(path, "KBO", "batting", 2025)
        self.assertEqual(actual.player_name.tolist(), ["Eligible Batter"])

    def test_real_kbo_2025_eligible_batters_are_not_dropped(self):
        path = model.TIERING / "KBO" / "kbo_batting_2025.csv"
        raw = model.read_csv(path)
        volume = model.coalesce_numeric(raw, ["PA", "pa", "advanced_PA", "npb_intl_standard_PA"])
        position = raw.get("position", pd.Series(pd.NA, index=raw.index)).astype("string").str.upper().str.strip()
        expected = volume.ge(50) & ~position.eq("P").fillna(False) & raw.player_name.map(model.norm_name).ne("")
        actual = model.extract_tiering_features(path, "KBO", "batting", 2025)
        self.assertGreater(int(expected.sum()), 0)
        self.assertEqual(len(actual), int(expected.sum()))
        self.assertEqual(set(actual.normalized_name), set(raw.loc[expected, "player_name"].map(model.norm_name)))


if __name__ == "__main__":
    unittest.main()

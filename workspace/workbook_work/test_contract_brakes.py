
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Regression tests for contract inference consistency, not predictive accuracy."""
import unittest
import numpy as np
import pandas as pd
import build_acquisition_model_v4 as v4
import build_acquisition_model_v41 as v41


class ContractBrakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = v4.read_csv(v41.OLD / 'acquisition_opportunity_ranking_2025.csv')
        cls.history = v4.read_csv(v41.OUT / 'career_evidence_rows.csv')
        cls.result = v41.apply_brakes(cls.base, cls.history)

    def test_role_specific_age_support(self):
        d = self.result
        contracts = v4.read_csv(v41.OLD / 'contract_model_oof_v4.csv')
        for role, sample in contracts.groupby('source_role'):
            rows = d[d.source_role.eq(role)]
            expected = rows.source_age_actual.between(sample.source_age_actual.min(), sample.source_age_actual.max())
            pd.testing.assert_series_equal(rows.contract_in_training_age_range, expected, check_names=False)
            self.assertTrue(rows.loc[~expected, 'contract_conditional_median_usd'].isna().all())

    def test_contract_input_matches_displayed_war(self):
        d = self.result
        np.testing.assert_allclose(d.contract_input_war_3yr, d.projected_mlb_war_3yr)
        recomputed = v4.apply_contract_model(v41.joblib.load(v41.OLD / 'models/conditional_contract_value.joblib'), d)
        available = d.contract_estimate_available
        for column in ['contract_conditional_median_usd', 'contract_decision_low_usd', 'contract_decision_high_usd']:
            np.testing.assert_allclose(d.loc[available, column], recomputed.loc[available, column])

    def test_withheld_values_cannot_keep_a_contract_rank(self):
        d = self.result
        self.assertTrue(d.loc[~d.contract_estimate_available, 'conditional_contract_rank'].isna().all())
        self.assertTrue(d.target_id.is_unique)
        self.assertEqual(set(d.target_id), set(self.base.target_id))

if __name__ == '__main__':
    unittest.main()

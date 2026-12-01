
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Synthetic regression tests: missing/ambiguous MLB data must not become zero."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import prepare_translation_model_data as prep


class TargetMissingnessTest(unittest.TestCase):
    def result(self, method):
        row = pd.Series({'WAR': 2., 'pa': 300., 'adv_wRC+': 110.})
        with patch.object(prep, 'find_player_row', side_effect=[(row,'exact_norm_name',1), (None,method,0), (row,'exact_norm_name',1)]):
            return prep.mlb_target_window('example', 'batting', 2020)

    def test_missing_file_is_not_zero(self):
        r = self.result('source_file_missing')
        self.assertTrue(np.isnan(r['target_war_3yr_cumulative']))
        self.assertFalse(r['target_data_complete'])
        self.assertEqual(r['partial_war_sum'], 4.)

    def test_ambiguous_match_is_not_zero(self):
        self.assertTrue(np.isnan(self.result('ambiguous_loose_norm_name')['target_war_3yr_cumulative']))

    def test_name_absence_is_explicit_assumption(self):
        r = self.result('name_not_found')
        self.assertEqual(r['target_war_3yr_cumulative'], 4.)
        self.assertEqual(r['target_absence_assumption_seasons'], '2021')
        self.assertEqual(r['target_label_status'], 'zero_absence_assumption_requires_verification')


if __name__ == '__main__':
    unittest.main()

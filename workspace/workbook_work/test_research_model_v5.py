
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
import unittest
import numpy as np
import pandas as pd
from build_research_model_v5 import radius, select, partitions

class V5Tests(unittest.TestCase):
    def test_quantile_finite_sample(self):
        self.assertEqual(radius([1,2,3,4], .8), 4)
        self.assertTrue(np.isinf(radius([1,2,3], .8)))

    def test_invalid_calibration(self):
        for x in [[],[np.nan]]:
            with self.assertRaises(ValueError): radius(x)

    def test_constant_target_prefers_baseline(self):
        import build_research_model_v5 as v
        cols = list(dict.fromkeys(['source_age_actual','league_kbo_indicator'] + v.old.BAT))
        d = pd.DataFrame({c:np.arange(12,dtype=float) for c in cols})
        d['y'] = 2.
        spec,_ = select(d,'y','batting',7)
        self.assertIsNone(spec[1])

    def test_time_split_waits_for_observed_targets(self):
        d=pd.DataFrame({'source_season':np.arange(1990,2020),'target_window_end':np.arange(1993,2023)})
        seen=False
        for label,tr,te,_ in partitions(d,'batting'):
            if label.startswith('time'):
                seen=True
                self.assertLess(d.iloc[tr].target_window_end.max(),d.iloc[te].source_season.min())
        self.assertTrue(seen)

if __name__ == '__main__': unittest.main()


# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Tests for held-out target isolation and fold-local preprocessing."""
import unittest
import numpy as np
import pandas as pd
from validate_model_generalization import predict, choose


class GeneralizationTest(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({'x':[1.,2.,3.,4.,5.,6.], 'y':[1.,1.,2.,3.,5.,8.]})
        self.test = pd.DataFrame({'x':[3.,np.nan], 'y':[100.,-100.]})

    def test_held_out_labels_not_read(self):
        spec = choose(self.train, 'y', [(['x'], 1., False), (['x'], 100., False)], False, 5)
        a = predict(self.train, self.test, 'y', spec, False)
        other = self.test.assign(y=[-1e10,1e10])
        b = predict(self.train, other, 'y', spec, False)
        np.testing.assert_array_equal(a,b)

    def test_median_baseline_is_training_median(self):
        p = predict(self.train,self.test,'y',(['x'],None,False),False)
        np.testing.assert_array_equal(p,[2.5,2.5])

    def test_unrelated_test_row_cannot_change_prediction(self):
        a = predict(self.train,self.test,'y',(['x'],1.,False),False)[0]
        b = predict(self.train,self.test.assign(x=[3.,1e12]),'y',(['x'],1.,False),False)[0]
        self.assertEqual(a,b)


if __name__ == '__main__':
    unittest.main()

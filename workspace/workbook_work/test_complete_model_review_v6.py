
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import complete_model_review_v6 as m

class StackIsolationTests(unittest.TestCase):
    def frames(self):
        d=pd.DataFrame({'normalized_name':[f'p{i}' for i in range(12)],'source_role':'batting','source_league':'NPB','source_season':2010,'target_window_end':2013,'target_window_complete':True,'target_war_3yr_cumulative':np.arange(12,dtype=float),'moved_to_mlb_next':[0,1]*6,'source_age_actual':27.,'league_kbo_indicator':0.})
        for col in m.v.BAT:d[col]=np.arange(12,dtype=float)/20+1
        return d

    def test_excluded_outcome_cannot_change_prediction(self):
        d=self.frames(); query=d.iloc[[0]].copy()
        a=m.upstream(d,d,query,{'p0'},None,'test')
        changed=d.copy(); changed.loc[0,'target_war_3yr_cumulative']=1e10
        changed.loc[0,'moved_to_mlb_next']=1
        b=m.upstream(changed,changed,query,{'p0'},None,'test')
        np.testing.assert_allclose(a[['refit_war','refit_move_score']],b[['refit_war','refit_move_score']])

    def test_missing_exclusion_raises(self):
        d=self.frames()
        with self.assertRaises(AssertionError):m.upstream(d,d,d.iloc[[0]],set(),None,'bad')

    def test_future_labels_not_used(self):
        d=self.frames(); future=d.copy(); future.normalized_name='future_'+future.normalized_name
        future.target_window_end=2030; future.source_season=2029
        query=d.iloc[[0]]
        a=m.upstream(d,d,query,{'p0'},2015,'past')
        b=m.upstream(pd.concat([d,future]),pd.concat([d,future]),query,{'p0'},2015,'future')
        np.testing.assert_allclose(a[['refit_war','refit_move_score']],b[['refit_war','refit_move_score']])

if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()

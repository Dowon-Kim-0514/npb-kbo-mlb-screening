
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Independent artifact-level checks for v4.1 brakes."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/'outputs/Model_4_1(evidence_brakes)'
d=pd.read_csv(OUT/'acquisition_opportunity_ranking_2025.csv',low_memory=False)
checks=[]
def check(name,ok):
    checks.append({'check':name,'status':'PASS' if bool(ok) else 'FAIL','detail':'artifact-level assertion'})
check('complete_rank_permutation', sorted(d.opportunity_rank)==list(range(1,708)))
check('no_under_three_on_board',d.loc[d.board_eligible,'evidence_seasons'].ge(3).all())
check('no_nonfinite_impact',np.isfinite(d.projected_mlb_war_3yr).all())
check('readiness_never_increased',(d.acquisition_readiness_score<=d.readiness_before_brake+1e-8).all())
unsupported=(d.evidence_seasons<3)|~d.source_age_actual.between(24,35)
for c in ['contract_decision_low_usd','contract_conditional_median_usd','contract_decision_high_usd','contract_conditional_p10_usd','contract_conditional_p90_usd']:
    check(c+'_withheld_when_unsupported',d.loc[unsupported,c].isna().all())
check('contract_weight_zero',d.contract_ranking_contribution.eq(0).all())
check('opportunity_formula',np.allclose(d.opportunity_score,.625*d.impact_percentile+.375*d.acquisition_readiness_score))
for name in ['Shuto, Ukyo','Tatsumi, Ryosuke']:
    check(name+'_still_watchlist',d.loc[d.player_name.eq(name),'board_segment'].eq('Watchlist').all())
check('murakami_unpenalized',d.loc[d.player_name.eq('Murakami, Munetaka'),'evidence_reliability'].eq(1).all())
check('kbo_batter_history_present',d.loc[d.player_name.eq('Jeong Choi'),'evidence_seasons'].ge(3).all())
pd.DataFrame(checks).to_csv(OUT/'independent_validation_v41.csv',index=False)
print(pd.DataFrame(checks).to_string(index=False))
if any(x['status']=='FAIL' for x in checks): raise SystemExit(1)

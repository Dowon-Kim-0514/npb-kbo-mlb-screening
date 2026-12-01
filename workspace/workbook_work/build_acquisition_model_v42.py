
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Transparent performance-first shortlist; age policy is not an MLB signing probability."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=_config.ROOT
SRC=ROOT/'outputs/Model_4_1(evidence_brakes)'
OUT=ROOT/'outputs/Model_4_2(performance_age_league)'

def score(d, kbo=.90):
    d=d.copy()
    d['domestic_performance_score']=(100-d.source_tier_percentile).clip(0,100)
    d['performance_tier']=np.select([d.source_tier_percentile.lt(10),d.source_tier_percentile.lt(30),d.source_tier_percentile.lt(70),d.source_tier_percentile.lt(90)],['S','A','B','C'],default='D')
    # Age is aligned with a move after the source season, not today's calendar.
    d['acquisition_age']=d.source_age_actual+1
    ages=d.acquisition_age
    d['acquisition_age_factor']=np.interp(ages,[18,24,27,28,29,30,31,32,33,34,35,45],[1,1,1,.95,.9,.82,.70,.55,.35,.15,0,0])
    d['league_strength_factor']=np.where(d.source_league.eq('NPB'),1.,kbo)
    d['unadjusted_scouting_score']=.70*d.domestic_performance_score+.30*d.elite_trait_score
    d['league_adjusted_score']=d.unadjusted_scouting_score*d.league_strength_factor
    d['age_adjusted_score']=d.league_adjusted_score*d.acquisition_age_factor
    d['recommendation_score']=d.age_adjusted_score*d.evidence_reliability
    # Missing age means no automatic recommendation, not a guessed age.
    d['recommendation_score']=d.recommendation_score.fillna(0.)
    veteran=ages.ge(35)
    prospect=d.evidence_seasons.lt(3)|ages.lt(24)
    eligible=(~veteran & ~prospect & ages.notna() & d.source_tier_percentile.lt(30)
              & d.mlb_acquisition_trait_gate & ~d.farm_primary_proxy.fillna(False)
              & d.sample_reliability_score.ge(45) & d.evidence_reliability.ge(.65)
              & d.recommendation_score.ge(60))
    d['board_eligible']=eligible
    d['board_segment']=np.select([veteran,ages.isna(),prospect,eligible],['Veteran review','Age unverified','Long-term Prospect Watch','Recommended'],default='Watchlist')
    d['v41_opportunity_rank']=d.opportunity_rank
    d=d.sort_values(['recommendation_score','domestic_performance_score','target_id'],ascending=[False,False,True]).reset_index(drop=True)
    d['opportunity_rank']=np.arange(1,len(d)+1)
    d['model_score_rank']=d.opportunity_rank
    d['recommendation_rank']=d.loc[d.board_eligible,'recommendation_score'].rank(ascending=False,method='first')
    d['recommendation_reason']=np.select([d.board_eligible,d.acquisition_age.ge(35),d.acquisition_age.isna(),d.evidence_seasons.lt(3),d.acquisition_age.lt(24)],['S/A domestic tier, age, league, trait and evidence criteria passed','35+ at assumed next-season move: manual review only','Age unavailable: manual review required','Fewer than 3 evidence seasons: prospect watch','Young prospect: separate review'],default='Below one or more shortlist quality / evidence thresholds')
    d['ranking_definition']='(70% domestic performance score + 30% elite trait score) × league factor × acquisition-age factor × career evidence reliability'
    d['model_version']='4.2.0'
    d['risk_flags']=d.risk_flags.astype(str)+'; '+d.recommendation_reason
    return d

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(SRC/'acquisition_opportunity_ranking_2025.csv',low_memory=False)
    d=score(base)
    d.to_csv(OUT/'acquisition_opportunity_ranking_2025.csv',index=False)
    d[d.board_eligible].to_csv(OUT/'recommended_players.csv',index=False)
    d[['player_name','source_league','source_age_actual','acquisition_age','performance_tier','domestic_performance_score','elite_trait_score','league_strength_factor','acquisition_age_factor','evidence_reliability','recommendation_score','v41_opportunity_rank','opportunity_rank','board_segment','recommendation_reason']].to_csv(OUT/'ranking_before_after_v42.csv',index=False)
    tests=[]
    def check(n,b):tests.append(dict(check=n,status='PASS' if bool(b) else 'FAIL',detail='artifact assertion'))
    check('all_707_retained',len(d)==707 and set(d.target_id)==set(base.target_id))
    check('no_age_35_plus_recommendations',d.loc[d.board_eligible,'acquisition_age'].lt(35).all())
    check('recommendations_are_S_or_A',d.loc[d.board_eligible,'performance_tier'].isin(['S','A']).all())
    check('tier_preserved_without_age_penalty',np.allclose(d.domestic_performance_score,100-d.source_tier_percentile))
    check('contract_has_no_rank_contribution',d.contract_ranking_contribution.eq(0).all())
    check('prospects_not_automatic_recommendations',d.loc[d.board_eligible,'evidence_seasons'].ge(3).all())
    check('no_farm_primary_recommendations',not d.loc[d.board_eligible,'farm_primary_proxy'].any())
    check('score_decomposition',np.allclose(d.recommendation_score,(d.unadjusted_scouting_score*d.league_strength_factor*d.acquisition_age_factor*d.evidence_reliability).fillna(0)))
    check('age_penalty_monotone_after_27',all(np.diff(np.interp(np.arange(27,46),[27,28,29,30,31,32,33,34,35,45],[1,.95,.9,.82,.7,.55,.35,.15,0,0]))<=0))
    check('jeong_contract_stays_withheld',d.loc[d.player_name.eq('Woo Joo Jeong'),'contract_conditional_median_usd'].isna().all())
    pd.DataFrame(tests).to_csv(OUT/'validation_checks_v42.csv',index=False)
    sensitivity=[]
    for factor in [.85,.90,.95]:
        s=score(base,factor);s['kbo_policy_factor']=factor
        sensitivity.append(s[['target_id','player_name','kbo_policy_factor','opportunity_rank','board_eligible','recommendation_score']])
    pd.concat(sensitivity).to_csv(OUT/'league_policy_sensitivity.csv',index=False)
    summary={'model_version':'4.2.0','status':'PASS' if all(x['status']=='PASS' for x in tests) else 'FAIL','candidate_count':len(d),'recommendation_count':int(d.board_eligible.sum()),'segments':d.board_segment.value_counts().to_dict(),'top10':d.head(10)[['player_name','acquisition_age','recommendation_score','board_segment']].to_dict('records')}
    (OUT/'run_summary_v42.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if summary['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()

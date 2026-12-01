
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Reproducible evidence brakes on frozen v4 outputs; policy, not fitted accuracy claim."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import build_acquisition_model_v4 as v4

ROOT = v4.ROOT
OLD = ROOT / 'outputs/Model_4(acquisition_opportunity_v4)'
OUT = ROOT / 'outputs/Model_4_1(evidence_brakes)'

def evidence_history():
    frames = []
    for league in ['NPB', 'KBO']:
        for role in ['batting', 'pitching']:
            for path in sorted((v4.TIERING / league).glob(f'{league.lower()}_{role}_*.csv')):
                year = int(path.stem.rsplit('_', 1)[1])
                if year <= 2025:
                    raw = v4.read_csv(path)
                    f = pd.DataFrame({'player_name':raw.player_name, 'normalized_name':raw.player_name.map(v4.norm_name), 'source_league':league, 'source_role':role, 'source_season':year})
                    f['player_id'] = raw.get('player_id')
                    f['team'] = raw.get('team')
                    f['source_volume'] = v4.coalesce_numeric(raw, ['PA','advanced_PA'] if role == 'batting' else ['IP_decimal','IP','advanced_IP'])
                    f = f[f.source_volume.ge(50 if role == 'batting' else 20)]
                    f['history_file'] = str(path.relative_to(ROOT))
                    frames.append(f)
    return pd.concat(frames, ignore_index=True)

def apply_brakes(base, history, volume_scale=1.0, contract_model=None):
    d = base.copy()
    records = []
    for r in d.itertuples():
        h = history[(history.normalized_name == r.normalized_name) & (history.source_league == r.source_league) & (history.source_role == r.source_role)]
        # A stable ID is required where homonyms exist. Never sum two players.
        ids = h.player_id.dropna().astype(str).unique()
        current = h[h.source_season == 2025]
        matched = 'name unique'
        if len(ids) > 1:
            team = str(getattr(r, 'league_fit_team', ''))
            current = current[current.team.astype(str).eq(team)]
            if current.player_id.nunique() == 1:
                h = h[h.player_id.astype(str).eq(str(current.player_id.iloc[0]))]
                matched = 'current team and stable ID'
            else:
                h = h.iloc[0:0]
                matched = 'ambiguous; no career credit'
        h = h.sort_values('source_volume').drop_duplicates('source_season', keep='last')
        records.append((len(h), h.source_volume.sum(), matched))
    d[['evidence_seasons', 'career_first_team_volume', 'history_match_status']] = pd.DataFrame(records, index=d.index)
    seasons = d.evidence_seasons.astype(float)
    # Qualified evidence seasons: >=50 PA or >=20 IP. Not registered service.
    season_weight = seasons.map(lambda n: 0 if n == 0 else .65 if n == 1 else .80 if n == 2 else 1.)
    threshold = np.where(d.source_role.eq('batting'), 1000., np.where(d.position_group.eq('SP'), 300., 120.)) * volume_scale
    d['evidence_reliability'] = np.sqrt(season_weight * (d.career_first_team_volume.astype(float) / threshold).clip(0, 1))
    d['volume_reference'] = threshold
    d['impact_before_brake'] = d.projected_mlb_war_3yr
    groups = np.where(d.source_role.eq('batting'), 'BAT', np.where(d.position_group.eq('SP'), 'SP', 'RP'))
    d['evidence_role'] = groups
    d['impact_shrinkage_reference'] = d.groupby('evidence_role').projected_mlb_war_3yr.transform('median')
    # Do not increase a weak estimate as a side effect of a confidence brake.
    shrunk = d.impact_shrinkage_reference + d.evidence_reliability * (d.impact_before_brake - d.impact_shrinkage_reference)
    d['projected_mlb_war_3yr'] = np.minimum(d.impact_before_brake, shrunk)
    d['readiness_before_brake'] = d.acquisition_readiness_score
    d['acquisition_readiness_score'] *= d.evidence_reliability
    contracts = v4.read_csv(OLD / 'contract_model_oof_v4.csv')
    # Batter and pitcher support differ. A pitcher's observed age must not
    # authorize extrapolation for a batter of the same age.
    age_support = contracts.groupby('source_role').source_age_actual.agg(['min', 'max'])
    lower_age = d.source_role.map(age_support['min'])
    upper_age = d.source_role.map(age_support['max'])
    d['contract_training_age_min'] = lower_age
    d['contract_training_age_max'] = upper_age
    d['contract_in_training_age_range'] = d.source_age_actual.between(lower_age, upper_age)
    d['market_access_status'] = 'unverified: experience proxy does not establish posting or FA'
    d['contract_ranking_contribution'] = 0.0
    d['contract_estimate_available'] = d.contract_in_training_age_range & seasons.ge(3)
    money_cols = [c for c in d if c.startswith('contract_conditional_') and c.endswith('_usd')]
    money_cols += ['contract_decision_low_usd','contract_decision_high_usd','contract_decision_width_usd','contract_likely_width_usd']
    for c in money_cols:
        d[c + '_before_brake'] = d[c]
    # Use the displayed, evidence-adjusted WAR as the contract input. Previously
    # this stage changed WAR but left all available dollar estimates frozen.
    if contract_model is None:
        contract_model = joblib.load(OLD / 'models/conditional_contract_value.joblib')
    d = v4.apply_contract_model(contract_model, d)
    d['contract_input_war_3yr'] = d.projected_mlb_war_3yr
    for c in money_cols:
        # Small-sample monetary estimates are withheld, rather than inventing a credible dollar floor.
        d.loc[~d.contract_estimate_available, c] = np.nan
    d['contract_estimate_status'] = np.where(d.contract_estimate_available, 'conditional research estimate; market access unverified', 'withheld: fewer than 3 evidence seasons or outside training age range')
    d['impact_percentile'] = d.groupby('source_role').projected_mlb_war_3yr.rank(pct=True) * 100
    d['opportunity_score'] = (.50*d.impact_percentile + .30*d.acquisition_readiness_score)/.80
    d['prospect_interest_score'] = .6*d.elite_trait_score + .4*d.empirical_move_score
    trait = d.mlb_acquisition_trait_gate | d.empirical_move_score.ge(90)
    reliable = d.sample_reliability_score.ge(45) & ~d.farm_primary_proxy.fillna(False)
    young = seasons.lt(3) | d.source_age_actual.lt(lower_age)
    d['board_segment'] = np.select([trait & reliable & young, trait & reliable & ~young], ['Long-term Prospect Watch','Board'], default='Watchlist')
    d['board_eligible'] = d.board_segment.eq('Board')
    d['v4_opportunity_rank'] = d.opportunity_rank
    d = d.sort_values(['board_eligible','opportunity_score','target_id'], ascending=[False,False,True]).reset_index(drop=True)
    d['opportunity_rank'] = np.arange(1,len(d)+1)
    d.loc[d.board_eligible & d.opportunity_rank.le(25),'board_segment'] = 'Priority'
    d['segment_rank'] = d.groupby('board_segment').opportunity_score.rank(ascending=False,method='first').astype(int)
    d['prospect_rank'] = d.loc[d.board_segment.eq('Long-term Prospect Watch'),'prospect_interest_score'].rank(ascending=False,method='first')
    d['impact_rank'] = d.projected_mlb_war_3yr.rank(ascending=False,method='min')
    d['readiness_rank'] = d.acquisition_readiness_score.rank(ascending=False,method='min')
    d['conditional_contract_rank'] = d.contract_conditional_median_usd.rank(ascending=False,method='min')
    d['risk_flags'] = d.risk_flags.fillna('none').astype(str) + '; market access unverified'
    d.loc[young,'risk_flags'] += '; limited career evidence / young prospect'
    d.loc[~d.contract_in_training_age_range,'risk_flags'] += '; contract age extrapolation blocked'
    d['model_version'] = '4.1.0'
    d['ranking_definition'] = '62.5% evidence-adjusted impact percentile + 37.5% evidence-adjusted readiness; contract contribution zero until market access verified'
    return d

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = v4.read_csv(OLD/'acquisition_opportunity_ranking_2025.csv')
    history = evidence_history()
    history.to_csv(OUT/'career_evidence_rows.csv',index=False)
    d = apply_brakes(base, history)
    d.to_csv(OUT/'acquisition_opportunity_ranking_2025.csv',index=False)
    d.head(30).to_csv(OUT/'top30_verification_v41.csv',index=False)
    d[d.board_segment.eq('Long-term Prospect Watch')].sort_values('prospect_rank').to_csv(OUT/'prospect_watch_v41.csv',index=False)
    cols=['player_name','source_league','source_role','v4_opportunity_rank','opportunity_rank','board_segment','evidence_seasons','career_first_team_volume','evidence_reliability','impact_before_brake','projected_mlb_war_3yr','contract_conditional_median_usd_before_brake','contract_conditional_median_usd','contract_estimate_status']
    d[cols].to_csv(OUT/'ranking_before_after_v41.csv',index=False)
    tests=[]
    def check(name,ok,detail): tests.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    check('candidate_identity_preserved',set(d.target_id)==set(base.target_id) and d.target_id.is_unique,'707 IDs preserved')
    check('reliability_bounds',d.evidence_reliability.between(0,1).all(),'[0,1]')
    check('brake_never_increases_impact',(d.projected_mlb_war_3yr<=d.impact_before_brake+1e-9).all(),'one-sided shrinkage')
    check('small_sample_contracts_withheld',d.loc[d.evidence_seasons.lt(3),'contract_conditional_median_usd'].isna().all(),'fewer than 3 evidence seasons')
    check('age_extrapolation_blocked',d.loc[~d.contract_in_training_age_range,'contract_conditional_median_usd'].isna().all(),'training age support')
    check('no_unverified_contract_rank_effect',d.contract_ranking_contribution.eq(0).all(),'all market access unverified')
    check('board_requires_three_seasons',d.loc[d.board_eligible,'evidence_seasons'].ge(3).all(),'qualified first-team evidence')
    check('no_farm_primary_board',not d.loc[d.board_eligible,'farm_primary_proxy'].any(),'no override')
    j=d[d.player_name.eq('Woo Joo Jeong')].iloc[0]
    check('jeong_is_prospect_without_contract',j.board_segment=='Long-term Prospect Watch' and pd.isna(j.contract_conditional_median_usd),str(j[cols].to_dict()))
    sensitivity=[]
    for scale in [.75,1.,1.25]:
        s=apply_brakes(base,history,scale)
        s['volume_scale']=scale
        sensitivity.append(s[['target_id','player_name','volume_scale','opportunity_rank','evidence_reliability','board_segment']])
    pd.concat(sensitivity).to_csv(OUT/'brake_policy_sensitivity.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'validation_checks_v41.csv',index=False)
    summary={'status':'PASS' if all(t['status']=='PASS' for t in tests) else 'FAIL','checks':len(tests),'segments':d.board_segment.value_counts().to_dict(),'top10':d.head(10)[['player_name','opportunity_rank']].to_dict('records'),'policy_not_empirically_calibrated':True}
    (OUT/'run_summary_v41.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()

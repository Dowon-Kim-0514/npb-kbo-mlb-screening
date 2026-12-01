
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Audited engineering release. Scouting policies are not calibrated forecasts."""
import json
import numpy as np
import pandas as pd
import build_acquisition_model_v4 as v4
import build_acquisition_model_v42 as v42

OUT = v4.ROOT / 'outputs/Model_4_3(audited_release)'
SRC = v4.ROOT / 'outputs/audit_rebuild_20260911/v42_repaired'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = v4.read_csv(SRC / 'acquisition_opportunity_ranking_2025.csv')
    before = v4.read_csv(v42.OUT / 'acquisition_opportunity_ranking_2025.csv')
    base['legacy_source_tier_percentile'] = base.source_tier_percentile
    base['source_tier_percentile'] = np.nan
    base['domestic_reference_n'] = 0
    pools = []
    for league in ['NPB', 'KBO']:
        for role in ['batting', 'pitching']:
            path = v4.TIERING / league / f'{league.lower()}_{role}_2025.csv'
            reference = v4.extract_tiering_features(path, league, role, 2025)
            if role == 'batting':
                # Candidate source_tier_raw is the batting-only composite, not
                # tier_final (which also incorporates fielding). Use identical
                # definitions on both sides of the percentile comparison.
                raw = v4.read_csv(path)
                raw_by_id = raw.set_index('player_id')['tier_batting_overall_leaguewide_raw']
                reference['source_tier_raw'] = reference.player_id.map(raw_by_id)
            # Avoid counting the same source ID twice if source exports contain
            # duplicate rows. Conflicting totals must be reviewed, not summed.
            if reference.player_id.duplicated().any():
                raise ValueError(f'Duplicate reference player IDs: {path}')
            reference['comparison_role'] = 'BAT' if role == 'batting' else np.where(reference.source_role_group.eq('SP'), 'SP', 'RP')
            for group, ref in reference.groupby('comparison_role'):
                values = np.sort(ref.source_tier_raw.dropna().to_numpy(float))
                mask = base.source_league.eq(league) & base.source_role.eq(role)
                if role == 'pitching':
                    mask &= base.position_group.eq(group)
                volume_ok = base.source_volume.ge(50 if role == 'batting' else 20)
                mask &= volume_ok & base.source_tier_raw.notna()
                scores = base.loc[mask, 'source_tier_raw'].to_numpy(float)
                # Midrank empirical percentile; higher raw domestic score is better.
                left = np.searchsorted(values, scores, side='left')
                right = np.searchsorted(values, scores, side='right')
                base.loc[mask, 'source_tier_percentile'] = 100 * (1 - (left + right) / (2 * len(values)))
                base.loc[mask, 'domestic_reference_n'] = len(values)
                pools.append({'league': league, 'role': group, 'n': len(values),
                              'minimum_volume': 50 if role == 'batting' else 20,
                              'source': str(path.relative_to(v4.ROOT))})
    d = v42.score(base)
    d.loc[d.source_tier_percentile.isna(), 'performance_tier'] = 'U'
    d['model_version'] = '4.3.0'
    d['source_war_status'] = np.where(d.source_war.notna(), 'NPB source WAR; provider definition',
                                    np.where(d.source_league.eq('KBO'), 'Not supplied by KBO source', 'Missing in source'))
    d['prediction_status'] = 'Research estimate: predictive calibration not established'
    d['contract_scope'] = 'Research point estimate; uncalibrated P35-P65 residual band; conditional on signing; 3-year equivalent; 2025 USD; excludes posting fees'
    d['estimated_years_to_international_fa'] = np.nan
    d['fa_estimate_status'] = 'Unverified: registered service days and posting permission unavailable'
    # A default 50 or composite fallback is not evidence about a pitch/velocity.
    for trait, observed in [('trait_fastball', 'fit_fastball'), ('trait_arsenal', 'fit_arsenal'), ('trait_pitch_quality', 'fit_pitch_quality')]:
        d[trait] = d[observed]
    d['trait_data_note'] = 'Derived statistical proxies, not direct tracking grades. Missing advanced inputs remain unavailable. Ranking retains the declared policy composite.'
    tests = []
    def check(name, ok, detail):
        tests.append(dict(check=name, status='PASS' if bool(ok) else 'FAIL', detail=detail))
    check('707_unique_candidates_preserved', len(d) == 707 and d.target_id.is_unique and set(d.target_id) == set(before.target_id), 'No candidate removed')
    check('contract_war_input_synchronized', np.allclose(d.contract_input_war_3yr, d.projected_mlb_war_3yr), 'Input matches displayed forecast')
    check('contract_age_support_by_role', d.loc[d.contract_estimate_available, 'contract_in_training_age_range'].all(), 'Batter and pitcher age bounds separate')
    check('withheld_contract_has_no_rank', d.loc[~d.contract_estimate_available, 'conditional_contract_rank'].isna().all(), 'Missing is not zero')
    check('no_35_plus_auto_recommendation', d.loc[d.board_eligible, 'acquisition_age'].lt(35).all(), 'Policy, not impossibility of signing')
    check('recommendations_have_three_evidence_seasons', d.loc[d.board_eligible, 'evidence_seasons'].ge(3).all(), 'Evidence seasons are not service years')
    check('no_farm_primary_auto_recommendation', not d.loc[d.board_eligible, 'farm_primary_proxy'].any(), 'Farm use is not stat contamination')
    check('reference_pool_for_scored_candidates', d.loc[d.domestic_performance_score.notna(), 'domestic_reference_n'].gt(0).all(), 'BAT / SP / RP, league-specific first-team minimum samples')
    check('domestic_percentiles_not_saturated', d.domestic_performance_score.eq(100).sum() < 10, 'Detect mismatched candidate/reference score definitions')
    check('missing_tracking_proxies_not_filled', all(d.loc[d[f].isna(), t].isna().all() for t, f in [('trait_fastball','fit_fastball'),('trait_arsenal','fit_arsenal'),('trait_pitch_quality','fit_pitch_quality')]), 'Unknown advanced evidence remains null')
    check('unverified_fa_date_not_invented', d.estimated_years_to_international_fa.isna().all(), 'Registered service not supplied')
    checks = pd.DataFrame(tests)
    checks.to_csv(OUT / 'validation_checks_v43.csv', index=False)
    if checks.status.eq('FAIL').any():
        raise ValueError(checks.to_string(index=False))
    d.to_csv(OUT / 'acquisition_opportunity_ranking_2025.csv', index=False)
    d[d.board_eligible].to_csv(OUT / 'recommended_players.csv', index=False)
    pd.DataFrame(pools).to_csv(OUT / 'domestic_reference_pools.csv', index=False)
    cols = ['target_id','player_name','opportunity_rank','performance_tier','domestic_performance_score','board_segment','contract_conditional_median_usd']
    before[cols].merge(d[cols], on=['target_id','player_name'], suffixes=('_before','_after'), validate='one_to_one').to_csv(OUT / 'ranking_before_after_audit.csv', index=False)
    d.head(30).to_csv(OUT / 'top30_verification.csv', index=False)
    summary = {'engineering_checks': len(checks), 'research_status': 'NOT_CALIBRATED',
               'candidate_count': len(d), 'recommended_count': int(d.board_eligible.sum()),
               'contract_available': int(d.contract_estimate_available.sum()), 'reference_pools': pools}
    (OUT / 'run_summary_v43.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

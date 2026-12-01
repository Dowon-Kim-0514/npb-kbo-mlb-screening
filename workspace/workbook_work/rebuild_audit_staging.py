
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Rebuild repaired dependencies in isolation; never publish from this script.

The old heuristic release tests are retained as diagnostics, not accepted as
evidence of predictive validity. This staging run isolates the effect of two
confirmed defects before broader model redesign.
"""
import json
from pathlib import Path
import pandas as pd
import build_acquisition_model_v4 as v4
import build_acquisition_model_v41 as v41
import build_acquisition_model_v42 as v42

ROOT=_config.ROOT
STAGING = ROOT / 'outputs/audit_rebuild_20260911'


def main():
    old = pd.read_csv(v42.OUT / 'acquisition_opportunity_ranking_2025.csv', low_memory=False)
    v4.OUTPUT = STAGING / 'v4_retrained'
    v4.MODEL_DIR = v4.OUTPUT / 'models'
    print('Rebuilding historical cohort, impact and contract dependencies', flush=True)
    v4.main()
    v41.OLD = v4.OUTPUT
    v41.OUT = STAGING / 'v41_repaired'
    print('Applying role-specific age support and synchronized contract inference', flush=True)
    v41.main()
    v42.SRC = v41.OUT
    v42.OUT = STAGING / 'v42_repaired'
    v42.main()
    new = pd.read_csv(v42.OUT / 'acquisition_opportunity_ranking_2025.csv', low_memory=False)
    cohort = pd.read_csv(v4.OUTPUT / 'historical_move_likelihood_training.csv', low_memory=False)
    coverage = cohort.groupby(['source_league', 'source_role']).agg(
        rows=('player_name', 'size'), positives=('moved_to_mlb_next', 'sum'))
    assert len(coverage) == 4 and coverage.rows.gt(0).all(), 'Missing league-role cohort'
    coverage.to_csv(STAGING / 'cohort_coverage.csv')
    columns = ['target_id', 'player_name', 'source_league', 'source_role', 'opportunity_rank',
               'board_segment', 'projected_mlb_war_3yr', 'contract_conditional_median_usd',
               'contract_decision_low_usd', 'contract_decision_high_usd', 'empirical_move_score']
    comparison = old[columns].merge(new[columns], on=['target_id', 'player_name', 'source_league', 'source_role'],
                                  suffixes=('_before', '_after'), validate='one_to_one')
    assert len(comparison) == len(old) == len(new) == 707
    comparison.to_csv(STAGING / 'dependency_repair_before_after.csv', index=False)
    report = {
        'status': 'RESEARCH_HOLD_NOT_PUBLISHED',
        'candidate_count': len(new),
        'contract_values_before': int(old.contract_conditional_median_usd.notna().sum()),
        'contract_values_after': int(new.contract_conditional_median_usd.notna().sum()),
        'cohort_coverage': coverage.reset_index().to_dict('records'),
        'remaining': [
            'Nested or temporal evaluation needed; old OOF scores include model selection optimism',
            'Domestic tier reference population and equal-category score require revision',
            'KBO actual WAR not supplied by local source; do not synthesize actual WAR',
            'Advanced trait proxies are not direct tracking observations',
            'Market access and registered service time remain unverified',
            'P35-P65 is a narrower nominal band, not demonstrated improved precision',
            'Website intentionally remains unchanged pending release review',
        ],
    }
    (STAGING / 'repair_status.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

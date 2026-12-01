
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Cross-check fixed training labels against season rows and raw MLB WAR exports."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
import prepare_translation_model_data as prep

ROOT=_config.ROOT
OUT = ROOT / 'outputs/model_generalization_audit_20260913'
RAW = Path('external_input /Stats/2026 summer/project/Baseball _Data/claude/dataset/MLB/mlb_value')

def ids(values):
    return {str(v).removesuffix('.0') for v in values if pd.notna(v) and str(v) not in {'', '0', '0.0'}}

@lru_cache(None)
def raw_season(role, year):
    path = RAW / f'mlb_{role}_value_{year}.csv'
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def main():
    prep.TIERING_DIR = ROOT / 'Data_cleaning(tiering)'
    prep.load_season.cache_clear()
    h = pd.read_csv(ROOT / 'outputs/audit_rebuild_20260911/v4_retrained/historical_76_model_input_v4.csv')
    rows, players = [], []
    for player in h.itertuples():
        observed = []
        # The training builder has an explicit Asia-to-MLB name mapping.
        # Reusing the Asian source name would falsely flag documented aliases.
        mlb_name = player.mlb_normalized_name if pd.notna(player.mlb_normalized_name) else player.normalized_name
        id_sets = {'MLBAMID': set(), 'PlayerId': set()}
        for year in range(int(player.target_window_start), min(int(player.target_window_end), 2025) + 1):
            row, method, n = prep.find_player_row('MLB', player.source_role, year, mlb_name)
            observed.append((year, row, method, n))
            if row is not None:
                for col in id_sets:
                    id_sets[col] |= ids([row.get(col)])
        for col, values in id_sets.items():
            if len(values) > 1:
                raise ValueError(f'Conflicting {col}: {player.normalized_name}: {values}')
        total = 0.
        complete = True
        statuses = []
        for year, row, method, n in observed:
            raw = raw_season(player.source_role, year)
            match = pd.Series(False, index=raw.index)
            for col, values in id_sets.items():
                if col in raw and values:
                    match |= raw[col].astype(str).str.replace(r'\.0$', '', regex=True).isin(values)
            matches = raw.loc[match]
            raw_war = float(pd.to_numeric(matches.WAR, errors='coerce').iloc[0]) if len(matches) == 1 and 'WAR' in matches else np.nan
            clean_war = prep.first_numeric(row, ['WAR','value_WAR']) if row is not None else np.nan
            if row is not None and len(matches) == 1 and np.isfinite(raw_war) and np.isclose(clean_war, raw_war):
                status = 'raw_id_war_matches_clean'
                total += raw_war
            elif row is None and len(matches) == 1 and np.isfinite(raw_war):
                status = 'raw_player_dropped_or_name_mismatch'
                total += raw_war
            elif row is None and not raw.empty and len(matches) == 0 and any(id_sets.values()):
                status = 'absent_from_local_raw_export_not_external_confirmation'
                # Absence remains the legacy zero assumption, explicitly exposed.
            else:
                status = 'unresolved_raw_or_war_mismatch'
                complete = False
            statuses.append(status)
            rows.append({'player':player.normalized_name,'role':player.source_role,'year':year,'lookup':method,'raw_matches':len(matches),'clean_war':float(clean_war) if np.isfinite(clean_war) else None,'raw_war':float(raw_war) if np.isfinite(raw_war) else None,'status':status})
        eligible = bool(player.target_window_complete)
        players.append({'player':player.normalized_name,'eligible':eligible,'local_raw_sum':total if complete and eligible else None,'saved_target':float(player.target_war_3yr_cumulative) if pd.notna(player.target_war_3yr_cumulative) else None,'target_matches':bool(complete and eligible and np.isclose(total, player.target_war_3yr_cumulative)), 'statuses':sorted(set(statuses))})
    counts = pd.Series([r['status'] for r in rows]).value_counts().to_dict()
    summary = {'season_status_counts':counts,'eligible_players':sum(r['eligible'] for r in players),'eligible_targets_match_local_raw':sum(r['target_matches'] for r in players),'raw_export_absence_is_not_proof_of_no_mlb_games':True}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'target_lineage_audit.json').write_text(json.dumps({'summary':summary,'players':players,'seasons':rows}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    main()

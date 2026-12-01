
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""V5 research challenger: conservative selection and held-out calibration.

Never publishes or rewrites production rankings. Historical data have already
been inspected: all performance numbers are exploratory, not a fresh holdout.
"""
from pathlib import Path
import hashlib
import json
import math
import platform
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.model_selection import KFold
import validate_model_generalization as old

OUT = old.ROOT / 'outputs/Model_5(research_validation)'
SEEDS = [20260913, 20260914, 20260915]

def specs(role):
    basic = ['source_age_actual', 'league_kbo_indicator']
    raw = old.BAT if role == 'batting' else old.PIT
    if role == 'contract':
        basic += ['role_pitcher']
        raw = list(dict.fromkeys(old.BAT + old.PIT))
    # Ordering is the declared simplicity preference, not tuned on outer errors.
    return [(basic, None, False)] + [(f, a, False) for f in [basic, basic + raw] for a in [100., 10., 1.]]

def select(train, target, role, seed):
    choices = specs(role)
    folds = list(KFold(3, shuffle=True, random_state=seed).split(train))
    losses = []
    for spec in choices:
        losses.append([float(np.mean(np.abs(train.iloc[te][target].to_numpy() -
            old.predict(train.iloc[tr], train.iloc[te], target, spec, role == 'contract')))) for tr, te in folds])
    means = np.mean(losses, axis=1)
    best = int(np.argmin(means))
    # Conventional 1-SE heuristic; correlated CV folds are not independent trials.
    threshold = means[best] + np.std(losses[best], ddof=1) / math.sqrt(len(folds))
    selected = next(i for i, m in enumerate(means) if m <= threshold)
    return choices[selected], {'selected_index':selected, 'cv_mae':float(means[selected]), 'best_cv_mae':float(means[best]), 'threshold':float(threshold)}

def radius(residuals, coverage=.8):
    values = np.sort(np.asarray(residuals, dtype=float))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Calibration residuals must be nonempty and finite')
    k = math.ceil((len(values) + 1) * coverage)
    return float(values[k - 1]) if k <= len(values) else math.inf

def partitions(frame, role):
    for seed in SEEDS:
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(frame)):
            yield f'random_{seed}_{fold}', tr, te, seed
    year = 'valuation_year' if role == 'contract' else 'source_season'
    for y in sorted(frame[year].unique()):
        available = frame[year].lt(y) if role == 'contract' else frame.target_window_end.le(y - 1)
        tr = np.flatnonzero(frame[year].lt(y) & available)
        te = np.flatnonzero(frame[year].eq(y))
        if len(tr) >= 12:
            yield f'time_{int(y)}', tr, te, SEEDS[0]

def evaluate(frame, target, role):
    d = frame.reset_index(drop=True)
    assert d.normalized_name.notna().all() and d.normalized_name.is_unique
    assert np.isfinite(d[target]).all()
    rows = []
    for label, tr, te, seed in partitions(d, role):
        train, test = d.iloc[tr], d.iloc[te]
        assert set(train.normalized_name).isdisjoint(test.normalized_name)
        spec, detail = select(train, target, role, seed)
        point = old.predict(train, test, target, spec, role == 'contract')
        baseline = old.predict(train, test, target, specs(role)[0], role == 'contract')
        # Calibration labels never participate in model selection or fitting.
        rng = np.random.default_rng(seed + int(tr.sum()))
        order = rng.permutation(len(train))
        ncal = max(4, math.ceil(.3 * len(train)))
        proper, cal = train.iloc[order[ncal:]], train.iloc[order[:ncal]]
        assert set(proper.normalized_name).isdisjoint(cal.normalized_name)
        cspec, _ = select(proper, target, role, seed)
        cp = old.predict(proper, cal, target, cspec, role == 'contract')
        center = old.predict(proper, test, target, cspec, role == 'contract')
        transform = np.log1p if role == 'contract' else np.asarray
        q = radius(np.abs(transform(cal[target].to_numpy()) - transform(cp)))
        lower, upper = transform(center) - q, transform(center) + q
        if role == 'contract':
            lower, upper = np.maximum(0, np.expm1(lower)), np.expm1(upper)
        for j, (_, r) in enumerate(test.iterrows()):
            rows.append({'task':role,'split':label,'player':r.normalized_name,'league':r.source_league,
                         'actual':float(r[target]),'prediction':float(point[j]),'baseline':float(baseline[j]),
                         'interval_center':float(center[j]),'lower':float(lower[j]),'upper':float(upper[j]),
                         'calibration_n':ncal,'selected_features':spec[0],'selected_alpha':spec[1], **detail})
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hp = old.SRC / 'historical_76_model_input_v4.csv'
    cp = old.SRC / 'contract_model_oof_v4.csv'
    h, c = pd.read_csv(hp), pd.read_csv(cp)
    h['league_kbo_indicator'] = h.source_league.eq('KBO').astype(float)
    h['role_pitcher'] = h.source_role.eq('pitching').astype(float)
    tasks = {}
    for role in ['batting','pitching']:
        tasks[role] = (h.loc[h.source_role.eq(role) & h.target_window_complete.eq(True) & h.target_war_3yr_cumulative.notna()].copy(), 'target_war_3yr_cumulative')
    contracts = h.merge(c[['normalized_name','actual_contract_2025_usd','valuation_year']], on='normalized_name', validate='one_to_one')
    tasks['contract'] = (contracts.loc[contracts.actual_contract_2025_usd.gt(0)].copy(), 'actual_contract_2025_usd')
    rows = []
    for role, (frame, target) in tasks.items():
        print(f'V5 evaluation: {role}, n={len(frame)}', flush=True)
        rows.extend(evaluate(frame, target, role))
    result = pd.DataFrame(rows)
    result['design'] = np.where(result.split.str.startswith('time'), 'time', 'random_nested')
    metrics = []
    for (task, design), d in result.groupby(['task','design']):
        err = (d.actual - d.prediction).abs()
        berr = (d.actual - d.baseline).abs()
        metrics.append({'task':task,'design':design,'players':int(d.player.nunique()),'mae':float(err.mean()),'baseline_mae':float(berr.mean()),'coverage_80':float(((d.actual>=d.lower)&(d.actual<=d.upper)).mean()),'median_interval_width':float((d.upper-d.lower).median()),'median_model_fraction':float(d.selected_alpha.isna().mean())})
    # Produce review-only revised forecasts for all existing candidate IDs.
    candidate_path = old.ROOT / 'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv'
    cand = pd.read_csv(candidate_path, low_memory=False)
    assert len(cand) == 707 and cand.target_id.is_unique
    cand['league_kbo_indicator'] = cand.source_league.eq('KBO').astype(float)
    cand['role_pitcher'] = cand.source_role.eq('pitching').astype(float)
    revised = cand[['target_id','player_name','source_role','source_league','source_age_actual','performance_tier','domestic_performance_score','projected_mlb_war_3yr','contract_conditional_median_usd']].copy()
    model_specs = {}
    for role, (frame, target) in tasks.items():
        spec, detail = select(frame, target, role, SEEDS[0])
        mask = pd.Series(True, index=cand.index) if role == 'contract' else cand.source_role.eq(role)
        column = 'experimental_contract_3yr_2025_usd' if role == 'contract' else 'experimental_war_3yr'
        revised.loc[mask,column] = old.predict(frame, cand.loc[mask], target, spec, role == 'contract')
        model_specs[role] = {'features':spec[0],'alpha':spec[1],**detail}
        fitted = old.estimator(spec[1])
        target_values = frame[target].to_numpy(float)
        fitted.fit(frame[spec[0]], np.log1p(target_values) if role == 'contract' else target_values)
        (OUT/'models').mkdir(exist_ok=True)
        joblib.dump({'pipeline':fitted,'features':spec[0],'log_target':role == 'contract',
                     'status':'RESEARCH_ONLY','role':role,'post_prediction_league_multiplier':False},
                    OUT/'models'/f'{role}_research.joblib')
        # Restrict experimental contract display to legacy support/evidence policy.
        if role == 'contract':
            revised.loc[~cand.contract_estimate_available.eq(True),column] = np.nan
    revised['status'] = 'RESEARCH ONLY — NOT APPROVED FOR WEBSITE'
    revised.to_json(OUT/'candidate_revision_707.json',orient='records',indent=2)
    summary = {'version':'5.0-research','production_changed':False,'release_gate':'HOLD','evaluation_scope':'Exploratory fixed-input-matrix evaluation; prior outcomes already inspected; not independent confirmation.', 'interval_scope':'80% split-conformal experimental intervals; separate calibration fit from full-data point estimate. Exchangeability not established for historical baseball transfers; time-shift coverage not guaranteed.', 'input_hashes':{str(p.relative_to(old.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [hp,cp,candidate_path]}, 'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'metrics':metrics,'full_data_model_specs':model_specs}
    (OUT/'validation_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (OUT/'held_out_predictions.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    print(json.dumps(metrics,indent=2),flush=True)

if __name__ == '__main__':
    main()

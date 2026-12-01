
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Nested evaluation on retained inputs, without mutating production outputs.

No saved OOF prediction or learned move-score is an input to a challenger.
This validates fixed input matrices, NOT their entire upstream provenance.
"""
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=_config.ROOT
SRC = ROOT / 'outputs/audit_rebuild_20260911/v4_retrained'
OUT = ROOT / 'outputs/model_generalization_audit_20260913'
SEEDS = [20260913, 20260914, 20260915]
ALPHAS = [1., 10., 100.]
BAT = ['log_volume', 'source_ops', 'source_iso', 'source_hr_rate', 'source_k_pct', 'source_bb_pct']
PIT = ['log_volume', 'source_k_pct', 'source_bb_pct', 'source_k_minus_bb_pct', 'source_hr_pct', 'source_fip']
RICH_BAT = BAT + ['source_z_contact','source_z_power','source_z_discipline','fit_contact','fit_discipline','fit_power','fit_fastball','fit_offense']
RICH_PIT = PIT + ['source_z_k','source_z_bb','source_z_hr','source_z_ip','fit_stuff','fit_command','fit_arsenal','fit_pitch_quality','fit_contact_management']

def estimator(alpha):
    model = DummyRegressor(strategy='median') if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model)

def predict(train, test, target, spec, log_target):
    features, alpha, multiplier = spec
    y = train[target].to_numpy(float)
    model = estimator(alpha)
    model.fit(train[features], np.log1p(y) if log_target else y)
    result = model.predict(test[features])
    if log_target:
        result = np.expm1(np.clip(result, -20, 30)).clip(100_000)
    if multiplier:
        f = test.league_strength_factor.to_numpy(float)
        result = np.where(result >= 0, result * f, result / f)
    return result

def choose(train, target, specs, log_target, seed):
    folds = list(KFold(3, shuffle=True, random_state=seed).split(train))
    losses = []
    for spec in specs:
        p = np.empty(len(train))
        for ti, vi in folds:
            p[vi] = predict(train.iloc[ti], train.iloc[vi], target, spec, log_target)
        losses.append(mean_absolute_error(train[target], p))
    return specs[int(np.argmin(losses))]

def candidates(role, contract=False):
    basic = ['source_age_actual', 'league_kbo_indicator']
    raw = BAT if role == 'batting' else PIT
    rich = RICH_BAT if role == 'batting' else RICH_PIT
    if contract:
        basic += ['role_pitcher']
        raw = list(dict.fromkeys(BAT + PIT))
    baseline = [(basic, None, False)]
    challenger = baseline + [(features, a, False) for features in [basic, basic + raw] for a in ALPHAS]
    incumbent = [(rich + ['source_age_actual','league_strength_factor'], a, True) for a in [0.1,0.3,1.,3.,10.,30.,100.]]
    return {'median_baseline': baseline, 'nested_challenger': challenger, **({} if contract else {'existing_war_recipe_nested': incumbent})}

def evaluate(frame, target, role, contract=False):
    # One retained observation per player: KFold is consequently player-disjoint.
    assert frame.normalized_name.notna().all() and frame.normalized_name.is_unique
    assert np.isfinite(frame[target]).all()
    frame = frame.reset_index(drop=True)
    families = candidates(role, contract)
    rows, splits = [], []
    for seed in SEEDS:
        splits.extend((f'random_{seed}_{fold}', ti, vi, seed) for fold, (ti,vi) in enumerate(KFold(5, shuffle=True, random_state=seed).split(frame)))
    year_col = 'valuation_year' if contract else 'source_season'
    for year in sorted(frame[year_col].dropna().unique()):
        test = np.flatnonzero(frame[year_col].eq(year))
        available = frame.valuation_year.lt(year) if contract else frame.target_window_end.le(year - 1)
        train = np.flatnonzero(frame[year_col].lt(year) & available)
        if len(train) >= 12:
            splits.append((f'time_{int(year)}', train, test, SEEDS[0]))
    for split, ti, vi, seed in splits:
        train, test = frame.iloc[ti], frame.iloc[vi]
        assert not set(train.normalized_name) & set(test.normalized_name)
        for family, specs in families.items():
            spec = choose(train, target, specs, contract, seed)
            pred = predict(train, test, target, spec, contract)
            for (_, row), value in zip(test.iterrows(), pred):
                rows.append({'task': role, 'split': split, 'family': family,
                             'player': row.normalized_name, 'league': row.source_league,
                             'actual': float(row[target]), 'predicted': float(value),
                             'train_n': len(train), 'selected_alpha': spec[1], 'selected_features': spec[0]})
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [SRC / 'historical_76_model_input_v4.csv', SRC / 'contract_model_oof_v4.csv']
    h = pd.read_csv(paths[0])
    c = pd.read_csv(paths[1])
    h['league_kbo_indicator'] = h.source_league.eq('KBO').astype(float)
    h['role_pitcher'] = h.source_role.eq('pitching').astype(float)
    all_rows = []
    for role in ['batting','pitching']:
        mask = h.source_role.eq(role) & h.target_window_complete.eq(True) & h.target_war_3yr_cumulative.notna()
        d = h.loc[mask].copy()
        print(f'Evaluating WAR {role}: {len(d)} players', flush=True)
        all_rows.extend(evaluate(d, 'target_war_3yr_cumulative', role))
    contract = h.merge(c[['normalized_name','actual_contract_2025_usd','valuation_year']], on='normalized_name', validate='one_to_one')
    contract = contract.loc[contract.actual_contract_2025_usd.gt(0)].copy()
    print(f'Evaluating direct contract challenger: {len(contract)} players', flush=True)
    all_rows.extend(evaluate(contract, 'actual_contract_2025_usd', 'contract', True))
    result = pd.DataFrame(all_rows)
    result['design'] = np.where(result.split.str.startswith('time'), 'time', 'random_nested')
    result['absolute_error'] = (result.actual - result.predicted).abs()
    metrics = []
    for keys, d in result.groupby(['task','design','family']):
        metrics.append(dict(zip(['task','design','family'], keys)) | {'n_predictions': len(d), 'n_players': d.player.nunique(), 'mae': float(d.absolute_error.mean()), 'median_absolute_error': float(d.absolute_error.median())})
    status = {'production_changed': False, 'deployment_gate': 'HOLD', 'reason': 'Fixed-matrix evaluation only. Upstream target and feature provenance, full stacked contract evaluation, intervals and policy brakes not yet validated.', 'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, 'metrics': metrics}
    (OUT / 'validation_results.json').write_text(json.dumps(status, indent=2))
    (OUT / 'held_out_predictions.json').write_text(json.dumps(all_rows, indent=2))
    lines = ['# 모델 일반화 검증\n', '기존 서비스 데이터는 변경하지 않았습니다. 배포 판정: HOLD.\n',
             '## 평가 방법\n', '선수 중복을 차단한 외부 5-fold × 3개 시드, 내부 3-fold로 모델과 강도를 선택했습니다. 결측 대체와 표준화는 각 학습 fold 내부에서 수행합니다. 시간 검증에서는 WAR 관측기간이 평가 선수의 예측 시점 전에 끝난 선수만 학습에 사용합니다.\n',
             '기존 WAR recipe는 종전 변수와 0.9 리그 배율을 재평가합니다. challenger는 나이·리그와 기본 성적만으로 학습하며 임의의 사후 리그 배율을 적용하지 않습니다. 계약 challenger는 사전 성적을 직접 사용하며 기존 WAR OOF·이적점수를 재사용하지 않습니다.\n',
             '| 대상 | 평가 | 방식 | 선수 수 | MAE |\n|---|---|---|---:|---:|']
    for m in metrics:
        lines.append(f"| {m['task']} | {m['design']} | {m['family']} | {m['n_players']} | {m['mae']:,.3f} |")
    lines.extend(['\nWAR 단위는 MLB 첫 3년 누적 WAR, 계약 단위는 2025 USD 기준 3년 환산 금액입니다. 무작위 반복 평가의 같은 선수 3회 예측은 독립 표본 3명으로 해석하지 않습니다.\n',
                  '## 남은 한계\n', '고정 입력표에 대한 검증이며 원본부터의 독립 검증이 아닙니다. 기존 contract OOF 성능과 이번 직접모델 성능은 동일 설계의 비교가 아니므로 우열을 단정하지 않습니다. 계약 신뢰구간·영입가능성·나이/경력 정책·웹 반영은 통과 판정을 내리지 않았습니다. 선수별 MLB 미관측 시즌의 0 처리와 원본 WAR 정의도 추가 확인이 필요합니다.\n',
                  '모델 선택과 성능평가 분리 근거: https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html\n'])
    (OUT / 'GENERALIZATION_REVIEW.md').write_text('\n'.join(lines))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()


# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Build research reports and independently verify saved results; no model mutation."""
from pathlib import Path
import json, hashlib, zipfile
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent; R=_config.ROOT
def read(n):return pd.read_csv(O/n)
def table(f):
    def fmt(x):
        if pd.isna(x):return 'NA'
        if isinstance(x,(float,np.floating)):return f'{x:.6g}'
        return str(x).replace('|','/')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in f.itertuples(index=False,name=None))
def write(n,t):(O/n).write_text(t,encoding='utf-8')
v=read('time_ordered_validation.csv'); w=read('window_weight_alternatives.csv'); c=read('career_time_validation.csv')
cases=read('okamoto_tatsumi_new_structure.csv'); inv=read('inversion_pairs_recheck.csv'); top=read('top30_age_composition.csv')
pop=read('career_model_populations.csv'); short=read('short_career_counts.csv'); allscores=read('candidate_joint_alternatives_707.csv')
selected=w[w.selected]; metrics=[]
for (alt,period),g in w.groupby(['alternative','period']):
    metrics.append(dict(alternative=alt,period=period,n=int(g.n.sum()),RMSE=np.sqrt(np.average(g.RMSE**2,weights=g.n))))
m=pd.DataFrame(metrics)
base=read('native_single_season_baseline.csv'); native=[]
for period,g in base.groupby('period'):native.append(dict(alternative='single_season',period=period,n=int(g.n.sum()),RMSE=np.sqrt(np.average(g.RMSE**2,weights=g.n))))
native=pd.DataFrame(native)
write('three_year_window_design.md',f'''# Three-season input study

Report date: 2026-10-11. Data snapshot: through 2025. Status: research only; incumbent retained.

The native next-season experiment selects common recency weights **43.2432%, 32.4324%, 24.3243%**, proportional to 1, 0.75, 0.75². These are weights before playing time. Final season shares are proportional to recency weight × PA for hitters or decimal IP for pitchers. The newest season has the highest recency weight, but a partial newest season can have a smaller final share than a complete prior season.

Qualification is at least 50 PA for hitters and 20 IP for pitchers. The window is the three calendar years ending at the latest qualifying season; missing years are not filled with older seasons. A missing year is unavailable evidence, not zero ability. For short windows the selected design shrinks toward the corresponding league/role/year reference mean by the observed recency mass. One/two-season cases depend on which years are observed. Existing career reliability remains an additional, frozen factor, so a second reliability penalty is possible and must be validated.

## Weight learning and alternatives

Development next-season targets end by 2014, selection targets fall in 2015–2019, and evaluation targets are 2020 onward. Native player IDs are disjoint hash partitions; historical evaluation transferees and evaluation candidate IDs are excluded from native fitting and selection. Source-category coefficients remain unchanged. Target is centered log OPS for batting and negative centered log FIP for pitching; this is a native performance target, not MLB acquisition value. Players must have a qualifying next season to enter this experiment, which creates survivor selection.

Decay candidates were 0, .1, .25, .5, .75, 1. Zero is the single-season benchmark. Shared and league/role-specific decays, exposure weighting and separate reliability shrinkage, and available-season renormalization versus reference shrinkage were implemented. Development loss selects decay, and selection loss chooses the structure using a one-standard-error simplicity preference. That standard error treats transitions as independent; repeated-player dependence makes it only a heuristic, not a confidence test.

{table(m)}

Native single-season comparison:

{table(native)}

Playing-time comparison:

{table(read('playing_time_treatment_comparison.csv'))}

The separate MLB three-year WAR experiment prefers decay .25 with reliability adjustment and available-season renormalization: recency shares 76.1905%, 19.0476%, 4.7619%. There are 41 development, 6 selection, and 8 evaluation observations with usable, mature outcomes. Development leave-one-out MAE is 2.63105 WAR; evaluation MAE is 2.90642 versus 2.97415 for single-season exposure. The alternatives disagree. This small transfer regression is supporting sensitivity, not grounds for replacing the native choice or the incumbent acquisition screen. Full results and missing-input exclusions are in transfer_outcome_weight_comparison.csv and transfer_window_missing_inputs.csv.

## Candidate coverage

{table(short[short.handling.eq('shrink')])}

Counts describe qualifying seasons within the three-calendar-year window, not total professional career length. All 707 remain in the research board.

## Okamoto and Tatsumi

{table(read('okamoto_tatsumi_season_contributions.csv')[['player_name','season','recency_weight','PA','games','OPS','effective_PA_share']])}

Okamoto's 293 PA in 2025 contribute 27.0654%, while 2024 contributes 42.3301% and 2023 contributes 30.6045%. His displayed weighted OPS becomes .93296 from 1.01361. This diagnostic is a PA-weighted average of seasonal OPS, not OPS reconstructed from pooled OBP/SLG denominators. Ranking aggregates original category z scores and traits, not OPS alone. Tatsumi's weighted OPS becomes .72169 from .66560. Source 2025 OPS differs from the earlier practitioner snapshot; no substitution of the quoted .729 was made.

The domestic score is recalculated against each comparison group's window distribution. This changes both inputs and relative ordering. Tat­sumi's three-year domestic raw score exceeds Okamoto's while Okamoto retains a trait advantage; equal category weights are frozen under this task.

{table(cases[cases.alternative.isin(['incumbent','three_year_only'])][['alternative','player_name','rank','score','age_factor','evidence_reliability','window_OPS','raw','domestic','trait']])}

## Acquisition holdout

{table(v[v.alternative.isin(['incumbent','three_year_only']) & v.period.eq('evaluation')][['alternative','role','n_transferred','n_censored','AP','AUC']])}

Five evaluation batting transfers are too few to establish that .630 exceeds .624038 in a stable way. Current controls are not confirmed lifetime non-transfers; the screen target is historical transfer versus current candidate status. Native prediction gains do not establish market valuation gains. The three-year screen reintroduces 19 previously resolved pairs and therefore fails the requested acceptance gate.
''')
write('remaining_career_estimation.md',f'''# Conditional remaining MLB career study

Report date: 2026-10-11. **Defensible lifetime remaining career is unavailable. No career estimate is adopted.**

The usable age panel contains 9,626 MLB player-season landmarks and 2,744 players from 2015–2025. MLB attendance includes all documented positive PA or IP appearances, including seasons below the aging-panel qualification threshold. Returning after a gap is allowed in the attendance models. There are 199 observed gaps of at least two missing seasons followed by a return; an absence cannot safely be called retirement.

## Time and population limitations

Required development ends in 2014. The age panel begins in 2015, so there are zero rows for that required development interval. Auxiliary training uses player partition 0 through 2019, selection uses distinct partition 1 landmarks in 2020 with one-year outcomes through 2021, and evaluation uses partition 2 landmarks from 2022 onward with outcomes through 2025. Historical acquisition evaluation transferees are excluded from auxiliary fitting and selection. This is a documented deviation, not the same mandated split. One-year selection cannot validate three-year or lifetime calibration.

{table(pop)}

The 118-record mapping matches 56 MLB IDs in attendance by normalized names and 45 in the qualified age panel. These are available matches, not evidence the others never appeared. Transfer-only training has only 8 players and 17 landmarks, so it cannot support a reliable age/performance curve. The transfer check below uses actual MLB performance after entry and does not validate prediction before entry.

{table(read('transfer_118_career_check.csv'))}

## Implemented estimators and censoring

Pooled Kaplan–Meier is a diagnostic unconditional baseline. Conditional KM uses 100 or 300 nearest landmarks in standardized age, age², performance percentile, log exposure and role. Role is a feature, not a hard separation. Player-cluster bootstrap (100 draws) gives illustrative uncertainty for the selected grid. Multiple landmarks of the same player remain in estimation, so prolific careers contribute more rows.

KM uses a two-year confirmed-absence endpoint proxy. Last appearances near the cutoff are censored rather than treated as retirements. **Audit limitation:** censor times are set to last appearance, which is outcome-dependent; the endpoint uses future absence confirmation and cannot distinguish permanent exit from a later return. KM survival is also not identical to the probability of appearing in a particular calendar year. Consequently these KM values are diagnostic scenarios, not accepted estimates of expected additional played seasons. Summing them in the scenario table does not cure this estimand mismatch.

The alternative horizon-specific attendance logistic models predict positive MLB appearances one, two and three calendar years later. Rows without observed follow-up for a horizon are omitted for that horizon, never labeled retired. Ages, production percentile, exposure and role enter the regression; ridge penalties 1 and 10 are compared. This handles administrative follow-up availability, but does not solve non-random MLB selection, immigration/entry, or lifetime tail identification. Fully observed horizon subsets use ordinary binary Brier error; these are not IPCW estimates for all censored landmarks.

{table(c[['model','period','horizon','n','n_players','Brier','mean_pred','observed_fraction']])}

One-year selection chooses all-MLB conditional KM300 (Brier .035402). At evaluation horizon 3 it predicts .800656 average continuation against .636943 observed attendance. This overprediction and the endpoint mismatch prevent adoption, even though it won selection. Logistic alternatives remain visible; evaluation was not used to retune or switch winners.

## Combining rate and length

Let Q be the screen before its age factor, a(age) the frozen MLB fixed-effect rate curve, and p(t) an illustrative conditional continuation probability. The restricted experimental sum is Q × Σ[t=0..3] p(t)a(age+t), with p(0)=1 conditional on MLB entry. This is entry season plus three further seasons, not an entire career. A second implemented form holds the rate at current age and uses Q a(age) × Σp(t). It ignores future rate aging. The alongside form S(current) × Σ p(t)a(age+t)/a(age) is algebraically equal to the first sum and counts the age effect once. See combination_equivalence_check.csv.

A discount rate was not invented: survival-weighted age terms and the expected-season multiplier supply two non-discounted alternatives. No empirically identified economic discount rate is available in these inputs. The sum framing is sound for a calibrated cardinal per-season production measure, but the current 70% domestic percentile + 30% trait index is not WAR or dollars. Summing this index therefore yields a research index only, not total economic value.

Candidate MLB performance is unavailable. Two unvalidated bridges were implemented: domestic percentile and legacy projected three-year WAR divided by three mapped to MLB WAR percentiles. The latter maps into a feature originally based on rate-production percentile, a further metric mismatch. Neither bridge is accepted. Existing age, league, evidence and category settings are frozen. Lifetime outputs and all contract amounts/terms are missing by design.

For censoring metric conventions, see [scikit-survival evaluation documentation](https://scikit-survival.readthedocs.io/en/v0.27.0/user_guide/evaluating-survival-models.html). This study's administrative complete-horizon comparison must not be confused with a validated lifetime survival model.
''')

# One record per implemented alternative, with measured results and explicit decisions.
dev=[]
for x in m.itertuples():dev.append(dict(decision='window_structure',alternative=x.alternative,period=x.period,metric='native_RMSE',value=x.RMSE,n=x.n,choice='research selection only' if x.alternative=='shared__exposure__shrink' else 'not selected',reason='Native time-ordered loss; deployment blocked by inversion/transfer uncertainty'))
for x in read('transfer_outcome_weight_comparison.csv').itertuples():dev.append(dict(decision='weight_learning_population',alternative=f'transfer_r{x.recency_ratio}_{x.playing_time}_{x.short_rule}',period='evaluation',metric='MLB_3yr_WAR_MAE',value=x.evaluation_WAR_MAE,n=x.evaluation_n,choice='sensitivity only',reason='Different target and small mature cohort; not used to tune on evaluation'))
for x in c.itertuples():dev.append(dict(decision='career_population_and_estimator',alternative=x.model,period=x.period,metric=f'Brier_h{x.horizon}',value=x.Brier,n=x.n,choice='none adopted',reason='Mandated development period unavailable; KM endpoint and Asian-entry validity unresolved'))
for x in v[~v.alternative.isin(['incumbent','three_year_only'])].itertuples():dev.append(dict(decision='combination_form_and_bridge',alternative=x.alternative,period=x.period,metric=f'{x.role}_AP',value=x.AP,n=x.n_transferred,choice='none adopted',reason='Restricted quality-index scenario, not lifetime WAR; fixed-age equivalent form does not count age twice'))
pd.DataFrame(dev).to_csv(O/'window_career_deviations.csv',index=False)

before=json.loads((O/'integrity_before.json').read_text()); integrity=[]
for rel,old in before.items():
    path=R/rel; h=hashlib.sha256()
    if path.exists():
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1048576),b''):h.update(b)
        current=h.hexdigest()
    else:current='MISSING'
    integrity.append(dict(path=rel,before_sha256=old,after_sha256=current,unchanged=current==old))
integ=pd.DataFrame(integrity);integ.to_csv(O/'integrity_verification.csv',index=False)
checks=[]
def check(name,passed,detail):checks.append(dict(check=name,passed=bool(passed),detail=str(detail)))
check('all baseline files unchanged',integ.unchanged.all(),len(integ))
substantive=integ[~integ.path.str.endswith('/.DS_Store')]
check('substantive data code and site files unchanged',substantive.unchanged.all(),f'{len(substantive)} files; Finder metadata changes reported separately')
check('707 unique candidates each alternative',allscores.groupby('alternative').key.nunique().eq(707).all(),allscores.groupby('alternative').key.nunique().to_dict())
check('83 pairs each alternative',inv.groupby('alternative').size().eq(83).all(),inv.groupby('alternative').size().to_dict())
check('incumbent batting AP reproduced',abs(v.query("alternative=='incumbent' and role=='batting' and period=='evaluation'").AP.iloc[0]-.6240384615384615)<1e-10,'5 transfers')
check('all contract estimates withheld',allscores[['contract_point_usd','contract_term_years']].isna().all().all(),'No prices or terms')
check('no lifetime claim',allscores.forecast_MLB_seasons_lifetime.isna().all(),'All unavailable')
check('short-window counts sum707',short.groupby('handling').n.sum().eq(707).all(),short.to_dict('records'))
frozen=pd.read_csv(R/'outputs/aging_curve_research_20261002/age_coefficient_old_vs_new.csv').set_index(['role','age']).new_coefficient
ar=pd.read_csv(R/'outputs/aging_curve_research_20261002/ranking_change_707.csv').set_index('target_id')
err=max(abs(x.age_factor-ar.loc[x.key,'new_age_factor']) for x in allscores.itertuples())
check('fixed age factors match frozen707',err<1e-10,err)
unsupported=allscores.loc[~allscores.age.between(18,42),['key','name','age']].drop_duplicates()
check('all future age terms within curve support',unsupported.empty,'Curve18–45: four-season sums unavailable outside entry ages18–42; '+unsupported.to_json(orient='records'))
check('no inversions reintroduced in proposed window',not inv.query("alternative=='three_year_only'").reintroduced.any(),'19 reintroduced; acceptance failure')
check('career mandated split available',False,'No aged MLB development data <=2014')
check('lifetime Asian-entry career validated',False,'Short follow-up, proxy exits, unvalidated performance bridge')
pd.DataFrame(checks).to_csv(O/'validation_checks.csv',index=False)
pairsummary=inv.groupby('alternative').agg(pairs=('resolved_now','size'),resolved_now=('resolved_now','sum'),reintroduced=('reintroduced','sum')).reset_index()
sanity=read('top30_joint_sanity.csv'); flags=sanity[sanity.alternative.eq('three_year_only') & ~sanity.sanity_flags.str.startswith('No predefined')]
write('conclusion.md',f'''# 3년 성적 창과 잔존 커리어 결합 검증

작성일: 2026-10-11. **모델 교체의 검증 요건을 통과하지 못했습니다. 기존 모델 유지가 현재 권고입니다.** 요청한 비교 계산과 실패 근거를 이 폴더에 저장했습니다.

3년 창은 국내 다음 시즌 성적 예측에서 유망합니다. 최근순 기본 비중은 43.24%, 32.43%, 24.32%이고 여기에 PA/IP를 곱합니다. 출전량 보정 방식의 평가 RMSE는 .20496, 별도 신뢰도 보정은 .20974였습니다. 그러나 영입 화면의 타자 AP는 .624038에서 .630으로 약 .006만 증가했습니다. 평가 이적 타자는 5명입니다. 이 차이로 개선을 확정할 수 없습니다.

오카모토의 2025 성적은 69경기·293타석이어서 최종 입력 비중이 27.07%로 낮아졌습니다. 3년 가중 OPS는 .933이고 순위는 3위를 유지합니다. 타츠미는 가중 OPS .722, 11위에서 6위가 됩니다. 오카모토가 타츠미보다 높은 상태는 유지하지만, 이 둘만으로 전체 설계를 승인할 수 없습니다.

## 시간순 평가

{table(v[v.period.eq('evaluation')][['alternative','role','n_transferred','AP','AUC','missing_estimates']])}

결합안은 추가 커리어 모듈이 기존 시간 분할을 충족하지 못하므로 같은 수준의 검증 결과로 해석하면 안 됩니다. 현재 후보는 향후 이적할 수도 있으므로 비이적 확정 음성 표본도 아닙니다.

## 역전 검증 실패

{table(pairsummary)}

3년 창만 적용하면 기존 해소 81쌍 중 19쌍이 다시 역전됩니다. 결합안은 17–20쌍입니다. 원래 83쌍 이외 새로 발생한 쌍은 3년 창 54쌍, 결합안 50–56쌍이며 이름과 점수는 newly_created_inversions.csv에 전부 기록했습니다. 이 기준은 원래의 단일 시즌 OPS/FIP 우위를 유지한 검사이므로, 다년 평균으로 평가 대상이 달라져 생긴 역전도 포함합니다. 모든 역전을 오류라고 단정할 수는 없지만, 요청한 ‘재발 없음’ 요건은 실패했습니다. 원하는 선수 순서를 맞추기 위해 가중치를 조정하지 않았습니다.

## 잔존 커리어를 채택할 수 없는 이유

MLB 나이 패널이 2015년에 시작해 2014년까지의 필수 개발 구간이 비어 있습니다. 별도 시간 분할에서 두 모집단과 다섯 추정기를 비교했으나, 선택된 KM 모형은 종료/검열 시점이 실제 은퇴와 일치하지 않고 평가 3년 시점 출현율을 .801로 예측해 실제 .637보다 높았습니다. 118명 명단 중 나이 패널에 매칭된 선수는 45명이고, 이적자만으로 학습 가능한 표본은 8명입니다. 아시아 성적을 MLB 성적 수준으로 연결하는 두 방법도 검증되지 않았습니다.

따라서 ‘남은 MLB 커리어가 몇 년’이라는 최종 값은 제공하지 않습니다. 저장된 숫자는 제한된 기간의 실험 시나리오이며, 생존확률과 특정 연도 출장확률의 차이까지 unresolved입니다. 현재 점수는 백분위 지수이므로 이를 여러 해 더해도 WAR나 계약가치가 되지는 않습니다.

## 상위 30명

{table(top[['alternative','age_min','age_max','age_mean','age35plus','age_under24']])}

모든 안에서 최고령은 32세이며 35세 이상은 없습니다. 하지만 3년 창부터 24세 미만 2명이 포함됩니다. 다음 행들은 직접 재검토가 필요한 사례입니다.

{table(flags[['rank','name','age','window_n','metric','sanity_flags']])}

타츠미처럼 기존 특질 기준을 통과하지 않는 선수가 여전히 상위에 있습니다. 이 표는 실력 지수 순서이며 실제 포스팅·FA 허가, 건강, 현시점 소속을 확인한 영입 가능 명단이 아닙니다. 따라서 상위 30명이 모두 현실적인 영입 대상이라는 검증은 통과하지 못했습니다. 계약 모델은 이번 범위 밖이므로 금액과 기간을 전부 비워 두었습니다. ‘35세 이상 고액/장기 계약 0건’은 가격 검증 성공을 뜻하지 않고, 이번 실험에서 계약을 생성하지 않았다는 뜻입니다.

## 무결성과 남은 작업

기존 파일 {len(integ):,}개의 SHA-256을 재확인했습니다. 동일: {int(integ.unchanged.sum()):,}, 변경/누락: {int((~integ.unchanged).sum()):,}. 변경된 항목은 outputs/.DS_Store 한 개로 macOS Finder 메타데이터입니다. 데이터·코드·사이트 소스 등 실질 파일은 모두 동일합니다. 메타데이터까지 포함한 엄격한 전체 동일성 검사는 실패로 남겼습니다. integrity_verification.csv에 경로별 전후 해시가 있습니다. 이 검사는 로컬 사본의 범위이며, 원격 배포 서버의 상태를 독립 검증한 것은 아닙니다. 사이트 배포 작업은 수행하지 않았습니다.

추가로 4명은 나이가 없고, 고효준(43)·이시카와 마사노리(46)는 현재 18–45세 커브로 미래 4개 시즌을 모두 계산할 수 없습니다. 해당 결합값은 미산출이며 임의 외삽하지 않았습니다. 707명 보존과 707명 모두의 새 점수 산출은 다릅니다.

현재 필요한 후속 작업은 (1) 다년 성적에 맞게 역전 검사 자체의 의미를 명시하고 선수별 재발 원인을 검토하는 것, (2) 더 긴 MLB 나이·출장 이력과 명확한 이탈/복귀 정의를 확보하는 것, (3) 아시아 성적에서 MLB 연간 생산성으로 연결하는 검증을 먼저 통과시키는 것입니다. 기존 707명 모델을 유지했고 나이 커브·범주 가중치·계약 모델을 변경하지 않았습니다.

## 검증 목록

{table(pd.DataFrame(checks))}

재현 순서: research.py → transfer_weights.py → career.py → combine.py → finalize.py. 모든 새 코드와 산출물은 이 폴더 안에 있습니다. 모델 개선 완료 또는 배포 가능으로 보고하지 않습니다.
''')
required=['three_year_window_design.md','window_weight_alternatives.csv','playing_time_treatment_comparison.csv','short_career_handling.csv','remaining_career_estimation.md','remaining_career_by_age_and_level.csv','combination_form_comparison.csv','time_ordered_validation.csv','inversion_pairs_recheck.csv','okamoto_tatsumi_new_structure.csv','top30_age_composition.csv','window_career_deviations.csv','conclusion.md']
assert all((O/n).exists() and (O/n).stat().st_size for n in required)
with zipfile.ZipFile(O/'window_career_research_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
print(json.dumps({'required_files':len(required),'prior_files':len(integ),'changed':int((~integ.unchanged).sum()),'checks':checks},ensure_ascii=False,indent=2))

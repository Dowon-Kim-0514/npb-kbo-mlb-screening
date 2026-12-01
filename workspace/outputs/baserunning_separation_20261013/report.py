
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Evidence report and verification for independent screen/contract inputs."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;R=_config.ROOT;W=R/'outputs/window_career_research_20261009';C=R/'outputs/split_acquisition_contract_research_20261005';I=R/'outputs/inversion_test_redesign_20261011'
def read(n):return pd.read_csv(O/n)
def save(f,n):f.to_csv(O/n,index=False,float_format='%.12g')
def write(n,t):(O/n).write_text(t,encoding='utf-8')
def table(f):
    def fmt(x):
        if pd.isna(x):return 'NA'
        return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in f.itertuples(index=False,name=None))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
scores=read('all_subject_screen_scores.csv');ev=read('predictive_evaluation_by_variant.csv');defs=read('screen_variant_definitions.csv');wd=read('weight_derivation_comparison.csv');diag=read('inversion_diagnostics_by_variant.csv');cases=read('okamoto_tatsumi_by_variant.csv');top=read('top30_by_variant.csv');proof=read('input_independence_proof.csv');contract=read('contract_model_unchanged_check.csv');collapse=read('S3_collapse_check.csv')
primary=['S0','S1','S2','S3']
def apauc(p,n):
    y=np.r_[np.ones(len(p)),np.zeros(len(n))];s=np.r_[p,n];ranked=y[np.argsort(-s,kind='stable')]
    return np.array([np.sum(np.cumsum(ranked)/np.arange(1,len(y)+1)*ranked)/len(p),np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:]))])
rng=np.random.default_rng(20261013);uncertainty=[]
for (window,role),g in scores[scores.period.eq('evaluation')].groupby(['window','role']):
    base=g[g.variant.eq('S0')].set_index('key');pos=base[base.transfer].index;neg=base[~base.transfer].index
    bp=base.loc[pos,'score'].to_numpy();bn=base.loc[neg,'score'].to_numpy();base_metric=apauc(bp,bn)
    for variant in [x for x in g.variant.unique() if x!='S0']:
        f=g[g.variant.eq(variant)].set_index('key');p=f.loc[pos,'score'].to_numpy();n=f.loc[neg,'score'].to_numpy();values=[]
        for _ in range(1000):
            pi=rng.integers(len(pos),size=len(pos));ni=rng.integers(len(neg),size=len(neg))
            values.append(apauc(p[pi],n[ni])-apauc(bp[pi],bn[ni]))
        values=np.array(values);delta=apauc(p,n)-base_metric
        for j,metric in enumerate(['AP','AUC']):uncertainty.append(dict(window=window,variant=variant,role=role,n_transferred=len(pos),n_current_controls=len(neg),metric=metric,delta_vs_S0=delta[j],bootstrap95_lo=np.quantile(values[:,j],.025),bootstrap95_hi=np.quantile(values[:,j],.975),bootstrap_repetitions=1000))
unc=pd.DataFrame(uncertainty);save(unc,'paired_predictive_uncertainty.csv')
age=[]
for (window,variant),g in top.groupby(['window','variant']):
    age.append(dict(window=window,variant=variant,n=30,oldest_age=g.age.max(),age35plus=int(g.age.ge(35).sum()),under24=int(g.age.lt(24).sum()),trait_gate_or_other_flags=int((~g.sanity_flag.str.startswith('No predefined')).sum()),mean_age=g.age.mean()))
age=pd.DataFrame(age);save(age,'top30_age_composition.csv')
policy_selection=ev[ev.variant.isin(primary)&ev.period.eq('selection')&ev.role.eq('batting')].sort_values(['window','AP','variant'],ascending=[True,False,True]).groupby('window').head(1)
save(policy_selection,'selection_window_choice.csv')
family=pd.read_csv(C/'contract_family_vs_baseline.csv');family=family[family.family.isin(['input:acquisition_score','input:underlying_categories'])]
save(family,'stored_contract_input_alternative_comparison.csv')

dev=[]
for x in wd.itertuples():
    if x.kind=='S2_choice':dev.append(dict(decision='S2 remaining-category weights',window=x.window,option=x.option,metric='selection_AP',value=x.AP,n_transferred=x.n_transferred,choice=defs[(defs.window==x.window)&defs.variant.eq('S2')].derivation.iloc[0],reason='Weights from development only; proportional and full-effect options compared on selection, no evaluation tuning'))
    elif x.kind=='development_effect':dev.append(dict(decision='development separation',window=x.window,option=x.role+'_'+x.option,metric='Hedges_g',value=x.hedges_g,n_transferred=x.n_transferred,choice='Nonnegative g normalized; not a causal market price',reason='Bootstrap uncertainty retained; negative running effect maps to zero'))
    else:dev.append(dict(decision='S3 penalty coefficient',window=x.window,option=x.option,metric=str(x.period)+'_AP',value=x.AP,n_transferred=x.n_transferred,choice='S3 uses original marginal .25; derived penalty is sensitivity',reason='No newly hand-tuned slope; S3 is an explicit policy experiment, not validated'))
for x in ev[(ev.period=='evaluation')].itertuples():dev.append(dict(decision='screen adoption' if x.variant.startswith('S') else 'pitcher equivalent change',window=x.window,option=x.variant+'_'+x.role,metric='evaluation_AP',value=x.AP,n_transferred=x.n_transferred,choice='S0 behaviour retained; no window decision',reason='Evaluation displayed for all; small transfer samples and selection reversals do not establish improvement'))
for x in family.itertuples():dev.append(dict(decision='contract composite versus separate categories',window=x.evaluation,option=x.family,metric='stored_log_MAE',value=x.log_mae,n_transferred=x.n,choice='Frozen composite retained',reason='Existing independent-input experiment replayed; no new fit permitted'))
save(pd.DataFrame(dev),'baserunning_separation_deviations.csv')

checks=[]
def check(n,passed,detail):checks.append(dict(check=n,passed=bool(passed),detail=str(detail)))
actual=proof[proof.window!='negative_control'];negative=proof[proof.window=='negative_control']
check('screen changes preserve all contract snapshot bytes',actual.byte_identical.all(),f'{len(actual)} actual variants including pitcher sensitivities; historical62/candidates707 and category schema')
check('negative control detects shared input contamination',not negative.byte_identical.any(),'Hypothetical contract composite changed to three categories; no file mutation')
check('screen changes actually affect scores',actual[actual.variant.eq('S1')].screen_subject_scores_changed.gt(0).all(),actual[actual.variant.eq('S1')].screen_subject_scores_changed.to_list())
check('contract stored evaluation replay exact before after',contract.exact_replay_match.all(),len(contract))
check('contract replay agrees with published rounded metrics',contract.stored_rounding_match.all(),'Relative/absolute tolerance1e-9 for CSV rounding')
check('S3 does not collapse into S1',not collapse.collapsed_into_S1.any(),collapse.penalized.to_list())
check('707 candidates retained for every variant',scores[~scores.transfer].groupby(['window','variant']).key.nunique().eq(707).all(),'Twelve grids: eight primary and four pitcher-only sensitivities')
check('development alone used for learned effects',not wd.evaluation_used.any(),'Declared fit split development; selection chooses S2 form')
membership=scores[scores.variant.eq('S0')][['window','key','pid','period','role','transfer','end_year']].copy()
membership['used_in_effect_fit']=membership.period.eq('development')&membership.end_year.notna()
membership['used_in_S2_selection']=membership.period.eq('selection')&membership.role.eq('batting')
save(membership,'fitting_selection_identity_audit.csv')
for window,g in membership.groupby('window'):
    held=set(g.loc[g.period.eq('evaluation'),'pid'])
    fit=set(g.loc[g.used_in_effect_fit,'pid']);selection=set(g.loc[g.used_in_S2_selection,'pid'])
    check('evaluation identities absent from fit and selection '+window,not(held&fit or held&selection),f'fit overlap {len(held&fit)}, selection overlap {len(held&selection)}')
oldval=pd.read_csv(W/'time_ordered_validation.csv')
for window,alt in [('single','incumbent'),('three_year','three_year_only')]:
    for role in ['batting','pitching']:
        new=ev[(ev.window==window)&ev.variant.eq('S0')&ev.role.eq(role)&ev.period.eq('evaluation')].iloc[0]
        old=oldval[(oldval.alternative==alt)&oldval.role.eq(role)&oldval.period.eq('evaluation')].iloc[0]
        check('S0 predictive reproduction '+window+' '+role,abs(new.AP-old.AP)<1e-10 and abs(new.AUC-old.AUC)<1e-10,f'AP {new.AP}; n {new.n_transferred}')
previous=pd.read_csv(I/'inversion_rates_by_structure.csv')
for window,alt in [('single','incumbent'),('three_year','three_year_only')]:
    for x in diag[(diag.window==window)&diag.variant.eq('S0')].itertuples():
        y=previous[(previous.universe=='primary_universe')&(previous.alternative==alt)&(previous.criterion==x.criterion)&(previous.role==x.role)].iloc[0]
        check('S0 diagnostic reproduction '+window+' '+x.role+' '+x.criterion,x.inversions==y.inversions and x.universe_pairs==y.universe_pairs,f'{x.inversions}/{x.universe_pairs}')
before=json.loads((O/'integrity_before.json').read_text());changes=[]
for rel,h in before.items():
    p=R/rel;after=sha(p) if p.exists() else 'MISSING';changes.append(dict(path=rel,before_sha256=h,after_sha256=after,unchanged=h==after))
integ=pd.DataFrame(changes);save(integ,'integrity_verification.csv')
check('all prior files unchanged',integ.unchanged.all(),f'{len(integ)} prior files')
check('all substantive prior files unchanged',integ[~integ.path.str.endswith('/.DS_Store')].unchanged.all(),'Includes previous scores, contract results and local site source')
save(pd.DataFrame(checks),'validation_checks.csv')

primary_eval=ev[ev.variant.isin(primary)&ev.period.eq('evaluation')]
bat=primary_eval[primary_eval.role.eq('batting')];pit=ev[ev.variant.isin(['S0','P_empirical','P_no_IP'])&ev.role.eq('pitching')&ev.period.isin(['selection','evaluation'])]
invs=diag[diag.variant.isin(primary)].groupby(['window','variant','criterion'],as_index=False)[['universe_pairs','inversions']].sum();invs['rate']=invs.inversions/invs.universe_pairs
save(invs,'pooled_inversion_diagnostics.csv')
wide=invs.pivot(index=['window','variant'],columns='criterion',values='rate').reset_index()
write('screen_contract_separation.md',f'''# Screen and contract category input separation

Report date: 2026-10-13. All work is isolated to this folder. No site deployment, contract retraining, new contract prices, age-curve change, or window adoption.

## Implemented input boundary

The contract path now reads independent snapshots through input_adapters.py. Its loader accepts only the snapshot directory, never screen weights or a window configuration. Historical contract features (62 rows), candidate features (707 rows), and the separate-category schema are snapshotted independently. The selected existing contract feature set remains acquisition_raw, age, age_missing, role_pitcher, league_kbo and log_volume_model. The misleading old name acquisition_raw is preserved for model schema compatibility but the screen no longer controls it.

Each actual screen calculation is bracketed by contract-input byte reads. input_independence_proof.csv records before/after SHA-256 of length-framed bytes from all three input snapshots. The screen actually changes hundreds of subject scores. A negative control changes the historical contract composite in memory to omit the fourth category, and the test detects that difference. The negative control's False is expected evidence the check can fail. Original contract labels, predictions and data remain independently protected by whole-file hashes.

The separate-category contract alternative is examined in two ways without fitting: (a) a quarter-weight adapter reconstructs the selected composite numerically, maximum input error below 5e-12 due to CSV rounding, (b) the previously stored experiment allowing category inputs is compared below. Neither changes the contract model. Refitting a new learned category contract model would violate this task's no-retraining condition.

{table(family[['family','evaluation','n','log_mae','dollar_mae']])}

The stored held-out total-guarantee log MAE is .962419 for the composite input versus .974702 for separate categories, each with 21 held-out contracts. This is existing evidence, not a new fit and not proof of a causal baserunning→WAR→price pathway.

## Screen definitions

{table(defs[defs.variant.isin(primary)])}

S0 retains original 25% weights and exact stored screen scores after an input reconciliation. S1 excludes baserunning and uses one third each for contact, power and discipline. S2 learns nonnegative Hedges g weights from development transfers and development controls only, normalizes them, and compares full reweighting with proportionally distributing the remaining weight across the first three categories. Selection batting AP chooses between those two S2 forms; an exact tie prefers the proportional form. Effects are descriptive group separation, not estimated causal coefficients or market prices.

S3 uses the mean of the first three categories plus .25 × min(running z − seasonal league/role/group median, 0). The .25 slope is the existing marginal category coefficient retained as a declared policy assumption; it was not estimated to optimize an evaluation result. A second S3 sensitivity substitutes the development-derived running coefficient. The threshold is the observed season/group median and the penalty is applied before temporal aggregation. For a 3-year score, a player may have a penalty from one below-median season even if their overall running average is high.

{table(wd[wd.kind.eq('S2_choice')][['window','option','n_transferred','n_current_controls','AP','AUC','weights']])}

Single-season development running g is −.172941 (13 development transfers, 135 controls), so the nonnegative derived weight is zero. Selection chooses proportional first-three weights, making S2 identical to S1 in that structure. In the 3-year structure the selected S2 weights are .318402 contact, .351230 power, .265250 discipline and .065118 running. Confidence intervals for each development effect are in weight_derivation_comparison.csv; running does not have a well-established positive separation effect.

### Prior implementation issue and comparability

The previous split-model research.py reads the all_historical_76 separation file when constructing variables named effects_dev. Thus those earlier non-incumbent weights were not restricted to the development cohort. This study uses development-only identities and never estimates weights on selection or evaluation subjects. The earlier drop-running result .471 on five evaluation hitters also used rederived nonrunning weights, whereas requested S1 here is exactly proportional one-third weights. These are different alternatives. S0 results reproduce the stored baseline exactly.

Historical76 split remains source season≤2014 development, 2015–2019 selection, 2020+ evaluation. Candidate controls use the same saved target-ID hash partitions. One development pitcher has no qualifying window and remains a zero-score subject in predictive evaluation, as in the frozen inputs; that player is excluded from category-effect fitting. Development effects therefore use 32 available pitchers rather than all 33 development pitcher subjects. All 76 subjects remain in the predictive comparison.

The 3-year recency and PA/IP treatment, short-window reference shrinkage, trait scores, league factor, age curve and career reliability are unchanged. The contract inputs remain single-season frozen inputs regardless of screen window. Missing screen input behavior is inherited from S0, not silently retuned.

## S3 collapse check

{table(collapse)}

Primary S3 does not collapse. Single-season candidate hitters: 164/387 receive a raw penalty; 3-year candidate hitters: 334/387. Score changes can outnumber penalized players because their comparison-group percentile distribution also changes. In the coefficient sensitivity, the single-season derived running coefficient is zero, so that alternative does collapse to S1; it is reported rather than counted as a distinct success.

## Predictive evaluation decides adoption

{table(primary_eval[['window','variant','role','n_transferred','n_current_controls','AP','AUC']])}

Each batting evaluation row has 5 transferred hitters and 130 current controls. Each pitching evaluation row has 11 transferred pitchers and 110 current controls. Every changed primary batting variant scores below S0 on evaluation AP in both window structures. Selection rankings are separately saved in selection_window_choice.csv; the evaluation was not used to revise weights or thresholds. The primary S variants intentionally keep pitchers fixed, so their within-role pitcher metrics match S0 within each window.

Paired subject-bootstrap AP differences (1000 replicates, resampling transfers and controls separately):

{table(unc[unc.variant.isin(['S1','S2','S3'])&unc.role.eq('batting')&unc.metric.eq('AP')])}

These are uncertainty summaries conditional on the five observed transferred hitters, not a new independent validation sample. The same historical evaluation has been examined repeatedly across project rounds. Current candidates are right-censored controls, not known permanently unposted players; this classification task is a proxy for acquisition screening, not direct projected MLB contribution.

## Pitcher equivalent alternatives

{table(pit[['window','variant','period','n_transferred','n_current_controls','AP','AUC']])}

P_empirical learns K/BB/HR/IP weights from development separation. P_no_IP drops IP and weights K/BB/HR one third each. These four supplementary window×pitcher experiments are not mixed into the eight primary screen comparisons. Single-season selection prefers P_empirical over S0, but evaluation falls below S0 (11 evaluation transfers). P_no_IP improves the single-season evaluation (11 transfers), but lost selection (8 selection transfers). In the 3-year structure both alternatives lost selection against S0 (8 transfers). Choosing them retrospectively because evaluation improved would tune on the holdout. Pitcher category behavior is therefore retained.

## Consistency diagnostics only

{table(wide)}

X1 uses frozen latest OPS/FIP; X2 uses frozen 3-year OPS/FIP from the redesigned test for every model, keeping its denominator and criterion identical. X2 is time-aligned specifically to the 3-year structure; X1 is aligned to the single-season structure. X3 uses the variant's own raw composite and is partly circular when weights change. P1 uses the frozen 3-year K%−BB% criterion and only the 1,404 pitcher pairs. The first three rates use the frozen 3,550 pairs (2,146 hitters and 1,404 pitchers). X4 is omitted. These diagnostics do not establish predictive improvement and do not override the evaluation AP results.

## Named players and top30

{table(cases[cases.variant.isin(primary)][['window','variant','name','age','rank','score','raw','domestic']])}

Removing running can make Tatsumi's displayed position match practitioner expectations while reducing historical transfer AP. That is exactly why named-player plausibility is not the adoption test. Okamoto remains ahead in every variant.

{table(age[age.variant.isin(primary)])}

top30_by_variant.csv lists every name and source age, role, score, domestic percentile, traits and review flags. Flags include 35+ veterans, under24 prospects, short-window histories, an existing trait-gate failure, and latest OPS below .750. These flags are descriptive review aids, not new scoring filters or proof of posting availability. No new external health, service-time or posting-permission evidence was collected. No dollar or contract-term prediction is produced.

## Decision

The input separation is implemented and tested in this isolated module. **No changed screen weighting is adopted.** S0 remains the recommendation within each window; this does not decide which window to use. The predictive evidence does not support a change, and five evaluation transfers cannot settle a universal optimal running weight.

If the product owner nevertheless chooses to prioritize the practitioners' stated market profile, S1 would be a transparent policy option: zero running in acquisition screening, proportional one-third batting skills, contract composite unchanged. Its basis would be group-separation evidence, counterfactual ranking diagnostics and practitioner preference. It must be labeled POLICY, NOT VALIDATED PREDICTIVE IMPROVEMENT, with its lower evaluation AP shown. This report does not enact that policy.
''')
write('conclusion.md',f'''# 주루 입력 분리 결과

작성일: 2026-10-13.

**영입 화면과 계약 입력을 분리했지만, 주루 가중치 변경을 예측 개선으로 채택할 근거는 확인되지 않았습니다.** 기존 S0를 유지하는 것이 권고입니다. 3년 창 채택 여부도 이번에 결정하지 않았습니다.

## 타자 평가 결과

아래 모든 행은 평가 이적 타자 5명·현재 후보 대조군 130명입니다. AP와 AUC 모두 표본 수를 함께 표시했습니다.

{table(bat[['window','variant','n_transferred','n_current_controls','AP','AUC']])}

주루 제외 S1, 개발 표본으로 추정한 S2, 비대칭 S3 모두 각 기간 구조의 S0보다 평가 AP가 낮았습니다. 작은 표본이라 주루의 최적 가중치를 확정할 수는 없지만, 이를 개선이라고 부를 수는 없습니다. 주루 제외가 오카모토·타츠미의 순서를 더 그럴듯하게 만든다는 점과 예측 결과를 혼동하지 않았습니다.

## 실제 구현과 확인

- 계약 입력은 영입 화면 가중치를 받지 않는 독립된 읽기 경로를 사용합니다. 학습·평가용 62명과 후보 707명 입력, 범주별 별도 스키마의 바이트를 화면 계산 전후 비교했습니다. 모든 실제 변형에서 동일했고, 의도적으로 공유 입력을 바꾼 대조 실험은 차이를 탐지했습니다.
- S2 단일 시즌은 주루 0%, 나머지 각각 33.33%로 S1과 동일해졌습니다. 3년 창은 컨택 31.84%·파워 35.12%·선구안 26.52%·주루 6.51%입니다. 개발 구간만으로 추정하고 선택 구간에서 두 재가중 방식을 비교했습니다.
- S3는 S1로 붕괴하지 않았습니다. 후보 타자 387명 중 단일 시즌 164명, 3년 창 334명에게 종합 원점수 감점이 생겼습니다. 별도 민감도 실험의 주루 계수 0인 경우에는 S1과 같아졌다는 사실도 남겼습니다.
- 투수는 K/BB/HR/IP의 개발 자료 기반 가중치와 IP 제외안을 추가 비교했습니다. 선택·평가 결과가 안정적으로 일치하지 않아 현재 처리를 유지했습니다. 평가 표본은 투수 11명입니다.

계약 검증은 저장된 실제 계약값과 예측값으로 평가식을 다시 실행한 것입니다. 새 모델 학습이나 후보 가격 생성은 하지 않았습니다. 2018년 이후 평가 계약 21건의 log MAE는 전후 **0.962419**로 같았고, 달러 MAE·중앙 절대오차·RMSE도 전후 동일했습니다. CSV에 저장된 기존 표시값과 재계산값의 아주 작은 반올림 차이는 별도로 확인했습니다.

## 선수와 상위 구성

{table(cases[cases.variant.isin(primary)][['window','variant','name','rank','score']])}

{table(age[age.variant.isin(primary)])}

모든 상위30 명단은 top30_by_variant.csv에 있으며, 자동 영입 권고가 아닙니다. 특질 기준 미달·짧은 경력·나이 등 검토 플래그를 보존했고 포스팅 가능성이나 건강 상태를 새로 검증한 것은 아닙니다.

## 진단과 예측을 분리한 결론

3,550쌍의 X1·X2·X3와 투수 P1을 모두 계산했습니다. X3는 바뀐 종합점수로 우위를 정의하므로 부분적으로 순환적입니다. 어떤 안이 역전률을 낮춰도 예측 개선의 증거로 삼지 않았습니다.

향후 실무자의 목적을 우선해 주루 제외를 선택한다면, 그것은 **정책 선택**입니다. 근거는 집단 구분 효과, 주루의 순위 기여, 실무자 기준이며 ‘검증된 예측 개선’이라는 근거는 아닙니다. 현재 산출물에는 그 정책을 적용하지 않았습니다.

이전 연구의 개발용 가중치 변수가 전체 이적 표본의 효과크기를 읽던 문제도 발견했습니다. 이번에는 개발 표본만 사용했습니다. 이전 .471 결과는 다른 비주루 재가중치였으므로 이번 정확히 1/3씩인 S1과 동일한 실험으로 취급하지 않았습니다.

## 검증 상태

{table(pd.DataFrame(checks))}

기존 {len(integ):,}개 파일의 변경/누락은 {int((~integ.unchanged).sum())}개입니다. 사이트 소스, 기존 결과, 계약 모델 자료를 보존했으며 배포하지 않았습니다. 검증은 로컬 파일에 대한 것입니다. 모든 검사 통과 여부: {all(x['passed'] for x in checks)}. 실패가 있으면 이 작업을 전체 완료로 해석하면 안 됩니다.

screen_contract_separation.md에 모든 대안·표본 수·불확실성·원인 설명을, baserunning_separation_deviations.csv에 선택 근거를 기록했습니다. research.py와 report.py로 재현할 수 있습니다. 아키텍처 분리의 검증과 통계적 모델 개선의 검증은 별개이며, 후자는 통과하지 않았습니다.
''')
required=['screen_contract_separation.md','input_independence_proof.csv','screen_variant_definitions.csv','weight_derivation_comparison.csv','predictive_evaluation_by_variant.csv','inversion_diagnostics_by_variant.csv','okamoto_tatsumi_by_variant.csv','top30_by_variant.csv','contract_model_unchanged_check.csv','baserunning_separation_deviations.csv','conclusion.md']
assert all((O/n).exists() and (O/n).stat().st_size for n in required)
with zipfile.ZipFile(O/'baserunning_separation_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
print(json.dumps({'required_files':len(required),'all_checks_passed':all(x['passed'] for x in checks),'failed':[x for x in checks if not x['passed']],'prior_files':len(integ),'changes':int((~integ.unchanged).sum())},indent=2))

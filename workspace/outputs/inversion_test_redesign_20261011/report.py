
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Summarize the frozen-score measurement and verify preservation."""
from pathlib import Path
import hashlib,json,zipfile,os
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;R=_config.ROOT;S=R/'outputs/window_career_research_20261009'
def read(n):return pd.read_csv(O/n)
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
def write(n,t):(O/n).write_text(t,encoding='utf-8')
def table(f):
    def fmt(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(float,np.floating)):return f'{v:.6g}'
        return str(v).replace('|','/')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in f.itertuples(index=False,name=None))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
u=read('pair_universe.csv');rates=read('inversion_rates_by_structure.csv');criteria=read('inversion_by_criterion.csv');dec=read('component_decomposition.csv');freq=read('decisive_component_frequency.csv');sub=read('original_83_subset_recheck.csv');audit=read('input_provenance_audit.csv')
shortnames={'incumbent':'Incumbent','three_year_only':'Three-year','domestic_percentile__expected_season_multiplier':'Domestic × seasons','domestic_percentile__survival_age_term_sum':'Domestic age sum','domestic_percentile__alongside_relative_curve':'Domestic relative curve','legacy_projected_WAR_percentile__expected_season_multiplier':'Legacy WAR × seasons','legacy_projected_WAR_percentile__survival_age_term_sum':'Legacy WAR age sum','legacy_projected_WAR_percentile__alongside_relative_curve':'Legacy WAR relative curve'}
def shorten(f):return f.assign(alternative=f.alternative.replace(shortnames)) if 'alternative' in f else f
primary=rates[rates.universe.eq('primary_universe')]
pooled=primary.groupby(['alternative','criterion'],as_index=False)[['universe_pairs','scorable_pairs','older_better_pairs','inversions','missing_pairs']].sum()
pooled['inversion_rate_universe']=pooled.inversions/pooled.universe_pairs
pooled['inversion_rate_among_better']=pooled.inversions/pooled.older_better_pairs
pooled['worst_case_rate_with_missing']=(pooled.inversions+pooled.missing_pairs)/pooled.universe_pairs
pooled['structure_rank_for_criterion']=pooled.groupby('criterion').inversion_rate_universe.rank(method='min')
save(pooled,'pooled_inversion_rates.csv')
ratewide=shorten(pooled[pooled.criterion.str.startswith('X')]).pivot(index='alternative',columns='criterion',values='inversion_rate_universe').reset_index()
oldsummary=sub.groupby('alternative',as_index=False).agg(named_pairs=('pair_id','size'),reintroduced=('reintroduced','sum'),resolved=('resolved_now','sum'),reproduced=('reproduces_previous','sum'))
oldsummary['legacy_rank_by_reintroduced']=oldsummary.reintroduced.rank(method='min')
ordering=pooled.merge(oldsummary[['alternative','legacy_rank_by_reintroduced','reintroduced']],on='alternative')
save(ordering,'structure_order_comparison.csv')
univ=[]
for field in ['primary_universe','age1_universe','equal_evidence_universe','role_only_universe']:
    f=u[u[field]];univ.append(dict(definition=field,pairs=len(f),batting=int(f.role.eq('batting').sum()),pitching=int(f.role.eq('pitching').sum()),unique_players=len(set(f.older_id)|set(f.younger_id))))
univ=pd.DataFrame(univ);save(univ,'universe_comparison.csv')

# Direct adjudication table: one row per flagged pair and criterion, retaining overlap.
flags=criteria[criteria.primary_universe & criteria.inversion]
resolution=dec.drop_duplicates(['alternative','criterion','pair_id'])[['alternative','criterion','pair_id','single_decisive_direct_terms','decisive_categories','minimal_joint_sets']]
flaglist=flags.merge(resolution,on=['alternative','criterion','pair_id'],validate='one_to_one')
save(flaglist,'flagged_pairs_with_decisive_components.csv')
br=dec[(dec.component=='baserunning') & dec.role.eq('batting')].copy()
br['only_decisive_category']=br.decisive_categories.eq('baserunning') & br.decisive
brsum=br.groupby(['alternative','criterion'],as_index=False).agg(flagged_pairs=('pair_id','size'),baserunning_decisive=('decisive','sum'),robust_all_three=('robust_decisive_all_three','sum'),baserunning_only_category=('only_decisive_category','sum'))
save(brsum,'baserunning_decisiveness.csv')
mainbr=shorten(brsum[brsum.criterion.eq('X2_window_OPS_FIP')])
claims=read('legacy_mismatch_reproduction.csv')
deviations=[]
for x in pooled.itertuples():deviations.append(dict(decision='external_internal_and_pitcher_criterion',option=x.criterion,structure=x.alternative,metric='inversion_rate_universe',value=x.inversion_rate_universe,n=x.universe_pairs,choice='X1 and X2 external diagnostics; X3 X4 internal diagnostics; P1 pitcher sensitivity',reason='No criterion measures all acquisition value; no aggregate inversion-rate acceptance gate'))
for x in rates[rates.criterion.eq('X2_window_OPS_FIP')].itertuples():deviations.append(dict(decision='age_gap_group_evidence',option=x.universe,structure=x.alternative,metric=x.role+'_rate',value=x.inversion_rate_universe,n=x.universe_pairs,choice='Primary retains age1or2 same BAT/SP/RP group and both full evidence',reason='Pre-score transparent universe; other universes reported, not selected for best rank'))
for x in read('threshold_comparison.csv').itertuples():deviations.append(dict(decision='magnitude',option=x.policy,structure=x.alternative,metric=x.criterion+'_'+x.role,value=x.performance_gap_weighted_rate if x.policy=='positive_gap_weighted' else x.rate_universe,n=x.universe_pairs,choice='Positive-gap flag plus gap-weighted and normalized rank severity; old cutoff sensitivity only',reason='No validated minimum clinically/practically important gap; no new pass threshold'))
for x in oldsummary.itertuples():deviations.append(dict(decision='universe_or_named_pair_gate',option='original83',structure=x.alternative,metric='reintroduced_fraction_of81',value=x.reintroduced/81,n=81,choice='Named subset for continuity only',reason='Pairs selected from old score failures; cannot be a model gate'))
for x in brsum.itertuples():
    for label,value in [('midpoint',x.baserunning_decisive),('both_endpoints_and_midpoint',x.robust_all_three)]:deviations.append(dict(decision='equalization_reference',option=label,structure=x.alternative,metric=x.criterion+'_baserunning_decisive_fraction',value=value/x.flagged_pairs,n=x.flagged_pairs,choice='Midpoint primary with endpoint robustness',reason='Counterfactual result can depend on common value; report sensitivity'))
save(pd.DataFrame(deviations),'inversion_test_deviations.csv')

write('inversion_test_redesign.md',f'''# 역전 검사 재설계

작성일: 2026-10-12. 모델 점수·가중치·커브·순위는 저장된 값을 그대로 사용했습니다. 이번 작업은 측정만 변경합니다.

## 1. 점수보다 먼저 고정한 비교 모집단

707명 원본 메타데이터에서 같은 리그·역할, 나이 차이 1–2세의 방향 있는 쌍 15,722개를 생성했습니다. older는 항상 더 나이가 많은 선수입니다. 주 분석은 같은 비교 집단(BAT/SP/RP), 양쪽 기존 evidence_reliability=1인 쌍입니다. 연령 24–34세 제한과 성적 우위 조건, 기존 역전 여부를 모집단 조건에서 제거했습니다. 나이가 없는 4명은 나이차를 정의할 수 없어 제외됩니다. unknown group도 주 분석에서 제외합니다.

{table(univ)}

주 분석 모집단은 **3,550쌍**으로 모든 구조와 네 기준에 동일합니다. pair_universe.csv는 넓은 15,722쌍 목록과 네 가지 모집단 소속 플래그를 저장하며 primary_universe=True가 주 분석입니다. universe_frozen.json에 점수 파일을 읽기 전에 저장한 모집단 해시가 있습니다. 기존 신뢰도 1 조건은 경력 충분한 선수끼리 비교하기 위해 유지한 것으로, 리그 전체의 무편향 추정치라는 뜻은 아닙니다. 같은 신뢰도 값이면 충분하다는 대안과 투수 SP/RP 구분을 풀어주는 대안도 계산했습니다.

## 2. 네 기준

- X1: source_ops 또는 source_fip, 2025 단일 시즌. OPS가 높거나 FIP가 낮으면 우위입니다.
- X2: 기존 연구 파일의 3년 PA/IP 가중 OPS/FIP. 8개 구조 모두 동일한 외부 기준을 사용합니다. 가중 OPS는 시즌별 OPS의 평균이며 pooled OBP+SLG를 다시 계산한 값이 아닙니다.
- X3: 각 구조가 실제 입력으로 사용한 범주 종합 원점수(raw). incumbent는 단일 시즌, 나머지는 기존 3년 창의 값입니다.
- X4: 각 구조의 domestic percentile. 비교 집단과 기간의 입력을 반영한 화면상 국내 점수입니다.

차이가 양수이고 older의 저장된 최종 점수가 더 낮을 때 역전으로 기록합니다. 점수 동률은 엄밀한 역전으로 세지 않습니다. 1e-9는 부동소수점 비교 오차 방지용이며 실질 차이 문턱이 아닙니다. 주 지표 분모는 3,550쌍이고, 추가로 해당 기준에서 older가 우위인 쌍만을 분모로 한 조건부 비율도 저장합니다. X3/X4의 우위 집합은 구조마다 다르므로 그 비율을 독립적인 모델 품질 점수로 쓰면 안 됩니다. 이번 같은 비교 집단에서는 raw에서 percentile로의 변환이 단조적이어서 X3/X4의 역전 개수가 동일하게 나왔습니다. 이는 독립적인 두 검증이 같은 결론을 냈다는 의미가 아닙니다.

투수 대안 P1은 3년 가중 K%−BB%입니다. FIP가 측정하는 홈런 허용 효과는 빠지고 탈삼진·볼넷 제어에 집중합니다. 어느 것이 MLB 영입 가치를 더 잘 측정하는지 이번 자료만으로 결정하지 못해 FIP와 나란히 표시합니다. P1은 투수 1,404쌍만의 비율입니다.

{table(ratewide)}

6개 커리어 조합안은 3쌍의 점수가 계산 불가능합니다. 해당 쌍을 조용히 분모에서 빼지 않았습니다. 위 비율은 확인된 역전 수/고정 모집단 수이며 결측 3쌍이 모두 역전일 때의 상한도 pooled_inversion_rates.csv에 기록했습니다. 기존/3년 창에는 결측 쌍이 없습니다.

## 3. 원인 분해와 주루

저장된 점수와 순위를 평가합니다. 원인 분해에 한해서 각 쌍의 항 하나를 공통값으로 맞춘 가상 점수를 계산합니다. 기본 공통값은 두 선수 값의 중간값이며, older 값과 younger 값으로 각각 맞춘 결과도 저장합니다. 어느 경우에도 실제 점수 파일을 갱신하지 않습니다.

최종식의 직접 항은 domestic, trait, 현재 age_factor, reliability, 그리고 커리어 조합 multiplier입니다. 리그는 같은 리그 쌍이므로 동일합니다. incumbent 점수에는 저장 파일의 trait 열이 아니라 **old_trait**가 실제 사용됐음을 확인했습니다. 그 열을 사용하면 기존 점수 재현 오차는 약 1.16e-10입니다. 이를 무시하면 최대 약 13.79점의 잘못된 분해가 생깁니다.

raw는 고정된 원래 비교 집단 누적분포를 통해 domestic percentile로 변환합니다. raw를 같게 하는 것과 percentile을 중간값으로 같게 하는 것은 동일하지 않을 수 있습니다. 주루·컨택·파워·선구안은 각각 25% 종합항의 해당 범주만 같게 하고 원래 누적분포를 적용합니다. 특질과 커리어 예측은 고정하므로 이 검사는 그 범주가 **종합점수 경로를 통해** 미치는 영향입니다. 특질까지 다시 계산하는 전체 개입 효과가 아닙니다.

OPS/FIP는 이 점수식에 직접 들어가지 않습니다. 따라서 OPS/FIP를 같게 했다고 종합 범주가 자동으로 어떻게 변하는지는 식별할 수 없습니다. window_metric 개입 값은 미산출로 표시하고 두 선수의 실제 지표 차이를 제공합니다. 임의로 OPS를 점수로 바꾸지 않았습니다.

‘decisive’는 한 항의 차이를 제거하면 older의 점수 열세가 해소된다는 뜻입니다. 여러 항이 각각 decisive일 수 있어 합계가 역전 수를 초과할 수 있습니다. 어느 한 직접 항만으로 해소되지 않으면 최소 공동 개입 집합도 기록했습니다. 이는 조건부 산술 민감도이지 실제 야구 인과효과가 아닙니다. 커리어 조합에서 현재 age_factor 개입은 미래 커리어 multiplier를 고정하므로 전체 연령 효과를 제거한 것이 아닙니다.

X2 타자 역전에서의 주루 결과:

{table(mainbr)}

3년 창에서 주루를 같게 하면 **226쌍 중 146쌍(64.60%)**의 점수 열세가 해소됩니다. 기존 구조는 **245쌍 중 92쌍(37.55%)**입니다. ‘주루만 유일한 원인’과는 다르며, baserunning_only_category는 다른 세 범주 하나씩의 개입으로는 해소되지 않은 경우만 셉니다. 직접 점수 항과 범주 항은 중첩되는 경로입니다. 신뢰도 기여 0은 주 모집단에서 양쪽 1로 맞췄기 때문에 생기는 설계 결과입니다.

## 4. 크기와 문턱

모든 플래그에 성적 차이, 실제 점수 차이, 실제 순위 차이를 보존했습니다. 구조별 점수 단위가 다르므로 0–100 정도인 기존 화면 점수와 여러 시즌을 더한 지수의 점수 차이를 직접 비교하지 않습니다. 비교 가능한 심각도는 순위 열세/706이며, 이를 양의 성적 차이로 가중한 값도 저장했습니다. 성적 차이 가중률은 Σ(양의 성적 차이×역전)/Σ(양의 성적 차이)입니다. 타자와 투수 단위가 다르므로 이 가중률은 역할별로 계산합니다.

세 방법을 나란히 비교합니다: 모든 양의 차이, 연속 성적 차이 가중, 기존 .100 OPS/.75 FIP 문턱. 연속 가중은 개수를 바꾸지 않지만 큰 성적 차이의 비중을 높이고, 기존 문턱은 개수를 줄입니다. 새로 ‘몇 점 이상이면 실패’ 같은 문턱을 만들지 않았습니다. 기존 문턱도 검증된 실무 손실 기준이 아니므로 민감도 분석일 뿐입니다. magnitude_distributions.csv에는 최소·사분위수·중앙값·90백분위·최대를 저장했습니다.

## 5. 기존 숫자 재현

{table(shorten(oldsummary))}

83쌍은 모두 새 주 모집단에 포함됩니다. 저장된 이전 결과 83×8=664개를 전부 재현했습니다. ‘재발 19쌍’이라는 수치 자체는 맞지만 신규 구조의 합격 기준이 될 수 없습니다.

{table(claims)}

첨부문이 제시한 23/54와 28/54는 현재 동결 파일에서 재현되지 않았습니다. 신규 54쌍에서 시간 정렬 후 older가 더 낮은 것은 18쌍이며, 시간 정렬 지표는 우위지만 raw가 열위인 것은 30쌍입니다. 재발 19쌍 중 raw 열위 16쌍은 재현됩니다. 신규 54쌍의 저장된 older_window_metric/younger_window_metric 열에서도 18쌍을 직접 확인했습니다. 숫자를 맞추기 위해 정의나 데이터 버전을 바꾸지 않았습니다.

## 6. 해석

기존 named-subset 검사에서는 incumbent가 재발 0쌍이고 3년 창이 19쌍이어서 3년 창이 나빠 보였습니다. 고정 모집단의 X2에서는 incumbent 443/3550=12.48%, 3년 창 364/3550=10.25%로 순서가 바뀝니다. X1에서는 325/3550=9.15%에서 497/3550=14.00%로 나빠집니다. X3/X4에서는 125쌍에서 115쌍으로 줄지만 내부 정합성 지표라는 한계가 있습니다. 따라서 ‘무조건 악화’라는 이전 결론은 철회해야 하지만 ‘모든 기준에서 개선’으로 바꿔 말해서도 안 됩니다.

시간순 평가 타자 AP .624→.630(5명), 투수 .709→.665(11명)의 결과는 그대로입니다. 이 검사는 예측 정확도 검사가 아니며 투수 성능 하락이나 커리어 추정의 미해결 문제를 뒤집지 않습니다.
''')

write('recommended_test_definition.md','''# 앞으로 사용할 검사 정의

작성일: 2026-10-12.

권고는 단일 역전률에 대한 자동 합격·불합격 문턱을 두지 않는 것입니다. 비순환적이고, 가중치·기간·예측 목표가 바뀌어도 공정하며, 좋은 모델은 통과하고 나쁜 모델은 탈락시키는 하나의 OPS/FIP 순위 규칙을 현재 자료로 정당화할 수 없습니다.

외부 기준 X1 최신 시즌과 X2 사전 고정 다년 성적을 병렬 보고합니다. 다음 모델 비교에서도 실험 결과를 보기 전에 스냅샷·기간·비교 집단·선수 쌍·분모·결측 처리·지표 방향을 고정해야 합니다. 현재 X2는 이번 3년 창과 맞춘 기준이므로 미래의 다른 기간을 평가할 때 자동으로 객관적인 정답이 되지 않습니다. 기준 기간을 바꾸는 경우 과거 버전의 결과와 함께 새 버전을 공개해야 합니다. 가중치를 새 모델에 맞춰 매번 바꾸면 다시 기준 편향이 생깁니다.

주 모집단은 같은 리그와 BAT/SP/RP 비교 집단, 나이 차이 1–2년, 양쪽 기존 신뢰도 1입니다. 1년 차이만, 같은 신뢰도 값의 모든 선수, SP/RP 구분을 푼 대안도 함께 보고합니다. 이 선택은 결과에 맞춰 최적화한 것이 아니라 원래 실무 질문을 단순하게 유지한 것입니다. 신뢰도 부족 선수에 관한 결론은 이 주 모집단에서 낼 수 없습니다.

각 외부 기준에 대해 (a) 고정 전체 쌍 중 역전률, (b) older가 더 좋은 쌍 중 역전률, (c) 성적 차이 가중 역전률, (d) 정규화한 순위 열세, (e) 결측의 하한·상한을 표시합니다. OPS .100과 FIP .75 기준은 과거와의 비교용으로만 보존합니다. 몇 쌍 감소를 의미 있는 개선으로 볼지는 외부 의사결정 손실 또는 충분한 검증 표본으로 정해야 합니다. 쌍들이 같은 선수를 공유하므로 3,550쌍을 독립 표본처럼 취급한 유의성 검정은 하지 않습니다.

X3 종합 원점수와 X4 국내 백분위는 내부 진단입니다. 더 높은 raw가 낮은 최종 점수가 되는 것은 나이·특질·잔존 커리어 차이 때문에 정상일 수도 있습니다. 이 플래그만으로 구현 버그라고 부르지 않습니다. 각 항의 중간값 및 양 끝값 동일화로 어느 경로가 순서를 바꿨는지 설명합니다. 주루 검사에서는 종합 경로만 바꾸고 특질을 고정했다는 조건을 반드시 붙입니다.

자동 차단할 수 있는 것은 검증 가능한 구현 불변식 위반입니다. 예를 들어 비교 가능한 모든 점수 입력이 같으면 같은 점수가 나와야 하며, 다른 입력을 고정하고 명시적으로 증가 방향인 항을 높였을 때 점수가 내려가면 안 됩니다. 이는 코딩 오류에 대한 검사로 유용하지만 예측력의 비순환적 증거가 아닙니다. 이번 작업은 모델별 그런 테스트를 재학습하거나 배포하는 작업이 아닙니다.

모델 채택 여부는 역할별 시간순 외부 평가와 불확실성, 실제 영입 가능성 및 목표 적합성으로 결정해야 합니다. 이번 역전 측정은 그 평가를 보완하는 진단이며 자동 채택 gate가 아닙니다. 83쌍과 오카모토·타츠미는 지속적인 설명 사례로 유지하되 전체 모집단을 대신하지 않습니다. 커리어 조합은 별도의 시간 분할·생존/출장 정의·아시아→MLB 생산성 연결 검증을 통과해야 합니다.
''')

# Independent checks of recorded outputs and before/after source preservation.
checks=[]
def check(n,ok,detail):checks.append(dict(check=n,passed=bool(ok),detail=str(detail)))
check('universe frozen file hash',sha(O/'pair_universe.csv')==json.loads((O/'universe_frozen.json').read_text())['file_sha256'],'No scores used to select pairs')
check('eight structures',criteria.alternative.nunique()==8,criteria.alternative.nunique())
check('same primary pair IDs every X criterion structure',all(set(g.pair_id)==set(u.loc[u.primary_universe,'pair_id']) for _,g in criteria[criteria.primary_universe & criteria.criterion.str.startswith('X')].groupby(['alternative','criterion'])),3550)
check('X1 X2 gaps unchanged across structures',criteria[criteria.criterion.isin(['X1_latest_OPS_FIP','X2_window_OPS_FIP'])].groupby(['pair_id','criterion']).performance_gap.nunique().max()==1,'Fixed external criteria')
check('every primary flag has decomposition',len(resolution)==len(flags),f'{len(flags)} flag records')
check('all original83 results reproduced',sub.reproduces_previous.all() and len(sub)==664,len(sub))
check('source raw values reconcile',audit.raw_residual.abs().max()<1e-8,audit.raw_residual.abs().max())
check('batting category means reconcile',audit.cat_mean_residual.abs().max()<1e-8,audit.cat_mean_residual.abs().max())
check('stored scores reproduced for counterfactual audit',audit.score_residual.abs().max()<1e-8,audit.score_residual.abs().max())
stored=pd.read_csv(S/'candidate_joint_alternatives_707.csv')
curve=pd.read_csv(R/'outputs/aging_curve_research_20261002/age_coefficient_old_vs_new.csv').set_index(['role','age']).new_coefficient
independent=[]
audit_index=audit.set_index(['alternative','key'])
for x in stored[stored.alternative.str.contains('__')].itertuples():
    probability=np.array([1.,x.P_year1,x.P_year2,x.P_year3])
    coefficients=np.array([curve.get((x.role,x.age+t),np.nan) for t in range(4)])
    expected=float(probability.sum()) if x.alternative.endswith('expected_season_multiplier') else float(np.sum(probability*coefficients)/x.age_factor)
    observed=audit_index.loc[(x.alternative,x.key),'career_multiplier']
    independent.append(dict(alternative=x.alternative,key=x.key,multiplier_from_frozen_probabilities_and_curve=expected,multiplier_from_stored_score=observed,residual=expected-observed))
independent=pd.DataFrame(independent);save(independent,'career_multiplier_independent_audit.csv')
check('career multiplier independently matches frozen probabilities curve',independent.residual.abs().max()<1e-8,independent.residual.abs().max())
check('baserunning CF all primary batting flags available',dec[(dec.role=='batting')&(dec.component=='baserunning')].counterfactual_gap.notna().all(),'Actual composite and original reference CDF')
check('no claims of career scores for missing pairs',int(primary.missing_pairs.sum())==int(primary[primary.alternative.str.contains('__')].missing_pairs.sum()),'Missing-score counts explicitly shown')
before=json.loads((O/'integrity_before.json').read_text());integ=[]
for rel,h in before.items():
    p=R/rel;after=sha(p) if p.exists() else 'MISSING'
    integ.append(dict(path=rel,before_sha256=h,after_sha256=after,unchanged=h==after))
integ=pd.DataFrame(integ);save(integ,'integrity_verification.csv')
substantive=integ[~integ.path.str.endswith('/.DS_Store')]
check('all prior files byte identical',integ.unchanged.all(),f'{len(integ)} files; mismatches {int((~integ.unchanged).sum())}')
check('all prior substantive files byte identical',substantive.unchanged.all(),len(substantive))
save(pd.DataFrame(checks),'validation_checks.csv')
time=pd.read_csv(S/'time_ordered_validation.csv');time=time[time.alternative.isin(['incumbent','three_year_only'])&time.period.eq('evaluation')]
cf=shorten(freq[(freq.alternative.isin(['incumbent','three_year_only']))&freq.criterion.eq('X2_window_OPS_FIP')&freq.role.eq('batting')])
mag=read('threshold_comparison.csv');mag=mag[mag.alternative.isin(['incumbent','three_year_only'])&mag.criterion.eq('X2_window_OPS_FIP')]
status='주 분석의 요청된 산출과 검증을 수행했습니다. 모델 채택·배포는 하지 않았습니다.' if all(x['passed'] for x in checks) else '검증 실패 항목이 있어 전체 완료로 보고하지 않습니다. 아래 검증 표에 실패 이유를 명시했습니다.'
write('conclusion.md',f'''# 역전 검사 재설계 결과

작성일: 2026-10-12. {status}

**기존 83쌍 재발 수만으로 3년 창을 탈락시킨 해석은 공정하지 않았습니다.** 기간을 맞춘 외부 기준에서는 3년 창의 역전률이 더 낮습니다. 다만 최신 시즌 기준에서는 더 높고, 예측 성능 검증은 별도입니다.

## 고정 모집단과 네 기준

707명에서 점수와 무관하게 주 비교 모집단 **3,550쌍(타자 2,146 / 투수 1,404)**을 먼저 고정했습니다. 같은 리그·BAT/SP/RP 집단, 나이 차이 1–2세, 양쪽 경력 신뢰도 1입니다. 이전 83쌍도 전부 이 안에 포함됩니다.

{table(ratewide)}

비율은 소수 표기입니다. 예를 들어 .102535는 10.2535%입니다. X2에서 incumbent는 443쌍/3,550=12.48%, 3년 창은 364쌍/3,550=10.25%입니다. 반대로 X1에서는 9.15%에서 14.00%로 증가합니다. 내부 X3/X4는 3.52%에서 3.24%로 감소합니다. 옛 검사의 재발 수 기준 순위와 새 X2 기준 구조 순서는 달라집니다. 3년 창은 X2에서 8개 구조 중 가장 낮은 역전률을 보였습니다. 동일한 수학식을 다른 형태로 표현한 커리어 조합 둘은 동일한 결과가 나오는 것이 정상입니다.

구조별 비교와 누락 가능성 상한은 pooled_inversion_rates.csv, 역할별·모집단별 결과는 inversion_rates_by_structure.csv에 있습니다. 커리어 조합의 미산출 3쌍을 제외해 성능이 좋아 보이게 만들지 않았습니다.

## 주루의 영향

{table(mainbr)}

3년 창의 X2 타자 역전 226쌍 중 146쌍(64.6%)은 주루 범주만 두 선수에게 같은 값으로 맞추면 열세가 해소됐습니다. 따라서 주루가 OPS 기준과 종합점수 간 불일치에 크게 관여한다는 근거는 있습니다. 그렇다고 가중치를 바꿔야 한다는 예측 검증까지 된 것은 아닙니다. ‘주루가 유일한 원인’인지와 공통값 선택에 무관하게 해소되는지도 위 표와 상세 파일에서 구분했습니다.

타자 X2 플래그의 항별 결과:

{table(cf[['alternative','component','flagged_pairs','counterfactual_available','decisive_pairs','robust_decisive_pairs']])}

점수 분해에서는 incumbent의 실제 특질 입력인 old_trait를 사용했습니다. 단순히 trait 열을 읽으면 잘못된 원인 분석이 됩니다. 원점수·백분위·특질·나이·신뢰도·커리어 조합항과 범주별 개입을 모두 기록했습니다. OPS/FIP 자체는 직접 점수 항이 아니어서 그 값을 동일화한 인과효과는 식별 불가로 표시했습니다.

## 크기 기준을 바꾸면

{table(shorten(mag[['alternative','role','policy','inversions','rate_universe','performance_gap_weighted_rate','mean_normalized_rank_deficit']]))}

단순 개수와 성적 차이 가중률, 기존 .100 OPS/.75 FIP 문턱은 다른 질문을 측정합니다. 특정 모델을 통과시키는 새 임계값은 정하지 않았습니다. 전체 크기 분포와 모든 쌍의 점수 차이·순위 차이도 저장했습니다.

## 과거 결과와의 연결

{table(shorten(oldsummary))}

이전 83쌍×8개 구조의 664개 판정이 모두 재현됐습니다. 다만 첨부문 숫자 23/54와 28/54는 현재 저장 파일에서 각각 18/54와 30/54로 나타났습니다. 16/19는 일치했습니다. 이 불일치를 숨기거나 수치를 맞추지 않았으며 legacy_mismatch_reproduction.csv에 재현값을 남겼습니다.

## 무엇을 결정할 수 있는가

이 검사는 어떤 성적 기준·기간·점수 경로에서 순서가 어긋나는지 설명할 수 있습니다. 모델의 MLB 예측 정확도나 실제 영입 가치가 개선됐는지는 결정하지 못합니다. 단일 비순환적 역전 정의가 그 모든 역할을 수행하지 못하므로 **X1/X2 외부 진단과 X3/X4 내부 진단을 병렬 보고하고, 역전률을 자동 채택 gate로 쓰지 않는 것**을 권고합니다. 원래 83쌍은 named subset으로만 유지합니다.

{table(shorten(time[['alternative','role','n_transferred','AP','AUC']]))}

타자 평가 5명에서 AP .624→.630, 더 큰 투수 평가 11명에서 .709→.665라는 결과는 바뀌지 않습니다. 3년 창의 일관성이 좋아졌다는 사실은 투수 예측력 하락을 상쇄하는 근거가 아닙니다. 이번에는 아무 구조도 채택하지 않았습니다.

## 보존과 검증

기존 {len(integ):,}개 파일의 전후 SHA-256을 비교했습니다. 변경/누락 {int((~integ.unchanged).sum())}개, 실질 데이터·코드·사이트 파일 변경/누락 {int((~substantive.unchanged).sum())}개입니다. 로컬 파일 검증이며 원격 배포 서버의 상태를 독립적으로 검증한 것은 아닙니다. 재배포 호출, 계약 추정, 기존 점수·순위 파일 쓰기는 수행하지 않았습니다.

{table(pd.DataFrame(checks))}

재현 코드 analyze.py와 report.py, 요청한 11개 산출물, 추가 진단 표와 해시 증거를 같은 폴더에 보관했습니다. pair_universe.csv의 primary_universe=True가 주 분석 대상이고, component_decomposition.csv는 주 분석에서 플래그된 모든 기준×구조×선수 쌍의 개입 결과입니다. 대안 모집단은 비율 민감도 비교이며 같은 규모의 상세 개입 표를 별도로 만들지는 않았습니다.
''')
required=['inversion_test_redesign.md','pair_universe.csv','inversion_by_criterion.csv','component_decomposition.csv','magnitude_distributions.csv','threshold_comparison.csv','inversion_rates_by_structure.csv','original_83_subset_recheck.csv','recommended_test_definition.md','inversion_test_deviations.csv','conclusion.md']
assert all((O/n).exists() and (O/n).stat().st_size>0 for n in required)
with zipfile.ZipFile(O/'inversion_test_redesign_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
print(json.dumps({'required_files':len(required),'checks':checks,'baserunning_X2':brsum[brsum.criterion.eq('X2_window_OPS_FIP')].to_dict('records')},ensure_ascii=False,indent=2))

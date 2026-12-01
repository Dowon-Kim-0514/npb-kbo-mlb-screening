
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Summarize completed v5/v6 calculations, inspect worst temporal failure."""
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import complete_model_review_v6 as m

def main():
    out=m.OUT
    summary=json.loads((out/'summary.json').read_text())
    rows=pd.DataFrame(json.loads((out/'held_out_predictions.json').read_text()))
    rows['absolute_error']=(rows.actual-rows.predicted).abs()
    temporal=rows[rows.split.str.startswith('time')]
    worst=temporal.nlargest(1,'absolute_error').iloc[0]
    h=m.numeric_frame(pd.read_csv(m.v.SRC/'historical_76_model_input_v4.csv'))
    c=pd.read_csv(m.v.SRC/'contract_model_oof_v4.csv')
    cohort=m.numeric_frame(pd.read_csv(m.v.SRC/'historical_move_likelihood_training.csv',low_memory=False))
    d=h.merge(c[['normalized_name','valuation_year','actual_contract_2025_usd']],on='normalized_name',validate='one_to_one')
    d=d[d.actual_contract_2025_usd.gt(0)].reset_index(drop=True)
    year=int(worst['split'].split('_')[1])
    train,test=d[d.valuation_year.lt(year)],d[d.valuation_year.eq(year)]
    a,b=m.make_design(h,cohort,train,test,set(test.normalized_name),year-1,20260913,'diagnostic')
    features=m.FAMILIES[worst.family]
    model=m.pipeline(Ridge(alpha=float(worst.alpha)))
    model.fit(a[features],np.log1p(a.actual_contract_2025_usd))
    one=b[b.normalized_name.eq(worst.player)]
    p=float(np.expm1(model.predict(one[features]))[0])
    assert np.isclose(p,worst.predicted)
    z=model[:-1].transform(one[features])[0]
    names=model[0].get_feature_names_out(features)
    contrib=[{'feature':str(name),'standardized_test':float(val),'log_prediction_contribution':float(val*coef)} for name,val,coef in zip(names,z,model[-1].coef_)]
    details={'player':worst.player,'year':year,'actual_2025_usd':float(worst.actual),'predicted_2025_usd':p,
             'same_league_role_contract_train_n':int(((train.source_league==one.source_league.iloc[0])&(train.source_role==one.source_role.iloc[0])).sum()),
             'feature_ranges':[{'feature':f,'train_min':float(a[f].min()) if a[f].notna().any() else None,'train_max':float(a[f].max()) if a[f].notna().any() else None,'test':float(one[f].iloc[0]) if pd.notna(one[f].iloc[0]) else None} for f in features],
             'contributions':sorted(contrib,key=lambda x:abs(x['log_prediction_contribution']),reverse=True)}
    (out/'temporal_failure_diagnosis.json').write_text(json.dumps(details,indent=2))
    # Check artifacts independently of success/failure of prediction performance.
    policy=json.loads((out/'policy_comparison_707.json').read_text())
    audit=json.loads((out/'upstream_exclusion_audit.json').read_text())
    checks={'all_36_splits_finished':rows.split.nunique()==36,'seven_families_per_split':bool(rows.groupby('split').family.nunique().eq(7).all()),
            'candidate_ids_unique_707':len(policy)==707 and len({r['target_id'] for r in policy})==707,
            'finite_predictions':bool(np.isfinite(rows.predicted).all()),'no_recorded_upstream_overlap':all(not r['destination_overlap'] for r in audit),
            'production_inputs_unchanged':all(hashlib.sha256((m.v.ROOT/p).read_bytes()).hexdigest()==sha for p,sha in summary['input_hashes'].items()),
            'worst_prediction_reproduced':bool(np.isclose(p,worst.predicted))}
    assert all(checks.values()),checks
    (out/'completion_checks.json').write_text(json.dumps(checks,indent=2))
    lines=['# 계산 완료 보고서\n','## 판정\n','**이번에 정의한 v5/v6 계산 묶음은 완료. 전체 모델 검증은 미완료. 배포는 HOLD.** 성공한 모델만 남기거나 큰 오차를 삭제하지 않았다.\n',
    '## 실행 범위\n','계약 정답 63명에 대해 5-fold × 3시드(15분할), 연도순 21분할, 총 36분할을 계산했다. 7가지 비교방식과 내부 3-fold에서 계약 Ridge 강도를 선택했다. 중간 WAR와 이적점수를 재학습하고 외부 및 내부 평가 선수는 해당 학습에서 제외했다. 시간순 검증은 당시 관측이 끝난 정답만 사용한다.\n',
    '이는 고정된 입력표부터 재학습한 연구 연결 모델이다. 기존 v4의 과거 OOF 혼합·전체 모델탐색을 그대로 재현한 검증은 아니다. 상위 WAR Ridge100/이적 Logistic C0.1은 이번 계산의 고정 설정이다. 이미 본 데이터에 대한 탐색이므로 새 외부 검증으로 부르지 않는다.\n',
    '## 계약 MAE 비교\n','단위: 백만 달러, 2025 USD 기준 3년 환산액. 실제 전체 계약 보장액이 아니다.\n','| 방식 | 반복 중첩 MAE | 시간순 MAE |\n|---|---:|---:|']
    labels={'pooled_median':'전체 중앙값','role_median':'역할별 중앙값','direct':'사전 성적 직접 모델','war_stack':'WAR→계약','war_move_stack':'WAR+이적점수→계약','war_move_legacy_traits':'WAR+이적점수+기존 특질합성','war_move_observed_traits':'WAR+이적점수+단일 관측 proxy'}
    for fam,label in labels.items():
        val={r['design']:r['mae_usd']/1e6 for r in summary['metrics'] if r['family']==fam}
        lines.append(f"| {label} | {val['random_nested']:.3f} | {val['time']:.3f} |")
    lines += ['\n시간순에서 WAR→계약 방식의 오차가 가장 낮았지만, 중앙값 대비 차이의 탐색적 bootstrap 구간은 0을 포함했다. 통계적 우월성이 확정됐다는 뜻이 아니다. 반복분할의 같은 선수는 독립 사례로 세지 않았다.\n',
    '## 극단값 진단\n',f"가장 큰 시간순 오류: {worst.player}, {year}년. 예측 ${p/1e6:,.1f}M, 정답 환산액 ${worst.actual/1e6:,.2f}M. 해당 리그·역할의 과거 계약 학습사례는 {details['same_league_role_contract_train_n']}건이다. 정확히 같은 계산으로 극단값을 재현했고 변수 범위·로그 기여도를 별도 JSON에 저장했다. 큰 값을 사후 절단해 성능을 좋게 보고하지 않았다.\n",
    '## 707명 특질점수 민감도\n','기존 합성 특질을 타자 파워/투수 구위 proxy 하나로 바꾸되 나이·리그·경력·70:30 가중은 고정했다. 상위30명 중 25명이 공통이고 5명이 교체된다. 이는 구성을 바꿨을 때의 민감도이지 예측력이 좋아졌다는 결과가 아니다. 단일 proxy도 직접 트래킹 자료가 아니다.\n',
    '| 선수 | 기존 전체 순위 | 민감도 순위 |\n|---|---:|---:|']
    for name in ['Murakami, Munetaka','Sato, Teruaki','Okamoto, Kazuma','Tatsumi, Ryosuke','Shuto, Ukyo','Woo Joo Jeong']:
        r=next(x for x in policy if x['player_name']==name)
        lines.append(f"| {name} | {r['legacy_rank']} | {int(r['observed_only_rank'])} |")
    lines += ['\n## v5 구간 검증 결과와 함께 해석\n','계약 80% 구간의 반복평가 포함률 84.1%지만 폭 중앙값 $50.625M, 시간순 포함률 90.0%·폭 $68.267M였다. 구간을 좁힐 근거가 부족하다. 타자 WAR 구간은 시간순 9명 중 3명만 포함했다.\n',
    '## 수정본과 보존\n','v5에 학습 모델 3개와 707명 수정 예측이 있다. v6에는 707명 정책 비교, 상위30명, 모든 외부 예측, 상위 학습 제외 감사, 극단값 진단, 완결성 검사가 있다. 기존 웹사이트/원본/배포 랭킹은 바꾸지 않았다.\n',
    '## 아직 완료라고 할 수 없는 항목\n','- 원본에서 고정 입력표까지의 모든 시점·파생변수 검증.\n- 보유 MLB 원본에 없는 43시즌의 외부 무출장 확인.\n- 기존 v4 OOF 혼합과 전체 탐색까지 포함한 정확한 재현 평가.\n- 새 독립 사례에서의 성능, 실제 서비스타임·포스팅 가능성, 직접 트래킹 특질.\n- 위 항목을 통과한 수정본의 웹 통합/브라우저 QA 및 배포.\n',
    '## 권고\n','연구용 계산은 종료하고 이 실패 결과를 보존한다. 현재 자료에서 좋은 결과가 나올 때까지 가중치를 반복 변경하지 않는다. 실무 피드백에는 후보 선별 도구의 목적과 부족한 관측항목을 명확히 제시한다. 새 예측값을 검증 완료 숫자로 사이트에 교체하지 않는다.\n']
    (out/'COMPLETION_REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'checks':checks,'worst_case':details},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()

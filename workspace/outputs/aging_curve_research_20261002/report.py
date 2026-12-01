
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
from html import escape
O=Path(__file__).resolve().parent;ROOT=_config.ROOT
def read(n): return pd.read_csv(O/n)
def table(d,digits=5):
    d=d.copy()
    for c in d:
        if pd.api.types.is_float_dtype(d[c]): d[c]=d[c].map(lambda v:'—' if pd.isna(v) else f'{v:.{digits}f}'.rstrip('0').rstrip('.'))
    return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in d.itertuples(index=False,name=None))
s=json.loads((O/'results_summary.json').read_text());sel=s['selection']
integrity=json.loads((O/'integrity_verification.json').read_text()) if (O/'integrity_verification.json').exists() else None
c=read('aging_curve_by_role.csv');m=read('method_comparison.csv');r=read('ranking_change_707.csv');inv=read('inversion_resolution_83pairs.csv');top=read('top30_sanity_review.csv');ct=read('age_coefficient_old_vs_new.csv');cross=read('mlb_out_of_time_source_comparison.csv');panel=read('primary_estimation_panel.csv');ci=read('mlb_FE_cluster_bootstrap_500.csv');pol=read('policy_alternatives.csv');norm=read('normalization_sensitivity.csv')
def chart(name,title,panels):
    width=1200;height=160+len(panels)*300
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#111;font-size:15px}.small{font-size:12px}</style>',f'<text x="72" y="38" font-size="23">{escape(title)}</text>','<text x="72" y="65">Research only | frozen 2025 inputs | peak-normalized relative rate, not signing probability</text>']
    for j,(heading,lines) in enumerate(panels):
        yy=110+j*300;x0=80;w=790;h=205
        svg.append(f'<text x="80" y="{yy-15}" font-weight="bold">{escape(heading)}</text>')
        for yv in [0,.25,.5,.75,1]:
            sy=yy+h*(1-yv);svg.append(f'<path d="M{x0} {sy}H{x0+w}" stroke="#ddd"/><text x="35" y="{sy+5}">{yv:.2f}</text>')
        for a in range(18,46,3):
            xx=x0+(a-18)/27*w;svg.append(f'<text x="{xx-8}" y="{yy+h+22}">{a}</text>')
        svg.append(f'<text x="450" y="{yy+h+45}">Season age</text>')
        for k,(label,df,dash) in enumerate(lines):
            points=' '.join(f'{x0+(a-18)/27*w:.2f},{yy+h*(1-v):.2f}' for a,v in zip(df.age,df.coefficient))
            svg.append(f'<polyline points="{points}" fill="none" stroke="#111" stroke-width="2.5" stroke-dasharray="{dash}"/>')
            ly=yy+30+k*35
            svg.append(f'<path d="M900 {ly}h45" stroke="#111" stroke-width="2.5" stroke-dasharray="{dash}"/><text x="955" y="{ly+5}">{escape(label)}</text>')
    svg.append('</svg>');(O/name).write_text('\n'.join(svg))
chart('aging_methods.svg','Aging curves: delta, survivor-weighted delta, player fixed effects',[(role.title(),[(meth,c[(c.league=='MLB')&(c.role==role)&(c.method==meth)],dash) for meth,dash in [('delta',''),('delta_ipw','8 5'),('player_FE','2 4')]]) for role in ['batting','pitching']])
chart('league_comparison.svg','League comparison: player fixed-effects curves',[(role.title(),[(league,c[(c.league==league)&(c.role==role)&(c.method=='player_FE')],dash) for league,dash in [('MLB',''),('NPB','8 5'),('KBO','2 4')]]) for role in ['batting','pitching']])
old=ct[ct.role=='batting'][['age','old_coefficient']].rename(columns={'old_coefficient':'coefficient'})
new=ct[ct.role=='batting'][['age','new_coefficient']].rename(columns={'new_coefficient':'coefficient'})
chart('old_new_coefficients.svg','Old policy versus estimated aging coefficient',[('Selected MLB shared curve', [('Old policy',old,'8 5'),('Estimated FE',new,'')])])

agg=cross.groupby(['league','method','shape']).agg(mean_role_mae=('mae','mean'),mean_role_rmse=('rmse','mean')).reset_index()
dec=[]
def add(decision,alternative,quantitative,selected,reason): dec.append(dict(decision=decision,alternative=alternative,quantitative_result=quantitative,selected=selected,reason=reason))
for row in agg[(agg.method=='player_FE')&(agg['shape']=='shared')].itertuples():
    add('source_league',row.league,f'MLB heldout mean-role MAE={row.mean_role_mae:.9f}',row.league=='MLB','MLB is target population. NPB slightly better on this selected-survivor holdout but only 2019-2021 training; not decisive transport evidence. KBO and pooled are worse.')
for method,val in sel['method_mae'].items():
    add('estimator',method,f'MLB heldout mean-role MAE={val:.9f}',method==sel['method'],'FE chosen within declared practical tie tolerance 0.001 log-rate MAE, not the minimum-MAE winner. Reduces time-invariant ability confounding, does not solve selection bias. Tolerance is a research judgment, not estimated truth.')
for shape,val in sel['fe_role_mae'].items():
    add('roles',shape,f'MAE={val:.9f}; age35 hitter-minus-pitcher coefficient bootstrap95%={sel["role_age35_difference_ci"]}',shape==sel['shape'],'Separate gain is tiny; age35 difference CI includes zero. Shared is parsimonious, not evidence of identical biology. Weights PA/600 and IP/180.')
for row in pol.itertuples():
    add('age_policy_and_35_cutoff',row.policy,f'eligible={row.eligible}; eligible35+={row.eligible_age35plus}; top30_35+={row.score_top30_age35plus}; zero_scores={row.score_zero}; O={row.okamoto_score:.6f}; T={row.tatsumi_score:.6f}',row.policy=='estimated_pure_gate35','Pure estimated scores; retain pre-existing 35+ manual-review classification only. Gate is operational policy, not statistically inferred. Old zero and stacking old policy are rejected.')
for row in norm.itertuples():
    add('normalization',row.normalization,f'O={row.okamoto_score:.6f}; T={row.tatsumi_score:.6f}; resolved={row.resolved}/83; eligible={row.eligible}; top30_35+={row.top30_age35plus}',row.normalization=='peak_relative','Peak-relative follows requested comparison. Forward ratio is more natural for forecasting already age-conditioned observed performance; neither is validated as a multiplier on percentile-based scouting scores. No deployment claim.')
add('data_availability','Lahman requested','0 located files',False,'Searched complete workspace including hidden paths and raw extract. Original named Desktop archive path unavailable. Do not substitute an unverified new download or claim Lahman use.')
add('sample','NPB recovered ages before 2019',f'{len(read("estimation_player_seasons.csv"))-len(panel)} NPB player-seasons excluded',False,'Historically recovered ages disproportionately cover known MLB movers; exclude selected slice. Broad 2019-2025 coverage retained.')
add('target_metric','FanGraphs WAR/full-season FE',str(read('fangraphs_value_WAR_sensitivity.csv').groupby('role')[['peak_age','player_seasons']].first().to_dict()),False,'Implemented sensitivity. Negative/zero WAR makes ratio to peak non-invariant to player fixed intercept; use additive effects only, not shifted arbitrary ratio.')
pd.DataFrame(dec).to_csv(O/'age_coefficient_deviations.csv',index=False)

summary=panel.groupby(['league','role']).agg(player_seasons=('id','size'),players=('id','nunique'),first_year=('year','min'),last_year=('year','max')).reset_index()
mc=m[m.role.isin(['batting','pitching'])&m.league.ne('POOLED')][['league','role','method','player_seasons','pairs','test_pairs','peak_age','test_mae']]
selected=c[(c.league=='MLB')&(c.role=='shared')&(c.method=='player_FE')]
peak=int(selected.peak_age.iloc[0]);surv=read('survival_correction_audit.csv')
note=f'''# 에이징 커브 추정 — 독립 연구판

작성 기준: 2026-10-02. 동결된 2025 선수 성적에 적용하는 다음 시즌 영입 연령. 현재 날짜의 나이나 실제 2026 계약 상황으로 교체하지 않았다.

## 핵심 판정

연구 비교안은 **MLB 선수 고정효과·타자/투수 공통 커브**다. 정수 연령 피크 {peak}세. 35세부터 0으로 처리하지 않는다. 다만 기존의 35세 이상 수동 검토 분류는 별도로 유지한다. 점수·추천 여부·실제 이적 가능성은 서로 다른 개념이다.

이 결과는 사이트에 적용되지 않았다. Lahman 원본 미확보 및 영입 점수 척도에 대한 외부 검증 부재 때문에 **전체 요구 충족/배포 승인 상태가 아니다**.

## 1. 자료와 모집단

{table(summary)}

- MLB: `Data_cleaning(integration)/MLB`. 자료 파일은 1993년부터 있으나 연령이 있는 분석 구간은 2015–2025다. 과거 파일 수를 분석 연도로 부풀리지 않았다.
- NPB: `outputs/npb_age_patch_v2_20260812/Data_cleaning(integration)/NPB`. 기본 통합본의 비어 있는 나이 대신 별도 복구본을 읽었다. raw ProEye의 `Game Type == Regular Season`에 속하는 PlayerID만 허용했다. 과거 복구 연령은 이적 선수 중심이므로 2019년 이전은 모집단 추정에서 제외했다. 1군 기록이 있다는 사실과 1군 주전이라는 사실은 다르다.
- KBO: 통합본 2002–2025. 리그 간 경력은 결합하지 않고 리그별 ID로 분리했다.
- 타자 PA≥100, 투수 IP≥30, 연령 18–45, 양수 OPS/FIP. 타자 OPS는 `adv_OPS → advanced_OPS → OPS → on_base_plus_slg`, 투수는 `FIP_final`. 결측은 임의 보간하지 않았다.
- 선수·역할·연도 중복 0개. 선수별 (연도−연령) 범위가 1년을 초과하는 ID는 배제하도록 검사했으며 {len(read('excluded_age_inconsistent.csv'))}행이었다. 이것은 원출처 생년월일 전수 대조를 대신하지 않는다.
- FanGraphs Value의 통합 WAR도 별도 민감도 분석에 사용했다. **Lahman은 현재 작업 공간에서 찾지 못했다. 사용하지 않았다.** 원본 경로가 필요하다.
- 원자료 정제 범위, 탈락 행 수, 출처 경로는 `source_availability.csv`, 실제 표본은 `primary_estimation_panel.csv`에 보존했다. 생존자의 성과만 관측하는 자료이므로 MLB 진입·탈락을 포함한 무조건부 커브가 아니다.

## 2. 목표량과 추정식

타자 y=log(OPS), 투수 y=−log(FIP). 각 리그×역할×연도에서 노출량 가중 평균을 빼 리그 환경의 연도 차이를 줄였다. 값이 클수록 좋은 경기력이다. 타자의 전체 WAR, 투수 부상 위험, 출전 가능성, 연봉, 포스팅 확률을 직접 예측하지 않는다.

공통 커브의 가중치는 타자 PA/600, 투수 IP/180으로 단위를 맞췄다. 원래 PA와 IP를 그냥 더하면 타자가 과도하게 가중된다. 이 스케일 선택도 모델링 판단이다. 개별 역할 곡선의 추정에는 이 상수 배율이 영향을 주지 않는다.

방법 A: 동일 ID의 연속 시즌과 정확히 +1세인 관측을 묶어 Δy를 구하고, 두 시즌 노출량의 조화평균으로 가중했다. 연령별 평균 Δy와 누적치는 `delta_age_bins.csv`, `delta_unsmoothed_cumulative.csv`에 있다. 관측 연령 구간이 끊기면 누적치를 별도 segment로 시작하고 빈 구간을 0으로 메우지 않는다. 최종 평활은 Δg(a)=b1+b2×[2(a−28)+1]에 가중 최소제곱: 이를 누적한 g(a)=b1(a−28)+b2(a−28)²와 같다.

방법 B: y_it=α_i+b1(a_it−28)+b2(a_it−28)²+ε_it. 선수별 가중 평균을 제거하는 within 변환으로 α_i를 제거한 뒤 추정했다. 공통 모델도 타자·투수 역할별 선수 절편은 구분했다. 유연한 고차식이나 문헌 피크 강제 조건은 쓰지 않았다.

연령·기간·출생 코호트의 선형 종속 때문에 선수 FE와 완전한 시즌 FE를 함께 넣고 연령 기울기를 식별했다고 주장하지 않는다. 여기서는 시즌 평균 정규화라는 식별 가정을 사용한다. 코호트 구성 변화, 선택적 탈락, 선수별 다른 커브는 여전히 한계다. 선수 FE는 생존 편향을 자동 제거하지 않는다.

2015/2019/2002–2021을 각각 학습 구간으로 쓰고 2022→23, 2023→24, 2024→25 연속 변화로 비교했다. 후보707명과 역전83쌍은 추정/방법 선택에 사용하지 않았다. 같은 선수가 학습·검증 양쪽에 있을 수 있는 시간 검증이며, 미관측 선수 검증은 아니다. 검증 연도의 평균으로 환경을 제거했으므로 이는 사후 환경-보정 변화 검증이지 시즌 전에 모든 것을 아는 실제 예측실험도 아니다.

## 3. 방법 비교와 문헌

{table(mc)}

![Method comparison]({O/'aging_methods.png'})

![League comparison]({O/'league_comparison.png'})

MLB 타자 피크는 델타 24세, 보정 델타 28세, FE 26세다. MLB 투수는 각각 25/29/26세다. 보정 전 델타의 이른 피크를 그대로 생물학적 진실로 해석하지 않는다. NPB와 KBO는 표본 기간도 다르므로 곡선 차이는 순수 리그 수준 차이라고 볼 수 없다.

[Fair(2008)](https://fairmodel.econ.yale.edu/rayfair/pdf/2005dol5.PDF)는 OPS 27.6세, OBP 28.3세, ERA 26.5세 피크를 보고했다. 장기 경력 선수 중심의 표본이고 이번 추정과 지표·대상이 달라 수치를 일치시켜야 할 정답은 아니다. [Bradbury(2009)](https://pubmed.ncbi.nlm.nih.gov/19308873/)는 전반적 경기력의 피크를 약29세로 보고하며 특질별 차이를 강조한다. 이번 FE 타자26세는 사용자가 제시한 26–29세 범위 하단이다. WAR/노출량 FE의 피크는 두 역할 모두25세로 나타나 지표 선택에도 의존한다. 문헌 범위에 맞추기 위한 계수 이동은 하지 않았다.

### 선택의 근거와 불확실성

{table(agg[(agg.method=='player_FE')&(agg['shape']=='shared')])}

NPB 커브가 이 MLB 검증에서 아주 조금 낮은 오차를 냈다. 따라서 MLB가 오차 최저라고 보고하지 않는다. 대상 모집단 일치, NPB의 짧은 학습 기간, 극히 작은 오차 차이를 근거로 MLB를 연구 기준으로 선택했다.

MLB 공통 커브 MAE는 델타 {sel['method_mae']['delta']:.9f}, 보정 델타 {sel['method_mae']['delta_ipw']:.9f}, FE {sel['method_mae']['player_FE']:.9f}. FE는 최저 오차 모델이 아니다. 차이 0.001 log-rate MAE 이내를 실용적 동률로 취급하고 선수 간 고정 자질 혼입을 줄이는 FE를 택했다. 이 허용치는 연구자의 명시적 판단이지 데이터로 증명된 임계치나 사전 등록된 기준이 아니다.

역할 분리 MAE {sel['fe_role_mae']['separate']:.9f}, 통합 {sel['fe_role_mae']['shared']:.9f}. 분리 개선폭은 매우 작다. 선수 단위500회 부트스트랩에서 35세 계수의 타자−투수 차이95% 구간은 [{sel['role_age35_difference_ci'][0]:.5f}, {sel['role_age35_difference_ci'][1]:.5f}]로 0을 포함한다. 이 표본에서는 분리 근거가 충분하지 않아 공통 커브를 택했다. 같은 커브가 참임을 입증한 것은 아니다. 연령 전체의 다중 비교 동등성 검정도 아니다.

## 4. 생존 편향 보정

연령, 연령², 현재 환경-보정 성과, log노출량으로 다음 연속 시즌 관측 가능성을 로지스틱 회귀로 추정했다. 최종 연도는 우측 검열이므로 제외했다. 관측된 연속 쌍에 1/p를 곱하되 p≥0.1로 잘라 최대10배를 허용했다. 학습 비교 시 보정 모형도 학습 구간에서만 적합했다.

{table(surv[surv.league.eq('MLB')])}

MLB 타자 피크는24→28세(+4), 투수25→29세(+4)로 이동했다. 하지만 검증 오차는 개선되지 않았다. 탈락자 다음 해의 잠재 경기력을 관측하지 못하므로 이는 관측 공변량 조건부 보정 시도일 뿐이다. 부상·계약·운·감독 판단·부분 생존 편향을 모두 제거하지 못한다. [Lichtman의 설명](https://tht.fangraphs.com/how-do-baseball-players-age-part-2/)처럼 생존자에게 첫해의 좋은 운이 조건화되면 다음 해 회귀가 허위 하락으로 보일 수 있다. FE에도 선택 편향은 남는다.

## 5. 계수 변환

c(a)=exp(g(a)−max[g(18),…,g(45)]). 절편에 의존하지 않고 양수이며 관측 지표의 상대율 변화로 해석할 수 있다. 정수 피크를1로 맞췄고 35세에서 절단하지 않는다. 범위 밖은18/45세 경계값으로 고정하며, 극단 연령은 외삽/희소표본 경고 대상이다. `age_support_counts.csv`와 부트스트랩 구간을 함께 확인해야 한다.

![Old and new coefficients]({O/'old_new_coefficients.png'})

{table(ct[(ct.role=='batting')&ct.age.between(24,40)][['age','old_coefficient','new_coefficient','old_adjacent_change_pct','new_adjacent_change_pct']])}

타자와 투수의 최종 적용 표는 동일하다. 기존 0→0 구간의 상대 하락률은 0%가 아니라 분모0으로 정의되지 않으므로 빈칸이다.

추가 비교로 이미 나이가 반영된 현재 성적을 다음 시즌으로 옮기는 c_forward(a)=exp(g(a)−g(a−1))도 계산했다:

{table(norm)}

현재 성적 자체에 이미 나이 영향이 들어가 있으므로 피크 대비 계수를 다시 곱하면 이중 할인 가능성이 있다. 이번 피크-정규화안은 요청된 동일 척도 비교를 위한 **연구안**이지 최적의 MLB 경기력 예측 모델이라는 증명이 아니다. forward안은 일부 나이에서1을 넘을 수 있으며 100점 척도의 상한 문제도 별도 결정이 필요하다. 계약·랭킹 목표값을 바꾸는 결정은 하지 않았다.

## 6. 효과와 남은 위험

{table(read('okamoto_tatsumi_before_after.csv')[['player_name','acquisition_age','old_age_factor','new_age_factor','old_score','new_score','old_rank','new_rank','new_board_segment']])}

역전 {s['resolved']}/83쌍({s['resolved']/83:.2%}) 해소. 83쌍은 선수가 반복되는 비교여서 독립된83번의 검증이 아니다. 나머지:

{table(inv[~inv.resolved][['older_player','younger_player','older_age','younger_age','older_score_no_age','younger_score_no_age','older_new_age_factor','younger_new_age_factor','new_score_gap']])}

미해소 두 쌍 모두 기존 나이-제외 종합점수 우위가 작아 추정된 잔여 나이 차감에 상쇄된다. OPS/FIP가 더 좋다는 조건만으로 주루·특질을 포함한 기존 종합점수 차이가 크게 벌어지지는 않는다. 이를 없애기 위해 계수를 추가 조정하지 않았다.

{table(read('age_group_rank_changes.csv'))}

35세 이상84명은 점수가 되살아나 평균 순위가 크게 상승했다. 그래도 점수 상위30명의35세 이상은0명이다. 후보707명을 삭제하지 않았고, 35세 이상은 수동 검토로 남는다. 연령 미상4명은 새 계수를 만들지 않고 기존 결측 점수 처리0을 보존한다. 나머지0점1명은 경력 신뢰도0 때문이며 고령 절단이 아니다.

{table(pol)}

상위30명 중 새 진입{s['top30_new']}명, 최고 나이{top.acquisition_age.max():.0f}세, 피크 {peak}세 초과 {int(top.acquisition_age.gt(peak).sum())}명. 피크를 넘었다는 이유만으로 현재 뛰어난 선수를 배제하지 않는다. 새로운 35세 이상 급상승이 상위30명을 차지하는 현상은 없었다.

다만 타츠미11위·슈토20위는 여전히 Watchlist다. 우에바야시8위(OPS .737), 곤도10위(OPS .902)의 순서는 남아 있다. 나이 계수 개선만으로 주루·국내 백분위·특질 점수의 타당성이 해결되지 않았다. 모든 상위30명을 적절한 MLB 영입 추천이라고 인증할 수 없다. 개별 표본·특질 통과 여부는 `top30_sanity_review.csv`, 추천 분류 안의30명은 `recommended_top30.csv`에 구분했다. 선수별 최신 부상·계약·포스팅 가능성의 외부 실사도 이 분석에는 없다.

## 7. 보존 및 재현

`research.py`가 새 연구 폴더에만 파일을 쓴다. 원자료·기존 outputs·파이프라인·사이트 소스/배포 산출물의 SHA-256을 시작 전과 종료 후 대조했다. 검사 {integrity['checked_files'] if integrity else '대기'}개, 변경 {integrity['changed_count'] if integrity else '대기'}개. 의존성 캐시(node_modules), git 메타데이터, Python 캐시는 제외한다. 원격 사이트를 변경하는 호출은 하지 않았다. 자세한 결과는 `integrity_verification.json`에 기록한다. 계산 결과가 기존 파일로 배포되거나 복사된 상태가 아니다.
'''
(O/'aging_curve_estimation.md').write_text(note)

con=f'''# 결론 — 나이 계수 교체 연구판

## 판정

**나이 계수 교체의 비교 계산은 수행했다. 전체 검증 완료 또는 실서비스 교체 완료로 보고하지 않는다.** Lahman 원본이 없어 요청한 원자료 교차검증을 충족하지 못했고, 나이 곡선을 기존 영입 점수에 곱하는 것 자체의 외부 타당성은 아직 확인되지 않았다. 기존 모델·사이트는 변경하지 않았다.

## 결과

{table(read('okamoto_tatsumi_before_after.csv')[['player_name','old_score','new_score','old_rank','new_rank','new_board_segment']])}

- 오카모토–타츠미 역전은 해소됐다. 순위는 동결 후보707명 전체의 점수 순위다. 타츠미는 특질 조건 미충족으로 자동 추천 대상이 아니다.
- 83쌍 중 {s['resolved']}쌍({s['resolved']/83:.2%}) 해소, {83-s['resolved']}쌍 유지. 곤도–우에바야시, 이케다–나카무라에서는 작은 나이-제외 종합점수 차이를 잔여 에이징 차감이 넘었다. 주루 가중치를 고쳐 강제로 해소하지 않았다.
- MLB 고정효과 공통 곡선, 피크26세를 연구 기준으로 선택. 29→30세 차감은 기존−8.89%에서−1.14%, 34→35세는−100%에서−2.67%로 완화. 35세 .87723, 37세 .82320이며0이 아니다.
- 타자·투수 별도 곡선도 추정했다. 역할 분리의 미래 성적 변화 오차 개선은 미미하고,35세 계수 차이의 부트스트랩 구간이0을 포함해 공통 적용을 선택했다. 동일한 생물학적 노화를 증명한 것은 아니다.
- 생존확률 보정 델타는 MLB 타자피크24→28, 투수25→29세로 이동했지만 검증오차는 개선되지 않았다. 미관측 탈락 편향까지 해결했다고 주장하지 않는다.
- 707명 유지. 자동 추천42→52명(기존 분류 규칙 유지). 35세 이상84명은 점수 복원, 수동 검토.35세 수동검토 규칙까지 없애면60명 중8명이35세 이상이 된다. 이 분류는 데이터에서 추정된 계약 확률이 아니라 기존 운영정책이다.
- 점수 상위30명에35세 이상0명, 최고32세. 상위3명 무라카미·사토·오카모토. 하지만 일부 낮은 OPS 선수의 높은 종합점수는 남아 있어 상식 점검을 무조건 PASS로 표시하지 않는다.

## 미충족·보류 항목

1. **Lahman 원본 확보 실패**: 작업 공간과 raw extract에 없음. MLB는2015–2025 연령 가용 자료로 추정. 정확한 Lahman 파일 경로 또는 파일이 있어야 더 긴 기간·생년월일 기반 재검증 가능.
2. **영입 점수에 대한 외부 타당성 미검증**: OPS/FIP 상대 에이징을 백분위 기반 종합점수에 곱하는 가정은 별도 검증이 필요하다. 원래 관측 성과에 이미 나이가 반영돼 있어 피크 대비 할인은 중복될 수 있다. forward ratio 대안도 계산했으나 이번에 목표/정렬 기준은 변경하지 않았다.
3. **상위30명 MLB 적합성 보증 불가**: 고령 급상승은 없지만 우에바야시·타츠미·슈토 등 기존 특질/주루 문제와 실제 계약 가능성은 남아 있다. 일부는 Watchlist와 Recommended가 구분된다. 이 파일의 전체 점수 순위를 영입 추천 순위로 그대로 소개하면 안 된다.
4. **통계적 한계**: 생존자·출전량 선택, 짧은 NPB 기간, 양끝 연령 희소성, 시즌 환경 정규화 가정. 부트스트랩 구간은 이 구조적 편향을 포함하지 않는다.

## 검증 체크리스트

| 항목 | 결과 |
| --- | --- |
| 델타·고정효과·보정 델타 및 문헌 대조 | 계산·보고 |
| MLB/NPB/KBO/결합 비교 | 계산·보고, Lahman 부재 별도 미충족 |
| 타자·투수 분리 대안 | 계산·보고 |
| 생존편향 보정 시도 | 수행, 완전 보정 아님 |
| 신구 계수와 인접 하락률 | 전체18–45세 CSV |
| 오카모토·타츠미 | 역전 해소 |
| 83쌍 | 81 해소·2 유지 |
| 707명 및 최대변화20명 | 전수 계산 |
| 상위30명 상식 점검 | 고령 문제 없음, 종합 MLB 적합성 보류 |
| 기존 파일 무결성 | {integrity['checked_files'] if integrity else '대기'}개 검사, 변경 {integrity['changed_count'] if integrity else '대기'}개 |
| 사이트 배포 | 하지 않음 |

## 순위 변동이 큰20명

{table(read('largest_20_rank_changes.csv')[['player_name','acquisition_age','old_score','new_score','old_rank','new_rank','rank_improvement','new_board_segment']],3)}

## 상위30명 전수 점검

{table(top[['new_rank','player_name','acquisition_age','source_ops','source_fip','old_rank','new_board_segment','review_flags']],3)}

계산·대안·자료 출처는 `aging_curve_estimation.md`, 모든 선택과 수치 근거는 `age_coefficient_deviations.csv`에 있다. 이 연구는 나이 계수 이외의 가중치나 계약모델을 변경하지 않는다.
'''
(O/'conclusion.md').write_text(con)
print('Reports and SVG figures written.')

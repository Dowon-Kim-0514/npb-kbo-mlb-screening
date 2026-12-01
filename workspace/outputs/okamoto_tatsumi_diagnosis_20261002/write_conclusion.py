
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import json
import pandas as pd

P=Path(__file__).parent
def load(s):return pd.read_csv(P/s)
def table(d):
    d=d.copy()
    for c in d:
        if pd.api.types.is_float_dtype(d[c]):d[c]=d[c].map(lambda v:'' if pd.isna(v) else f'{v:.6f}'.rstrip('0').rstrip('.'))
    return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in d.itertuples(index=False,name=None))
s=json.loads((P/'diagnostic_summary.json').read_text())
attr=load('score_gap_attribution.csv')
cf=load('counterfactual_term_tests.csv')
dec=load('okamoto_tatsumi_score_decomposition.csv')
inv=load('similar_rank_inversions.csv')
age=load('age_factor_impact_707.csv')
slopes=load('age_coefficient_slope_table.csv')
small=dec[dec.metric.isin(['G','PA','OPS','ISO_final','HR','SB','CS','WAR','source_role','position_group','source_age_actual','acquisition_age','source_tier_raw','domestic_reference_n','domestic_performance_score','trait_power','trait_offense','trait_fastball','elite_trait_score','league_strength_factor','acquisition_age_factor','evidence_seasons','career_first_team_volume','evidence_reliability','sample_reliability_score','unadjusted_scouting_score','recommendation_score','opportunity_rank','recommendation_rank','board_segment'])][['metric','okamoto','tatsumi']]
examples=inv[((inv.older_player=='Min-jae Shin')&(inv.younger_player=='Do-yun Lee'))|((inv.older_player=='Nishikawa, Ryoma')&(inv.younger_player=='Ogoh, Yuya'))|((inv.older_player=='Kondoh, Kensuke')&(inv.younger_player=='Wakatsuki, Kenya'))]
extras=inv.groupby(['league','role']).size().reset_index(name='inversion_pair_count')
top=load('age_rank_movers_top20.csv')[['player_name','source_league','acquisition_age','acquisition_age_factor','rank_without_age','rank_with_age','rank_change_due_to_age']]
report=f'''# 오카모토·타츠미 순위 역전 진단

작성일: 2026-10-02. 분석 시즌: 2025. 대상: Model 4.3.0 로컬 감사 산출물 707명.

## 1. 판정

**주된 직접 원인은 나이 계수다. 동일한 나이 계수를 적용하면 역전이 사라진다.** 오카모토는 나이 적용 전 98.128554점, 타츠미는 92.362928점이다. 각각 0.82와 0.90을 곱하면 80.465415점과 83.126635점으로 뒤집힌다.

**사용자 가설은 핵심 방향에서 지지되지만 불완전하다.** 상위 백분위 압축은 실재한다. 그러나 백분위 이전의 균등 카테고리 합성이 타츠미의 높은 주루 점수로 오카모토의 타격 우위를 상당 부분 상쇄한 것도 중요하다. 이를 생략하고 '백분위와 나이만 문제'라고 결론내리면 안 된다.

**엄밀히는 전체 점수순 역전이다.** opportunity_rank는 타츠미 20위, 오카모토 27위지만, 추천 필터 통과자는 오카모토이며 추천 부분집합에서 15위다. 타츠미는 핵심 특질 gate를 통과하지 못한 Watchlist라 recommendation_rank가 없다. '추천 대상 타츠미가 오카모토보다 우선'이라는 해석은 현재 데이터와 다르다.

사이트 데이터 준비 코드는 Model_4_3(audited_release)를 읽어 opportunity_rank를 화면 rank로 매핑한다. 이번에는 호스팅된 화면의 실제 최신 버전을 확인하지 않았으므로 로컬 배포 입력과 온라인 상태의 동일성을 새로 보증하지 않는다. 미배포 v5/v6 실험은 섞지 않았다.

## 2. 점수 재현과 전체 분해

```text
D = 100 − source_tier_percentile
E = 0.65 × Power + 0.20 × Offense + 0.15 × Fastball proxy
U = 0.70 × D + 0.30 × E
S = U × League × AcquisitionAgeFactor × CareerEvidenceReliability
```

707명 전체에서 재계산 오차 최대 {s['max_score_reproduction_error']:.3g}. 저장된 순위도 전원 재현했다. 점수 동률은 국내 점수 내림차순, target_id 오름차순으로 해소한다. 결측 계산은 코드상 최종 0으로 채워진다. 해당 두 선수는 결측 경로를 타지 않는다.

{table(small)}

위 표의 출장 경기는 원본 계열 티어 파일 G에서 확인했다. 랭킹 CSV의 source_games는 두 선수 모두 결측이지만 source_pa가 존재해 표본 신뢰도는 계산된다. 결측 G를 0으로 해석하지 않았다. 두 선수의 원자료·8개 지표 Z·4개 카테고리 Z·특질별 Z와 표본 수·계수·중간 계산값은 `okamoto_tatsumi_score_decomposition.csv`에 수록했다.

### 비교집단과 표본

- 국내 최종 백분위: 같은 NPB/2025/BAT, 240명. 3B와 CF를 분리하지 않는다.
- 상류 국내 Z: NPB 2025 타격 원본 482행 전체의 평균과 모집단 표준편차. PA 50 기준은 뒤의 백분위 기준집단에 적용되며 Z를 새로 계산하지 않는다. 이 단계에는 작은 표본 및 투수 타격이 포함될 수 있다.
- 특질: 같은 NPB/2025/타격 자료를 이용해 각 지표 Z의 카테고리 평균을 낸 뒤 경험적 순위 점수로 바꾼다. 파워·공격 종합은 중복 정보가 있고, Fastball은 구속대별 직접 고속구 대처력이 아니라 구종별 득점가치 proxy다.
- Power 입력: ISO, SLG, HR/PA, HR/FB, Hard%, 역방향 Soft%. Offense: OBP, OPS, wOBA, wRC+. Fastball: wFA/C, wFT/C, wSI/C. 각 카테고리에서 관측된 지표 Z를 동일 비중으로 평균하며, 최종 특질 가중은 65:20:15이다. 두 선수는 해당 카테고리 결측 대체값을 사용하지 않는다.
- 경력 근거: PA ≥ 50인 시즌이 오카모토 8개/4,418 PA, 타츠미 7개/3,084 PA. 기존 파일에서 연도별 합계를 독립 확인했다. 이는 데뷔 후 연수나 등록 서비스타임과 다르다.
- 경력 계수: sqrt(시즌계수 × min(누적 PA/1000,1)). 시즌계수는 0시즌=0, 1시즌=.65, 2시즌=.80, 3시즌 이상=1. 둘 다 1이다.
- 2025 표본 신뢰도: 오카모토 76.550637, 타츠미 91.869473. 타자 sqrt(min(PA/500,1))×100에 해당하며 두 선수 모두 gate 45를 넘는다. **최종 점수에 추가로 곱하는 항이 아니므로 역전의 원인이 아니다.**
- WAR, 계약가치, 과거 경험치, CF와 3B의 포지션 차이는 현재 S의 독립 곱셈항이 아니다. 2025 성적이 점수의 성적 입력이며 과거 연도는 경력 근거량으로 쓰인다. '2025년까지 통산 실력'을 직접 예측한 순위가 아니다.

## 3. 점수 차이 기여도와 반사실 검사

기여도는 오카모토−타츠미 부호다. 모든 5개 항의 교체 순서 120개를 평균하는 Shapley 분해로 곱셈 상호작용을 대칭 배분했다. 인과 추정이나 학습 중요도가 아니라 고정 산식의 산술 분해다.

{table(attr)}

합계 -2.661220점. 오카모토를 불리하게 하는 차이항은 **나이 하나**다. 특질과 국내 점수는 오히려 오카모토를 높이고, 리그·경력 계수 차이는 0이다. 따라서 여러 불리한 최종 계수가 합쳐져야 역전되는 경우가 아니다.

각 항을 두 선수 평균값에 고정한 독립 실험:

{table(cf[cf.scenario.eq('equal_midpoint')][['term','common_value','okamoto_score','tatsumi_score','gap_O_minus_T','okamoto_above']])}

각 선수의 원래 값으로 동일하게 고정한 결과와 항 제거 실험도 `counterfactual_term_tests.csv`에 있다. 나이를 양쪽 1로 두면 오카모토가 +5.765627점 앞선다. 같은 양수 나이 계수라면 어느 값을 골라도 그의 순위가 높다. 나이 외 항을 평균값으로 같게 하면 역전은 유지된다. 가중 항을 0으로 제거하는 실험은 척도 자체를 달리하므로 평균 동일화와 구분해 기록했다.

나이 차이는 사전 점수 기준 오카모토 -17.663140점, 타츠미 -9.236293점의 절대 감점을 만든다. 상대 추가 감점 8.426847점이 사전 우위 5.765627점을 넘는다. 이는 '무나이' 경로 분해이며 위 대칭 Shapley 수치와 혼합해 더하면 안 된다.

타츠미 계수 .90을 유지할 때 오카모토 손익분기 계수는 약 .847120이다. 현재 .82가 이보다 작다. 이는 계산상 경계일 뿐 권장 계수나 수정안이 아니다.

## 4. 백분위 압축 가설

OPS는 1.013610 대 .665599로 오카모토가 약 52.29% 높지만 국내 점수는 98.541667 대 98.125000으로 0.416667점 차이다. 원자료의 상대 차이와 백분위 점수 차이는 다른 단위이므로 그 자체를 압축률로 부르지 않는다.

실제 raw→국내 점수 변환을 기준집단 전체에서 측정했다. 중앙 50%의 기울기는 raw 1단위당 162.092점, 상위 5%는 11.071점, 상위 1%는 8.317점이다. 상위 5%의 기울기는 중앙의 약 6.83%다. 전체 분위별 기울기는 단조롭지 않지만 꼬리의 압축은 명확하다. 상위 5% 12명의 점수 범위는 95.208333~99.791667, 상위 1% 3명은 98.958333~99.791667이다. 두 선수는 모두 상위 2%지만 상위 1%에는 들지 않는다.

변환 직전에도 이미 격차가 좁다. 컨택·파워·선구안의 raw 기여 합계는 +.698862이나 주루 기여가 -.589363이어서 합계는 +.109499만 남는다. 타츠미의 주루가 앞선 세 범주의 우위 약 84.33%를 상쇄한다. SB/CS는 출장량으로 나눈 비율이 아니라 개수이므로 타석·기회 차이도 이 경로에 들어갈 수 있다. 포지션 수비 능력이 국내 항에 직접 반영돼 벌어진 차이는 아니다.

자세한 분포·히스토그램·변환 관계·분위별 기울기: [score_compression_analysis.md](score_compression_analysis.md).

## 5. 나이 계수 전체와 전체 후보 영향

현재 코드 knot: [18,24,27,28,29,30,31,32,33,34,35,45] → [1,1,1,.95,.90,.82,.70,.55,.35,.15,0,0]. 중간은 선형 보간, 양 끝 밖은 끝값 고정. 결측 나이는 계수 결측 후 점수 0. 나이는 2025 실제 나이+1인 '다음 시즌 이동 가정 나이'다. 오늘 날짜 기준 만 나이가 아니다.

{table(slopes[['acquisition_age','factor','next_age','next_factor','absolute_difference','relative_change_pct']])}

29→30은 -0.08, **상대 -8.888889%**다. 8%p 감소와 8.89% 상대 감소를 구분해야 한다. 35세부터 0은 노화로 능력이 0이 된다는 뜻이 아니라 선별 정책을 점수에 강하게 구현한 것이다.

707명의 다른 항과 tie break를 고정한 채 모든 나이 계수를 1로 놓았다. {s['changed_ranks']}명의 서열이 달라졌다. 나이 보정은 본인 감점뿐 아니라 다른 선수의 감점 때문에도 순위를 움직인다. 오카모토는 무나이 3위→현재 27위, 타츠미는 10위→20위다.

이 실험은 **전체 점수순 민감도**이며 추천 gate를 해제하거나 재선정하지 않는다. 35세 이상·24세 미만·경력 부족 gate는 그대로 표시했다. 나이 미확인 4명도 '계수를 모두 1'이라는 산술 실험에서는 나이 감점이 제거되지만 실제 영입 가능성이 확인됐다는 뜻은 아니다. 0점 동률의 서열은 tie break 영향이 크다.

순위 변화 절댓값 상위 20명:

{table(top)}

### 문헌과의 비교

- [Schulz 외 (1994), 원논문 초록](https://pubmed.ncbi.nlm.nih.gov/8054176/): 주요 지표의 피크를 약 27세로 보고하고, 우수 선수는 높은 성과가 더 오래 지속된다고 설명한다. 단일한 모든 능력의 피크 연령이나 획일적 감점률로 읽을 수 없다.
- [Fair (2008), Yale 제공 출판본, Table 1·2](https://fairmodel.econ.yale.edu/rayfair/pdf/2005dol5.PDF): OPS 피크 약 27.6세, OBP 약 28.3세. Table 2의 29→30 OBP 변화는 -0.36%다. 장기 생존 선수 표본과 추정법에 한계가 있다.
- [Bradbury (2009), 원논문 초록](https://pubmed.ncbi.nlm.nih.gov/19308873/): 종합 성과 피크 약 29세, 기술마다 노화 패턴이 다름을 보고한다.
- [Lichtman (2009), 본인 델타 분석](https://tht.fangraphs.com/how-do-baseball-players-age-part-2/): 생존·출장 선택 때문에 단순 델타 방법이 하락을 과대 추정할 수 있음을 논의한다.

**판정: 현재 기울기를 실증적 야구 에이징 커브로 정당화할 근거가 없다.** 다만 OPS·OBP 변화율을 우리의 합성 영입 점수 감소율과 직접 같은 단위로 비교할 수 없으므로 '문헌상 정확히 몇 배 틀렸다'거나 최적 계수를 계산하지 않는다. 피크 연령이 있다는 사실만으로 29→30세 -8.89%, 30→31세 -14.63%, 34→35세 -100%를 도출할 수 없다. 영입기간·재판매가치·시장 선호 등을 나타내려는 정책이라면 별도의 목적과 검증이 필요하다. 우리 자료에서는 1세 차이가 두 선수의 전체 비나이 점수 우위보다 강한 반전 효과를 냈다는 점이 직접 입증됐다.

## 6. 다른 역전 사례

검색 기준은 같은 시즌·리그·역할, 양쪽 경력 신뢰도 1, 다음 시즌 가정 나이 24~34세, 연장자가 1~2세 많음이다. 타자는 OPS 차이 ≥ .100, 투수는 FIP가 ≥ .75 낮은 것을 '큰 차이'로 조작적 정의했다. 투수는 SP/RP까지 일치시켰다. 나이 제거 시 연장자가 높은데 현재 점수는 낮은 경우만 셌다. 기준은 진단 필터이지 새 추천 규칙이 아니다.

이 기준으로 성적 차이가 큰 비교쌍 {s['similar_pair_qualifying_comparisons']}개 중 {s['similar_inversions']}개가 나이 적용에서 뒤집혔다. 본 사례 제외 **{s['similar_inversions_excluding_focal']}쌍**, 확인 가능한 포지션까지 동일한 사례 {s['same_position_inversions']}쌍이다. KBO UNKNOWN끼리는 동일 포지션으로 세지 않았다. 같은 선수가 여러 쌍에 등장하므로 독립 표본 수나 오류율·통계적 유의성으로 해석하지 않는다. OPS와 FIP 차이는 다른 단위라 서로 크기를 비교하지 않는다.

{table(extras)}

오카모토·타츠미 외 예시 3쌍:

{table(examples[['older_player','younger_player','older_age','younger_age','older_metric','younger_metric','older_score_no_age','younger_score_no_age','older_final','younger_final']])}

위 예시는 모두 타자이며 원자료 metric은 OPS다. 신민재·이도윤은 30세/29세, 니시카와·오고는 동일 OF 비교다. **고립된 사례가 아니라 점수 구조에서 반복되는 현상이다.** 단, 이 결과는 OPS 하나가 실제 MLB 가치를 완전히 대표한다는 주장이나 모든 역전이 야구적으로 잘못됐다는 확정은 아니다.

## 7. 검증과 보존

| 요구 | 결과 |
| --- | --- |
| 두 선수/707명 점수와 순위 재현 | 통과, 최대 수치 오차 {s['max_score_reproduction_error']:.3g} |
| 국내 백분위 기준집단 및 Z 원자료 재현 | 통과, 240명 기준, 482행 상류 Z |
| 특질 카테고리 percentile 재현 | 통과, NPB/2025/타격 |
| 항별 기여도 합계 | 통과, -2.661220점과 일치 |
| 동일 계수/항 제거 실험 | 완료, 나이 동일화만으로 역전 해소 |
| 나이 기울기 전체표/707명 영향/상위20 | 완료 |
| 분포 및 상위구간 압축 | 완료, 별도 보고서·그림 |
| 추가 유사 사례 | {s['similar_inversions_excluding_focal']}쌍 |
| 경력 시즌·누적 PA 독립 대조 | 통과 |
| 기존 코드·입력 보존 | 전후 SHA256 동일 |

이번 작업은 진단 산출물만 새 폴더에 작성했다. **기존 척도·계수·모델·랭킹·웹사이트는 수정하거나 배포하지 않았다.** 반사실 계산은 별도 분석 메모리에서만 수행했다. 입력과 생산 코드 해시는 `input_hashes.json`에 남겼다.

분석의 한계: 원자료가 공식 최신 기록과 일치하는지 전부 새로 재수집한 작업은 아니다. 현 모델 산출물의 계산 원인 규명이다. 문헌은 현재 정책을 정당화하지 못한다는 근거이며 이 두 선수의 최적 노화율을 추정한 것은 아니다. 모델 성능이나 최적 대안 가중치를 검증 완료로 보고하지 않는다.
'''
(P/'diagnosis_conclusion.md').write_text(report)
print('Conclusion written')

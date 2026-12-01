
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Read-only model diagnosis. Writes only to this diagnostic output directory."""
from pathlib import Path
import hashlib, json, itertools, math, re
from html import escape
import numpy as np
import pandas as pd

ROOT=_config.ROOT
OUT=Path(__file__).parent
RANK=ROOT/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv'
TIER=ROOT/'Data_cleaning(tiering)/NPB/npb_batting_2025.csv'
FIT=ROOT/'outputs/league_fit_score_20260812/league_fit_scores.csv'
codes=[ROOT/'workbook_work'/f for f in ['build_acquisition_model_v4.py','build_acquisition_model_v41.py','build_acquisition_model_v42.py','build_acquisition_model_v43.py','build_league_fit_scores.py']]+[ROOT/'pipeline/stage2_tiering.py',ROOT/'App(scouting_report_site)/scripts/prepare_encrypted_data.py']
inputs=[RANK,TIER,FIT]+codes
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
skip={'risk_flags','contract_comps','contract_comp_details'}
d=pd.read_csv(RANK,usecols=lambda c:c not in skip and not c.startswith('contract_'),low_memory=False)
raw=pd.read_csv(TIER)
names=['Okamoto, Kazuma','Tatsumi, Ryosuke']
pair=d.set_index('player_name').loc[names]
rpair=raw.set_index('player_name').loc[names]
assert len(d)==707 and d.target_id.is_unique
assert (pair.model_version=='4.3.0').all()
def save(frame,name): frame.to_csv(OUT/name,index=False,float_format='%.12g')
def table(frame):
    f=frame.copy()
    for c in f:
        if pd.api.types.is_float_dtype(f[c]): f[c]=f[c].map(lambda v:'' if pd.isna(v) else f'{v:.6f}'.rstrip('0').rstrip('.'))
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in f.itertuples(index=False,name=None))

# Independent reproduction of production formulas, without importing mutating entry points.
knots=[18,24,27,28,29,30,31,32,33,34,35,45]
factors=[1,1,1,.95,.90,.82,.70,.55,.35,.15,0,0]
age=np.interp(d.acquisition_age,knots,factors)
base=.7*d.domestic_performance_score+.3*d.elite_trait_score
pred=(base*d.league_strength_factor*age*d.evidence_reliability).fillna(0)
assert np.allclose(pred,d.recommendation_score,atol=1e-7)
assert np.allclose(age,d.acquisition_age_factor,equal_nan=True)
def ranks(score):
    z=d[['target_id','domestic_performance_score']].copy();z['score']=score
    z=z.sort_values(['score','domestic_performance_score','target_id'],ascending=[False,False,True])
    return pd.Series(np.arange(1,len(z)+1),index=z.index).reindex(d.index)
assert (ranks(d.recommendation_score)==d.opportunity_rank).all()

# Reconstruct NPB BAT reference pool from the exact eligibility used in v4.3.
ref=raw[raw.PA.ge(50)&~raw.position.fillna('').str.upper().str.strip().eq('P')].copy()
ref=ref[ref.tier_batting_overall_leaguewide_raw.notna()].copy()
ref['raw_composite']=ref.tier_batting_overall_leaguewide_raw
values=np.sort(ref.raw_composite.to_numpy())
def pct(x):
    x=np.asarray(x)
    return 100*(np.searchsorted(values,x,'left')+np.searchsorted(values,x,'right'))/(2*len(values))
ref['domestic_score']=pct(ref.raw_composite)
assert len(ref)==240 and ref.player_id.is_unique
assert np.allclose(pct(pair.source_tier_raw),pair.domestic_performance_score,atol=1e-7)
assert np.allclose(rpair.tier_batting_overall_leaguewide_raw,pair.source_tier_raw,atol=1e-7)

rows=[]
def add(section,metric,vals,source,formula=''):
    rows.append(dict(section=section,metric=metric,okamoto=vals[0],tatsumi=vals[1],source=source,formula_or_note=formula))
for c in ['player_id','team','position','season','league','G','PA','AB','BA','OBP','SLG','OPS','H','1B','2B','3B','HR','R','RBI','SB','CS','BB','IBB','K','ISO_final','BABIP_final','BB%_final','K%_final','npb_intl_advanced_wRC+','npb1_advanced_wRC+','WAR','npb1_battedball_HR/FB','npb1_battedball_Hard%','npb1_battedball_Soft%','npb1_pitchvalue_wFA/C','npb1_pitchvalue_wFT/C','npb1_pitchvalue_wSI/C','npb1_advanced_wOBA']:
    add('source_stats',c,rpair[c].tolist(),str(TIER.relative_to(ROOT)))
for c in [c for c in raw if c.startswith('bat_') and c.endswith('_leaguewide')]:
    add('domestic_z',c,rpair[c].tolist(),'pipeline/stage2_tiering.py','z=(x-pool_mean)/population_sd; K and CS sign reversed; category mean then equal four-category mean')
for c in ['source_role','position_group','source_age_actual','acquisition_age','source_tier_raw','source_tier_percentile','domestic_reference_n','domestic_performance_score','performance_tier','fit_power','fit_offense','fit_fastball','trait_power','trait_offense','trait_fastball','elite_trait_score','league_strength_factor','acquisition_age_factor','evidence_seasons','career_first_team_volume','volume_reference','evidence_reliability','sample_reliability_score','farm_primary_proxy','unadjusted_scouting_score','league_adjusted_score','age_adjusted_score','recommendation_score','opportunity_rank','recommendation_rank','board_eligible','board_segment','mlb_acquisition_trait_gate']:
    add('score_or_gate',c,pair[c].tolist(),str(RANK.relative_to(ROOT)))
add('formula','domestic_weight',[.7,.7],'workbook_work/build_acquisition_model_v42.py')
add('formula','elite_weight',[.3,.3],'workbook_work/build_acquisition_model_v42.py')
for c,w in [('trait_power',.65),('trait_offense',.20),('trait_fastball',.15)]:
    add('elite_component',c+'_weighted',(pair[c]*w).tolist(),'workbook_work/build_acquisition_model_v4.py',f'{w} * {c}')
assert np.allclose(.65*pair.trait_power+.20*pair.trait_offense+.15*pair.trait_fastball,pair.elite_trait_score,atol=1e-7)

# Trait ingredient lineage, same league/year/role, no manual substitution.
fit=pd.read_csv(FIT,low_memory=False)
fp=fit[(fit.league=='NPB')&(fit.season==2025)&fit.player_name.isin(names)].copy()
assert fp.player_name.is_unique
fp=fp.set_index('player_name').loc[names]
for c in [c for c in fp if any(k in c for k in ['power_impact','overall_offensive_skill','fastball_adaptability'])]:
    add('trait_lineage',c,fp[c].tolist(),str(FIT.relative_to(ROOT)))
fitref=fit[(fit.league=='NPB')&(fit.season==2025)&fit.role.eq('batting')]
for c in ['power_impact','overall_offensive_skill','fastball_adaptability']:
    series=fitref[f'league_fit_{c}_z']
    calculated=(series.rank(method='first')-1)/series.notna().sum()*100
    assert np.allclose(calculated,fitref[f'league_fit_{c}_score'],equal_nan=True,atol=1e-7)
    add('trait_lineage',c+'_reference_n',[series.notna().sum()]*2,str(FIT.relative_to(ROOT)))
save(pd.DataFrame(rows),'okamoto_tatsumi_score_decomposition.csv')

# Independent category audit and exact additive raw-composite attribution.
cats=['contact','power','discipline','baserunning']
catrows=[]
for c in cats:
    col=f'bat_{c}_z_leaguewide';o,t=rpair[col]
    catrows.append(dict(category=c,okamoto_z=o,tatsumi_z=t,delta_z=o-t,contribution_to_raw_composite=(o-t)/4))
catdf=pd.DataFrame(catrows)
for metric,column in [('avg','BA'),('babip','BABIP_final'),('iso','ISO_final'),('slg','SLG'),('bb','BB%_final'),('k','K%_final'),('sb','SB'),('cs','CS')]:
    z=(raw[column]-raw[column].mean())/raw[column].std(ddof=0)
    if metric in ['k','cs']:z=-z
    assert np.allclose(z,raw[f'bat_z_{metric}_leaguewide'],equal_nan=True,atol=1e-7)
assert np.isclose(catdf.contribution_to_raw_composite.sum(),pair.source_tier_raw.iloc[0]-pair.source_tier_raw.iloc[1],atol=1e-8)
save(catdf,'raw_category_contributions.csv')

# Symmetric Shapley decomposition over five top-level terms. Sum equals O minus T.
terms=['domestic_performance_score','elite_trait_score','league_strength_factor','acquisition_age_factor','evidence_reliability']
o=pair.loc[names[0],terms].to_numpy(float);t=pair.loc[names[1],terms].to_numpy(float)
def calc(x):return (.7*x[0]+.3*x[1])*x[2]*x[3]*x[4]
phi=np.zeros(5)
for order in itertools.permutations(range(5)):
    x=t.copy();prev=calc(x)
    for j in order:
        x[j]=o[j];v=calc(x);phi[j]+=v-prev;prev=v
phi/=math.factorial(5)
assert np.isclose(phi.sum(),calc(o)-calc(t),atol=1e-9)
attrib=pd.DataFrame({'term':terms,'okamoto':o,'tatsumi':t,'contribution_O_minus_T':phi})
attrib['absolute_contribution_rank']=attrib.contribution_O_minus_T.abs().rank(method='min',ascending=False).astype(int)
attrib=attrib.sort_values('absolute_contribution_rank')
save(attrib,'score_gap_attribution.csv')
cf=[]
for j,term in enumerate(terms):
    for mode,value in [('equal_midpoint',(o[j]+t[j])/2),('equal_tatsumi',t[j]),('equal_okamoto',o[j]),('remove_term',0. if j<2 else 1.)]:
        a=o.copy();b=t.copy();a[j]=b[j]=value
        cf.append(dict(term=term,scenario=mode,common_value=value,okamoto_score=calc(a),tatsumi_score=calc(b),gap_O_minus_T=calc(a)-calc(b),okamoto_above=calc(a)>calc(b)))
save(pd.DataFrame(cf),'counterfactual_term_tests.csv')

# Career evidence: source years meeting existing evidence thresholds, not service years.
hist=[]
for p in sorted((ROOT/'Data_cleaning(tiering)/NPB').glob('npb_batting_*.csv')):
    yr=int(p.stem.rsplit('_',1)[1])
    if yr>2025:continue
    before[str(p.relative_to(ROOT))]=sha(p)
    h=pd.read_csv(p,usecols=lambda c:c in ['player_name','player_id','PA','G','season'],low_memory=False)
    for name in names:
        h2=h[h.player_name.eq(name)&h.PA.ge(50)].sort_values('PA').tail(1)
        for q in h2.to_dict('records'):hist.append(dict(**q,source_file=str(p.relative_to(ROOT))))
hist=pd.DataFrame(hist);save(hist,'career_evidence_years.csv')
for name in names:
    h=hist[hist.player_name.eq(name)]
    assert len(h)==pair.loc[name,'evidence_seasons']
    assert np.isclose(h.PA.sum(),pair.loc[name,'career_first_team_volume'])
    assert np.isclose(pair.loc[name,'evidence_reliability'],1.)

# Score-only intervention: hold gate decisions fixed and remove age multiplier.
d['score_without_age']=(base*d.league_strength_factor*d.evidence_reliability).fillna(0)
d['rank_without_age']=ranks(d.score_without_age)
d['rank_with_age']=d.opportunity_rank
d['rank_change_due_to_age']=d.rank_with_age-d.rank_without_age
d['absolute_rank_change']=d.rank_change_due_to_age.abs()
d['score_change_due_to_age']=d.recommendation_score-d.score_without_age
impactcols=['target_id','player_name','source_league','source_role','position_group','source_age_actual','acquisition_age','acquisition_age_factor','domestic_performance_score','elite_trait_score','evidence_reliability','score_without_age','recommendation_score','score_change_due_to_age','rank_without_age','rank_with_age','rank_change_due_to_age','absolute_rank_change','board_segment','board_eligible']
save(d[impactcols].sort_values('rank_with_age'),'age_factor_impact_707.csv')
top20=d[impactcols].sort_values(['absolute_rank_change','target_id'],ascending=[False,True]).head(20)
save(top20,'age_rank_movers_top20.csv')
slopes=[]
for a in range(min(18,int(d.acquisition_age.min())),max(45,int(d.acquisition_age.max()))+1):
    f=float(np.interp(a,knots,factors));n=float(np.interp(a+1,knots,factors))
    slopes.append(dict(acquisition_age=a,factor=f,next_age=a+1,next_factor=n,absolute_difference=n-f,relative_change_pct=(n/f-1)*100 if f else np.nan,rule='linear interpolation; endpoints clamped; missing age -> missing factor then score 0'))
save(pd.DataFrame(slopes),'age_coefficient_slope_table.csv')

# Similar cases: prespecified descriptive thresholds; same league/role and full career reliability.
# Batter OPS difference >= .100, or same SP/RP pitcher FIP advantage >= .75, 1 or 2 age gap.
inv=[];eligible_pairs=0
for league in ['NPB','KBO']:
    for role in ['batting','pitching']:
        g=d[d.source_league.eq(league)&d.source_role.eq(role)&d.evidence_reliability.ge(1-1e-8)&d.acquisition_age.between(24,34)]
        for a,b in itertools.permutations(g.to_dict('records'),2):
            if a['acquisition_age']-b['acquisition_age'] not in (1,2):continue
            if role=='pitching' and a['position_group']!=b['position_group']:continue
            metric='source_ops' if role=='batting' else 'source_fip'
            gap=(a.get(metric,np.nan)-b.get(metric,np.nan))*(1 if role=='batting' else -1)
            if not np.isfinite(gap) or gap<(.1 if role=='batting' else .75):continue
            eligible_pairs+=1
            if not (a['score_without_age']>b['score_without_age'] and a['recommendation_score']<b['recommendation_score']):continue
            same_known=a['position_group']==b['position_group'] and a['position_group'] not in ['UNKNOWN','',None]
            inv.append(dict(older_player=a['player_name'],younger_player=b['player_name'],league=league,role=role,older_position=a['position_group'],younger_position=b['position_group'],older_age=a['acquisition_age'],younger_age=b['acquisition_age'],metric=metric,older_metric=a[metric],younger_metric=b[metric],performance_advantage=gap,older_age_factor=a['acquisition_age_factor'],younger_age_factor=b['acquisition_age_factor'],older_score_no_age=a['score_without_age'],younger_score_no_age=b['score_without_age'],older_final=a['recommendation_score'],younger_final=b['recommendation_score'],older_rank=a['opportunity_rank'],younger_rank=b['opportunity_rank'],older_segment=a['board_segment'],younger_segment=b['board_segment'],same_position=same_known,both_career_reliability=1))
inversions=pd.DataFrame(inv).sort_values(['role','league','performance_advantage','older_player'],ascending=[True,True,False,True])
save(inversions,'similar_rank_inversions.csv')

# Distribution and compression. Never infer ratio-scale meaning from percentile ratios.
bands=[]
for label,lo,hi in [('all',0,1),('middle_50',.25,.75),('top_10',.9,1),('top_5',.95,1),('top_1',.99,1)]:
    a,b=ref.raw_composite.quantile([lo,hi]);h=ref[ref.raw_composite.between(a,b)]
    ds=h.domestic_score.max()-h.domestic_score.min();dx=h.raw_composite.max()-h.raw_composite.min()
    bands.append(dict(band=label,n=len(h),raw_min=h.raw_composite.min(),raw_max=h.raw_composite.max(),raw_span=dx,score_min=h.domestic_score.min(),score_max=h.domestic_score.max(),score_span=ds,points_per_raw_unit=ds/dx if dx else np.nan))
banddf=pd.DataFrame(bands);save(banddf,'score_distribution_bands.csv')
dec=[]
for i in range(10):
    a,b=ref.raw_composite.quantile([i/10,(i+1)/10]);h=ref[ref.raw_composite.ge(a)&(ref.raw_composite.le(b) if i==9 else ref.raw_composite.lt(b))]
    dec.append(dict(decile=i+1,n=len(h),raw_min=h.raw_composite.min(),raw_max=h.raw_composite.max(),score_min=h.domestic_score.min(),score_max=h.domestic_score.max(),secant_slope=(h.domestic_score.max()-h.domestic_score.min())/(h.raw_composite.max()-h.raw_composite.min())))
decdf=pd.DataFrame(dec);save(decdf,'compression_decile_slopes.csv')
comparison=[]
for c in ['OPS','npb_intl_advanced_wRC+','npb1_advanced_wRC+','ISO_final','WAR','tier_batting_overall_leaguewide_raw']:
    a,b=rpair[c]
    comparison.append(dict(metric=c,okamoto=a,tatsumi=b,difference=a-b,relative_difference_pct=(a/b-1)*100 if b and c!='tier_batting_overall_leaguewide_raw' else np.nan))
comparison.append(dict(metric='domestic_performance_score',okamoto=o[0],tatsumi=t[0],difference=o[0]-t[0],relative_difference_pct=np.nan))
comp=pd.DataFrame(comparison);save(comp,'raw_to_score_comparison.csv')

# Deterministic SVG scientific figure, no synthetic illustration.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="980" viewBox="0 0 1400 980">','<rect width="1400" height="980" fill="white"/>']
def txt(x,y,s,size=17,anchor='start'):svg.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="{size}" text-anchor="{anchor}" fill="#111">{escape(str(s))}</text>')
def ln(x,y,x2,y2,c='#777',w=1):svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
txt(45,38,'NPB 2025 BAT: frozen domestic reference pool (n = 240)',26)
def axes(x,y,w,h,xmin,xmax,ymin,ymax,title,xlabel,ylabel):
    txt(x,y-25,title,19);ln(x,y,x,y+h);ln(x,y+h,x+w,y+h)
    for v in np.linspace(xmin,xmax,6):
        xx=x+(v-xmin)/(xmax-xmin)*w;ln(xx,y+h,xx,y+h+5);txt(xx,y+h+25,f'{v:.2f}',13,'middle')
    for v in np.linspace(ymin,ymax,5):
        yy=y+h-(v-ymin)/(ymax-ymin)*h;ln(x-5,yy,x,yy);txt(x-9,yy+4,f'{v:.1f}',13,'end')
    txt(x+w/2,y+h+50,xlabel,16,'middle');txt(x,y-8,ylabel,13)
    return lambda a,b:(x+(a-xmin)/(xmax-xmin)*w,y+h-(b-ymin)/(ymax-ymin)*h)
for j,(col,title) in enumerate([('raw_composite','A. Raw composite distribution'),('domestic_score','B. Percentile score distribution')]):
    counts,edges=np.histogram(ref[col],bins=20)
    x=90+j*680;mapping=axes(x,115,560,290,edges[0],edges[-1],0,max(counts)*1.12,title,col,'players')
    for k,n in enumerate(counts):
        xx,yy=mapping(edges[k],n);xr,yb=mapping(edges[k+1],0)
        svg.append(f'<rect x="{xx}" y="{yy}" width="{max(1,xr-xx-2)}" height="{yb-yy}" fill="#aaa"/>')
    for ix,name in enumerate(names):
        v=pair.loc[name,'source_tier_raw' if j==0 else 'domestic_performance_score'];xx,_=mapping(v,0)
        ln(xx,115,xx,405,'#111',2 if ix==0 else 1)
        txt(x+20,135+23*ix,f'{name.split(",")[0]} = {v:.4f}',14)
for j,(col,title) in enumerate([('raw_composite','C. Tail flattening of empirical percentile map'),('OPS','D. OPS is not the domestic composite')]):
    x=90+j*680;xmin=ref[col].min();xmax=ref[col].max()
    mapping=axes(x,585,560,270,xmin,xmax,0,100,title,col,'domestic score')
    for a,b in zip(ref[col],ref.domestic_score):
        if not (np.isfinite(a) and np.isfinite(b)):continue
        xx,yy=mapping(a,b);svg.append(f'<circle cx="{xx}" cy="{yy}" r="2.5" fill="#999"/>')
    for i,name in enumerate(names):
        a=pair.loc[name,'source_tier_raw'] if j==0 else rpair.loc[name,'OPS'];xx,yy=mapping(a,pair.loc[name,'domestic_performance_score'])
        svg.append(f'<circle cx="{xx}" cy="{yy}" r="5" fill="white" stroke="#111" stroke-width="2"/>')
        txt(x+20,610+i*23,f'{name.split(",")[0]}: {a:.3f}, {pair.loc[name,"domestic_performance_score"]:.3f}',14)
txt(45,959,'Black markers: focal players. Percentiles preserve ordering, not distances. Scores and coefficients are unchanged.',17)
svg.append('</svg>');(OUT/'score_compression_distribution.svg').write_text('\n'.join(svg))

summary={'candidate_count':len(d),'reference_n':len(ref),'pair_final_gap':calc(o)-calc(t),'pair_no_age_gap':(.7*o[0]+.3*o[1])-(.7*t[0]+.3*t[1]),'break_even_okamoto_age_factor':calc(t)/(.7*o[0]+.3*o[1]),'similar_pair_qualifying_comparisons':eligible_pairs,'similar_inversions':len(inversions),'similar_inversions_excluding_focal':len(inversions[~((inversions.older_player==names[0])&(inversions.younger_player==names[1]))]),'same_position_inversions':int(inversions.same_position.sum()),'changed_ranks':int(d.rank_change_due_to_age.ne(0).sum()),'missing_age_n':int(d.acquisition_age.isna().sum()),'max_score_reproduction_error':float(np.max(np.abs(pred-d.recommendation_score))),'reference_z_pool_rows':len(raw),'shapley_sum':float(phi.sum())}
(OUT/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2))

compression=f'''# 국내 실력 점수 압축 진단

## 범위와 재현

2025 NPB BAT 기준집단 240명. PA ≥ 50, 포지션 P 제외. 두 선수 모두 이 동일 집단을 사용한다. CF와 3B는 최종 국내 백분위 집단을 나누지 않는다.
단, 상류 Z 점수는 stage2에서 원본 NPB 타격 {len(raw)}행 전체를 대상으로 산출된다. 최종 백분위 기준집단만 240명으로 좁혀졌으며 Z 자체는 재표준화되지 않았다. 따라서 두 층의 비교집단을 혼동하면 안 된다.

국내 raw = (컨택 Z + 파워 Z + 선구안 Z + 주루 Z)/4.
국내 점수 = 100 × (raw보다 작은 기준행 수 + 0.5 × 같은 기준행 수)/240.
방향은 높을수록 우수. 원본 source_tier_percentile은 100에서 이를 뺀 역방향 값이다.

![분포와 변환](score_compression_distribution.png)

## 상위 꼬리와 중앙부

구간은 raw의 경험적 분위수로 선정한다. 상위 1%는 소수 행이라 국소 기울기가 불안정하다.

{table(banddf)}

{table(decdf)}

백분위는 순서에 일정 점수 간격을 주므로, raw 간격이 넓은 꼬리에서는 같은 raw 증가당 점수 증가가 작다. 이는 특정 선수 이름과 무관한 척도 성질이다. 경험분포이므로 매 구간에서 단조롭게 기울기가 줄어드는 것은 아니다. 점수 히스토그램이 대체로 균일한 것도 정상이다. 이는 오류나 같은 값으로의 하드캡과 다르다.

## 원자료와 변환 후 차이

{table(comp)}

OPS와 국내 점수는 동일 개념도 동일 단위도 아니다. OPS 차이의 퍼센트와 점수 차이만으로 압축률을 정의하지 않는다. 변환 자체의 압축은 위 raw→백분위 기울기로 판단한다. wRC+는 제공자별 값을 함께 제시했고 하나로 섞지 않았다.

## 백분위 이전의 주루 상쇄

{table(catdf)}

타츠미의 주루 Z는 2.193484, 오카모토는 -0.163968이다. SB/CS의 원시 개수를 Z로 바꾼 뒤 두 개 평균을 내고 전체 점수의 1/4로 넣는다. 이 주루 항은 오카모토의 컨택·파워·선구안 우위 합계를 상당 부분 상쇄한다. 이는 백분위 압축과 별도의 효과다. 수비/포지션 보정 raw는 이 추천 점수의 국내 항에 사용되지 않는다.

## 결론

상위권의 raw 차이를 백분위가 작게 표현하는 현상은 기준집단 전반에서 확인된다. 그러나 두 선수의 OPS 차이가 거의 사라지는 이유를 백분위 하나로 설명하면 틀린다. 먼저 균등 카테고리 합성이 주루로 타격 차이를 상쇄하고, 이어 상위 꼬리에서 raw 차이가 국내 점수 0.416667점으로 표현된다. 최종 역전은 그 뒤 나이 계수에서 발생한다. 이 문서는 진단이며 대체 척도를 배포하지 않았다.
'''
(OUT/'score_compression_analysis.md').write_text(compression)

after={p:sha(ROOT/p) for p in before}
assert before==after
(OUT/'input_hashes.json').write_text(json.dumps({'before':before,'after':after,'unchanged':before==after},indent=2))
print(json.dumps(summary,indent=2))
print(attrib.to_string(index=False))
print(banddf.to_string(index=False))
print(inversions.head(8).to_string(index=False))

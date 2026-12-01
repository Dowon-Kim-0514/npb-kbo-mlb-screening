
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Isolated aging sensitivity study. Never writes to production paths."""
from pathlib import Path
import hashlib, json, math, os
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=_config.ROOT
PY_SEED=20261002
AGES=np.arange(18,46)
RANK=ROOT/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv'
DIAG=ROOT/'outputs/okamoto_tatsumi_diagnosis_20261002'
def save(x,n): x.to_csv(OUT/n,index=False,float_format='%.12g')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def manifest():
    dirs=['outputs','Data_cleaning(integration)','Data_cleaning(tiering)','Data_cleaning_2(with_fee)','pipeline','workbook_work','App(scouting_report_site)','analysis_work/raw_extract']
    result={}
    for d in dirs:
        for parent,subs,files in os.walk(ROOT/d):
            subs[:]=[s for s in subs if s not in ['node_modules','.git','__pycache__',OUT.name]]
            for name in files:
                p=Path(parent)/name
                result[str(p.relative_to(ROOT))]=sha(p)
    return result
if not (OUT/'integrity_before.json').exists():
    (OUT/'integrity_before.json').write_text(json.dumps(manifest(),indent=2))
def pick(d,cols):
    s=pd.Series(np.nan,index=d.index)
    for c in cols:
        if c in d: s=s.fillna(pd.to_numeric(d[c],errors='coerce'))
    return s
panels=[];audit=[]
for league in ['MLB','NPB','KBO']:
    folder=ROOT/'Data_cleaning(integration)'/league
    if league=='NPB': folder=ROOT/'outputs/npb_age_patch_v2_20260812/Data_cleaning(integration)/NPB'
    for role in ['batting','pitching']:
        for p in sorted(folder.glob(f'{league.lower()}_{role}_*.csv')):
            d=pd.read_csv(p,low_memory=False); y=int(p.stem[-4:])
            z=pd.DataFrame({'id':league+':'+d.player_id.astype(str),'name':d.player_name,'age':pick(d,['age']), 'year':y,'league':league,'role':role})
            z['volume']=pick(d,['pa','PA']) if role=='batting' else pick(d,['IP_decimal'])
            z['metric']=pick(d,['adv_OPS','advanced_OPS','OPS','on_base_plus_slg']) if role=='batting' else pick(d,['FIP_final'])
            z['war']=pick(d,['WAR','value_WAR','npb1_value_WAR','npb1_dashboard_WAR'])
            z['source_file']=str(p.relative_to(ROOT))
            # Explicitly validate NPB regular-season provenance against raw ProEye IDs.
            if league=='NPB':
                rp=ROOT/f'analysis_work/raw_extract/dataset/NPB/Player {role.title()} Stats/player_{role}_stats_en_{y}.csv'
                r=pd.read_csv(rp,low_memory=False)
                good=set(pd.to_numeric(r.loc[r['Game Type'].eq('Regular Season'),'PlayerID'],errors='coerce').dropna().astype(int).astype(str))
                z=z[d.player_id.astype(str).str.replace(r'\.0$','',regex=True).isin(good)]
            valid=z.age.between(18,45)&z.metric.gt(0)&np.isfinite(z.metric)&z.volume.ge(100 if role=='batting' else 30)
            audit.append({'league':league,'role':role,'year':y,'raw_rows':len(d),'age_present':int(z.age.notna().sum()),'valid_rows':int(valid.sum()),'path':str(p.relative_to(ROOT))})
            panels.append(z[valid])
panel=pd.concat(panels,ignore_index=True)
assert not panel.duplicated(['id','role','year']).any(), 'Duplicated player season: requires explicit aggregation'
# Reject inconsistent longitudinal age identities rather than repairing silently.
panel['birth_year_proxy']=panel.year-panel.age
span=panel.groupby('id').birth_year_proxy.agg(lambda s:s.max()-s.min())
bad=set(span[span>1].index)
save(panel[panel.id.isin(bad)],'excluded_age_inconsistent.csv')
panel=panel[~panel.id.isin(bad)].copy()
panel['log_raw']=np.where(panel.role.eq('batting'),np.log(panel.metric),-np.log(panel.metric))
panel['weighted_log']=panel.log_raw*panel.volume
g=panel.groupby(['league','role','year'])
panel['year_mean']=g.weighted_log.transform('sum')/g.volume.transform('sum')
panel['y']=panel.log_raw-panel.year_mean
save(pd.DataFrame(audit),'source_availability.csv')
save(panel,'estimation_player_seasons.csv')
# Earlier NPB recovered ages are disproportionately known future MLB movers.
# Exclude that selected historical slice from population aging estimation.
panel=panel[~(panel.league.eq('NPB')&panel.year.lt(2019))].copy()
panel['actual_exposure']=panel.volume
# Common-curve exposure weights use full-season equivalents, not PA + innings.
panel['volume']=panel.volume/np.where(panel.role.eq('batting'),600,180)
save(panel,'primary_estimation_panel.csv')

def pairs(d):
    nxt=d[['id','year','age','y','volume']].copy()
    nxt['year']-=1
    p=d.merge(nxt,on=['id','year'],suffixes=('','_next'))
    p=p[np.isclose(p.age_next,p.age+1)].copy()
    p['delta']=p.y_next-p.y
    p['w']=2/(1/p.volume+1/p.volume_next)
    return p

def design(age):
    a=np.asarray(age,dtype=float)-28
    return np.column_stack([a,a*a])
def fit_fe(d):
    # Weighted within-player transform, no unidentified full year fixed effects.
    z=d[['id','y','volume','age']].copy()
    z['x1']=z.age-28; z['x2']=z.x1**2
    sw=z.groupby('id').volume.transform('sum')
    arr=[]
    for c in ['x1','x2','y']:
        z['tmp']=z[c]*z.volume
        arr.append(z[c].to_numpy()-(z.groupby('id').tmp.transform('sum')/sw).to_numpy())
    x=np.column_stack(arr[:2]); yy=arr[2]; w=z.volume.to_numpy()
    return np.linalg.lstsq(x*np.sqrt(w[:,None]),yy*np.sqrt(w),rcond=None)[0]
def fit_delta(d,ipw=False):
    p=pairs(d); w=p.w.to_numpy().copy(); diagnostic={}
    if ipw:
        # Observed-covariate selection correction only; unobserved injury/ability remains MNAR.
        risk=d[d.year<d.year.max()].copy()
        ids=set(zip(p.id,p.year))
        response=np.array([int((i,y) in ids) for i,y in zip(risk.id,risk.year)])
        def rawx(z): return np.column_stack([z.age-28,(z.age-28)**2,z.y,np.log(z.volume)])
        rx=rawx(risk); mu=rx.mean(0); sd=rx.std(0); sd[sd==0]=1
        x=np.column_stack([np.ones(len(rx)),(rx-mu)/sd]); b=np.zeros(x.shape[1])
        for _ in range(40):
            pr=1/(1+np.exp(-np.clip(x@b,-25,25)))
            ww=np.maximum(pr*(1-pr),1e-6)
            h=x.T@(ww[:,None]*x)+np.diag([1e-8,1,1,1,1])
            step=np.linalg.solve(h,x.T@(response-pr)-np.r_[0,b[1:]])
            b+=step
            if np.max(abs(step))<1e-8: break
        px=np.column_stack([np.ones(len(p)),(rawx(p)-mu)/sd])
        prob=1/(1+np.exp(-np.clip(px@b,-25,25)))
        iw=1/np.maximum(prob,.1);w*=iw
        diagnostic={'risk_n':len(risk),'survival_rate':float(response.mean()),'ipw_max':float(iw.max()),'ipw_ess':float(iw.sum()**2/(iw@iw))}
    p['fit_w']=w;p['wd']=w*p.delta
    grouped=p.groupby('age').agg(weight=('fit_w','sum'),wd=('wd','sum'),n=('id','size')).reset_index()
    grouped['mean_delta']=grouped.wd/grouped.weight
    # First difference of quadratic: b1+b2*(2*(age-28)+1).
    x=design(grouped.age+1)-design(grouped.age)
    b=np.linalg.lstsq(x*np.sqrt(grouped.weight.to_numpy()[:,None]),grouped.mean_delta*np.sqrt(grouped.weight),rcond=None)[0]
    return b,grouped,diagnostic

curves={}; comparisons=[]; bins=[]; ipwdiag=[]
methods=['delta','delta_ipw','player_FE']
for league in ['MLB','NPB','KBO','POOLED']:
    for role in ['batting','pitching','shared']:
        d=panel if league=='POOLED' else panel[panel.league.eq(league)]
        if role!='shared': d=d[d.role.eq(role)]
        # Shared curves keep two-way players' batting and pitching intercepts separate.
        d=d.copy();d['id']=d.id+':'+d.role
        train=d[d.year<=2021];test=pairs(d[d.year>=2022])
        for method in methods:
            if method=='player_FE': b=fit_fe(d);bt=fit_fe(train)
            else:
                b,bins_,di=fit_delta(d,method=='delta_ipw');bt,_,_=fit_delta(train,method=='delta_ipw')
                bins_.insert(0,'method',method);bins_.insert(0,'role',role);bins_.insert(0,'league',league);bins.append(bins_)
                if di: ipwdiag.append(dict(league=league,role=role,**di))
            curves[league,role,method]=b
            err=test.delta.to_numpy()-(design(test.age+1)-design(test.age))@bt
            ga=design(AGES)@b;peak=int(AGES[ga.argmax()])
            comparisons.append(dict(league=league,role=role,method=method,player_seasons=len(d),players=d.id.nunique(),pairs=len(pairs(d)),test_pairs=len(test),test_mae=float(np.average(abs(err),weights=test.w)),test_rmse=float(np.sqrt(np.average(err**2,weights=test.w))),peak_age=peak,beta_linear=b[0],beta_quadratic=b[1],boundary_peak=peak in [18,45]))
comp=pd.DataFrame(comparisons)
save(comp,'method_comparison.csv');save(pd.concat(bins),'delta_age_bins.csv');save(pd.DataFrame(ipwdiag),'survival_correction_audit.csv')
print(comp.to_string(index=False),flush=True)

# Model choice is performed on MLB held-out changes, before reading target rankings.
cross=[]
for league in ['MLB','NPB','KBO','POOLED']:
    for method in methods:
        for shape in ['separate','shared']:
            for role in ['batting','pitching']:
                src=panel if league=='POOLED' else panel[panel.league.eq(league)]
                if shape=='separate': src=src[src.role.eq(role)]
                src=src.copy();src['id']=src.id+':'+src.role
                src=src[src.year<=2021]
                b=fit_fe(src) if method=='player_FE' else fit_delta(src,method=='delta_ipw')[0]
                test=pairs(panel[(panel.league=='MLB')&(panel.role==role)&(panel.year>=2022)])
                e=test.delta.to_numpy()-(design(test.age+1)-design(test.age))@b
                cross.append(dict(league=league,method=method,shape=shape,role=role,test_pairs=len(test),mae=np.average(abs(e),weights=test.w),rmse=np.sqrt(np.average(e*e,weights=test.w))))
cross=pd.DataFrame(cross);save(cross,'mlb_out_of_time_source_comparison.csv')

# Cluster bootstrap: resample players, preserving complete careers and weights.
def fe_bootstrap(d,n=500):
    d=d.copy();x=design(d.age);w=d.volume.to_numpy();y=d.y.to_numpy()
    ids,ii=np.unique(d.id,return_inverse=True);k=len(ids)
    sw=np.bincount(ii,weights=w)
    xm=np.column_stack([np.bincount(ii,weights=w*x[:,j])/sw for j in range(2)])
    ym=np.bincount(ii,weights=w*y)/sw
    x=x-xm[ii];y=y-ym[ii]
    xx=np.zeros((k,2,2));xy=np.zeros((k,2))
    for j in range(2):
        xy[:,j]=np.bincount(ii,weights=w*x[:,j]*y,minlength=k)
        for t in range(2): xx[:,j,t]=np.bincount(ii,weights=w*x[:,j]*x[:,t],minlength=k)
    rng=np.random.default_rng(PY_SEED);bb=[]
    for _ in range(n):
        ix=rng.integers(0,k,k);bb.append(np.linalg.lstsq(xx[ix].sum(0),xy[ix].sum(0),rcond=None)[0])
    return np.array(bb)
boots={};role_ci=[]
for role in ['batting','pitching','shared']:
    d=panel[panel.league.eq('MLB')].copy()
    if role!='shared': d=d[d.role.eq(role)]
    d['id']=d.id+':'+d.role
    boots[role]=fe_bootstrap(d)
    vals=design(AGES)@boots[role].T
    factors=np.exp(vals-vals.max(0))
    peaks=AGES[vals.argmax(0)]
    for j,age in enumerate(AGES):
        role_ci.append(dict(role=role,age=age,coefficient_lo=np.quantile(factors[j],.025),coefficient_hi=np.quantile(factors[j],.975),peak_lo=np.quantile(peaks,.025),peak_hi=np.quantile(peaks,.975)))
save(pd.DataFrame(role_ci),'mlb_FE_cluster_bootstrap_500.csv')
def coefficients(b,ages=AGES):
    return np.exp(design(np.clip(ages,18,45))@b-(design(AGES)@b).max())
g1=design(AGES)@boots['batting'].T;g2=design(AGES)@boots['pitching'].T
diff35=np.exp(g1[AGES==35]-g1.max(0)).ravel()-np.exp(g2[AGES==35]-g2.max(0)).ravel()
lo,hi=np.quantile(diff35,[.025,.975])
fe_cross=cross[(cross.league=='MLB')&(cross.method=='player_FE')].groupby('shape').mae.mean()
# Predefined conservative simplicity rule: split only with supported age35 difference
# AND improved held-out mean error. A failure to reject is not proof of equality.
split=bool((lo>0 or hi<0) and fe_cross['separate']<fe_cross['shared'])
selected_shape='separate' if split else 'shared'
mlb_scores=cross[(cross.league=='MLB')&(cross['shape']==selected_shape)].groupby('method').mae.mean()
# Differences below 0.001 absolute log-rate MAE are treated as practically tied.
# Prefer within-player FE in a tie; uncorrected delta predicts selected survivors.
best=mlb_scores.idxmin()
selected_method='player_FE' if mlb_scores.player_FE<=mlb_scores.min()+.001 else best
selected_league='MLB'  # Target-population priority; transport diagnostics are recorded.
selection=dict(league=selected_league,method=selected_method,shape=selected_shape,role_age35_difference_ci=[lo,hi],fe_role_mae=fe_cross.to_dict(),method_mae=mlb_scores.to_dict(),seed=PY_SEED)
(OUT/'selection.json').write_text(json.dumps(selection,indent=2))
cr=[]
for (league,role,method),b in curves.items():
    c=coefficients(b)
    for age,coef in zip(AGES,c): cr.append(dict(league=league,role=role,method=method,age=age,relative_log_performance=(design([age])@b).item(),coefficient=coef,peak_age=int(AGES[c.argmax()]),selected=league==selected_league and method==selected_method and (role!='shared' if split else role=='shared')))
save(pd.DataFrame(cr),'aging_curve_by_role.csv')

d=pd.read_csv(RANK,usecols=lambda c:c not in {'risk_flags','contract_comps','contract_comp_details'} and not c.startswith('contract_'),low_memory=False)
assert len(d)==707 and d.target_id.is_unique
base=(.7*d.domestic_performance_score+.3*d.elite_trait_score)*d.league_strength_factor*d.evidence_reliability
old=(base*d.acquisition_age_factor).fillna(0)
assert np.allclose(old,d.recommendation_score,atol=1e-7)
def rank(s):
    x=d[['target_id','domestic_performance_score']].copy();x['score']=s
    x=x.sort_values(['score','domestic_performance_score','target_id'],ascending=[False,False,True])
    return pd.Series(np.arange(1,len(x)+1),index=x.index).reindex(d.index)
assert (rank(old)==d.opportunity_rank).all()
newcoef=pd.Series(np.nan,index=d.index)
coeftab=[]
for role in ['batting','pitching']:
    b=curves[selected_league,role if split else 'shared',selected_method]
    ix=d.source_role.eq(role)&d.acquisition_age.notna()
    newcoef.loc[ix]=coefficients(b,d.loc[ix,'acquisition_age'].to_numpy())
    oldc=np.interp(AGES,[18,24,27,28,29,30,31,32,33,34,35,45],[1,1,1,.95,.9,.82,.70,.55,.35,.15,0,0])
    nc=coefficients(b)
    for j,a in enumerate(AGES):
        coeftab.append(dict(role=role,age=a,old_coefficient=oldc[j],new_coefficient=nc[j],old_adjacent_change_pct=100*(oldc[j]/oldc[j-1]-1) if j and oldc[j-1]>0 else np.nan,new_adjacent_change_pct=100*(nc[j]/nc[j-1]-1) if j else np.nan,tail_extrapolation=a<22 or a>39))
save(pd.DataFrame(coeftab),'age_coefficient_old_vs_new.csv')
new=(base*newcoef).fillna(0)
def eligible(scores,gate35=True):
    a=d.acquisition_age
    return (a.notna()&a.ge(24)&(a.lt(35) if gate35 else True)&d.evidence_seasons.ge(3)&d.source_tier_percentile.lt(30)&d.mlb_acquisition_trait_gate&~d.farm_primary_proxy.fillna(False)&d.sample_reliability_score.ge(45)&d.evidence_reliability.ge(.65)&scores.ge(60))
assert (eligible(old)==d.board_eligible).all()
keepcols=['target_id','player_name','source_league','source_role','position_group','source_age_actual','acquisition_age','domestic_performance_score','elite_trait_score','league_strength_factor','evidence_reliability','evidence_seasons','sample_reliability_score','farm_primary_proxy','mlb_acquisition_trait_gate','source_ops','source_fip','source_pa','source_ip','board_segment','board_eligible','recommendation_rank']
z=d[[c for c in keepcols if c in d]].copy()
z['score_no_age']=base;z['old_age_factor']=d.acquisition_age_factor;z['new_age_factor']=newcoef
z['old_score']=old;z['new_score']=new;z['old_rank']=rank(old);z['new_rank']=rank(new)
z['rank_improvement']=z.old_rank-z.new_rank;z['new_board_eligible']=eligible(new)
z['new_recommendation_rank']=z.loc[eligible(new),'new_rank'].rank(method='first')
z['new_board_segment']=np.select([d.acquisition_age.ge(35),d.acquisition_age.isna(),d.evidence_seasons.lt(3)|d.acquisition_age.lt(24),eligible(new)],['Veteran review','Age unverified','Long-term Prospect Watch','Recommended'],default='Watchlist')
save(z.sort_values('new_rank'),'ranking_change_707.csv')
save(z.loc[z.rank_improvement.abs().sort_values(ascending=False).index].head(20),'largest_20_rank_changes.csv')
save(z[z.player_name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])],'okamoto_tatsumi_before_after.csv')
top=z.sort_values('new_rank').head(30).copy()
top['new_to_top30']=top.old_rank.gt(30)
top['review_flags']=top.apply(lambda r:'; '.join(k for k,v in [('35+ manual review only',r.acquisition_age>=35),('trait gate fails',not r.mlb_acquisition_trait_gate),('limited career',r.evidence_seasons<3),('farm proxy',bool(r.farm_primary_proxy)),('low season sample',r.sample_reliability_score<45)] if v) or 'No automatic red flag; not a scouting endorsement',axis=1)
save(top,'top30_sanity_review.csv')
save(z[eligible(new)].sort_values('new_rank').head(30),'recommended_top30.csv')
inv=pd.read_csv(DIAG/'similar_rank_inversions.csv');assert len(inv)==83
lookup=z.set_index(['source_league','source_role','player_name'])
assert lookup.index.is_unique
for side in ['older','younger']:
    for col in ['new_age_factor','new_score','new_rank']:
        inv[side+'_'+col]=[lookup.loc[(r.league,r.role,getattr(r,side+'_player')),col] for r in inv.itertuples()]
inv['resolved']=inv.older_new_score>inv.younger_new_score
inv['new_score_gap']=inv.older_new_score-inv.younger_new_score
inv['remaining_reason']=np.where(inv.resolved,'Resolved','Residual estimated age penalty exceeds pre-age composite advantage; OPS/FIP is not the composite target')
save(inv,'inversion_resolution_83pairs.csv')
policies=[]
for label,s,g35 in [('old_zero35',old,True),('estimated_pure_gate35',new,True),('estimated_pure_no_gate35',new,False),('estimated_times_old_policy',new*d.acquisition_age_factor.fillna(0),True)]:
    rr=rank(s);en=eligible(s,g35)
    policies.append(dict(policy=label,eligible=int(en.sum()),eligible_age35plus=int((en&d.acquisition_age.ge(35)).sum()),score_top30_age35plus=int((rr.le(30)&d.acquisition_age.ge(35)).sum()),score_zero=int(s.eq(0).sum()),okamoto_score=float(s[d.player_name.eq('Okamoto, Kazuma')].iloc[0]),tatsumi_score=float(s[d.player_name.eq('Tatsumi, Ryosuke')].iloc[0])))
save(pd.DataFrame(policies),'policy_alternatives.csv')
z['age_group']=pd.cut(z.acquisition_age,[0,23,27,30,34,100],labels=['18-23','24-27','28-30','31-34','35+'])
ag=z.groupby('age_group',observed=False).agg(n=('target_id','size'),mean_rank_improvement=('rank_improvement','mean'),median_rank_improvement=('rank_improvement','median'),mean_old_score=('old_score','mean'),mean_new_score=('new_score','mean'))
save(ag.reset_index(),'age_group_rank_changes.csv')
summary=dict(selection=selection,pair=z[z.player_name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])][['player_name','old_score','new_score','old_rank','new_rank']].to_dict('records'),resolved=int(inv.resolved.sum()),pairs=83,top30_35plus=int(top.acquisition_age.ge(35).sum()),top30_new=int(top.new_to_top30.sum()),age_missing=int(d.acquisition_age.isna().sum()),policies=policies)
(OUT/'results_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)

# FanGraphs Value WAR is a sensitivity endpoint, not a new production target.
warrows=[]
for role in ['batting','pitching']:
    w=panel[(panel.league=='MLB')&(panel.role==role)&panel.war.notna()].copy()
    w['rate']=w.war/w.volume
    w['tmp']=w.rate*w.volume
    yr=w.groupby('year')
    w['y']=w.rate-yr.tmp.transform('sum')/yr.volume.transform('sum')
    b=fit_fe(w)
    for age,val in zip(AGES,design(AGES)@b):
        warrows.append(dict(role=role,age=age,war_per_full_season_age_effect_relative_age28=val,peak_age=int(AGES[(design(AGES)@b).argmax()]),player_seasons=len(w),unit='WAR/600 PA' if role=='batting' else 'WAR/180 IP'))
save(pd.DataFrame(warrows),'fangraphs_value_WAR_sensitivity.csv')

# Literal cumulative delta, separate from the smoothed quadratic used above.
cum=[]
for (league,role,method),q in pd.concat(bins).groupby(['league','role','method']):
    q=q.sort_values('age');value=0.;last=None;segment=0
    for r in q.itertuples():
        if last is None or r.age!=last+1: value=0.;segment+=1
        cum.append(dict(league=league,role=role,method=method,age=r.age,segment=segment,cumulative_log_change=value,pairs_in_next_delta=r.n))
        value+=r.mean_delta;last=r.age
    cum.append(dict(league=league,role=role,method=method,age=last+1,segment=segment,cumulative_log_change=value,pairs_in_next_delta=0))
save(pd.DataFrame(cum),'delta_unsmoothed_cumulative.csv')
support=panel.groupby(['league','role','age']).agg(player_seasons=('id','size'),players=('id','nunique'),actual_exposure=('actual_exposure','sum')).reset_index()
save(support,'age_support_counts.csv')

# Coefficient interpretation check; not a change to the requested selected scheme.
norm=[]
for label in ['peak_relative','one_year_forward_ratio']:
    c=pd.Series(np.nan,index=d.index)
    for role in ['batting','pitching']:
        ix=d.source_role.eq(role)&d.acquisition_age.notna()
        b=curves['MLB',role if split else 'shared',selected_method]
        age=d.loc[ix,'acquisition_age'].to_numpy()
        c.loc[ix]=coefficients(b,age) if label=='peak_relative' else np.exp((design(age)-design(age-1))@b)
    s=(base*c).fillna(0);rr=rank(s)
    ss=z[['source_league','source_role','player_name']].copy();ss['s']=s;ss=ss.set_index(['source_league','source_role','player_name']).s
    resolved=sum(ss.loc[(r.league,r.role,r.older_player)]>ss.loc[(r.league,r.role,r.younger_player)] for r in inv.itertuples())
    norm.append(dict(normalization=label,okamoto_score=s[d.player_name.eq('Okamoto, Kazuma')].iloc[0],tatsumi_score=s[d.player_name.eq('Tatsumi, Ryosuke')].iloc[0],resolved=resolved,eligible=int(eligible(s).sum()),top30_age35plus=int((rr.le(30)&d.acquisition_age.ge(35)).sum())))
save(pd.DataFrame(norm),'normalization_sensitivity.csv')

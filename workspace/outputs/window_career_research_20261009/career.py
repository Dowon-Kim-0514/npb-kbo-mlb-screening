
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Censor-aware, restricted-horizon MLB career scenarios; no lifetime/contract claims."""
from pathlib import Path
import hashlib,json,re,unicodedata,itertools
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;R=_config.ROOT;SEED=20261009
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
def norm(v):
    if pd.isna(v):return ''
    s=str(v)
    if ',' in s:a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
def part(s):return int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%3
q=pd.read_csv(R/'outputs/aging_curve_research_20261002/primary_estimation_panel.csv')
q=q[q.league.eq('MLB')].copy();q['level']=q.groupby(['role','year']).y.rank(pct=True)
q['partition']=q.id.map(part)

# Attendance is any documented MLB appearance, even if too small to enter the aging panel.
attendance=[]
for role in ['batting','pitching']:
    for path in sorted((R/'Data_cleaning(integration)/MLB').glob(f'mlb_{role}_*.csv')):
        year=int(path.stem[-4:])
        if not 2015<=year<=2025:continue
        f=pd.read_csv(path,usecols=lambda c:c in ['player_id','player_name','pa','PA','IP_decimal','IP'],low_memory=False)
        volume=f['pa'] if 'pa' in f else f['PA'] if 'PA' in f else f['IP_decimal'] if 'IP_decimal' in f else f['IP']
        f=f[pd.to_numeric(volume,errors='coerce').gt(0)]
        attendance.extend(dict(id='MLB:'+str(i).removesuffix('.0'),name=n,year=year) for i,n in zip(f.player_id,f.player_name))
a=pd.DataFrame(attendance).drop_duplicates(['id','year']);a['norm']=a.name.map(norm)
present=set(zip(a.id,a.year));years=a.groupby('id').year.apply(lambda s:set(s)).to_dict()
mapping=pd.read_csv(R/'outputs/npb_kbo_to_mlb_mapping_20260805/npb_kbo_to_mlb_confirmed.csv')
names=set(mapping.mlb_name.map(norm))|set(mapping.player_name.map(norm))
transfer_ids=set(a.loc[a.norm.isin(names),'id'])
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
held_names=set(h.loc[h.source_season.ge(2020),'player_name'].map(norm))
held_ids=set(a.loc[a.norm.isin(held_names),'id'])
q['is_transfer']=q.id.isin(transfer_ids)

# Training cutoff2019, selection landmark2020 (only2021 outcome), evaluation2022+.
# These are auxiliary splits because the mandated <=2014 development period has zero age data.
train=q[q.year.le(2019)&q.partition.eq(0)&~q.id.isin(held_ids)].copy()
select=q[q.year.eq(2020)&q.partition.eq(1)&~q.id.isin(held_ids)].copy()
evaluate=q[q.year.ge(2022)&q.partition.eq(2)].copy()
def proxy_end(frame,cutoff):
    z=frame.copy();dur=[];event=[]
    for x in z.itertuples():
        observed=[y for y in years[x.id] if x.year<=y<=cutoff]
        last=max(observed)
        confirmed=last<=cutoff-2
        dur.append(last-x.year+1 if confirmed else last-x.year)
        event.append(confirmed)
    z['duration']=dur;z['event']=event
    return z
train=proxy_end(train,2019)
def features(f):
    age=f.age.to_numpy(float);level=f.level.to_numpy(float)
    return np.column_stack([age,age**2,level,np.log1p(f.actual_exposure.to_numpy(float)),f.role.eq('pitching').astype(float)])
def fit_logit(x,y,alpha=1,weights=None):
    w=np.ones(len(y)) if weights is None else weights
    beta=np.zeros(x.shape[1]);pen=np.eye(x.shape[1])*alpha;pen[0,0]=1e-8
    for _ in range(35):
        p=1/(1+np.exp(-np.clip(x@beta,-25,25)));v=np.maximum(p*(1-p),1e-6)*w
        step=np.linalg.solve(x.T@(v[:,None]*x)+pen,x.T@(w*(y-p))-pen@beta)
        beta+=step
        if np.max(np.abs(step))<1e-7:break
    return beta
def km_curve(duration,event,weights=None):
    weights=np.ones(len(duration)) if weights is None else weights
    value=1.;answer=[]
    for t in range(1,4):
        risk=weights[duration>=t].sum();events=weights[(duration==t)&event].sum()
        if risk==0:answer.append(np.nan);continue
        value*=1-events/risk;answer.append(value)
    return np.asarray(answer)
models={};rows=[]
for population in ['MLB_all','MLB_transfers']:
    f=train if population=='MLB_all' else train[train.is_transfer]
    if not len(f):
        rows.append(dict(population=population,method='no_data',n_rows=0,n_players=0));continue
    xx=features(f);mu=xx.mean(0);sd=xx.std(0);sd[sd<1e-8]=1.;xs=(xx-mu)/sd
    for method in ['pooled_KM','conditional_KM100','conditional_KM300','attendance_logit1','attendance_logit10']:
        obj=dict(population=population,method=method,train=f,mu=mu,sd=sd,xs=xs)
        if method.startswith('attendance'):
            alpha=1 if method.endswith('1') else 10
            fits=[];horizon_n=[]
            for horizon in [1,2,3]:
                known=f.year.add(horizon).le(2019).to_numpy()
                y=np.array([int((i,int(yr+horizon)) in present) for i,yr in zip(f.id,f.year)],float)
                design=np.column_stack([np.ones(known.sum()),xs[known]])
                fits.append(fit_logit(design,y[known],alpha) if known.sum()>=10 else None)
                horizon_n.append(int(known.sum()))
            obj.update(fits=fits,alpha=alpha,horizon_n=horizon_n)
        models[population+'__'+method]=obj
        rows.append(dict(population=population,method=method,n_rows=len(f),n_players=f.id.nunique(),events=int(f.event.sum()),right_censored=int((~f.event).sum()),MLB_year_start=int(f.year.min()),MLB_year_end=int(f.year.max())))
save(pd.DataFrame(rows),'career_model_populations.csv')

def predict(obj,f,cluster_weights=None):
    tr=obj['train'];xs=obj['xs'];target=(features(f)-obj['mu'])/obj['sd'];meth=obj['method']
    if meth.startswith('attendance'):
        pp=[]
        for horizon,beta in zip([1,2,3],obj['fits']):
            if cluster_weights is not None:
                known=tr.year.add(horizon).le(2019).to_numpy()
                y=np.array([int((i,int(yr+horizon)) in present) for i,yr in zip(tr.id,tr.year)],float)
                design=np.column_stack([np.ones(known.sum()),xs[known]])
                beta=fit_logit(design,y[known],obj['alpha'],cluster_weights[known]) if known.sum()>=10 else None
            pp.append(np.full(len(f),np.nan) if beta is None else 1/(1+np.exp(-np.clip(np.column_stack([np.ones(len(f)),target])@beta,-25,25))))
        return np.column_stack(pp)
    dur=tr.duration.to_numpy(float);ev=tr.event.to_numpy(bool);cw=np.ones(len(tr)) if cluster_weights is None else cluster_weights
    if meth=='pooled_KM':return np.tile(km_curve(dur,ev,cw),(len(f),1))
    k=int(meth.replace('conditional_KM',''));out=[]
    for targetrow in target:
        distance=np.sum((xs-targetrow)**2,axis=1);idx=np.argsort(distance)[:min(k,len(xs))]
        out.append(km_curve(dur[idx],ev[idx],cw[idx]))
    return np.asarray(out)

results=[]
for name,obj in models.items():
    for period,f,cutoff in [('aux_selection',select,2021),('aux_evaluation',evaluate,2025)]:
        predictions=predict(obj,f)
        for horizon in [1,2,3]:
            if period=='aux_selection' and horizon!=1:continue
            known=f.year.add(horizon).le(cutoff).to_numpy();pred=predictions[:,horizon-1]
            valid=known&np.isfinite(pred)
            actual=np.array([int((i,int(yr+horizon)) in present) for i,yr in zip(f.id,f.year)])
            results.append(dict(model=name,population=obj['population'],method=obj['method'],period=period,horizon=horizon,n=int(valid.sum()),n_players=f.loc[valid,'id'].nunique(),Brier=float(np.mean((actual[valid]-pred[valid])**2)) if valid.any() else np.nan,mean_pred=float(np.mean(pred[valid])) if valid.any() else np.nan,observed_fraction=float(np.mean(actual[valid])) if valid.any() else np.nan,unknown_future_rows=int((~known).sum())))
result=pd.DataFrame(results);save(result,'career_time_validation.csv')
choices=result[(result.population=='MLB_all')&result.period.eq('aux_selection')].dropna(subset=['Brier'])
choice=choices.sort_values(['Brier','model']).iloc[0].model;obj=models[choice]
print('Career auxiliary choice',choice,flush=True)

# The grid is restricted to three further calendar seasons, never extrapolated to lifetime.
grid=[]
for role,age,level in itertools.product(['batting','pitching'],range(18,46),[.1,.5,.9]):
    exposure=float(train.loc[train.role.eq(role),'actual_exposure'].median())
    grid.append(dict(role=role,age=age,level=level,actual_exposure=exposure))
grid=pd.DataFrame(grid)
grid_out=[]
for name,obj0 in models.items():
    pp=predict(obj0,grid)
    for j,x in enumerate(grid.itertuples()):grid_out.append(dict(population=obj0['population'],model=name,role=x.role,age=x.age,MLB_performance_percentile=x.level*100,P_year1=pp[j,0],P_year2=pp[j,1],P_year3=pp[j,2],expected_additional_seasons_next3=np.sum(pp[j]) if np.isfinite(pp[j]).all() else np.nan,lifetime_expected_remaining_seasons=np.nan,estimate_status='auxiliary restricted-horizon scenario; not validated Asian-entry lifetime',selected_model=name==choice))
gout=pd.DataFrame(grid_out)

# Player bootstrap uncertainty of selected restricted-horizon estimates.
rng=np.random.default_rng(SEED);ids=obj['train'].id.unique();index=pd.Categorical(obj['train'].id,categories=ids).codes
draws=[]
for _ in range(100):
    counts=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids));cw=counts[index].astype(float)
    if not cw.any():continue
    pp=predict(obj,grid,cw);draws.append(np.sum(pp,axis=1))
draws=np.asarray(draws)
selected=gout.model.eq(choice);gout.loc[selected,'bootstrap95_lo_next3']=np.nanquantile(draws,.025,axis=0);gout.loc[selected,'bootstrap95_hi_next3']=np.nanquantile(draws,.975,axis=0)
save(gout,'remaining_career_by_age_and_level.csv')

# Domain-shift check on known118 movers: actual MLB states, not pre-entry predictions.
checks=[]
for period,f,cutoff in [('aux_selection',select,2021),('aux_evaluation',evaluate,2025)]:
    z=f[f.is_transfer];pp=predict(models[choice],z)
    for horizon in [1,2,3]:
        known=z.year.add(horizon).le(cutoff).to_numpy()
        if period=='aux_selection' and horizon!=1:continue
        pred=pp[:,horizon-1];valid=known&np.isfinite(pred)
        actual=np.array([int((i,int(yr+horizon)) in present) for i,yr in zip(z.id,z.year)])
        checks.append(dict(period=period,horizon=horizon,n_landmarks=int(valid.sum()),n_transfer_players=z.loc[valid,'id'].nunique(),Brier=np.mean((actual[valid]-pred[valid])**2) if valid.any() else np.nan,mean_pred=np.mean(pred[valid]) if valid.any() else np.nan,actual=np.mean(actual[valid]) if valid.any() else np.nan))
save(pd.DataFrame(checks),'transfer_118_career_check.csv')
save(a[a.id.isin(transfer_ids)],'transfer_118_MLB_attendance_matches.csv')

# Return after an absence makes last-appearance and first-absence poor retirement labels.
gap=[]
for pid,yy in years.items():
    ys=sorted(yy)
    for before,after in zip(ys[:-1],ys[1:]):
        if after-before>1:gap.append(dict(id=pid,last_year_before_gap=before,return_year=after,missing_seasons=after-before-1))
save(pd.DataFrame(gap,columns=['id','last_year_before_gap','return_year','missing_seasons']),'MLB_reentry_gaps.csv')

# Asian inputs are two unvalidated performance-level bridges, compared as sensitivity.
subjects=pd.read_csv(O/'window_score_all_subjects.csv')
base=pd.read_csv(O/'incumbent_score_all_subjects.csv')
old=dummy=None
candidate=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=['target_id','projected_mlb_war_3yr','source_volume'])
legacy=dict(zip(candidate.target_id,candidate.projected_mlb_war_3yr/3))
legacy.update(dict(zip(h.player_name,h.impact_oof_war_3yr/3)))
source_volume=dict(zip(candidate.target_id,candidate.source_volume));source_volume.update(dict(zip(h.player_name,h.source_volume)))
out=[]
for bridge in ['domestic_percentile','legacy_projected_WAR_percentile']:
    bridgeframes=[]
    for x in subjects.itertuples():
        if bridge=='domestic_percentile':level=x.domestic/100
        else:
            value=legacy.get(x.key,np.nan);ref=np.sort(q.loc[q.year.le(2019)&q.role.eq(x.role),'war'].dropna())
            level=np.searchsorted(ref,value,side='right')/len(ref) if np.isfinite(value) and len(ref) else np.nan
        bridgeframes.append(dict(role=x.role,age=x.age,level=level,actual_exposure=source_volume.get(x.key,np.nan)))
    bridgeframe=pd.DataFrame(bridgeframes)
    valid=bridgeframe[['age','level','actual_exposure']].notna().all(axis=1);pp=np.full((len(subjects),3),np.nan)
    pp[valid]=predict(models[choice],bridgeframe[valid])
    for j,x in enumerate(subjects.itertuples()):
        out.append(dict(key=x.key,player_name=x.name,bridge=bridge,MLB_level_assumption=bridgeframe.level.iloc[j],P_year1=pp[j,0],P_year2=pp[j,1],P_year3=pp[j,2],expected_additional_next3=np.sum(pp[j]) if np.isfinite(pp[j]).all() else np.nan,lifetime_estimate=np.nan,validated_for_Asian_entry=False,career_model=choice))
save(pd.DataFrame(out),'career_scenarios_all_subjects.csv')
summary=dict(panel_year_min=int(q.year.min()),panel_year_max=int(q.year.max()),MLB_landmarks=len(q),MLB_players=q.id.nunique(),train_n=len(train),train_players=train.id.nunique(),training_censored=int((~train.event).sum()),selected_model=choice,transfer_ids_matched_in_any_MLB_attendance=len(transfer_ids),transfer_ids_in_qualified_age_panel=q[q.is_transfer].id.nunique(),long_gap_returns=sum(x['missing_seasons']>=2 for x in gap),same_required_development_split_available=False,lifetime_defensible=False,Asian_entry_bridge_validated=False)
(O/'career_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

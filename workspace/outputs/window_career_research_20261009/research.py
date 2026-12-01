
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Three-season window and conditional remaining-career research. Isolated outputs."""
from pathlib import Path
import hashlib,json,math,os,re,unicodedata,itertools
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent;R=_config.ROOT;SEED=20261009
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
def sha(p):
    hh=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):hh.update(b)
    return hh.hexdigest()
def manifest():
    res={}
    for root in ['outputs','pipeline','workbook_work','document_work','Data_cleaning(integration)','Data_cleaning(tiering)','Data_cleaning_2(with_fee)','App(scouting_report_site)']:
        for parent,dirs,files in os.walk(R/root):
            dirs[:]=[s for s in dirs if s not in ['node_modules','.git','__pycache__',O.name]]
            for n in files:
                p=Path(parent)/n;res[str(p.relative_to(R))]=sha(p)
    return res
if not (O/'integrity_before.json').exists():(O/'integrity_before.json').write_text(json.dumps(manifest(),indent=2))
def norm(v):
    if pd.isna(v):return ''
    s=str(v)
    if ',' in s:a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
def pick(f,cols):
    s=pd.Series(np.nan,index=f.index)
    for c in cols:
        if c in f:s=s.fillna(pd.to_numeric(f[c],errors='coerce'))
    return s
def idnorm(s):return s.astype(str).str.replace(r'\.0$','',regex=True)
def part(s):return int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%3
BAT=['contact','power','discipline','baserunning'];PIT=['k','bb','hr','ip']
d=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=lambda c:c not in {'risk_flags','comp_details_json'},low_memory=False)
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
ar=pd.read_csv(R/'outputs/aging_curve_research_20261002/ranking_change_707.csv').set_index('target_id')
agecoef=pd.read_csv(R/'outputs/aging_curve_research_20261002/age_coefficient_old_vs_new.csv').set_index(['role','age']).new_coefficient
assert len(d)==707 and len(h)==76

# Read a compact first-team source panel; preserve all source category z values and equal weights.
frames=[]
for league,role in itertools.product(['NPB','KBO'],['batting','pitching']):
    for path in sorted((R/'Data_cleaning(tiering)'/league).glob(f'{league.lower()}_{role}_*.csv')):
        y=int(path.stem[-4:]);f=pd.read_csv(path,low_memory=False)
        z=pd.DataFrame(dict(league=league,role=role,year=y,id=idnorm(f.player_id),name=f.player_name,norm=f.player_name.map(norm)))
        z['group']='BAT' if role=='batting' else np.where(f.role_group.eq('SP'),'SP','RP')
        z['volume']=pick(f,['PA','pa','advanced_PA','npb_intl_standard_PA'] if role=='batting' else ['IP_decimal','IP','advanced_IP'])
        z['games']=pick(f,['G','npb_intl_standard_G']);z['age']=pick(f,['age','Age'])
        z['metric']=pick(f,['OPS','advanced_OPS','npb1_advanced_OPS']) if role=='batting' else pick(f,['FIP_final','NPB_MLB_formula_FIP','advanced_FIP'])
        cats=BAT if role=='batting' else PIT
        for j,c in enumerate(cats):z['cat'+str(j)]=pick(f,[f'bat_{c}_z_leaguewide' if role=='batting' else f'pitch_z_{c}'])
        z['raw']=pick(f,['tier_batting_overall_leaguewide_raw' if role=='batting' else 'tier_pitching_overall_raw'])
        qual=z.volume.ge(50 if role=='batting' else 20)&z.raw.notna()
        if role=='batting':qual&=~f.position.fillna('').str.upper().eq('P')
        elif 'is_position_player_pitching' in f:qual&=~f.is_position_player_pitching.fillna(False).astype(bool)
        z['qual']=qual;z['source_file']=str(path.relative_to(R));frames.append(z)
p=pd.concat(frames,ignore_index=True)
assert not p.duplicated(['league','role','id','year']).any()
p['pid']=p.league+':'+p.role+':'+p.id

# Per-season elite traits use the existing stat-proxy formula, unchanged weights.
fit=pd.read_csv(R/'outputs/league_fit_score_20260812/league_fit_scores.csv',low_memory=False)
fit['id']=idnorm(fit.player_id);fit['year']=pd.to_numeric(fit.season,errors='coerce')
fit['role']=fit.role.replace({'batter':'batting','pitcher':'pitching'})
mapping={
 'league_fit_power_impact_score':'power','league_fit_contact_bat_to_ball_score':'contact',
 'league_fit_plate_discipline_score':'discipline','league_fit_fastball_adaptability_score':'fastball',
 'league_fit_overall_offensive_skill_score':'offense','league_fit_bat_miss_stuff_score':'stuff',
 'league_fit_command_zone_control_score':'command','league_fit_arsenal_portability_score':'arsenal',
 'league_fit_pitch_quality_score':'quality'}
ff=fit[['league','role','id','year']+list(mapping)].rename(columns=mapping)
ff['complete']=ff[list(mapping.values())].notna().sum(axis=1)
ff=ff.sort_values('complete',ascending=False).drop_duplicates(['league','role','id','year'])
p=p.merge(ff.drop(columns='complete'),on=['league','role','id','year'],how='left',validate='one_to_one')
for col,j in [('contact',0),('power',1),('discipline',2),('stuff',0),('command',1)]:
    fallback=p.groupby(['league','role','year'])['cat'+str(j)].rank(pct=True)*100
    p[col]=p[col].fillna(fallback)
p['neutral_proxy_used']=p.fastball.isna()|p.arsenal.isna()
p['fastball']=p.fastball.fillna(50);p['arsenal']=p.arsenal.fillna(50)
p['offense']=p.offense.fillna(p[['power','contact','discipline']].mean(axis=1))
p['quality']=p.quality.fillna(p[['stuff','command','arsenal']].mean(axis=1))
p['trait']=np.where(p.role.eq('batting'),.65*p.power+.20*p.offense+.15*p.fastball,.55*p.stuff+.25*p.quality+.20*p.arsenal)

lookup=p.set_index(['league','role','year','norm']).sort_index()
def source_row(x):
    q=lookup.loc[(x.source_league,x.source_role,x.source_season,norm(x.source_player_name_in_tiering))]
    if isinstance(q,pd.DataFrame):
        if len(q)!=1:raise ValueError('Ambiguous historical source '+x.player_name)
        q=q.iloc[0]
    return q
source=[source_row(x) for x in h.itertuples()]
h['pid']=[x.pid for x in source];h['id']=[x.id for x in source]
d['id']=idnorm(d.league_fit_player_id);d['pid']=d.source_league+':'+d.source_role+':'+d.id
h['period']=np.select([h.source_season.le(2014),h.source_season.le(2019)],['development','selection'],default='evaluation')
d['partition']=d.target_id.map(part)
exclude_ids=set(h.loc[h.period.eq('evaluation'),'pid'])|set(d.loc[d.partition.eq(2),'pid'])
p['heldout_identity']=p.pid.isin(exclude_ids);p['partition']=p.pid.map(part)

q=p[p.qual].copy()
q['log_metric']=np.where(q.role.eq('batting'),np.log(q.metric.where(q.metric.gt(0))),-np.log(q.metric.where(q.metric.gt(0))))
q['metric_weighted']=q.log_metric*q.volume
g=q.groupby(['league','role','year'])
q['performance']=q.log_metric-g.metric_weighted.transform('sum')/g.volume.transform('sum')
q['raw_mean']=q.groupby(['league','role','year','group']).raw.transform('mean')
q['trait_mean']=q.groupby(['league','role','year','group']).trait.transform('mean')

# Window ending at latest qualifying calendar season. No distant season fills an injury gap.
windows=q.copy()
columns=['performance','volume','raw','trait','metric','games','cat0','cat1','cat2','cat3']
for lag in range(3):
    zz=q[['pid','year']+columns].copy();zz['year']+=lag
    zz=zz.rename(columns={c:f'{c}_{lag}' for c in columns})
    windows=windows.merge(zz,on=['pid','year'],how='left',validate='one_to_one')
nxt=q[['pid','year','performance','volume']].copy();nxt['year']-=1
nxt=nxt.rename(columns={'performance':'following_performance','volume':'following_volume'})
transitions=windows.merge(nxt,on=['pid','year'],how='inner',validate='one_to_one')
transitions=transitions.dropna(subset=['following_performance','performance_0'])
transitions['target_year']=transitions.year+1
training=transitions[transitions.target_year.le(2014)&transitions.partition.eq(0)&~transitions.heldout_identity].copy()
selection=transitions[transitions.target_year.between(2015,2019)&transitions.partition.eq(1)&~transitions.heldout_identity].copy()
evaluation=transitions[transitions.target_year.ge(2020)&transitions.partition.eq(2)].copy()
refs=training.groupby(['league','role']).volume.quantile(.95).to_dict()
save(pd.DataFrame([dict(league=l,role=r,development_full_season_reference=v) for (l,r),v in refs.items()]),'playing_time_reference.csv')

def weights(r):return np.array([1,r,r*r],float)/(1+r+r*r)
def apply_window(f,r,treatment,short='available',variable='performance'):
    w=weights(r);val=f[[f'{variable}_{j}' for j in range(3)]].to_numpy(float)
    vol=f[[f'volume_{j}' for j in range(3)]].to_numpy(float);valid=np.isfinite(val)&np.isfinite(vol)
    ref=np.array([refs[(l,role)] for l,role in zip(f.league,f.role)])[:,None]
    if treatment=='exposure':effective=w[None,:]*np.nan_to_num(vol)
    else:effective=np.broadcast_to(w,val.shape).copy()
    if variable=='raw':mean=f.raw_mean.to_numpy()[:,None]
    elif variable=='trait':mean=f.trait_mean.to_numpy()[:,None]
    else:mean=np.zeros((len(f),1))
    if treatment=='reliability':
        rel=np.minimum(np.nan_to_num(vol)/ref,1)
        val=mean+rel*(val-mean)
    effective=effective*valid;den=effective.sum(axis=1)
    answer=np.divide(np.nansum(effective*val,axis=1),den,out=np.full(len(f),np.nan),where=den>0)
    if short=='shrink':
        mass=(valid*w).sum(axis=1);answer=mean[:,0]+mass*(answer-mean[:,0])
    return answer
def errors(f,r,pt,short):
    pred=apply_window(f,r,pt,short);e=pred-f.following_performance.to_numpy(float);ok=np.isfinite(e)
    return dict(n=int(ok.sum()),RMSE=float(np.sqrt(np.mean(e[ok]**2))),MAE=float(np.mean(np.abs(e[ok]))),MSE_se=float(np.std(e[ok]**2,ddof=1)/np.sqrt(ok.sum())))

grid=[]
for (league,role),tt in training.groupby(['league','role']):
    for r,pt,short in itertools.product([0,.1,.25,.5,.75,1.],['exposure','reliability'],['available','shrink']):
        grid.append(dict(league=league,role=role,recency_ratio=r,playing_time=pt,short_rule=short,**errors(tt,r,pt,short),weight_recent=weights(r)[0],weight_lag1=weights(r)[1],weight_lag2=weights(r)[2]))
gg=pd.DataFrame(grid)
# Learned common or separate decay from development only, while playing-time/short policies
# are chosen with native selection outcomes; no late transfer or native evaluation labels choose them.
specs=[]
for shape,pt,short in itertools.product(['shared','separate'],['exposure','reliability'],['available','shrink']):
    sub=gg[(gg.playing_time.eq(pt))&(gg.short_rule.eq(short))&gg.recency_ratio.gt(0)]
    if shape=='shared':
        s=sub.assign(loss=sub.RMSE**2*sub.n).groupby('recency_ratio').agg(loss=('loss','sum'),n=('n','sum'))
        rr=float((s.loss/s.n).idxmin());rs={(l,role):rr for l,role in refs}
    else:rs={(l,role):float(z.loc[z.RMSE.idxmin()].recency_ratio) for (l,role),z in sub.groupby(['league','role'])}
    selection_e=[]
    for key,t in selection.groupby(['league','role']):
        pred=apply_window(t,rs[key],pt,short);selection_e.extend(pred-t.following_performance)
    ee=np.asarray(selection_e,float);ee=ee[np.isfinite(ee)]
    specs.append(dict(name=f'{shape}__{pt}__{short}',shape=shape,playing_time=pt,short_rule=short,ratios=rs,selection_n=len(ee),selection_RMSE=np.sqrt(np.mean(ee**2)),selection_MSE_se=np.std(ee**2,ddof=1)/np.sqrt(len(ee))))
best=min(specs,key=lambda x:x['selection_RMSE'])
near=[s for s in specs if s['selection_RMSE']**2<=best['selection_RMSE']**2+best['selection_MSE_se']]
chosen=sorted(near,key=lambda s:(s['shape']!='shared',s['playing_time']!='exposure',s['short_rule']!='available',s['selection_RMSE']))[0]
altrows=[]
for s in specs:
    for period,f in [('selection',selection),('native_evaluation',evaluation)]:
        for key,t in f.groupby(['league','role']):
            rr=s['ratios'][key]
            altrows.append(dict(alternative=s['name'],shape=s['shape'],period=period,league=key[0],role=key[1],recency_ratio=rr,playing_time=s['playing_time'],short_rule=s['short_rule'],**errors(t,rr,s['playing_time'],s['short_rule']),weight_recent=weights(rr)[0],weight_lag1=weights(rr)[1],weight_lag2=weights(rr)[2],selected=s['name']==chosen['name']))
save(gg,'development_weight_grid.csv');save(pd.DataFrame(altrows),'window_weight_alternatives.csv')
pt_comparison=[]
for pt in ['exposure','reliability']:
    ss=min([s for s in specs if s['playing_time']==pt],key=lambda s:s['selection_RMSE'])
    for period in ['selection','native_evaluation']:
        zz=pd.DataFrame(altrows);zz=zz[(zz.alternative.eq(ss['name']))&zz.period.eq(period)]
        pt_comparison.append(dict(playing_time=pt,alternative=ss['name'],period=period,n=zz.n.sum(),pooled_RMSE=np.sqrt(np.average(zz.RMSE**2,weights=zz.n)),selected=chosen['playing_time']==pt))
save(pd.DataFrame(pt_comparison),'playing_time_treatment_comparison.csv')
native_base=[]
for period,f in [('development',training),('selection',selection),('evaluation',evaluation)]:
    for key,tt in f.groupby(['league','role']):native_base.append(dict(period=period,league=key[0],role=key[1],**errors(tt,0.,'exposure','available')))
save(pd.DataFrame(native_base),'native_single_season_baseline.csv')
print('Window selected',chosen['name'],chosen['ratios'],flush=True)

wlookup=windows.set_index(['pid','year']);ql=q.set_index(['pid','year'])
def end_row(pid,year):
    available=windows[(windows.pid==pid)&windows.year.le(year)]
    return None if not len(available) else available.sort_values('year').iloc[-1]

# Historical career reliability is reconstructed through each source season only.
history=q.groupby('pid')
hrecords=[]
for x in h.itertuples():
    z=q[q.pid.eq(x.pid)&q.year.le(x.source_season)]
    n=len(z);threshold=1000 if x.source_role=='batting' else 300 if str(x.source_role_group)=='SP' else 120
    sw=0 if n==0 else .65 if n==1 else .8 if n==2 else 1.
    reliability=np.sqrt(sw*min(z.volume.sum()/threshold,1))
    hrecords.append(dict(key=x.player_name,name=x.player_name,pid=x.pid,league=x.source_league,role=x.source_role,year=x.source_season,age=x.source_age_actual+1,age_factor=agecoef.get((x.source_role,x.source_age_actual+1),np.nan),evidence=reliability,old_trait=x.elite_trait_score,old_score=np.nan,period=x.period,transfer=True,group='BAT' if x.source_role=='batting' else ('SP' if str(x.source_role_group)=='SP' else 'RP')))
crecords=[]
for x in d.itertuples():
    crecords.append(dict(key=x.target_id,name=x.player_name,pid=x.pid,league=x.source_league,role=x.source_role,year=2025,age=x.acquisition_age,age_factor=ar.loc[x.target_id,'new_age_factor'],evidence=x.evidence_reliability,old_trait=x.elite_trait_score,old_score=ar.loc[x.target_id,'new_score'],period=['development','selection','evaluation'][x.partition],transfer=False,group='BAT' if x.source_role=='batting' else x.position_group))
records=pd.DataFrame(hrecords+crecords)

def window_scores(rulespec,short_override=None):
    ans=[]
    # References are the qualifying current-season players with their own three-calendar-year window.
    reference={}
    for league,role,year in records[['league','role','year']].drop_duplicates().itertuples(index=False,name=None):
        f=windows[(windows.league==league)&(windows.role==role)&windows.year.eq(year)]
        rr=rulespec['ratios'][(league,role)];ss=short_override or rulespec['short_rule']
        raw=apply_window(f,rr,rulespec['playing_time'],ss,'raw')
        for group in f.group.unique():reference[league,role,year,group]=np.sort(raw[f.group.eq(group)&np.isfinite(raw)])
    for x in records.itertuples():
        z=end_row(x.pid,x.year)
        if z is None:ans.append(dict(key=x.key,score=0.,raw=np.nan,domestic=np.nan,trait=np.nan,window_n=0,end_year=np.nan,metric=np.nan,exposure=0.));continue
        f=z.to_frame().T;rr=rulespec['ratios'][(x.league,x.role)];ss=short_override or rulespec['short_rule']
        raw=apply_window(f,rr,rulespec['playing_time'],ss,'raw')[0]
        trait=apply_window(f,rr,rulespec['playing_time'],ss,'trait')[0]
        vals=reference.get((x.league,x.role,x.year,x.group),np.array([]))
        dom=100*(np.searchsorted(vals,raw,'left')+np.searchsorted(vals,raw,'right'))/(2*len(vals)) if len(vals) else np.nan
        score=(.7*dom+.3*trait)*(1 if x.league=='NPB' else .9)*x.age_factor*x.evidence
        if not np.isfinite(score):score=0.
        vol=np.array([z[f'volume_{j}'] for j in range(3)],float);met=np.array([z[f'metric_{j}'] for j in range(3)],float)
        ww=weights(rr)*np.nan_to_num(vol);ok=np.isfinite(met);metric=np.nansum(ww*met)/np.sum(ww*ok) if np.sum(ww*ok)>0 else np.nan
        ans.append(dict(key=x.key,score=score,raw=raw,domestic=dom,trait=trait,window_n=int(np.isfinite(vol).sum()),end_year=z.year,metric=metric,exposure=np.nansum(vol)))
    return records.merge(pd.DataFrame(ans),on='key',validate='one_to_one')

new=window_scores(chosen)
# The incumbent uses exact old elite traits and the original current-season comparison pools.
base_spec=dict(ratios={k:0. for k in refs},playing_time='exposure',short_rule='available')
base=window_scores(base_spec)
base['score']=(.7*base.domestic+.3*base.old_trait)*np.where(base.league.eq('NPB'),1,.9)*base.age_factor*base.evidence
base.loc[~base.transfer,'score']=base.loc[~base.transfer,'old_score']
base['score']=base.score.fillna(0)

short=[]
for rule in ['available','shrink']:
    zz=window_scores(chosen,rule)
    for x in zz[~zz.transfer].itertuples():short.append(dict(target_id=x.key,player_name=x.name,handling=rule,qualifying_seasons_in_window=x.window_n,case='0' if x.window_n==0 else str(x.window_n),window_end_year=x.end_year,score=x.score,missing_season_treatment='renormalize observed seasons' if rule=='available' else 'shrink unavailable recency mass toward observed league/role reference means'))
save(pd.DataFrame(short),'short_career_handling.csv')
short_counts=pd.DataFrame(short).groupby(['handling','case']).size().reindex(pd.MultiIndex.from_product([['available','shrink'],['0','1','2','3']],names=['handling','case']),fill_value=0).rename('n').reset_index()
save(short_counts,'short_career_counts.csv')

def ranking_metrics(frame,period,role):
    z=frame[(frame.period==period)&(frame.role==role)];pos=z[z.transfer].score.to_numpy(float);neg=z[~z.transfer].score.to_numpy(float)
    yy=np.r_[np.ones(len(pos)),np.zeros(len(neg))];vv=np.r_[pos,neg];order=np.argsort(-vv,kind='stable');ranked=yy[order]
    return dict(n_transferred=len(pos),n_censored=len(neg),AP=float(np.sum(np.cumsum(ranked)/np.arange(1,len(yy)+1)*ranked)/len(pos)),AUC=float(np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:]))),baseline_AP=len(pos)/len(yy),top_decile_recall=float(np.mean(pos>=np.quantile(neg,.9))))
validation=[]
for name,z in [('incumbent',base),('three_year_only',new)]:
    for period,role in itertools.product(['development','selection','evaluation'],['batting','pitching']):validation.append(dict(alternative=name,period=period,role=role,**ranking_metrics(z,period,role)))
save(pd.DataFrame(validation),'time_ordered_validation.csv')
save(new,'window_score_all_subjects.csv');save(base,'incumbent_score_all_subjects.csv')

# Explicit per-season case contribution table.
case=[]
for name in ['Okamoto, Kazuma','Tatsumi, Ryosuke']:
    x=records[records.name.eq(name)].iloc[0];z=end_row(x.pid,x.year);rr=chosen['ratios'][(x.league,x.role)];w=weights(rr)
    vol=np.array([z[f'volume_{j}'] for j in range(3)],float);effective=w*np.nan_to_num(vol);effective/=effective.sum()
    for j in range(3):case.append(dict(player_name=name,season=z.year-j,recency_weight=w[j],PA=vol[j],games=z[f'games_{j}'],OPS=z[f'metric_{j}'],raw=z[f'raw_{j}'],trait=z[f'trait_{j}'],effective_PA_share=effective[j],reliability_if_used=min(vol[j]/refs[(x.league,x.role)],1),playing_time_method=chosen['playing_time'],short_rule=chosen['short_rule']))
save(pd.DataFrame(case),'okamoto_tatsumi_season_contributions.csv')

# Data required by the survival module and the final joint comparison.
save(p[['league','role','pid','id','name','year','volume','qual','raw','trait','metric']],'source_panel_compact.csv')
(O/'window_selection.json').write_text(json.dumps({k:({f'{l}|{r}':v for (l,r),v in value.items()} if k=='ratios' else value) for k,value in chosen.items()},indent=2))
print(pd.DataFrame(validation).to_string(index=False),flush=True)

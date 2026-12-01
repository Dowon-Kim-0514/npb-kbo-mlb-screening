
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Alternative weight-learning route using the small transfer cohort's MLB WAR."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,re,unicodedata,itertools
O=Path(__file__).resolve().parent;R=_config.ROOT
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
def norm(s):
    if pd.isna(s):return ''
    s=str(s)
    if ',' in s:a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
p=pd.read_csv(O/'source_panel_compact.csv');p['norm']=p.name.map(norm)
refs=pd.read_csv(O/'playing_time_reference.csv').set_index(['league','role']).development_full_season_reference
values=[]
for x in h.itertuples():
    z=p[(p.league==x.source_league)&(p.role==x.source_role)&(p.year==x.source_season)&p.norm.eq(norm(x.source_player_name_in_tiering))]
    if len(z)!=1:raise ValueError(x.player_name)
    pid=z.pid.iloc[0];qq=p[p.pid.eq(pid)&p.qual&p.year.le(x.source_season)]
    end=int(qq.year.max()) if len(qq) else int(x.source_season)
    ss=qq[qq.year.between(end-2,end)].set_index('year')
    rows=[]
    for lag in range(3):
        t=ss.loc[end-lag] if end-lag in ss.index else None
        rows.append((float(t.raw),float(t.volume)) if t is not None else (np.nan,np.nan))
    values.append(rows)
array=np.asarray(values,float)
def raw(r,pt,short):
    w=np.array([1,r,r*r],float);w/=w.sum();v=array[:,:,0].copy();vol=array[:,:,1];valid=np.isfinite(v)&np.isfinite(vol)
    if pt=='reliability':v*=np.minimum(np.nan_to_num(vol)/np.array([refs[(l,role)] for l,role in zip(h.source_league,h.source_role)])[:,None],1)
    weights=w*valid*(np.nan_to_num(vol) if pt=='exposure' else 1)
    den=weights.sum(axis=1)
    pred=np.divide(np.nansum(weights*v,axis=1),den,out=np.full(len(h),np.nan),where=den>0)
    if short=='shrink':pred*=np.sum(w*valid,axis=1)
    return pred
def predict(train,test,x):
    mu=x[train].mean(0);sd=x[train].std(0);sd[sd<1e-8]=1
    xx=np.column_stack([np.ones(len(train)),(x[train]-mu)/sd]);xt=np.column_stack([np.ones(len(test)),(x[test]-mu)/sd]);pen=np.eye(xx.shape[1])*10;pen[0,0]=0
    b=np.linalg.pinv(xx.T@xx+pen)@xx.T@y[train]
    return xt@b
y=h.target_war_3yr_cumulative.to_numpy(float)
inputs_available=np.isfinite(array[:,:,0]).any(axis=1)&np.isfinite(h.source_age_actual.to_numpy())
save(h.loc[~inputs_available,['player_name','source_league','source_role','source_season']],'transfer_window_missing_inputs.csv')
dev=np.flatnonzero(np.isfinite(y)&inputs_available&h.source_season.le(2014)&h.target_window_end.le(2014))
sel=np.flatnonzero(np.isfinite(y)&inputs_available&h.source_season.between(2015,2019)&h.target_window_end.le(2019))
ev=np.flatnonzero(np.isfinite(y)&inputs_available&h.source_season.ge(2020))
configs=[]
for r,pt,short in itertools.product([0,.1,.25,.5,.75,1.],['exposure','reliability'],['available','shrink']):
    x=np.column_stack([raw(r,pt,short),h.source_age_actual,h.source_league.eq('KBO'),h.source_role.eq('pitching')]).astype(float)
    loss=[]
    for i in dev:
        keep=dev[dev!=i];loss.append(abs(predict(keep,np.array([i]),x)[0]-y[i]))
    configs.append(dict(recency_ratio=r,playing_time=pt,short_rule=short,development_n=len(dev),development_LOO_WAR_MAE=np.mean(loss),selection_n=len(sel),selection_WAR_MAE=np.mean(np.abs(predict(dev,sel,x)-y[sel])) if len(sel) else np.nan,x=x))
winner=min([c for c in configs if c['recency_ratio']>0],key=lambda c:c['development_LOO_WAR_MAE'])
rows=[]
for c in configs:
    x=c['x'];row={k:v for k,v in c.items() if k!='x'};row['evaluation_n']=len(ev)
    row['evaluation_WAR_MAE']=np.mean(np.abs(predict(dev,ev,x)-y[ev])) if len(ev) else np.nan
    row['development_median_LOO_MAE']=np.mean([abs(y[i]-np.median(y[dev[dev!=i]])) for i in dev])
    row['evaluation_median_MAE']=np.mean(np.abs(y[ev]-np.median(y[dev]))) if len(ev) else np.nan
    row['selected_by_development']=c is winner;row['evaluation_used_in_selection']=False;rows.append(row)
save(pd.DataFrame(rows),'transfer_outcome_weight_comparison.csv')
(O/'transfer_weight_selection.json').write_text(json.dumps({k:v for k,v in winner.items() if k!='x'},indent=2))
print(pd.DataFrame(rows).query('selected_by_development').to_string(index=False),flush=True)

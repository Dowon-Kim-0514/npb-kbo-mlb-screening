
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Audit the actual composite acquisition score, including frozen age and evidence."""
from pathlib import Path
import pandas as pd
import numpy as np
import re,unicodedata,hashlib
O=Path(__file__).resolve().parent;R=_config.ROOT
def norm(v):
    if pd.isna(v):return ''
    s=str(v)
    if ',' in s:a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
def idnorm(s):return s.astype(str).str.replace(r'\.0$','',regex=True)
def numeric(f,names):
    v=pd.Series(np.nan,index=f.index)
    for n in names:
        if n in f:v=v.fillna(pd.to_numeric(f[n],errors='coerce'))
    return v
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
d=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=lambda c:c not in {'risk_flags','comp_details_json'})
a=pd.read_csv(R/'outputs/aging_curve_research_20261002/ranking_change_707.csv').set_index('target_id')
hist=pd.read_csv(R/'outputs/Model_4_1(evidence_brakes)/career_evidence_rows.csv')
hist['idnorm']=idnorm(hist.player_id)
coef=pd.read_csv(R/'outputs/aging_curve_research_20261002/age_coefficient_old_vs_new.csv').set_index(['role','age']).new_coefficient
alts=pd.read_csv(O/'acquisition_screen_alternatives.csv').drop_duplicates('alternative').set_index('alternative')
cache={}
def frame(l,r,y):
    key=(l,r,int(y))
    if key not in cache:
        f=pd.read_csv(R/f'Data_cleaning(tiering)/{l}/{l.lower()}_{r}_{int(y)}.csv',low_memory=False)
        f['norm']=f.player_name.map(norm);f['idnorm']=idnorm(f.player_id);cache[key]=f
    return cache[key]
def scored(f,r,w):
    if r=='pitching':return f.tier_pitching_overall_raw.to_numpy(float)
    if np.allclose(w,.25):return f.tier_batting_overall_leaguewide_raw.to_numpy(float)
    mat=f[[f'bat_{c}_z_leaguewide' for c in ['contact','power','discipline','baserunning']]].to_numpy(float)
    den=np.isfinite(mat)@w
    return np.divide(np.nan_to_num(mat)@w,den,out=np.full(len(f),np.nan),where=den>0)
def pct(f,r,raw,i,group):
    vol=numeric(f,['PA','advanced_PA','advanced_PA','npb_intl_standard_PA'] if r=='batting' else ['IP_decimal','IP','advanced_IP'])
    ref=vol.ge(50 if r=='batting' else 20)&np.isfinite(raw)
    if r=='batting':ref&=~f.position.fillna('').str.upper().eq('P')
    else:ref&=f.role_group.eq('SP') if group=='SP' else ~f.role_group.eq('SP')
    vals=np.sort(raw[ref]);v=raw[i]
    if not vol.iloc[i]>= (50 if r=='batting' else 20):return 0.
    return 100*(np.searchsorted(vals,v,'left')+np.searchsorted(vals,v,'right'))/(2*len(vals))
rows=[]
for alt,definition in alts.iterrows():
    w=definition[['weight_contact','weight_power','weight_discipline','weight_baserunning']].to_numpy(float)
    for is_transfer,df in [(True,h),(False,d)]:
        for x in df.itertuples():
            f=frame(x.source_league,x.source_role,x.source_season);raw=scored(f,x.source_role,w)
            if is_transfer:
                q=f[f.norm.eq(norm(x.source_player_name_in_tiering))]
                assert len(q)==1,(x.player_name,len(q))
            else:q=f[f.idnorm.eq(str(x.league_fit_player_id).removesuffix('.0'))]
            i=q.index[0]
            group='BAT' if x.source_role=='batting' else ('SP' if str(x.source_role_group)=='SP' else 'RP')
            dom=pct(f,x.source_role,raw,i,group)
            if is_transfer:
                hh=hist[hist.source_league.eq(x.source_league)&hist.source_role.eq(x.source_role)&hist.idnorm.eq(q.idnorm.iloc[0])&hist.source_season.le(x.source_season)]
                hh=hh.sort_values('source_volume').drop_duplicates('source_season',keep='last')
                n=len(hh);volume=hh.source_volume.sum();sw=0 if n==0 else .65 if n==1 else .80 if n==2 else 1.
                threshold=1000 if group=='BAT' else 300 if group=='SP' else 120
                evidence=np.sqrt(sw*min(volume/threshold,1));age=x.source_age_actual+1
                agefactor=coef.get((x.source_role,age),np.nan)
                partition='development' if x.source_season<=2014 else 'selection' if x.source_season<=2019 else 'evaluation'
                key=x.player_name
            else:
                evidence=x.evidence_reliability;n=x.evidence_seasons;age=x.acquisition_age;agefactor=a.loc[x.target_id,'new_age_factor']
                p=int(hashlib.sha256(x.target_id.encode()).hexdigest()[:8],16)%3
                partition=['development','selection','evaluation'][p];key=x.target_id
            score=(.7*dom+.3*x.elite_trait_score)*x.league_strength_factor*agefactor*evidence
            if not np.isfinite(score):score=0.
            rows.append(dict(alternative=alt,player_name=x.player_name,stable_id=key,is_transfer=is_transfer,role=x.source_role,league=x.source_league,period=partition,domestic_score=dom,age=age,age_factor=agefactor,evidence_seasons=n,evidence_reliability=evidence,screen_score=score))
long=pd.DataFrame(rows);long.to_csv(O/'full_screen_player_scores.csv',index=False)
def metrics(q):
    p=q[q.is_transfer].screen_score.to_numpy();n=q[~q.is_transfer].screen_score.to_numpy();y=np.r_[np.ones(len(p)),np.zeros(len(n))];s=np.r_[p,n]
    auc=np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:]));order=np.argsort(-s,kind='stable');ranked=y[order];ap=np.sum(np.cumsum(ranked)/np.arange(1,len(y)+1)*ranked)/len(p)
    return dict(n_transfers=len(p),n_censored=len(n),ROC_AUC=auc,AP=ap,constant_AP=len(p)/len(y),constant_AUC=.5,top_decile_recall=np.mean(p>=np.quantile(n,.9)))
out=[]
for (alt,period,role),q in long.groupby(['alternative','period','role']):out.append(dict(alternative=alt,period=period,role=role,**metrics(q)))
performance=pd.DataFrame(out)
performance.to_csv(O/'full_screen_ranking_performance.csv',index=False)
main=pd.read_csv(O/'acquisition_screen_alternatives.csv')
main=main.drop(columns=[c for c in main if c.startswith('full_screen_')],errors='ignore')
combined=performance.rename(columns={'ROC_AUC':'full_screen_ROC_AUC','AP':'full_screen_AP','constant_AP':'full_screen_constant_AP','constant_AUC':'full_screen_constant_AUC','top_decile_recall':'full_screen_top_decile_recall'})
main=main.merge(combined.drop(columns=['n_transfers','n_censored']),on=['alternative','period','role'],how='left',validate='one_to_one')
main.to_csv(O/'acquisition_screen_alternatives.csv',index=False)
base=long[long.alternative.eq('equal_25')&~long.is_transfer].set_index('stable_id').screen_score
assert np.allclose(base.reindex(a.index),a.new_score,atol=1e-8)
print(pd.DataFrame(out).query("role=='batting'").to_string(index=False))

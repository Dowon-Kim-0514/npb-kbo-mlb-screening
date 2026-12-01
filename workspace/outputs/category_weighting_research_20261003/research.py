
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Isolated category-weight sensitivity study. Production inputs are read-only."""
from pathlib import Path
import os, json, hashlib, re, unicodedata, itertools, math, ast
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;R=_config.ROOT;SEED=20261003
AGE=R/'outputs/aging_curve_research_20261002'
HIST=R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv'
RANK=R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv'
MAP=R/'outputs/npb_kbo_to_mlb_mapping_20260805/npb_kbo_to_mlb_confirmed.csv'
CON=R/'Data_cleaning_2(with_fee)/_reference/contract_units_original.csv'
CAT={'batting':['contact','power','discipline','baserunning'],'pitching':['k','bb','hr','ip']}
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(1048576),b''):h.update(v)
    return h.hexdigest()
def snapshot():
    out={}
    for folder in ['outputs','Data_cleaning(integration)','Data_cleaning(tiering)','Data_cleaning_2(with_fee)','pipeline','workbook_work','document_work','App(scouting_report_site)','analysis_work/raw_extract']:
        for parent,dirs,files in os.walk(R/folder):
            dirs[:]=[x for x in dirs if x not in ['node_modules','.git','__pycache__',O.name]]
            for n in files:
                p=Path(parent)/n;out[str(p.relative_to(R))]=sha(p)
    return out
if not (O/'integrity_before.json').exists():(O/'integrity_before.json').write_text(json.dumps(snapshot(),indent=2))
def norm(v):
    if pd.isna(v):return ''
    s=str(v)
    if ',' in s:
        a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
def numeric(d,cols):
    z=pd.Series(np.nan,index=d.index)
    for col in cols:
        if col in d:z=z.fillna(pd.to_numeric(d[col],errors='coerce'))
    return z
cache={}
def season(l,role,y):
    key=(l,role,int(y))
    if key not in cache:
        p=R/f'Data_cleaning(tiering)/{l}/{l.lower()}_{role}_{int(y)}.csv'
        if not p.exists():return None
        f=pd.read_csv(p,low_memory=False);f['norm']=f.player_name.map(norm);cache[key]=f
    return cache[key]
def cats(f,role,suffix='leaguewide'):
    cols=[f'bat_{v}_z_{suffix}' for v in CAT[role]] if role=='batting' else [f'pitch_z_{v}' for v in CAT[role]]
    return f[cols].rename(columns=dict(zip(cols,CAT[role])))
def subject(row,role):
    return {v:row.get('source_z_'+v,np.nan) for v in CAT[role]}

h=pd.read_csv(HIST,low_memory=False);h['norm']=h.player_name.map(norm)
d=pd.read_csv(RANK,usecols=lambda c:c not in {'risk_flags','contract_comps','contract_comp_details'} and not c.startswith('contract_'),low_memory=False)
d['norm']=d.player_name.map(norm)
mapping=pd.read_csv(MAP,low_memory=False);contracts=pd.read_csv(CON,low_memory=False)
assert len(mapping)==118 and len(h)==76 and len(d)==707
for c in ['source_year','contract_start_year','contract_guarantee_usd','contract_aav_usd','contract_years']:contracts[c]=pd.to_numeric(contracts[c],errors='coerce')
contracts['norm']=contracts.player_name.map(norm)
known=set()
for col in ['player_name','asia_name','mlb_name','translation_source_player_name']:
    known.update(mapping[col].dropna().map(norm))
d['known_prior_transfer']=d.norm.isin(known)
save(d[['target_id','player_name','source_league','source_role','known_prior_transfer']],'candidate_prior_transfer_audit.csv')
# Historical 76 features are verified against their exact pre-move source season.
lineage=[]
for row in h.itertuples():
    f=season(row.source_league,row.source_role,row.source_season)
    q=f[f.norm.eq(norm(row.source_player_name_in_tiering))] if f is not None else pd.DataFrame()
    ok=len(q)==1
    if ok:
        a=cats(q,row.source_role).iloc[0].to_numpy(float);b=np.array([getattr(row,'source_z_'+x) for x in CAT[row.source_role]])
        ok=np.allclose(a,b,equal_nan=True,atol=1e-8)
    lineage.append(dict(player=row.player_name,role=row.source_role,year=row.source_season,matches=len(q),category_match=ok))
save(pd.DataFrame(lineage),'historical_category_lineage.csv')
assert all(x['category_match'] for x in lineage)

effect=[]
def effect_test(pos,neg,label,role):
    rng=np.random.default_rng(SEED)
    for cat in CAT[role]:
        a=pos['source_z_'+cat].dropna().to_numpy(float);b=neg['source_z_'+cat].dropna().to_numpy(float)
        diff=a.mean()-b.mean();sp=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
        hedges=diff/sp*(1-3/(4*(len(a)+len(b))-9))
        boot=[]
        for _ in range(2000):boot.append(rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean())
        lo,hi=np.quantile(boot,[.025,.975]);pool=np.r_[a,b];extreme=0
        for _ in range(3000):
            ix=rng.permutation(len(pool));val=pool[ix[:len(a)]].mean()-pool[ix[len(a):]].mean();extreme+=abs(val)>=abs(diff)
        auc=np.mean((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:]))
        effect.append(dict(comparison=label,role=role,category=cat,n_transferred=len(a),n_current_controls=len(b),mean_transferred=a.mean(),mean_current=b.mean(),mean_difference=diff,bootstrap95_lo=lo,bootstrap95_hi=hi,hedges_g=hedges,auc_directional=auc,permutation_p=(extreme+1)/3001,ci_excludes_zero=lo>0 or hi<0,label_warning='Transferred vs current censored candidates; not posted vs permanently unposted'))
for role in CAT:
    pos=h[h.source_role.eq(role)];neg=d[d.source_role.eq(role)&~d.known_prior_transfer]
    effect_test(pos,neg,'all_historical_76',role)
    effect_test(pos[pos.target_war_3yr_cumulative.notna()],neg,'valid_MLB_outcome_68',role)
    for league in ['NPB','KBO']:
        if (pos.source_league==league).sum()>=4:effect_test(pos[pos.source_league==league],neg[neg.source_league==league],'within_'+league,role)
ef=pd.DataFrame(effect)
# Benjamini-Hochberg adjustment within each comparison/role family.
ef['bh_q']=np.nan
for _,idx in ef.groupby(['comparison','role']).groups.items():
    p=ef.loc[idx,'permutation_p'];order=np.argsort(p.to_numpy());q=p.to_numpy()[order]*len(p)/np.arange(1,len(p)+1);q=np.minimum.accumulate(q[::-1])[::-1].clip(0,1);res=np.empty(len(q));res[order]=q;ef.loc[idx,'bh_q']=res
save(ef,'posted_vs_unposted_category_analysis.csv')

# 91-person first-contract source joined to the verified 76, no unknown contract=0.
core=contracts[contracts.contract_source.eq('core_91_first_mlb')].copy()
assert len(core)==91
joined=h.merge(core,on='norm',how='left',suffixes=('','_contract'),validate='one_to_one')
joined['year']=joined.contract_start_year
joined['age']=joined.source_age_actual+1
joined['volume']=joined.source_volume
joined['cluster']=joined.norm
for v in set(sum(CAT.values(),[])):joined[v]=joined.get('source_z_'+v,np.nan)
save(joined[['player_name','source_role','source_league','source_season','year','age','contract_guarantee_usd','contract_aav_usd','contract_years']+list(set(sum(CAT.values(),[])))],'first_contract_linked.csv')

# Rebuild MLB one-contract observations rather than using the latest-contract-only pool.
# Exclude conflicting year labels in the primary analysis to avoid future-performance leakage.
fa=contracts[contracts.contract_source.eq('cots_free_agency')].copy()
fa['year_conflict']=fa.source_year.ne(fa.contract_start_year)
save(fa[fa.year_conflict],'mlb_contract_year_conflicts.csv')
fa['valid_amount']=fa.contract_guarantee_usd.gt(1)&fa.contract_years.ge(1)
fa['in_horizon']=fa.contract_start_year.le(2025)&fa.contract_start_year.ge(1994)
fa['duplicate_contract']=fa.duplicated(['norm','contract_start_year','contract_guarantee_usd','contract_years','contract_new_club'],keep='first')
fa_rows=[];fa_audit=[]
for x in fa.itertuples():
    reason=''
    if x.year_conflict:reason='conflicting_year_labels'
    elif not x.valid_amount:reason='missing_minor_or_placeholder_amount_or_years'
    elif not x.in_horizon:reason='outside_2025_horizon'
    elif x.duplicate_contract:reason='duplicate_contract'
    else:
        f=season('MLB',x.contract_role,int(x.contract_start_year)-1)
        q=f[f.norm.eq(x.norm)] if f is not None else pd.DataFrame()
        if len(q)!=1:reason='precontract_name_missing_or_ambiguous'
        else:
            row=q.iloc[0];z=cats(q,x.contract_role).iloc[0]
            vol=numeric(q,['PA','pa']).iloc[0] if x.contract_role=='batting' else numeric(q,['IP_decimal']).iloc[0]
            if z.isna().any():reason='missing_category'
            elif vol<(50 if x.contract_role=='batting' else 20):reason='insufficient_precontract_volume'
            else:
                fa_rows.append(dict(player_name=row.player_name,norm=x.norm,cluster=x.norm,player_id=row.player_id,source_role=x.contract_role,source_league='MLB',year=x.contract_start_year,age=pd.to_numeric(row.age,errors='coerce')+1,volume=vol,position=str(row.get('position','UNKNOWN')),pitch_role=str(row.get('role_group','UNKNOWN')),contract_id=x.contract_id,contract_guarantee_usd=x.contract_guarantee_usd,contract_aav_usd=x.contract_guarantee_usd/x.contract_years,contract_years=x.contract_years,**z.to_dict()))
    fa_audit.append(dict(contract_id=x.contract_id,player=x.player_name,year=x.contract_start_year,reason=reason or 'included'))
market=pd.DataFrame(fa_rows)
save(market,'mlb_FA_linked_contracts.csv');save(pd.DataFrame(fa_audit),'mlb_FA_join_audit.csv')

def controls(t,domain,kind):
    # Fixed study coding avoids unseen-level reordering across temporal splits.
    age=t.age.fillna(30).to_numpy(float)-30
    arr=[np.ones(len(t)),age/10,age**2/100,t.age.isna().to_numpy(float)]
    if kind=='adjusted':
        if domain=='MLB_FA':
            arr += [t.year.eq(y).to_numpy(float) for y in range(1995,2026)]
            if t.source_role.iloc[0]=='batting':
                arr += [t.position.str.upper().eq(p).to_numpy(float) for p in ['C','1B','2B','3B','SS','LF','CF','RF','DH']]
        else:arr += [(t.year.to_numpy(float)-2010)/10,t.source_league.eq('KBO').to_numpy(float)]
        if t.source_role.iloc[0]=='batting':arr += [np.log1p(t.volume.to_numpy(float))/5]
        elif domain=='MLB_FA':arr += [t.pitch_role.eq(p).to_numpy(float) for p in ['SP','CL','SU']]
    return np.column_stack(arr)
def ols_cluster(X,y,clusters):
    b=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X@b;bread=np.linalg.pinv(X.T@X)
    codes,ii=np.unique(clusters,return_inverse=True);sums=np.zeros((len(codes),X.shape[1]));np.add.at(sums,ii,X*res[:,None])
    factor=(len(codes)/max(len(codes)-1,1))*((len(y)-1)/max(len(y)-np.linalg.matrix_rank(X),1))
    cov=bread@(sums.T@sums)*factor@bread
    se=np.sqrt(np.maximum(np.diag(cov),0))
    return b,se
relationships=[]
for domain,t0 in [('first_MLB_contract',joined),('MLB_FA',market)]:
    for role in CAT:
        t=t0[t0.source_role.eq(role)].dropna(subset=CAT[role]+['year','age'] if domain=='first_MLB_contract' else CAT[role]+['year']).copy()
        for target in ['contract_guarantee_usd','contract_aav_usd']:
            q=t[t[target].gt(1)&t.contract_years.ge(1)].copy()
            for kind in ['unadjusted','adjusted','adjusted_known_age']:
                qq=q[q.age.notna()].copy() if kind=='adjusted_known_age' else q
                C=np.ones((len(qq),1)) if kind=='unadjusted' else controls(qq,domain,'adjusted')
                X=np.column_stack([C,qq[CAT[role]].to_numpy(float)]);y=np.log(qq[target].to_numpy(float))
                b,se=ols_cluster(X,y,qq.cluster.to_numpy());n=len(C[0])
                lower=b-1.96*se;upper=b+1.96*se
                interval='player_cluster_robust_normal'
                if domain=='first_MLB_contract':
                    rng=np.random.default_rng(SEED);draws=[]
                    for _ in range(1500):
                        ix=rng.integers(0,len(y),len(y));draws.append(np.linalg.lstsq(X[ix],y[ix],rcond=None)[0])
                    lower,upper=np.quantile(draws,[.025,.975],axis=0);interval='player_bootstrap_percentile_1500'
                for j,cat in enumerate(CAT[role]):
                    beta=b[n+j];err=se[n+j]
                    relationships.append(dict(domain=domain,role=role,target=target,specification=kind,category=cat,n_contracts=len(qq),n_players=qq.cluster.nunique(),known_age_count=int(qq.age.notna().sum()),log_beta_per_z=beta,cluster95_lo=lower[n+j],cluster95_hi=upper[n+j],interval_method=interval,conditional_percent_change=100*np.expm1(beta),normal_p=math.erfc(abs(beta/max(err,1e-12))/np.sqrt(2)),association_not_causal=True))
save(pd.DataFrame(relationships),'contract_category_relationship.csv')
print('Prepared:',len(market),'MLB contracts;',joined.groupby('source_role').contract_guarantee_usd.count().to_dict(),flush=True)

# Learn illustrative alternatives on pre-2018 MLB contracts; later prices are held out.
# This is a diagnostic price regression, not a modification to the production contract model.
bat=market[market.source_role.eq('batting')].copy()
train=bat[bat.year.le(2017)].copy();test=bat[bat.year.ge(2018)].copy()
def small_controls(q):
    a=q.age.fillna(30).to_numpy(float)-30
    return np.column_stack([np.ones(len(q)),a/10,a*a/100,q.age.isna().astype(float),(q.year.to_numpy(float)-2010)/10,np.log1p(q.volume.to_numpy(float))/5]+[q.position.eq(p).astype(float) for p in ['C','1B','2B','3B','SS','LF','CF','RF','DH']])
C=small_controls(train);Y=np.log(train.contract_guarantee_usd.to_numpy(float));X=train[CAT['batting']].to_numpy(float)
def residual(a,C):return REDACTED_EMAIL(C,a,rcond=None)[0]
def nnls4(x,y):
    best=(np.inf,np.zeros(x.shape[1]))
    for mask in itertools.product([0,1],repeat=x.shape[1]):
        idx=np.flatnonzero(mask);b=np.zeros(x.shape[1])
        if len(idx):b[idx]=np.linalg.lstsq(x[:,idx],y,rcond=None)[0]
        if np.any(b<0):continue
        loss=np.mean((y-x@b)**2)
        if loss<best[0]:best=(loss,b)
    return best[1]
coef=nnls4(residual(X,C),residual(Y,C));wb=coef/coef.sum()
alts={'A_equal':dict(type='linear',weights=[.25]*4),'B_market_power':dict(type='linear',weights=wb.tolist())}
def raw_score(Z,spec):
    a=np.asarray(Z,dtype=float)
    if spec['type']=='cap':a=np.clip(a,-spec['cap'],spec['cap'])
    if spec['type']=='penalty':
        count=np.isfinite(a[:,:3]).sum(axis=1)
        mean=np.divide(np.nansum(a[:,:3],axis=1),count,out=np.full(len(a),np.nan),where=count>0)
        return mean+spec['gamma']*np.minimum(a[:,3]-spec['threshold'],0)
    w=np.array(spec['weights']);valid=np.isfinite(a)
    den=valid@w
    return np.divide(np.nan_to_num(a)@w,den,out=np.full(len(a),np.nan),where=den>0)
def pricing_loss(spec,qtrain=train,qtest=test):
    xx=raw_score(qtrain[CAT['batting']],spec);xt=raw_score(qtest[CAT['batting']],spec)
    cc=small_controls(qtrain);ct=small_controls(qtest)
    b=np.linalg.lstsq(np.column_stack([cc,xx]),np.log(qtrain.contract_guarantee_usd),rcond=None)[0]
    err=np.log(qtest.contract_guarantee_usd)-np.column_stack([ct,xt])@b
    return float(np.mean(abs(err))),float(np.sqrt(np.mean(err**2)))
# Low-running policy constraint from user; actual running share is chosen in historical train only.
innertrain=train[train.year.le(2010)];innertest=train[train.year.ge(2011)]
csearch=[]
for wr in np.linspace(0,.1,21):
    spec=dict(type='linear',weights=[(1-wr)/3]*3+[wr]);mae,rmse=pricing_loss(spec,innertrain,innertest)
    csearch.append(dict(running_weight=wr,inner_mae=mae,inner_rmse=rmse))
cs=pd.DataFrame(csearch);wr=float(cs.sort_values(['inner_mae','running_weight']).iloc[0].running_weight)
alts['C_low_running']=dict(type='linear',weights=[(1-wr)/3]*3+[wr])
alts['D_no_running']=dict(type='linear',weights=[1/3]*3+[0.])
save(cs,'C_running_weight_search.csv')
for quant in [.10,.25]:
    threshold=float(train.baserunning.quantile(quant))
    batmean=train[CAT['batting'][:3]].mean(axis=1).to_numpy();pen=np.minimum(train.baserunning.to_numpy()-threshold,0)
    bb=nnls4(residual(np.column_stack([batmean,pen]),C),residual(Y,C))
    gamma=float(bb[1]/bb[0]) if bb[0]>0 else 0.
    alts[f'E_penalty_q{int(quant*100)}']=dict(type='penalty',weights=[1/3]*3+[0.],threshold=threshold,gamma=gamma)
for cap in [2.,3.]:alts[f'F_cap_{int(cap)}']=dict(type='cap',weights=[.25]*4,cap=cap)
(O/'alternative_definitions.json').write_text(json.dumps(alts,indent=2))
# Uncertainty of learned market weights (player-cluster bootstrap).
rng=np.random.default_rng(SEED);players=train.cluster.unique();inds={p:np.where(train.cluster.to_numpy()==p)[0] for p in players};wdraw=[]
for _ in range(400):
    ix=np.concatenate([inds[p] for p in rng.choice(players,len(players))]);b=nnls4(residual(X[ix],C[ix]),residual(Y[ix],C[ix]));wdraw.append(b/b.sum() if b.sum()>0 else np.full(4,np.nan))
wdraw=np.array(wdraw)
save(pd.DataFrame([dict(category=cat,weight=wb[j],bootstrap95_lo=np.nanquantile(wdraw[:,j],.025),bootstrap95_hi=np.nanquantile(wdraw[:,j],.975)) for j,cat in enumerate(CAT['batting'])]),'market_weight_uncertainty.csv')

# Asymmetric hypothesis: independent above-average bonus and severe deficit associations.
asym=[]
for domain,t in [('first_MLB_contract',joined[joined.source_role.eq('batting')]),('MLB_FA',bat)]:
    t=t[t.contract_guarantee_usd.gt(1)&t.contract_years.ge(1)].dropna(subset=CAT['batting']+['year']).copy()
    for quant in [.1,.25]:
        th=float(train.baserunning.quantile(quant));pos=np.maximum(t.baserunning,0);pen=np.minimum(t.baserunning-th,0)
        cc=controls(t,domain,'adjusted');xx=np.column_stack([cc,t[CAT['batting'][:3]],pos,pen]);yy=np.log(t.contract_guarantee_usd)
        b,se=ols_cluster(xx,yy.to_numpy(),t.cluster.to_numpy())
        for j,term in [(-2,'positive_running_bonus'),(-1,'severe_running_deficit')]:
            asym.append(dict(domain=domain,threshold_quantile=quant,threshold=th,n=len(t),term=term,beta=b[j],normal95_lo=b[j]-1.96*se[j],normal95_hi=b[j]+1.96*se[j]))
save(pd.DataFrame(asym),'asymmetric_running_hypothesis.csv')

# Freeze the exact age-study coefficients, not a refit or a rounded replacement.
ar=pd.read_csv(AGE/'ranking_change_707.csv').set_index('target_id')
assert set(ar.index)==set(d.target_id)
d['fixed_age_factor']=d.target_id.map(ar.new_age_factor)
def ranks(scores):
    z=d[['target_id']].copy();z['domestic']=d['working_domestic'];z['score']=scores
    z=z.sort_values(['score','domestic','target_id'],ascending=[False,False,True]);return pd.Series(np.arange(1,708),index=z.index).reindex(d.index)
allrank=[];comparisons=[]
for alt,spec in alts.items():
    dom=d.domestic_performance_score.copy();newraw=d.source_tier_raw.copy()
    for league in ['NPB','KBO']:
        f=season(league,'batting',2025);mat=cats(f,'batting');rr=raw_score(mat,spec)
        if alt=='A_equal':rr=f.tier_batting_overall_leaguewide_raw.to_numpy(float)
        volume=numeric(f,['PA','pa','advanced_PA','npb_intl_standard_PA'])
        ref=volume.ge(50)&~f.position.fillna('').str.upper().eq('P')&np.isfinite(rr)
        values=np.sort(rr[ref])
        ix=d.source_role.eq('batting')&d.source_league.eq(league)
        # Score each source record once, then map it into the target and reference sets.
        # Separate floating-point recomputation can split a candidate from its own midrank tie.
        ids=f.player_id.astype(str).str.replace(r'\.0$','',regex=True)
        assert ids.is_unique
        lookup=pd.Series(rr,index=ids)
        targetids=d.loc[ix,'league_fit_player_id'].astype(str).str.replace(r'\.0$','',regex=True)
        v=targetids.map(lookup).to_numpy(float)
        assert np.isfinite(v).all()
        pct=100*(np.searchsorted(values,v,'left')+np.searchsorted(values,v,'right'))/(2*len(values))
        eligible=d.loc[ix,'source_volume'].ge(50)&np.isfinite(v)
        dom.loc[ix]=np.where(eligible,pct,np.nan);newraw.loc[ix]=v
    d['working_domestic']=dom
    score=((.7*dom+.3*d.elite_trait_score)*d.league_strength_factor*d.fixed_age_factor*d.evidence_reliability).fillna(0)
    rank=ranks(score)
    if alt=='A_equal':
        assert np.allclose(dom,d.domestic_performance_score,equal_nan=True,atol=1e-7)
        assert np.allclose(score,d.target_id.map(ar.new_score),atol=1e-7)
        assert np.array_equal(rank,d.target_id.map(ar.new_rank))
        baseline=rank.copy()
    en=(d.acquisition_age.notna()&d.acquisition_age.between(24,34)&d.evidence_seasons.ge(3)&dom.gt(70)&d.mlb_acquisition_trait_gate&~d.farm_primary_proxy.fillna(False)&d.sample_reliability_score.ge(45)&d.evidence_reliability.ge(.65)&score.ge(60))
    segment=np.select([d.acquisition_age.ge(35),d.acquisition_age.isna(),d.evidence_seasons.lt(3)|d.acquisition_age.lt(24),en],['Veteran review','Age unverified','Long-term Prospect Watch','Recommended'],default='Watchlist')
    z=d[['target_id','player_name','source_league','source_role','acquisition_age','fixed_age_factor','source_ops','source_fip','source_volume','elite_trait_score','league_strength_factor','evidence_reliability','evidence_seasons','sample_reliability_score','mlb_acquisition_trait_gate','farm_primary_proxy']].copy()
    z['alternative']=alt;z['domestic_raw']=newraw;z['domestic_score']=dom;z['final_score']=score;z['rank']=rank;z['rank_change']=baseline-rank;z['eligible']=en;z['segment']=segment
    allrank.append(z)
    mae,rmse=pricing_loss(spec)
    comparisons.append(dict(alternative=alt,**{f'weight_{cat}':spec['weights'][i] for i,cat in enumerate(CAT['batting'])},running_threshold=spec.get('threshold',np.nan),running_penalty_gamma=spec.get('gamma',np.nan),z_cap=spec.get('cap',np.nan),market_train_n=len(train),market_test_n=len(test),market_test_log_MAE=mae,market_test_log_RMSE=rmse,eligible_n=int(en.sum()),top30_age35plus=int((rank.le(30)&d.acquisition_age.ge(35)).sum()),top30_new_vs_A=int((rank.le(30)&baseline.gt(30)).sum())))
ranklong=pd.concat(allrank,ignore_index=True)
save(ranklong,'ranking_707_by_alternative.csv')
top=ranklong[ranklong['rank'].le(30)].copy()
top['review_note']=top.apply(lambda x:'; '.join(k for k,v in [('35+ manual review',x.acquisition_age>=35),('trait gate fails',not x.mlb_acquisition_trait_gate),('limited career',x.evidence_seasons<3),('OPS below .750',x.source_role=='batting' and x.source_ops<.750)] if v) or 'No listed red flag; not an MLB signing endorsement',axis=1)
save(top.sort_values(['alternative','rank']),'top30_by_alternative.csv')
save(ranklong.assign(abs_move=ranklong.rank_change.abs()).sort_values('abs_move',ascending=False).groupby('alternative').head(20),'largest20_by_alternative.csv')
save(ranklong[ranklong.player_name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])].sort_values(['alternative','player_name']),'okamoto_tatsumi_by_alternative.csv')

# Re-run the original 64-case criteria using the original comparison pools, not v4.3 pools.
award=pd.read_csv(R/'document_work/validation_results.csv');assert len(award)==64
details=[];hong=[]
def tier(p):return np.select([np.asarray(p)<10,np.asarray(p)<30,np.asarray(p)<70,np.asarray(p)<90],['S','A','B','C'],default='D')
for alt,spec in alts.items():
    for e in award.itertuples(index=False):
        league='MLB' if str(e.Group).startswith('MLB') else ('NPB' if str(e.Group).startswith('NPB') else 'KBO')
        role='pitching' if str(e.Basis).startswith('Pitching') else 'batting'
        f=season(league,role,e.Year);q=f[f.norm.eq(norm(e.Player))];assert len(q)==1,(e.Player,len(q));idx=q.index[0]
        if e.Basis=='Fielding tier':grade=q.tier_fielding_overall.iloc[0]
        elif role=='pitching':grade=q.tier_pitching_overall.iloc[0]
        else:
            suffix='byposition' if 'position pool' in e.Basis else 'leaguewide'
            a=cats(f,'batting',suffix);sc=pd.Series(raw_score(a,spec),index=f.index)
            if suffix=='byposition':
                # Existing category z groups use tier_position; use stored pool category.
                groupcol='tier_pool_position'
                if groupcol not in f:groupcol='_tier_position'
                if groupcol in f:pool=f[groupcol].eq(q[groupcol].iloc[0])
                else:raise ValueError('Missing position pool identifier')
            else:pool=sc.notna()
            ss=sc[pool&sc.notna()];pct=(ss.rank(method='first',ascending=False)-1)/len(ss)*100;grade=tier([pct.loc[idx]])[0]
        passed=grade in str(e.Expected).split('/')
        details.append(dict(alternative=alt,group=e.Group,league=league,year=e.Year,player=e.Player,basis=e.Basis,tier=grade,expected=e.Expected,match=passed,original_tier=e.Tier))
        if e.Player=='Chang-ki Hong':
            zz=cats(q,'batting').iloc[0]
            hong.append(dict(alternative=alt,player=e.Player,year=e.Year,raw_score=float(raw_score(zz.to_numpy()[None,:],spec)[0]),tier=grade,award_match=passed,**zz.to_dict(),SB=q.SB.iloc[0],CS=q.CS.iloc[0]))
det=pd.DataFrame(details);save(det,'award_case_details.csv');save(pd.DataFrame(hong),'hong_changki_case.csv')
aw=det.groupby('alternative').agg(n=('match','size'),matched=('match','sum')).reset_index();aw['concordance']=aw.matched/aw.n
aw['affected_batting_cases']=45;aw['unchanged_fielding_pitching_cases']=19
save(aw,'award_concordance_by_alternative.csv')
assert int(aw.loc[aw.alternative.eq('A_equal'),'matched'].iloc[0])==63

oldinv=pd.read_csv(AGE/'inversion_resolution_83pairs.csv');rem=oldinv[~oldinv.resolved].copy();assert len(rem)==2
remaining=[]
for e in rem.itertuples():
    for alt in alts:
        rr=ranklong[ranklong.alternative.eq(alt)].set_index('player_name')
        a=rr.loc[e.older_player];b=rr.loc[e.younger_player]
        row=dict(alternative=alt,older_player=e.older_player,younger_player=e.younger_player,role=e.role,older_score=a.final_score,younger_score=b.final_score,older_rank=a['rank'],younger_rank=b['rank'],resolved=a.final_score>b.final_score)
        # Record all original category contributions, not only the running hypothesis.
        da=d[d.player_name.eq(e.older_player)].iloc[0];db=d[d.player_name.eq(e.younger_player)].iloc[0]
        for cat in CAT[e.role]:row['A_raw_gap_'+cat]=.25*(da['source_z_'+cat]-db['source_z_'+cat])
        remaining.append(row)
save(pd.DataFrame(remaining),'remaining_2pairs_analysis.csv')
comp=pd.DataFrame(comparisons).merge(aw,on='alternative');save(comp,'weighting_alternatives_comparison.csv')
print(json.dumps(alts,indent=2));print(comp[['alternative','market_test_log_MAE','matched','eligible_n']].to_string(index=False),flush=True)

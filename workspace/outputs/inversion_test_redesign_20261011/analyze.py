
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Measurement-only analysis of frozen rankings. Counterfactuals never replace scores."""
from pathlib import Path
import hashlib,json,itertools,os
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent; R=_config.ROOT; S=R/'outputs/window_career_research_20261009'
EPS=1e-9
def save(f,n):f.to_csv(O/n,index=False,float_format='%.12g')
def read(n):return pd.read_csv(S/n)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def manifest():
    out={}
    for root in ['outputs','pipeline','workbook_work','document_work','Data_cleaning(integration)','Data_cleaning(tiering)','Data_cleaning_2(with_fee)','App(scouting_report_site)']:
        for par,dirs,files in os.walk(R/root):
            dirs[:]=[x for x in dirs if x not in ['node_modules','.git','__pycache__',O.name]]
            for n in files:
                p=Path(par)/n;out[str(p.relative_to(R))]=sha(p)
    return out
if not (O/'integrity_before.json').exists():(O/'integrity_before.json').write_text(json.dumps(manifest(),indent=2))

# Universe uses source metadata only, before any scores are read.
d=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=['target_id','player_name','source_league','source_role','position_group','acquisition_age','evidence_reliability','source_ops','source_fip','league_fit_player_id'])
assert len(d)==707 and d.target_id.is_unique
d['group']=np.where(d.source_role.eq('batting'),'BAT',d.position_group)
d['pid']=d.source_league+':'+d.source_role+':'+d.league_fit_player_id.astype(str).str.replace(r'\.0$','',regex=True)
d=d.set_index('target_id'); pairs=[]
for (league,role),g in d.groupby(['source_league','source_role']):
    for oi,yi in itertools.permutations(g.index,2):
        a,b=d.loc[oi],d.loc[yi];gap=a.acquisition_age-b.acquisition_age
        if gap not in (1,2):continue
        full=a.evidence_reliability>=1-1e-8 and b.evidence_reliability>=1-1e-8
        eq=abs(a.evidence_reliability-b.evidence_reliability)<1e-8
        same=a['group']==b['group'] and a['group'] in ['BAT','SP','RP']
        pairs.append(dict(pair_id=oi+'__'+yi,older_id=oi,younger_id=yi,older_name=a.player_name,younger_name=b.player_name,league=league,role=role,older_group=a['group'],younger_group=b['group'],older_age=a.acquisition_age,younger_age=b.acquisition_age,age_gap=gap,older_evidence=a.evidence_reliability,younger_evidence=b.evidence_reliability,same_group=same,both_full_evidence=full,equal_evidence=eq,primary_universe=same and full,age1_universe=same and full and gap==1,equal_evidence_universe=same and eq,role_only_universe=full))
u=pd.DataFrame(pairs);save(u,'pair_universe.csv')
(O/'universe_frozen.json').write_text(json.dumps({'file_sha256':sha(O/'pair_universe.csv'),'conditions':'same league/role/group; age gap1 or2; both reliability1; no performance/score filters','primary_pairs':int(u.primary_universe.sum()),'source_metadata_sha256':sha(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv')},indent=2))
print('Universe fixed',len(u),int(u.primary_universe.sum()),flush=True)

# Read stored scores only after the universe has been fixed.
scores=read('candidate_joint_alternatives_707.csv'); names=list(scores.alternative.unique())
assert len(names)==8 and scores.groupby('alternative').key.nunique().eq(707).all()
scoremap={n:g.set_index('key') for n,g in scores.groupby('alternative')}
new=scoremap['three_year_only']; old=scoremap['incumbent']
prior=read('inversion_pairs_recheck.csv')
orig=pd.read_csv(R/'outputs/aging_curve_research_20261002/inversion_resolution_83pairs.csv')
assert len(orig)==83

# Reconstruct only the input provenance needed for controlled counterfactuals.
# All saved scores and ranks above remain immutable.
p=read('source_panel_compact.csv');p=p[p.year.between(2023,2025)&p.qual].copy()
frames=[]
for league,role,year in itertools.product(['NPB','KBO'],['batting','pitching'],[2023,2024,2025]):
    f=pd.read_csv(R/'Data_cleaning(tiering)'/league/f'{league.lower()}_{role}_{year}.csv',low_memory=False)
    z=pd.DataFrame({'pid':league+':'+role+':'+f.player_id.astype(str).str.replace(r'\.0$','',regex=True),'year':year})
    z['group']='BAT' if role=='batting' else np.where(f.role_group.eq('SP'),'SP','RP')
    cats=['contact','power','discipline','baserunning'] if role=='batting' else ['k','bb','hr','ip']
    for j,cat in enumerate(cats):z['cat'+str(j)]=pd.to_numeric(f['bat_'+cat+'_z_leaguewide' if role=='batting' else 'pitch_z_'+cat],errors='coerce')
    if role=='pitching':
        z['k_minus_bb']=pd.to_numeric(f['K%_final'],errors='coerce')-pd.to_numeric(f['BB%_final'],errors='coerce')
    else:z['k_minus_bb']=np.nan
    frames.append(z)
p=p.merge(pd.concat(frames),on=['pid','year'],validate='one_to_one')
cols=['raw','cat0','cat1','cat2','cat3','k_minus_bb'];means=p.groupby(['league','role','year','group'])[cols].mean()
lk=p.set_index(['pid','year']);agg=[]
for x in p[p.year.eq(2025)].itertuples():
    rows=[lk.loc[(x.pid,y)] if (x.pid,y) in lk.index else None for y in [2025,2024,2023]]
    weights=np.array([1,.75,.75**2]);weights/=weights.sum()
    vol=np.array([z.volume if z is not None else np.nan for z in rows]);out={'pid':x.pid,'league':x.league,'role':x.role,'group':x.group}
    for col in cols:
        val=np.array([z[col] if z is not None else np.nan for z in rows]);valid=np.isfinite(val)&np.isfinite(vol)
        ef=weights*np.nan_to_num(vol)*valid
        value=np.nansum(ef*val)/ef.sum() if ef.sum()>0 else np.nan
        mean=means.loc[(x.league,x.role,2025,x.group),col]
        if col!='k_minus_bb':value=mean+(weights*valid).sum()*(value-mean)
        out[col]=value
    agg.append(out)
agg=pd.DataFrame(agg).set_index('pid');latest=p[p.year.eq(2025)].set_index('pid')
refs={}
for structure,f in [('incumbent',latest),('window',agg)]:
    for key,g in f.groupby(['league','role','group']):refs[(structure,*key)]=np.sort(g.raw.dropna().to_numpy(float))
def pct(ref,value):return 50*(np.searchsorted(ref,value,'left')+np.searchsorted(ref,value,'right'))/len(ref) if len(ref) and np.isfinite(value) else np.nan
inputs=[]
for n,z in scoremap.items():
    for k,x in z.iterrows():
        src=latest if n=='incumbent' else agg; row=src.loc[x.pid]
        trait=x.old_trait if n=='incumbent' else x.trait
        rate=(.7*x.domestic+.3*trait)*(1 if x.league=='NPB' else .9)*x.age_factor*x.evidence
        career=1. if n in ['incumbent','three_year_only'] else x.score/rate if rate>0 and np.isfinite(rate) else np.nan
        inputs.append(dict(alternative=n,key=k,raw_stored=x.raw,raw_from_sources=row.raw,raw_residual=x.raw-row.raw,domestic_stored=x.domestic,domestic_from_raw=pct(refs[('incumbent' if n=='incumbent' else 'window',x.league,x.role,x['group'])],x.raw),trait_used=trait,trait_column_saved=x.trait,career_multiplier=career,reconstructed_score=rate*career,stored_score=x.score,score_residual=rate*career-x.score,cat0=row.cat0,cat1=row.cat1,cat2=row.cat2,cat3=row.cat3,cat_mean_residual=row.raw-np.mean([row.cat0,row.cat1,row.cat2,row.cat3]) if x.role=='batting' else np.nan))
inp=pd.DataFrame(inputs);save(inp,'input_provenance_audit.csv');im={n:g.set_index('key') for n,g in inp.groupby('alternative')}
print('Input audit max residual',inp.score_residual.abs().max(),inp.raw_residual.abs().max(),flush=True)

# Criteria are explicitly separate. X1/X2 are fixed across structures, X3/X4 vary
# with the structure inputs, making them diagnostic rather than cross-model gates.
rows=[]
for pair in u.itertuples():
    oi,yi=pair.older_id,pair.younger_id;sign=1 if pair.role=='batting' else -1
    x1=(d.loc[oi,'source_ops']-d.loc[yi,'source_ops']) if sign==1 else d.loc[yi,'source_fip']-d.loc[oi,'source_fip']
    x2=sign*(new.loc[oi,'metric']-new.loc[yi,'metric'])
    kb=agg.loc[new.loc[oi,'pid'],'k_minus_bb']-agg.loc[new.loc[yi,'pid'],'k_minus_bb'] if pair.role=='pitching' else np.nan
    for n,z in scoremap.items():
        a,b=z.loc[oi],z.loc[yi];sgap=a.score-b.score
        for criterion,gap in [('X1_latest_OPS_FIP',x1),('X2_window_OPS_FIP',x2),('X3_composite_raw',a.raw-b.raw),('X4_domestic_percentile',a.domestic-b.domestic),('P1_window_K_minus_BB',kb)]:
            if criterion.startswith('P1') and pair.role!='pitching':continue
            scorevalid=np.isfinite(a.score) and np.isfinite(b.score)
            criterionvalid=np.isfinite(gap)
            better=criterionvalid and gap>EPS
            lower=scorevalid and sgap<-EPS
            rows.append(dict(pair_id=pair.pair_id,alternative=n,criterion=criterion,role=pair.role,league=pair.league,older_id=oi,younger_id=yi,older_name=pair.older_name,younger_name=pair.younger_name,performance_gap=gap,score_gap_older_minus_younger=sgap,older_rank=a['rank'],younger_rank=b['rank'],score_valid=scorevalid,criterion_valid=criterionvalid,older_better=better,inversion=better and lower,score_tie=scorevalid and abs(sgap)<=EPS,primary_universe=pair.primary_universe,age1_universe=pair.age1_universe,equal_evidence_universe=pair.equal_evidence_universe,role_only_universe=pair.role_only_universe))
results=pd.DataFrame(rows);save(results,'inversion_by_criterion.csv')

# The assessment denominator is fixed even when criterion superiority or availability varies.
rate_rows=[]; mag=[]; th=[]
for universe in ['primary_universe','age1_universe','equal_evidence_universe','role_only_universe']:
    f=results[results[universe]]
    for (n,criterion,role),g in f.groupby(['alternative','criterion','role']):
        valid=g.score_valid & g.criterion_valid; better=valid & g.older_better; flags=g.inversion
        rate_rows.append(dict(universe=universe,alternative=n,criterion=criterion,role=role,universe_pairs=len(g),scorable_pairs=int(valid.sum()),older_better_pairs=int(better.sum()),inversions=int(flags.sum()),inversion_rate_universe=flags.sum()/len(g),inversion_rate_among_better=flags.sum()/better.sum() if better.sum() else np.nan,missing_pairs=int((~valid).sum())))
        if universe!='primary_universe':continue
        z=g[flags]
        for metric,s in [('performance_gap',z.performance_gap),('score_deficit',-z.score_gap_older_minus_younger),('rank_deficit',z.older_rank-z.younger_rank)]:
            mag.append(dict(alternative=n,criterion=criterion,role=role,metric=metric,n=len(s),q0=s.min(),q25=s.quantile(.25),q50=s.median(),q75=s.quantile(.75),q90=s.quantile(.9),q100=s.max()))
        # No score-calibrated threshold. Existing OPS/FIP cutoffs are retained only
        # for historical sensitivity. Positive-gap weighting avoids new cutoffs.
        pos=g.performance_gap.clip(lower=0).where(valid,0).fillna(0)
        threshold=(.1 if role=='batting' else .75) if criterion in ['X1_latest_OPS_FIP','X2_window_OPS_FIP'] else np.nan
        for policy in ['any_positive','positive_gap_weighted','legacy_gap_cutoff']:
            if policy=='legacy_gap_cutoff' and not np.isfinite(threshold):continue
            mask=g.inversion if policy!='legacy_gap_cutoff' else g.inversion & g.performance_gap.ge(threshold)
            weighted=float(pos[g.inversion].sum()/pos.sum()) if pos.sum()>0 else np.nan
            th.append(dict(alternative=n,criterion=criterion,role=role,policy=policy,threshold=threshold if policy=='legacy_gap_cutoff' else 0,inversions=int(mask.sum()),universe_pairs=len(g),rate_universe=mask.sum()/len(g),performance_gap_weighted_rate=weighted if policy=='positive_gap_weighted' else np.nan,mean_normalized_rank_deficit=float(np.sum(pos*np.maximum(g.older_rank-g.younger_rank,0)/706)/pos.sum()) if pos.sum()>0 else np.nan))
save(pd.DataFrame(rate_rows),'inversion_rates_by_structure.csv');save(pd.DataFrame(mag),'magnitude_distributions.csv');save(pd.DataFrame(th),'threshold_comparison.csv')

# Controlled pairwise interventions. Counterfactuals preserve original population
# reference CDF and all other input axes; they are not alternative production scores.
decomp=[]
flags=results[results.primary_universe & results.inversion]
latest_gap_map=results[results.criterion.eq('X1_latest_OPS_FIP')].set_index(['alternative','pair_id']).performance_gap.to_dict()
for (n,pairid),ff in flags.groupby(['alternative','pair_id']):
    rr=ff.iloc[0];a=scoremap[n].loc[rr.older_id];b=scoremap[n].loc[rr.younger_id]
    ia=im[n].loc[rr.older_id];ib=im[n].loc[rr.younger_id]
    va=dict(domestic=a.domestic,trait=ia.trait_used,age_factor=a.age_factor,reliability=a.evidence,career_multiplier=ia.career_multiplier)
    vb=dict(domestic=b.domestic,trait=ib.trait_used,age_factor=b.age_factor,reliability=b.evidence,career_multiplier=ib.career_multiplier)
    league=1 if a.league=='NPB' else .9
    def formula(z):return (.7*z['domestic']+.3*z['trait'])*league*z['age_factor']*z['reliability']*z['career_multiplier']
    actual=a.score-b.score
    ref=refs[('incumbent' if n=='incumbent' else 'window',a.league,a.role,a['group'])]
    calculations=[]
    for component in ['window_metric','composite_raw','domestic','trait','age_factor','reliability','career_multiplier','contact','power','discipline','baserunning']:
        aa=va.copy();bb=vb.copy();status='controlled equalization; frozen other inputs';cv=np.nan
        if component=='window_metric':status='not a direct score input; no intervention map identified';gap=np.nan
        elif component=='composite_raw':
            cv=(a.raw+b.raw)/2;aa['domestic']=bb['domestic']=pct(ref,cv);gap=formula(aa)-formula(bb)
        elif component in va:
            cv=(va[component]+vb[component])/2;aa[component]=bb[component]=cv;gap=formula(aa)-formula(bb)
        elif a.role!='batting':status='not applicable to pitcher';gap=np.nan
        else:
            j=['contact','power','discipline','baserunning'].index(component);ac=ia['cat'+str(j)];bc=ib['cat'+str(j)];cv=(ac+bc)/2
            if max(abs(ia.cat_mean_residual),abs(ib.cat_mean_residual))>1e-8 or not np.isfinite(cv):
                status='unavailable: category aggregate does not reconcile';gap=np.nan
            else:
                aa['domestic']=pct(ref,a.raw+.25*(cv-ac));bb['domestic']=pct(ref,b.raw+.25*(cv-bc));gap=formula(aa)-formula(bb)
                status='category in composite only; trait and career probability held fixed'
        decisive=bool(np.isfinite(gap) and gap>=-EPS)
        endpoints=[]
        for use_older in [True,False]:
            aaa=va.copy();bbb=vb.copy();value=np.nan
            if component in va:
                value=va[component] if use_older else vb[component]
                aaa[component]=bbb[component]=value
            elif component=='composite_raw':
                value=a.raw if use_older else b.raw
                aaa['domestic']=bbb['domestic']=pct(ref,value)
            elif a.role=='batting' and component in ['contact','power','discipline','baserunning'] and np.isfinite(gap):
                j=['contact','power','discipline','baserunning'].index(component);ac=ia['cat'+str(j)];bc=ib['cat'+str(j)]
                value=ac if use_older else bc
                aaa['domestic']=pct(ref,a.raw+.25*(value-ac));bbb['domestic']=pct(ref,b.raw+.25*(value-bc))
            endpoints.append(formula(aaa)-formula(bbb) if np.isfinite(value) else np.nan)
        calculations.append(dict(component=component,common_value=cv,counterfactual_gap=gap,change_in_gap=gap-actual if np.isfinite(gap) else np.nan,decisive=decisive,gap_equalized_to_older=endpoints[0],gap_equalized_to_younger=endpoints[1],robust_decisive_all_three=bool(decisive and all(np.isfinite(t) and t>=-EPS for t in endpoints)),status=status))
    direct=[z['component'] for z in calculations if z['decisive'] and z['component'] in va]
    cats=[z['component'] for z in calculations if z['decisive'] and z['component'] in ['contact','power','discipline','baserunning']]
    # All minimal resolving sets among direct score axes, when no single one suffices.
    minimal=[]
    if not direct:
        for size in range(2,6):
            for components in itertools.combinations(va,size):
                aa=va.copy();bb=vb.copy()
                for c0 in components:aa[c0]=bb[c0]=(va[c0]+vb[c0])/2
                if formula(aa)-formula(bb)>=-EPS:minimal.append('+'.join(components))
            if minimal:break
    for criterion in ff.criterion:
        for calculation in calculations:
            decomp.append(dict(pair_id=pairid,alternative=n,criterion=criterion,older_name=rr.older_name,younger_name=rr.younger_name,role=a.role,original_score_gap=actual,latest_metric_gap=latest_gap_map.get((n,pairid),np.nan),window_metric_gap=(new.loc[rr.older_id,'metric']-new.loc[rr.younger_id,'metric'])*(1 if a.role=='batting' else -1),composite_raw_gap=a.raw-b.raw,domestic_gap=a.domestic-b.domestic,trait_gap=ia.trait_used-ib.trait_used,age_factor_gap=a.age_factor-b.age_factor,reliability_gap=a.evidence-b.evidence,single_decisive_direct_terms=';'.join(direct) or 'none',decisive_categories=';'.join(cats) or 'none',minimal_joint_sets=';'.join(minimal),**calculation))
decomp=pd.DataFrame(decomp);save(decomp,'component_decomposition.csv')
freq=decomp.groupby(['alternative','criterion','role','component']).agg(flagged_pairs=('pair_id','size'),counterfactual_available=('counterfactual_gap','count'),decisive_pairs=('decisive','sum'),robust_decisive_pairs=('robust_decisive_all_three','sum')).reset_index();freq['decisive_fraction']=freq.decisive_pairs/freq.counterfactual_available.replace(0,np.nan);save(freq,'decisive_component_frequency.csv')

# Original83 is reported as a named subset, including pairs outside the primary universe.
subset=[]
result_index=results.set_index(['pair_id','alternative','criterion'])
universe_index=u.set_index('pair_id')
prior_index=prior.set_index(['alternative','older_player','younger_player'])
for x in orig.itertuples():
    aa=d[(d.player_name==x.older_player)&(d.source_league==x.league)&(d.source_role==x.role)&(d.acquisition_age==x.older_age)]
    bb=d[(d.player_name==x.younger_player)&(d.source_league==x.league)&(d.source_role==x.role)&(d.acquisition_age==x.younger_age)]
    assert len(aa)==len(bb)==1
    pid=aa.index[0]+'__'+bb.index[0]
    for n in names:
        a=scoremap[n].loc[aa.index[0]];b=scoremap[n].loc[bb.index[0]]
        valid=np.isfinite(a.score) and np.isfinite(b.score);resolved=valid and a.score>b.score
        oldrow=prior_index.loc[(n,x.older_player,x.younger_player)]
        entry=dict(pair_id=pid,alternative=n,older_name=x.older_player,younger_name=x.younger_player,role=x.role,previously_resolved=x.resolved,resolved_now=resolved,reintroduced=bool(x.resolved and not resolved),reproduces_previous=resolved==bool(oldrow.resolved_now),score_gap=a.score-b.score,primary_universe=bool(universe_index.loc[pid,'primary_universe']) if pid in universe_index.index else False)
        for criterion in ['X1_latest_OPS_FIP','X2_window_OPS_FIP','X3_composite_raw','X4_domestic_percentile']:
            key=(pid,n,criterion)
            z=result_index.loc[key] if key in result_index.index else None
            entry[criterion+'_gap']=z.performance_gap if z is not None else np.nan
            entry[criterion+'_flag']=bool(z.inversion) if z is not None else False
        subset.append(entry)
save(pd.DataFrame(subset),'original_83_subset_recheck.csv')

# Reproduce the user's reported23/28/16 distinctions from the frozen old lists.
claims=[]
fresh=read('newly_created_inversions.csv');fresh=fresh[fresh.alternative.eq('three_year_only')]
for label,df in [('new54',fresh),('reintroduced19',prior[prior.alternative.eq('three_year_only')&prior.reintroduced])]:
    metric_worse=raw_worse=metric_better_raw_worse=0
    for x in df.itertuples():
        a=new[new.name.eq(x.older_player)&new.role.eq(x.role)].iloc[0];b=new[new.name.eq(x.younger_player)&new.role.eq(x.role)].iloc[0]
        gap=(a.metric-b.metric)*(1 if a.role=='batting' else -1);raw=a.raw-b.raw
        metric_worse+=gap<0;raw_worse+=raw<0;metric_better_raw_worse+=gap>0 and raw<0
    claims.append(dict(list=label,n=len(df),window_metric_older_worse=int(metric_worse),raw_older_worse=int(raw_worse),window_metric_better_raw_worse=int(metric_better_raw_worse)))
save(pd.DataFrame(claims),'legacy_mismatch_reproduction.csv')
print('Done measurements',len(results),len(decomp),flush=True)

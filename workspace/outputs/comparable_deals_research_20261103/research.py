
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json,itertools,re
O=Path(__file__).resolve().parent;R=_config.ROOT;C=R/'outputs/split_acquisition_contract_research_20261005';B=R/'outputs/baserunning_separation_20261013';REL=R/'release_20261103'
def save(f,n):f.to_csv(O/n,index=False,float_format='%.12g')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest():
    roots=[p for p in (R/'outputs').iterdir() if p.is_dir() and re.search('202610[0-9]{2}$',p.name)]+[REL]
    return {str(p.relative_to(R)):sha(p) for root in roots for p in root.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.git','__pycache__','node_modules'])}
if not (O/'before.json').exists():(O/'before.json').write_text(json.dumps(manifest()))
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv');h['norm']=h.player_name.str.lower().str.replace(r'[^a-z0-9]','',regex=True)
l=pd.read_csv(C/'contract_label_construction.csv').query("label_status=='usable_for_model'");l['norm']=l.player_name.str.lower().str.replace(r'[^a-z0-9]','',regex=True)
f=h.merge(l[['norm','contract_start_year','contract_years','total_guarantee_2025_usd']],on='norm',validate='one_to_one');assert len(f)==62
s=pd.read_csv(B/'all_subject_screen_scores.csv').query("window=='three_year' and variant=='S3'");hist=s[s.transfer].set_index('name')
f['age']=f.source_age_actual+f.contract_start_year-f.source_season;f['domestic']=f.player_name.map(hist.domestic);f['trait']=f.player_name.map(hist.trait);f['group']=np.where(f.source_role.eq('batting'),'BAT',np.where(f.source_role_group.eq('SP'),'SP','RP'));f['position']=np.where(f.group.eq('BAT'),f.position_group,'NA');f['league']=f.source_league;f['year']=f.contract_start_year.astype(int);f['guarantee']=f.total_guarantee_2025_usd;f['name']=f.player_name
f['feature_valid']=f[['age','domestic','trait']].notna().all(axis=1)&f.source_season.lt(f.year)&(f.position.ne('unknown'))
save(f[['name','league','group','position','year','source_season','age','domestic','trait','guarantee','contract_years','feature_valid']],'historical_feature_provenance.csv')
inv=f.groupby(['league','group','position'],dropna=False).agg(usable_guarantees=('name','size'),pre_signing_features=('feature_valid','sum')).reset_index();save(inv,'deal_inventory_by_cell.csv')
def pool(x,earlier=True,era=False):
    z=f[f.feature_valid&f.group.eq(x['group'])&f.position.eq(x['position'])]
    if earlier:z=z[z.year.lt(x['year'])]
    if era:z=z[z.year.ge(2018)] if x['year']>=2018 else z[z.year.lt(2018)]
    return z
def distance(x,p,feature):
    # Only earlier reference feature values set scales; no guarantees enter matching.
    names=['age','domestic','trait'];v=p[names].to_numpy(float);scale=np.std(v,axis=0);scale[scale<1e-8]=1
    weights=np.array([1,1,1]) if feature=='balanced' else np.array([2,1,2])
    d=np.sqrt(np.mean(weights*((v-np.array([x[k] for k in names]))/scale)**2,axis=1)/np.mean(weights))
    if feature=='balanced':d=np.sqrt(d*d+(p.league.ne(x['league']).to_numpy(float)))
    else:d=np.sqrt(d*d+2*p.league.ne(x['league']).to_numpy(float))
    return d
def bounds(v,kind):return (float(np.min(v)),float(np.max(v))) if kind=='full' else tuple(np.quantile(v,[.2,.8]))
def band(v):return np.searchsorted([20e6,60e6],v,side='right')
def mode(v):return int(np.argmax(np.bincount(band(v),minlength=3)))
rng=np.random.default_rng(20261103);rows=[];rands=[]
for feature,k,era,kind in itertools.product(['balanced','age_trait'],[3,5,7],[False,True],['full','inner20_80']):
    option=f'{feature}_k{k}_{"era2018" if era else "allera"}_{kind}'
    for _,x in f.iterrows():
        p=pool(x,True,era) if x.feature_valid else f.iloc[:0]
        if len(p)<k:continue
        dd=distance(x,p,feature);ix=np.argsort(dd,kind='stable')[:k];chosen=p.iloc[ix];lo,hi=bounds(chosen.guarantee,kind);ratio=hi/lo;covered=lo<=x.guarantee<=hi
        rv=[];rw=[];rb=[]
        for _ in range(300):
            z=p.iloc[rng.choice(len(p),k,replace=False)].guarantee.to_numpy();a,b=bounds(z,kind);rv.append(a<=x.guarantee<=b);rw.append(b/a);rb.append(mode(z)==band(x.guarantee))
        similar=np.abs(np.log(np.array(rw)/ratio))<=np.log(1.2)
        row=dict(option=option,name=x['name'],year=x.year,league=x.league,group=x.group,feature=feature,k=k,era=era,range=kind,low=lo,high=hi,width_ratio=ratio,covered=covered,distance_max=float(dd[ix].max()),band_correct=mode(chosen.guarantee.to_numpy())==band(x.guarantee),comparables=';'.join(chosen.name),random_coverage=float(np.mean(rv)),random_width_ratio=float(np.median(rw)),random_band_accuracy=float(np.mean(rb)),random_similar_width_coverage=float(np.mean(np.array(rv)[similar])) if similar.any() else np.nan,random_similar_width_n=int(similar.sum()))
        rows.append(row)
z=pd.DataFrame(rows);save(z,'time_ordered_deal_results.csv');agg=[]
for opt,g in z.groupby('option'):
    for segment,gg in [('all',g),('development_pre2018',g[g.year<2018]),('holdout2018plus',g[g.year>=2018])]+[(str(a)+'_'+str(b),t) for (a,b),t in g.groupby(['league','group'])]:
        agg.append(dict(option=opt,segment=segment,n=len(gg),coverage=gg.covered.mean(),median_width_ratio=gg.width_ratio.median(),random_coverage=gg.random_coverage.mean(),random_median_width_ratio=gg.random_width_ratio.median(),random_similar_width_coverage=gg.random_similar_width_coverage.mean(),coverage_margin=gg.covered.mean()-gg.random_coverage.mean(),band_accuracy=gg.band_correct.mean(),random_band_accuracy=gg.random_band_accuracy.mean()))
summary=pd.DataFrame(agg);save(summary,'loo_coverage_width_by_option.csv');save(summary[['option','segment','n','coverage','random_coverage','coverage_margin','median_width_ratio','random_median_width_ratio','random_similar_width_coverage']],'matched_vs_random.csv');save(summary[['option','segment','n','band_accuracy','random_band_accuracy']],'band_fallback.csv')
# Pick design and thresholds on pre2018 only. Distance thresholds derive from historical distributions.
thresholds=[]
for opt,g in z[z.year<2018].groupby('option'):
    for q,width in itertools.product([.5,.75,1],[2.,3.,5.]):
        cut=float(g.distance_max.quantile(q));gg=g[(g.distance_max<=cut)&(g.width_ratio<=width)];n=len(gg)
        # Paired target-level uncertainty, random expectation has300 draws per target.
        diff=gg.covered.to_numpy(float)-gg.random_similar_width_coverage.to_numpy(float);diff=diff[np.isfinite(diff)]
        lower=float(np.quantile([np.mean(rng.choice(diff,len(diff))) for _ in range(500)],.025)) if len(diff) else np.nan
        thresholds.append(dict(option=opt,distance_quantile=q,distance_limit=cut,width_limit=width,n=n,coverage=gg.covered.mean(),margin=gg.covered.mean()-gg.random_similar_width_coverage.mean(),margin95_lower=lower,accepted=n>=8 and gg.covered.mean()>=.8 and lower>0))
tt=pd.DataFrame(thresholds);save(tt,'threshold_development_comparison.csv');qualified=tt[tt.accepted]
# No display unless a development-supported rule also passes untouched-rule2018+ descriptive check.
choice=None
if len(qualified):choice=qualified.sort_values(['n','width_limit','option'],ascending=[False,True,True]).iloc[0].to_dict()
locked=dict(choice=choice,range_support=False,band_support=False,band_rule=None,reason='No qualified development rule' if choice is None else 'Pending fixed-rule historical evaluation')
if choice:
    g=z[(z.option==choice['option'])&(z.year>=2018)&z.distance_max.le(choice['distance_limit'])&z.width_ratio.le(choice['width_limit'])];diff=g.covered.to_numpy(float)-g.random_similar_width_coverage.to_numpy(float);diff=diff[np.isfinite(diff)]
    lower=float(np.quantile([np.mean(rng.choice(diff,len(diff))) for _ in range(1000)],.025)) if len(diff) else np.nan
    locked.update(range_support=bool(len(g)>=8 and g.covered.mean()>=.8 and lower>0),holdout_n=len(g),holdout_coverage=float(g.covered.mean()),holdout_margin95_lower=lower)
# Band eligibility is selected on pre2018; require positive paired95% margin and at least8 targets at both stages.
bandchoices=[]
for opt,g in z[z.year<2018].groupby('option'):
    diff=g.band_correct.to_numpy(float)-g.random_band_accuracy.to_numpy(float);lo=float(np.quantile([np.mean(rng.choice(diff,len(diff))) for _ in range(500)],.025));bandchoices.append((opt,len(g),g.band_correct.mean(),lo))
if bandchoices:
    selected=max(bandchoices,key=lambda x:(x[3],x[2],x[0]));g=z[(z.option==selected[0])&(z.year>=2018)];diff=g.band_correct.to_numpy(float)-g.random_band_accuracy.to_numpy(float);lo=float(np.quantile([np.mean(rng.choice(diff,len(diff))) for _ in range(1000)],.025)) if len(diff) else np.nan
    locked.update(band_rule=selected[0],band_support=bool(selected[1]>=8 and selected[3]>0 and len(g)>=8 and lo>0),band_development_margin95_lower=selected[3],band_holdout_n=len(g),band_holdout_margin95_lower=lo)
(O/'threshold_locked_before_candidates.json').write_text(json.dumps(locked,indent=2,default=lambda v:bool(v) if isinstance(v,np.bool_) else float(v)))
print('Rule locked before candidate read',locked,flush=True)
# Stored model comparison, matched-target overlap where a stored model prediction exists.
pred=pd.read_csv(C/'contract_evaluation_players.csv');interval=pd.read_csv(C/'nested_interval_evaluation_players.csv').query("interval_method=='global_log_conformal'")
ic=pd.read_csv(C/'interval_coverage_measured.csv');width=float(ic.query("evaluation=='time_ordered_holdout_2018_plus' and interval_method=='global_log_conformal' and nominal_coverage==.8").median_width_to_point_ratio.iloc[0]);radius=np.arcsinh(width/2)
old=pred.query("evaluation=='time_ordered_holdout_2018_plus'").copy();old['low']=old.predicted_2025_usd*np.exp(-radius);old['high']=old.predicted_2025_usd*np.exp(radius);old['actual']=old.actual_2025_usd
mi=pd.concat([interval[['player_name','low','high','actual']],old[['player_name','low','high','actual']]]).set_index('player_name');comparisons=[]
for opt,g in z.groupby('option'):
    gg=g[g.name.isin(mi.index)];mm=mi.loc[gg.name]
    comparisons.append(dict(option=opt,n=len(gg),matched_coverage=gg.covered.mean(),matched_median_high_low=gg.width_ratio.median(),model_coverage=float(((mm.actual>=mm.low)&(mm.actual<=mm.high)).mean()),model_median_high_low=float((mm.high/mm.low).median()),note='Same target names; original model development used nestedLOO, not strictly earlier-only; holdout global radius reconstructed from stored width/point'))
save(pd.DataFrame(comparisons),'matched_vs_model_intervals.csv')
# Read707 only after rules are frozen; never relax them based on candidate yield.
board=json.loads((REL/'checkout/release-static/board.json').read_text());current=s[~s.transfer].set_index('key');display=[];named=[]
review_names={'Murakami, Munetaka','Sato, Teruaki','Okamoto, Kazuma'}|set(current[current.group!='BAT'].sort_values('score',ascending=False).head(5).name)
def position(v):
    if v in ['C']:return 'catcher'
    if v in ['LF','CF','RF','OF']:return 'outfield'
    if v in ['1B','2B','3B','SS','IF']:return 'infield'
    if v in ['DH']:return 'dh'
    return 'unknown'
inspect_option=choice['option'] if choice else 'balanced_k3_allera_full'
for b in board:
    a=current.loc[b['id']];x=dict(group=a['group'],position=position(b['position']) if a['group']=='BAT' else 'NA',league=a.league,year=2026,age=a.age,domestic=a.domestic,trait=a.trait)
    p=pool(x,False,False) if all(np.isfinite(x[t]) for t in ['age','domestic','trait']) and x['position']!='unknown' else f.iloc[:0]
    rule=choice['option'] if choice else inspect_option;parts=rule.split('_');feature='age_trait' if rule.startswith('age_trait') else 'balanced';k=int(re.search('_k(\d+)_',rule)[1]);era='era2018' in rule;kind='inner20_80' if 'inner' in rule else 'full'
    if era:p=p[p.year>=2018]
    valid=len(p)>=k;lo=hi=dist=np.nan;selected=f.iloc[:0]
    if valid:
        dd=distance(x,p,feature);ix=np.argsort(dd,kind='stable')[:k];selected=p.iloc[ix];lo,hi=bounds(selected.guarantee,kind);dist=float(dd[ix].max())
    allow=bool(valid and locked['range_support'] and dist<=choice['distance_limit'] and hi/lo<=choice['width_limit']) if choice else False
    text=f'Similar past transfers signed for \u0024{lo/1e6:.1f}M to \u0024{hi/1e6:.1f}M (2025 dollars). Reference deals, not a price estimate.' if allow else 'Not enough evidence to price'
    # Band-only assignment requires its own selected option; not silently substituted for inspect_option.
    band_text=None
    if locked['band_support'] and not allow:
        br=locked['band_rule'];bf='age_trait' if br.startswith('age_trait') else 'balanced';bk=int(re.search('_k(\d+)_',br)[1]);bp=pool(x,False,'era2018' in br)
        if len(bp)>=bk and all(np.isfinite(x[t]) for t in ['age','domestic','trait']):
            bz=bp.iloc[np.argsort(distance(x,bp,bf))[:bk]];band_text=['under20M','20Mto60M','60Mplus'][mode(bz.guarantee.to_numpy())]
    display.append(dict(id=b['id'],name=a['name'],group=a['group'],league=a.league,display_type='range' if allow else 'band' if band_text else 'label',display_text=text if not band_text else 'Reference deal band: '+band_text,low_2025=lo if allow else np.nan,high_2025=hi if allow else np.nan,n_reference=len(selected),max_distance=dist,comparison_option=rule))
    if a['name'] in review_names:
        for t in selected.itertuples():named.append(dict(candidate=a['name'],candidate_group=a['group'],candidate_position=x['position'],candidate_age=x['age'],comparable=t.name,league=t.league,role=t.group,position=t.position,signing_year=t.year,age_at_signing=t.age,term=t.contract_years,guarantee_2025=t.guarantee,display_approved=allow,review='Role/position match; league and age gap require review' if t.league!=a.league or abs(t.age-x['age'])>3 else 'Role/position and age plausible; descriptive research only'))
save(pd.DataFrame(display),'candidate_price_display_707.csv');save(pd.DataFrame(named),'named_player_comparables.csv')
summary=dict(counts=pd.DataFrame(display).display_type.value_counts().to_dict(),rules=locked,n_deals=len(f),valid_features=int(f.feature_valid.sum()),n_named=len(review_names));(O/'summary.json').write_text(json.dumps(summary,indent=2,default=float));print(summary,flush=True)

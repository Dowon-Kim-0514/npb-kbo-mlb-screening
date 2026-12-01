
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Run the isolated study and add uncertainty, reconciliation and QA outputs."""
import runpy
from pathlib import Path
globals().update(runpy.run_path(str(Path(__file__).with_name('research.py'))))

# Reconcile all 118, without manufacturing missing pre-transfer features.
recon=[]
for x in mapping.itertuples():
    role={'batter':'batting','pitcher':'pitching'}.get(x.asia_role)
    year=pd.to_numeric(x.last_asia_season_before_mlb,errors='coerce')
    f=season(x.source_league_for_translation,role,year) if role and pd.notna(year) else None
    q=f[f.norm.eq(norm(x.translation_source_player_name))] if f is not None else pd.DataFrame()
    member=norm(x.player_name) in set(h.norm)
    lookup_method='118_mapping_name'
    if len(q)!=1 and member:
        hh=h[h.norm.eq(norm(x.player_name))].iloc[0]
        f=season(hh.source_league,hh.source_role,hh.source_season)
        q=f[f.norm.eq(norm(hh.source_player_name_in_tiering))]
        lookup_method='verified_76_alias'
    row=dict(player_name=x.player_name,role=role,origin=x.player_origin_type,translation_eligible=x.translation_model_eligible,in_verified_76=member,source_year=year,source_matches=len(q),category_available=len(q)==1,lookup_method=lookup_method)
    if len(q)==1:row.update(cats(q,role).iloc[0].to_dict())
    recon.append(row)
rec=pd.DataFrame(recon);save(rec,'transfer_118_reconciliation.csv')
start=len(effect)
for role in CAT:
    pos=rec[rec.origin.eq('domestic_developed')&rec.role.eq(role)&rec.category_available].rename(columns={c:'source_z_'+c for c in CAT[role]})
    effect_test(pos,d[d.source_role.eq(role)&~d.known_prior_transfer],'expanded_domestic_transfer_list',role)
save(pd.DataFrame(effect[start:]),'expanded_transfer_sensitivity.csv')

# Held-out comparisons: resample players, not repeated contracts independently.
errors={}
for alt,spec in alts.items():
    xx=np.column_stack([small_controls(train),raw_score(train[CAT['batting']],spec)])
    xt=np.column_stack([small_controls(test),raw_score(test[CAT['batting']],spec)])
    b=np.linalg.lstsq(xx,np.log(train.contract_guarantee_usd),rcond=None)[0]
    errors[alt]=np.abs(np.log(test.contract_guarantee_usd.to_numpy())-xt@b)
rng=np.random.default_rng(SEED);players=test.cluster.unique();ixs={p:np.flatnonzero(test.cluster.to_numpy()==p) for p in players}
bootix=[np.concatenate([ixs[p] for p in rng.choice(players,len(players))]) for _ in range(3000)]
rows=[]
for alt in alts:
    diff=errors[alt]-errors['A_equal'];bs=[diff[ix].mean() for ix in bootix]
    rows.append(dict(alternative=alt,n=len(test),MAE=errors[alt].mean(),MAE_difference_vs_A=diff.mean(),paired_player_bootstrap95_lo=np.quantile(bs,.025),paired_player_bootstrap95_hi=np.quantile(bs,.975)))
save(pd.DataFrame(rows),'heldout_paired_uncertainty.csv')

# Small first-contract sample: LOOCV with the same low-dimensional controls.
q=joined[joined.source_role.eq('batting')&joined.contract_guarantee_usd.gt(1)&joined.contract_years.ge(1)].dropna(subset=CAT['batting']+['age','year']).copy()
cc=np.column_stack([np.ones(len(q)),(q.age.to_numpy()-30)/10,(q.year.to_numpy()-2010)/10,q.source_league.eq('KBO').astype(float)])
yy=np.log(q.contract_guarantee_usd.to_numpy());loo=[]
for alt,spec in alts.items():
    xx=np.column_stack([cc,raw_score(q[CAT['batting']],spec)]);err=[]
    for j in range(len(q)):
        keep=np.arange(len(q))!=j;b=np.linalg.lstsq(xx[keep],yy[keep],rcond=None)[0];err.append(yy[j]-xx[j]@b)
    loo.append(dict(alternative=alt,n=len(q),LOOCV_log_MAE=np.abs(err).mean(),LOOCV_log_RMSE=np.sqrt(np.mean(np.array(err)**2)),warning='Small selected transfer sample; exploratory, not independent of case review'))
save(pd.DataFrame(loo),'first_contract_LOOCV.csv')

# Top-30 audit explicitly separates overall scores from recommendation eligibility.
base=set(top.loc[top.alternative.eq('A_equal'),'target_id']);reviews=[]
for x in top.itertuples():
    flags=[]
    if x.acquisition_age>=35:flags.append('35+ veteran review')
    if x.acquisition_age<24:flags.append('under24 prospect watch')
    if x.evidence_seasons<3:flags.append('under3 evidence seasons')
    if not x.mlb_acquisition_trait_gate:flags.append('trait gate fails')
    if x.source_role=='batting' and x.source_ops<.750:flags.append('OPS below .750; review power/league context')
    reviews.append(dict(alternative=x.alternative,rank=x.rank,player=x.player_name,new_vs_A=x.target_id not in base,age=x.acquisition_age,role=x.source_role,OPS=x.source_ops,eligible=x.eligible,segment=x.segment,review='; '.join(flags) or 'No predefined red flag; availability not verified'))
save(pd.DataFrame(reviews),'top30_manual_review.csv')

checks=[]
def check(name,ok,detail):checks.append(dict(check=name,passed=bool(ok),detail=detail))
check('historical_features_76',all(x['category_match'] for x in lineage),'Source-season identity and category values verified')
check('707_per_alternative',ranklong.groupby('alternative').size().eq(707).all(),'8 variants')
check('age_factor_unchanged',all(np.array_equal(z.set_index('target_id').fixed_age_factor.sort_index().to_numpy(),ar.new_age_factor.sort_index().to_numpy(),equal_nan=True) for _,z in ranklong.groupby('alternative')),'Exact frozen prior-study coefficients; missing ages remain missing')
aa=ranklong[ranklong.alternative.eq('A_equal')].set_index('target_id')
check('baseline_score_rank_reproduction',np.allclose(aa.final_score,ar.loc[aa.index].new_score,atol=1e-7) and np.array_equal(aa['rank'],ar.loc[aa.index].new_rank),'Against previous aging study')
pp=aa[aa.source_role.eq('pitching')]
check('pitcher_scores_unchanged',all(np.allclose(z.set_index('target_id').loc[pp.index].final_score,pp.final_score) for _,z in ranklong.groupby('alternative')),'Ranks may move only because hitters move')
check('legacy_awards_reproduction',int(aw.loc[aw.alternative.eq('A_equal'),'matched'].iloc[0])==63,'63 of64')
before=json.loads((O/'integrity_before.json').read_text());after=snapshot()
changes=[dict(path=p,before=hsh,after=after.get(p,'MISSING')) for p,hsh in before.items() if after.get(p)!=hsh]
save(pd.DataFrame(changes,columns=['path','before','after']),'existing_file_changes.csv')
(O/'integrity_after.json').write_text(json.dumps(after,indent=2))
check('existing_file_hashes_unchanged',len(changes)==0,f'{len(before)} pre-existing files checked; {len(changes)} changed')
save(pd.DataFrame(checks),'validation_checks.csv')
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(loo).to_string(index=False));print(rec.groupby(['origin','in_verified_76','category_available']).size());print(pd.DataFrame(checks).to_string(index=False))


# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Isolated screen variants; frozen contract adapter and evaluation replay."""
from pathlib import Path
import json,hashlib,os,itertools,re,unicodedata
import numpy as np
import pandas as pd
from input_adapters import contract_input_bytes
O=Path(__file__).resolve().parent;R=_config.ROOT;W=R/'outputs/window_career_research_20261009';C=R/'outputs/split_acquisition_contract_research_20261005';I=R/'outputs/inversion_test_redesign_20261011'
def save(f,n):f.to_csv(O/n,index=False,float_format='%.12g')
def digest(b):return hashlib.sha256(b).hexdigest()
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
def norm(v):
    s=str(v)
    if ',' in s:a,b=s.split(',',1);s=b+' '+a
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
def serialized(f):return f.to_csv(index=False,float_format='%.12g').encode()

# Contract inputs are frozen into their own snapshot, with no screen config argument.
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
labels=pd.read_csv(C/'contract_label_construction.csv');labels=labels[labels.label_status.eq('usable_for_model')].copy()
h['join_norm']=h.player_name.map(norm);labels['join_norm']=labels.player_name.map(norm)
contract=h.merge(labels[['join_norm','contract_start_year']],on='join_norm',validate='one_to_one')
for j,(bat,pit) in enumerate(zip(['contact','power','discipline','baserunning'],['k','bb','hr','ip'])):contract[f'cat{j}']=np.where(contract.source_role.eq('batting'),contract['source_z_'+bat],contract['source_z_'+pit])
contract['acquisition_raw']=contract[[f'cat{j}' for j in range(4)]].mean(axis=1)
contract['age']=contract.source_age_actual+contract.contract_start_year-contract.source_season
contract['age_missing']=contract.age.isna().astype(float);contract['role_pitcher']=contract.source_role.eq('pitching').astype(float);contract['league_kbo']=contract.source_league.eq('KBO').astype(float);contract['log_volume_model']=np.log1p(contract.source_volume)
features=['acquisition_raw','age','age_missing','role_pitcher','league_kbo','log_volume_model']
frozen=contract[['player_name']+features].copy()
save(frozen,'contract_input_snapshot.csv');save(contract[['player_name']+[f'cat{j}' for j in range(4)]+features[1:]],'contract_category_snapshot.csv')
board=pd.read_csv(C/'board_707_split_outputs.csv')
candidate_contract=pd.DataFrame(dict(player_name=board.player_name,acquisition_raw=board.acquisition_category_raw,age=board.acquisition_age,age_missing=board.acquisition_age.isna().astype(float),role_pitcher=board.source_role.eq('pitching').astype(float),league_kbo=board.source_league.eq('KBO').astype(float),log_volume_model=np.log1p(board.source_volume)))
save(candidate_contract,'contract_candidate_input_snapshot.csv')
def contract_inputs():return contract_input_bytes(O)
initial_contract=contract_inputs()

# Read the exact retained single/window subjects, including historical76 split.
subjects={name:pd.read_csv(W/file) for name,file in [('single','incumbent_score_all_subjects.csv'),('three_year','window_score_all_subjects.csv')]}
assert all(len(f)==783 for f in subjects.values())
panel=pd.read_csv(W/'source_panel_compact.csv');panel=panel[panel.qual].copy()
frames=[]
for league,role in itertools.product(['NPB','KBO'],['batting','pitching']):
    cats=['bat_'+x+'_z_leaguewide' for x in ['contact','power','discipline','baserunning']] if role=='batting' else ['pitch_z_'+x for x in ['k','bb','hr','ip']]
    for path in sorted((R/'Data_cleaning(tiering)'/league).glob(f'{league.lower()}_{role}_*.csv')):
        year=int(path.stem[-4:]);f=pd.read_csv(path,usecols=lambda c:c in ['player_id','role_group']+cats)
        z=pd.DataFrame({'pid':league+':'+role+':'+f.player_id.astype(str).str.replace(r'\.0$','',regex=True),'year':year})
        z['group']='BAT' if role=='batting' else np.where(f.role_group.eq('SP'),'SP','RP')
        for j,c in enumerate(cats):z[f'cat{j}']=pd.to_numeric(f[c],errors='coerce')
        frames.append(z)
panel=panel.merge(pd.concat(frames),on=['pid','year'],validate='one_to_one')
assert not panel.duplicated(['pid','year']).any()
panel['running_median']=panel.groupby(['league','role','year','group']).cat3.transform('median')
lags=panel.copy()
for j in range(3):
    z=panel[['pid','year','volume']+[f'cat{k}' for k in range(4)]].copy();z.year+=j
    lags=lags.merge(z.rename(columns={c:f'{c}_lag{j}' for c in z if c not in ['pid','year']}),on=['pid','year'],validate='one_to_one',how='left')

def aggregate(annual_values,window):
    """Fixed temporal weighting; no parameters fit here."""
    a=panel[['pid','year','league','role','group','volume']].copy();a['value']=annual_values
    a['reference']=a.groupby(['league','role','year','group']).value.transform('mean')
    if window=='single':return a.value.to_numpy()
    for lag in range(3):
        z=a[['pid','year','value','volume']].copy();z.year+=lag
        a=a.merge(z.rename(columns={'value':f'v{lag}','volume':f'n{lag}'}),on=['pid','year'],how='left',validate='one_to_one')
    val=a[['v0','v1','v2']].to_numpy(float);vol=a[['n0','n1','n2']].to_numpy(float);valid=np.isfinite(val)&np.isfinite(vol)
    w=np.array([1,.75,.75**2]);w/=w.sum();ef=np.nan_to_num(vol)*w*valid
    result=np.nansum(val*ef,axis=1)/ef.sum(axis=1);mass=(w*valid).sum(axis=1)
    return a.reference.to_numpy()+mass*(result-a.reference.to_numpy())
catwindows={win:pd.DataFrame({f'cat{j}':aggregate(panel[f'cat{j}'].to_numpy(),win) for j in range(4)},index=pd.MultiIndex.from_frame(panel[['pid','year']])) for win in subjects}
def g_effect(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a[np.isfinite(a)];b=b[np.isfinite(b)]
    if len(a)<2 or len(b)<2:return np.nan
    df=len(a)+len(b)-2;s=np.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(b)-1)*np.var(b,ddof=1))/df)
    return (1-3/(4*df-1))*(np.mean(a)-np.mean(b))/s if s>0 else 0
def metrics(f):
    pos=f[f.transfer].score.to_numpy();neg=f[~f.transfer].score.to_numpy();y=np.r_[np.ones(len(pos)),np.zeros(len(neg))];s=np.r_[pos,neg]
    order=np.argsort(-s,kind='stable');ranked=y[order]
    return dict(n_transferred=len(pos),n_current_controls=len(neg),AP=float(np.sum(np.cumsum(ranked)/np.arange(1,len(y)+1)*ranked)/len(pos)),AUC=float(np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:]))))
def score_screen(window,weights,asymmetric=False,pitch_weights=None):
    sub=subjects[window].copy();values=panel[[f'cat{j}' for j in range(4)]].to_numpy(float)
    raw=panel.raw.to_numpy(float).copy();bat=panel.role.eq('batting').to_numpy()
    if asymmetric:
        raw[bat]=np.nanmean(values[bat,:3],axis=1)+weights[3]*np.minimum(values[bat,3]-panel.running_median.to_numpy()[bat],0)
    elif not np.allclose(weights,.25):
        den=np.isfinite(values[bat])@weights;raw[bat]=np.divide(np.nan_to_num(values[bat])@weights,den,out=np.full(bat.sum(),np.nan),where=den>0)
    if pitch_weights is not None:
        den=np.isfinite(values[~bat])@pitch_weights;raw[~bat]=np.divide(np.nan_to_num(values[~bat])@pitch_weights,den,out=np.full((~bat).sum(),np.nan),where=den>0)
    newraw=aggregate(raw,window)
    lookup=pd.Series(newraw,index=pd.MultiIndex.from_frame(panel[['pid','year']]))
    refs={key:np.sort(newraw[g.index][np.isfinite(newraw[g.index])]) for key,g in panel.groupby(['league','role','year','group'])}
    newdom=[];raws=[]
    for x in sub.itertuples():
        if not np.isfinite(x.end_year) or (x.pid,x.end_year) not in lookup.index:
            raws.append(np.nan);newdom.append(np.nan);continue
        value=lookup.loc[(x.pid,x.end_year)];ref=refs[x.league,x.role,x.year,x.group]
        pct=50*(np.searchsorted(ref,value,'left')+np.searchsorted(ref,value,'right'))/len(ref)
        raws.append(value);newdom.append(pct)
    sub['raw']=raws;sub['domestic']=newdom
    sub['score']=((.7*sub.domestic+.3*(sub.old_trait if window=='single' else sub.trait))*np.where(sub.league.eq('NPB'),1,.9)*sub.age_factor*sub.evidence).fillna(0)
    # Exactly retain stored S0 values, verifying reconstruction first.
    if np.allclose(weights,.25) and not asymmetric and pitch_weights is None:
        err=np.max(np.abs(sub.score-subjects[window].score))
        assert err<1e-7,(window,'S0 did not reproduce',err)
        sub['score']=subjects[window].score
    return sub

# Estimate separation effects on development identities only, per window and role.
derivation=[];definitions=[];allvariants=[];effects={};runtime_contract_proof={};rng=np.random.default_rng(20261013)
for window,sub in subjects.items():
    cc=catwindows[window];dev=sub[sub.period.eq('development') & sub.end_year.notna()]
    for role in ['batting','pitching']:
        group=dev[dev.role.eq(role)];a=np.array([cc.loc[(x.pid,x.end_year),:].to_numpy(float) for x in group[group.transfer].itertuples()]);b=np.array([cc.loc[(x.pid,x.end_year),:].to_numpy(float) for x in group[~group.transfer].itertuples()])
        gs=np.array([g_effect(a[:,j],b[:,j]) for j in range(4)]);positive=np.maximum(gs,0);positive=np.nan_to_num(positive)
        w=positive/positive.sum() if positive.sum()>0 else np.full(4,.25)
        effects[window,role]=w
        draws=np.array([[g_effect(a[rng.integers(len(a),size=len(a)),j],b[rng.integers(len(b),size=len(b)),j]) for j in range(4)] for _ in range(500)])
        for j in range(4):derivation.append(dict(window=window,role=role,kind='development_effect',option=f'category{j}',n_transferred=len(a),n_current_controls=len(b),hedges_g=gs[j],bootstrap95_lo=np.nanquantile(draws[:,j],.025),bootstrap95_hi=np.nanquantile(draws[:,j],.975),weight=w[j],evaluation_used=False))
    w=effects[window,'batting'];prop=np.r_[np.repeat((1-w[3])/3,3),w[3]]
    alternatives={'effect_all_categories':w,'running_derived_others_proportional':prop}
    trial={}
    for label,ww in alternatives.items():
        f=score_screen(window,ww);ms=metrics(f[(f.period=='selection')&(f.role=='batting')]);trial[label]=(ww,ms)
        derivation.append(dict(window=window,role='batting',kind='S2_choice',option=label,**ms,weights=json.dumps(ww.tolist()),evaluation_used=False))
    # Selection chooses AP; exact ties prefer proportional, the simpler form.
    chosen=max(trial,key=lambda k:(trial[k][1]['AP'],k=='running_derived_others_proportional'))
    s2=trial[chosen][0]
    for name,ww,asym in [('S0',np.full(4,.25),False),('S1',np.array([1/3,1/3,1/3,0.]),False),('S2',s2,False),('S3',np.array([1/3,1/3,1/3,.25]),True)]:
        contract_before=contract_inputs()
        f=score_screen(window,ww,asym);f['window']=window;f['variant']=name;allvariants.append(f)
        runtime_contract_proof[window,name]=(contract_before,contract_inputs())
        definitions.append(dict(window=window,variant=name,contact_weight=ww[0],power_weight=ww[1],discipline_weight=ww[2],baserunning_weight=ww[3],asymmetric=asym,derivation=chosen if name=='S2' else 'frozen original coefficient on below-season-group-median penalty' if name=='S3' else 'unchanged' if name=='S0' else 'proportional renormalization',pitcher_change=False))
    # Pitcher-only alternatives; batting S0 held constant. Not mixed into four primary variants.
    for label,pw in [('P_empirical',effects[window,'pitching']),('P_no_IP',np.array([1/3,1/3,1/3,0.]))]:
        contract_before=contract_inputs()
        f=score_screen(window,np.full(4,.25),pitch_weights=pw);f['window']=window;f['variant']=label;allvariants.append(f)
        runtime_contract_proof[window,label]=(contract_before,contract_inputs())
        definitions.append(dict(window=window,variant=label,contact_weight=np.nan,power_weight=np.nan,discipline_weight=np.nan,baserunning_weight=np.nan,asymmetric=False,derivation=json.dumps(pw.tolist()),pitcher_change=True))
    # S3 penalty strength sensitivity, without selecting a new value on evaluation.
    f=score_screen(window,np.r_[np.repeat(1/3,3),w[3]],True)
    for period in ['selection','evaluation']:
        derivation.append(dict(window=window,role='batting',kind='S3_penalty_sensitivity',option='development_derived_running_penalty',period=period,**metrics(f[(f.period==period)&(f.role=='batting')]),weight=w[3],evaluation_used=False))
    print('window computed',window,'S2',s2,flush=True)
long=pd.concat(allvariants,ignore_index=True);save(long,'all_subject_screen_scores.csv');save(pd.DataFrame(definitions),'screen_variant_definitions.csv');save(pd.DataFrame(derivation),'weight_derivation_comparison.csv')

ev=[]
for (window,variant,period,role),g in long.groupby(['window','variant','period','role']):ev.append(dict(window=window,variant=variant,period=period,role=role,**metrics(g),n_statement=f'{int(g.transfer.sum())} transferred {role} players; {int((~g.transfer).sum())} current controls',is_primary_variant=variant.startswith('S')))
evals=pd.DataFrame(ev);save(evals,'predictive_evaluation_by_variant.csv')

# Independently loaded contract bytes remain identical through every actual screen variant.
proof=[]
for (window,variant),g in long.groupby(['window','variant']):
    actual_before,after=runtime_contract_proof[window,variant];baseline=long[(long.window==window)&(long.variant=='S0')].set_index('key')
    score_changes=int(np.sum(abs(g.set_index('key').score-baseline.score)>1e-8))
    proof.append(dict(window=window,variant=variant,contract_input_sha256_before=digest(actual_before),contract_input_sha256_after=digest(after),byte_identical=actual_before==after==initial_contract,screen_subject_scores_changed=score_changes,contract_feature_rows=len(frozen),candidate_contract_feature_rows=len(candidate_contract),contract_loader_accepts_screen_config=False))
# Negative control must detect the old shared-input coupling, without touching any snapshot.
bad=frozen.copy();bad.acquisition_raw=contract[['cat0','cat1','cat2']].mean(axis=1).to_numpy()
baseline_hist=serialized(frozen)
proof.append(dict(window='negative_control',variant='simulated_shared_drop_running',contract_input_sha256_before=digest(baseline_hist),contract_input_sha256_after=digest(serialized(bad)),byte_identical=baseline_hist==serialized(bad),screen_subject_scores_changed=np.nan,contract_feature_rows=len(frozen),candidate_contract_feature_rows=len(candidate_contract),contract_loader_accepts_screen_config=True))
save(pd.DataFrame(proof),'input_independence_proof.csv')

# Replay only stored predictions, no fitting and no new candidate prices.
pred=pd.read_csv(C/'contract_evaluation_players.csv');stored_metrics=pd.read_csv(C/'contract_model_vs_baseline.csv');contract_checks=[]
def price_metrics(actual,predicted):
    error=predicted-actual
    return dict(log_mae=np.mean(abs(np.log(np.maximum(predicted,1))-np.log(actual))),dollar_mae=np.mean(abs(error)),dollar_median_ae=np.median(abs(error)),rmse=np.sqrt(np.mean(error**2)))
for evaluation,g in pred.groupby('evaluation'):
    for model,col in [('selected_model','predicted_2025_usd'),('constant_training_median','baseline_2025_usd')]:
        before=price_metrics(g.actual_2025_usd.to_numpy(),g[col].to_numpy());after=price_metrics(g.actual_2025_usd.to_numpy(),g[col].to_numpy())
        stored=stored_metrics[(stored_metrics.evaluation==evaluation)&(stored_metrics.model==model)].iloc[0]
        for metric,value in before.items():contract_checks.append(dict(evaluation=evaluation,model=model,n=len(g),metric=metric,stored_metric=stored[metric],replayed_before=value,replayed_after=after[metric],exact_replay_match=value==after[metric],stored_rounding_match=np.isclose(value,stored[metric],rtol=1e-9,atol=1e-9),retrained=False))
save(pd.DataFrame(contract_checks),'contract_model_unchanged_check.csv')
# Separate category input schema, deterministic quarter-weight adapter; no learned weights.
separate=pd.read_csv(O/'contract_category_snapshot.csv');roundtrip=separate[['player_name']+features[1:]].copy();roundtrip.insert(1,'acquisition_raw',separate[[f'cat{j}' for j in range(4)]].mean(axis=1));error=np.nanmax(abs(roundtrip[features].to_numpy()-frozen[features].to_numpy()))
save(pd.DataFrame([dict(option='frozen_composite',max_feature_error=0,n=len(frozen),learned_weights=False),dict(option='separate_categories_fixed_quarter_adapter',max_feature_error=error,n=len(frozen),learned_weights=False)]),'contract_schema_comparison.csv')

# Frozen measurement universe. X2 and P1 are exactly copied external criteria.
universe=pd.read_csv(I/'pair_universe.csv');universe=universe[universe.primary_universe].copy();assert len(universe)==3550
previous=pd.read_csv(I/'inversion_by_criterion.csv',usecols=['pair_id','alternative','criterion','performance_gap']);external=previous[(previous.alternative=='incumbent')&previous.criterion.isin(['X1_latest_OPS_FIP','X2_window_OPS_FIP','P1_window_K_minus_BB'])].set_index(['pair_id','criterion']).performance_gap
d=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=['target_id','mlb_acquisition_trait_gate','source_ops','source_fip','farm_primary_proxy']).set_index('target_id')
ranks=[];diagnostics=[];case=[];s3=[]
for (window,variant),g in long.groupby(['window','variant']):
    f=g[~g.transfer].sort_values(['score','domestic','key'],ascending=[False,False,True]).copy();f['rank']=np.arange(1,708);f=f.set_index('key',drop=False)
    f['sanity_flag']=['; '.join(label for yes,label in [(x.age>=35,'35+ veteran'),(x.age<24,'under24'),(x.window_n<3,'fewer3 window seasons'),(not bool(d.loc[x.key,'mlb_acquisition_trait_gate']),'trait gate fails'),(x.role=='batting' and d.loc[x.key,'source_ops']<.750,'latest OPS below .750')] if yes) or 'No predefined flag; posting/health status unverified' for x in f.itertuples()]
    ranks.append(f.head(30).reset_index(drop=True))
    case.append(f[f.name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])].reset_index(drop=True))
    for criterion in ['X1_latest_OPS_FIP','X2_window_OPS_FIP','X3_composite_raw','P1_window_K_minus_BB']:
        for role in ['batting','pitching']:
            if criterion.startswith('P1') and role=='batting':continue
            pairs=universe[universe.role==role];flags=better=0
            for p0 in pairs.itertuples():
                a,b=f.loc[p0.older_id],f.loc[p0.younger_id];gap=a.raw-b.raw if criterion.startswith('X3') else external.loc[(p0.pair_id,criterion)]
                better+=gap>1e-9;flags+=gap>1e-9 and a.score<b.score-1e-9
            diagnostics.append(dict(window=window,variant=variant,criterion=criterion,role=role,universe_pairs=len(pairs),older_better_pairs=int(better),inversions=int(flags),rate_universe=flags/len(pairs),rate_among_better=flags/better if better else np.nan,diagnostic_only=True,X3_partly_circular=criterion.startswith('X3')))
    if variant=='S3':
        s1=long[(long.window==window)&long.variant.eq('S1')].set_index('key');bat=g[g.role=='batting'].set_index('key')
        for cohort,bb in [('all_subjects',bat),('candidates',bat[~bat.transfer]),('historical',bat[bat.transfer])]:
            penalty=bb.raw-s1.loc[bb.index,'raw'];s3.append(dict(window=window,cohort=cohort,n=len(bb),penalized=int((penalty<-1e-9).sum()),max_penalty=-penalty.min(),changed_scores=int((abs(bb.score-s1.loc[bb.index,'score'])>1e-9).sum()),collapsed_into_S1=bool(np.allclose(bb.score,s1.loc[bb.index,'score']))))
save(pd.DataFrame(diagnostics),'inversion_diagnostics_by_variant.csv');save(pd.concat(ranks),'top30_by_variant.csv');save(pd.concat(case),'okamoto_tatsumi_by_variant.csv');save(pd.DataFrame(s3),'S3_collapse_check.csv')
print(evals[(evals.period=='evaluation') & evals.is_primary_variant].to_string(index=False),flush=True)

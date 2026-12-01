
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""End-to-end refitted research stack and 707-player policy ablations.

Not an exact replay of v4: fixed upstream regularization replaces its previously
selected blend. Old OOF features are never reused. Fixed source matrices remain
an explicit scope limit. No web publishing or original data writes.
"""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import validate_model_generalization as v
import build_research_model_v5 as v5

OUT = v.ROOT / 'outputs/Model_6(completed_calculation_review)'
BASE = ['source_age_actual','age_squared','league_kbo_indicator','role_pitcher']
FAMILIES = {'direct':BASE + list(dict.fromkeys(v.BAT+v.PIT)),
            'war_stack':BASE+['refit_war'],
            'war_move_stack':BASE+['refit_war','refit_move_score'],
            'war_move_legacy_traits':BASE+['refit_war','refit_move_score','elite_trait_score'],
            'war_move_observed_traits':BASE+['refit_war','refit_move_score','observed_trait','observed_trait_coverage']}
AUDIT = []

def numeric_frame(d):
    d=d.copy()
    d['league_kbo_indicator']=d.source_league.eq('KBO').astype(float)
    d['role_pitcher']=d.source_role.eq('pitching').astype(float)
    d['age_squared']=d.source_age_actual.pow(2)
    # One direct proxy per domain; no fastball/arsenal=50 default or overlapping offense blend.
    d['observed_trait']=np.where(d.source_role.eq('batting'),d.fit_power,d.fit_stuff)
    d['observed_trait_coverage']=d.observed_trait.notna().astype(float)
    return d

def pipeline(model):
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True),StandardScaler(),model)

def upstream(history, cohort, destination, excluded, cutoff, label):
    h=history[~history.normalized_name.isin(excluded)].copy()
    c=cohort[~cohort.normalized_name.isin(excluded)].copy()
    if cutoff is not None:
        h=h[h.target_window_end.le(cutoff)]
        c=c[c.source_season.add(1).le(cutoff)]
    h=h[h.target_window_complete.eq(True)&h.target_war_3yr_cumulative.notna()]
    assert set(destination.normalized_name).isdisjoint(h.normalized_name)
    assert set(destination.normalized_name).isdisjoint(c.normalized_name)
    d=destination.copy()
    d['refit_war']=np.nan
    d['refit_move_score']=np.nan
    for role in ['batting','pitching']:
        mask=d.source_role.eq(role)
        if not mask.any():continue
        hr=h[h.source_role.eq(role)]
        cr=c[c.source_role.eq(role)]
        features=(v.BAT if role=='batting' else v.PIT)+['source_age_actual','league_kbo_indicator']
        # Frozen before this run; alpha/C are not chosen using external outcomes.
        if len(hr)>=4:
            war=pipeline(Ridge(alpha=100.)).fit(hr[features],hr.target_war_3yr_cumulative)
            d.loc[mask,'refit_war']=war.predict(d.loc[mask,features])
        elif len(hr):
            d.loc[mask,'refit_war']=hr.target_war_3yr_cumulative.median()
        if cr.moved_to_mlb_next.nunique()==2:
            move=pipeline(LogisticRegression(C=.1,class_weight='balanced',max_iter=1500))
            move.fit(cr[features],cr.moved_to_mlb_next)
            ref=np.sort(move.predict_proba(cr[features])[:,1])
            scores=move.predict_proba(d.loc[mask,features])[:,1]
            d.loc[mask,'refit_move_score']=np.searchsorted(ref,scores,side='right')/len(ref)*100
        AUDIT.append({'label':label,'role':role,'war_train_n':len(hr),'move_train_n':len(cr),
                      'move_positives':int(cr.moved_to_mlb_next.sum()),'cutoff':cutoff,
                      'destination_n':int(mask.sum()),'destination_overlap':False})
    return d

def make_design(history, cohort, train, test, blocked, cutoff, seed, label):
    assert set(train.normalized_name).isdisjoint(test.normalized_name)
    blocked=set(blocked)|set(test.normalized_name)
    parts=[]
    for f,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=seed).split(train)):
        val=train.iloc[va]
        parts.append(upstream(history,cohort,val,blocked|set(val.normalized_name),cutoff,f'{label}/crossfit{f}'))
    xtrain=pd.concat(parts).loc[train.index]
    xtest=upstream(history,cohort,test,blocked,cutoff,f'{label}/predict')
    return xtrain,xtest

def fit_predict(train,test,features,alpha):
    m=pipeline(Ridge(alpha=alpha))
    m.fit(train[features],np.log1p(train.actual_contract_2025_usd))
    return np.expm1(np.clip(m.predict(test[features]),-20,30)).clip(100000.)

def policies(cand):
    d=cand.copy()
    prior=d.recommendation_score.copy()
    # Preserve 70:30 and age/league/evidence policies for a controlled ablation.
    d['legacy_score']=prior
    d['observed_trait_score']=np.where(d.source_role.eq('batting'),d.fit_power,d.fit_stuff)
    missing=d.observed_trait_score.isna()
    d['observed_only_score']=(.7*d.domestic_performance_score+.3*d.observed_trait_score)*d.league_strength_factor*d.acquisition_age_factor*d.evidence_reliability
    # No neutral or domestic-only substitute when trait evidence is absent.
    d.loc[missing,'observed_only_score']=np.nan
    d['observed_only_rank']=d.observed_only_score.rank(ascending=False,method='min')
    d['legacy_rank']=d.opportunity_rank
    d['rank_change']=d.legacy_rank-d.observed_only_rank
    d['missing_trait_evidence']=missing
    d['status']='POLICY SENSITIVITY ONLY; no validated new recommendation'
    cols=['target_id','player_name','source_league','source_role','performance_tier','domestic_performance_score','source_age_actual','evidence_seasons','legacy_rank','observed_only_rank','rank_change','elite_trait_score','observed_trait_score','legacy_score','observed_only_score','missing_trait_evidence','status']
    d[cols].to_json(OUT/'policy_comparison_707.json',orient='records',indent=2)
    d.sort_values('observed_only_rank').head(30)[cols].to_json(OUT/'policy_top30_review.json',orient='records',indent=2)
    return {'candidate_count':len(d),'missing_observed_trait':int(missing.sum()),
            'top30_overlap':len(set(d.nsmallest(30,'legacy_rank').target_id)&set(d.nsmallest(30,'observed_only_rank').target_id)),
            'interpretation':'Proxy composition sensitivity, not an accuracy test. Percentile proxies are not direct tracking.'}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[v.SRC/'historical_76_model_input_v4.csv',v.SRC/'contract_model_oof_v4.csv',v.SRC/'historical_move_likelihood_training.csv',v.ROOT/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv']
    h=numeric_frame(pd.read_csv(paths[0])); c=pd.read_csv(paths[1]); cohort=numeric_frame(pd.read_csv(paths[2],low_memory=False))
    d=h.merge(c[['normalized_name','valuation_year','actual_contract_2025_usd']],on='normalized_name',validate='one_to_one')
    d=d[d.actual_contract_2025_usd.gt(0)].reset_index(drop=True)
    assert d.normalized_name.is_unique and len(d)==63
    rows=[]
    splits=list(v5.partitions(d,'contract'))
    for n,(label,tr,te,seed) in enumerate(splits):
        print(f'{n+1}/{len(splits)} {label}',flush=True)
        train,test=d.iloc[tr],d.iloc[te]
        cutoff=int(test.valuation_year.min())-1 if label.startswith('time') else None
        blocked=set(test.normalized_name)
        inner=[]
        for k,(it,iv) in enumerate(KFold(3,shuffle=True,random_state=seed).split(train)):
            inner.append(make_design(h,cohort,train.iloc[it],train.iloc[iv],blocked,cutoff,seed,f'{label}/inner{k}'))
        fulltrain,fulltest=make_design(h,cohort,train,test,blocked,cutoff,seed,label)
        family_predictions={}
        for family,features in FAMILIES.items():
            errors=[]
            for alpha in [100.,10.,1.]:
                actual=np.concatenate([t.actual_contract_2025_usd.to_numpy() for _,t in inner])
                pred=np.concatenate([fit_predict(a,b,features,alpha) for a,b in inner])
                errors.append(float(np.mean(np.abs(actual-pred))))
            alpha=[100.,10.,1.][int(np.argmin(errors))]
            family_predictions[family]=(fit_predict(fulltrain,fulltest,features,alpha),alpha)
        family_predictions['pooled_median']=(np.full(len(test),train.actual_contract_2025_usd.median()),None)
        rolemed=train.groupby('source_role').actual_contract_2025_usd.median()
        family_predictions['role_median']=(test.source_role.map(rolemed).fillna(train.actual_contract_2025_usd.median()).to_numpy(),None)
        for family,(pred,alpha) in family_predictions.items():
            for j,(_,r) in enumerate(test.iterrows()):
                rows.append({'split':label,'family':family,'player':r.normalized_name,'role':r.source_role,'league':r.source_league,'actual':float(r.actual_contract_2025_usd),'predicted':float(pred[j]),'alpha':alpha})
        # Checkpoint progress without treating partial runs as completed.
        (OUT/'progress.json').write_text(json.dumps({'completed_splits':n+1,'total_splits':len(splits),'status':'RUNNING'}))
    results=pd.DataFrame(rows)
    results['design']=np.where(results.split.str.startswith('time'),'time','random_nested')
    results['ae']=(results.actual-results.predicted).abs()
    metrics=[]
    for (design,family),g in results.groupby(['design','family']):
        metrics.append({'design':design,'family':family,'players':int(g.player.nunique()),'mae_usd':float(g.ae.mean()),'median_ae_usd':float(g.ae.median())})
    # Paired player-level bootstrap; repeated predictions first averaged within player.
    uncertainty=[]
    rng=np.random.default_rng(20260920)
    for design,g in results.groupby('design'):
        errors=g.groupby(['player','family']).ae.mean().unstack()
        for fam in FAMILIES:
            dif=(errors[fam]-errors.pooled_median).dropna().to_numpy()
            boots=np.mean(rng.choice(dif,size=(3000,len(dif)),replace=True),axis=1)
            uncertainty.append({'design':design,'family':fam,'mae_difference_vs_pooled':float(dif.mean()),'bootstrap_95_low':float(np.quantile(boots,.025)),'bootstrap_95_high':float(np.quantile(boots,.975)),'scope':'Descriptive player bootstrap; not independent confirmation; training-fold dependence not modeled'})
    cand=numeric_frame(pd.read_csv(paths[3],low_memory=False))
    assert len(cand)==707 and cand.target_id.is_unique
    policy=policies(cand)
    outputs={'metrics':metrics,'paired_uncertainty':uncertainty,'policy_audit':policy,
             'calculation_status':'COMPLETE','deployment_status':'HOLD',
             'scope':'New fully refitted stack on retained feature matrices; not exact legacy v4 replay. Fixed WAR Ridge100/move logistic C0.1. Legacy OOF WAR blending not reused. Prior outcomes already inspected.',
             'remaining':['Raw-to-feature time/provenance audit','43 absent MLB seasons require external verification','Exact legacy blend selection is not reproduced','Fresh external validation and site release QA'],
             'input_hashes':{str(p.relative_to(v.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (OUT/'summary.json').write_text(json.dumps(outputs,indent=2,allow_nan=False))
    (OUT/'held_out_predictions.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    (OUT/'upstream_exclusion_audit.json').write_text(json.dumps(AUDIT,indent=2,allow_nan=False))
    (OUT/'progress.json').write_text(json.dumps({'completed_splits':len(splits),'total_splits':len(splits),'status':'COMPLETE'}))
    print(json.dumps(outputs,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()


# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Joint alternatives, inversion recheck and board sanity. No contracts are priced."""
from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;R=_config.ROOT
def read(n):return pd.read_csv(O/n)
def save(d,n):d.to_csv(O/n,index=False,float_format='%.12g')
new=read('window_score_all_subjects.csv');base=read('incumbent_score_all_subjects.csv')
career=read('career_scenarios_all_subjects.csv')
coef=pd.read_csv(R/'outputs/aging_curve_research_20261002/age_coefficient_old_vs_new.csv').set_index(['role','age']).new_coefficient
d=pd.read_csv(R/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=lambda c:c not in {'risk_flags','comp_details_json'},low_memory=False).set_index('target_id')
ar=pd.read_csv(R/'outputs/aging_curve_research_20261002/ranking_change_707.csv').set_index('target_id')
prior=pd.read_csv(R/'outputs/aging_curve_research_20261002/inversion_resolution_83pairs.csv')
assert len(prior)==83 and prior.resolved.sum()==81

variants={'incumbent':base.copy(),'three_year_only':new.copy()}
equivalence=[]
for bridge,g in career.groupby('bridge'):
    zz=new.merge(g,on='key',how='left',validate='one_to_one')
    for form in ['expected_season_multiplier','survival_age_term_sum','alongside_relative_curve']:
        aa=zz.copy();scores=[]
        for x in aa.itertuples():
            probabilities=np.array([1.,x.P_year1,x.P_year2,x.P_year3])
            curve=np.array([coef.get((x.role,x.age+t),np.nan) for t in range(4)])
            unaged=(.7*x.domestic+.3*x.trait)*(1 if x.league=='NPB' else .9)*x.evidence
            if not np.isfinite(probabilities).all() or not np.isfinite(curve).all():score=np.nan
            elif form=='expected_season_multiplier':score=unaged*x.age_factor*probabilities.sum()
            elif form=='survival_age_term_sum':score=unaged*np.sum(curve*probabilities)
            else:score=x.score*np.sum(probabilities*curve/x.age_factor) if x.age_factor>0 else np.nan
            scores.append(score)
        aa['score']=scores;aa['score_status']='Experimental restricted4-season quality-index sum; not lifetime WAR or contract term'
        variants[bridge+'__'+form]=aa
    x=variants[bridge+'__survival_age_term_sum'].set_index('key').score
    y=variants[bridge+'__alongside_relative_curve'].set_index('key').score
    equivalence.append(dict(bridge=bridge,max_absolute_difference=np.nanmax(np.abs(x-y)),interpretation='Replacement sum and alongside relative curve are algebraically equivalent; current age factor counted once'))
save(pd.DataFrame(equivalence),'combination_equivalence_check.csv')

def metrics(f,period,role):
    z=f[(f.period==period)&(f.role==role)];pos=z[z.transfer].score.to_numpy(float);neg=z[~z.transfer].score.to_numpy(float)
    # Missing experimental estimates are reported separately; unavailable ranks go last,
    # never interpreted as a measured zero remaining career.
    missing=np.isnan(pos).sum()+np.isnan(neg).sum();pos=np.nan_to_num(pos,nan=-1e9);neg=np.nan_to_num(neg,nan=-1e9)
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))];score=np.r_[pos,neg];order=np.argsort(-score,kind='stable');ranked=y[order]
    return dict(n_transferred=len(pos),n_censored=len(neg),AP=np.sum(np.cumsum(ranked)/np.arange(1,len(y)+1)*ranked)/len(pos),AUC=np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])),missing_estimates=missing,baseline_AP=len(pos)/len(y))
validation=[];ranks=[];composition=[];pairrows=[];newpairs=[];cases=[]
oldpairset=set(zip(prior.older_player,prior.younger_player))
for name,f in variants.items():
    for period,role in itertools.product(['development','selection','evaluation'],['batting','pitching']):
        validation.append(dict(alternative=name,period=period,role=role,**metrics(f,period,role),career_component='none' if name in ['incumbent','three_year_only'] else 'auxiliary',original_career_time_split_satisfied=name in ['incumbent','three_year_only'],lifetime_career_validated=False if name not in ['incumbent','three_year_only'] else np.nan))
    z=f[~f.transfer].copy();z['target_id']=z.key
    z=z.sort_values(['score','domestic','key'],ascending=[False,False,True],na_position='last').reset_index(drop=True);z['rank']=np.arange(1,len(z)+1)
    z['alternative']=name
    z['incumbent_rank']=z.target_id.map(ar.new_rank);z['rank_change']=z.incumbent_rank-z['rank']
    z['forecast_MLB_seasons_lifetime']=np.nan
    z['contract_point_usd']=np.nan;z['contract_term_years']=np.nan;z['contract_status']='withheld; contract model not retrained or deployed'
    z['review_eligible']=z.age.between(24,34)&z.target_id.map(d.evidence_seasons).ge(3)&z.domestic.gt(70)&z.target_id.map(d.mlb_acquisition_trait_gate)&~z.target_id.map(d.farm_primary_proxy).fillna(False)
    z['sanity_flags']=z.apply(lambda x:'; '.join(label for label,yes in [
        ('35+ veteran; no automatic recommendation',x.age>=35),('under24 prospect',x.age<24),
        ('fewer than3 window seasons',x.window_n<3),('stale qualifying season',x.end_year<2025),
        ('OPS below.750',x.role=='batting' and d.loc[x.target_id,'source_ops']<.750),
        ('existing trait gate fails',not d.loc[x.target_id,'mlb_acquisition_trait_gate'])] if yes) or 'No predefined flag; posting/FA permission unverified',axis=1)
    ranks.append(z)
    tt=z.head(30);composition.append(dict(alternative=name,n=30,age_min=tt.age.min(),age_max=tt.age.max(),age_mean=tt.age.mean(),age35plus=int(tt.age.ge(35).sum()),age30to34=int(tt.age.between(30,34).sum()),age_under24=int(tt.age.lt(24).sum()),large_contract_projections35plus=0,long_contract_projections35plus=0,contract_check='All contract amounts/terms withheld; participation probabilities are not contract years'))
    for x in z[z.name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])].itertuples():
        orig=d.loc[x.target_id]
        cases.append(dict(alternative=name,player_name=x.name,rank=x.rank,score=x.score,age=x.age,age_factor=x.age_factor,evidence_reliability=x.evidence,window_n=x.window_n,window_end=x.end_year,latest_PA=orig.source_volume,latest_OPS=orig.source_ops,window_OPS=x.metric,raw=x.raw,domestic=x.domestic,trait=x.trait,P_year1=getattr(x,'P_year1',np.nan),P_year2=getattr(x,'P_year2',np.nan),P_year3=getattr(x,'P_year3',np.nan),expected_additional_next3=getattr(x,'expected_additional_next3',np.nan),lifetime_career=np.nan,contract_value=np.nan,contract_term=np.nan))
    zz=z.set_index('target_id')
    for p in prior.itertuples():
        # Names in83 diagnostics are unique; preserve them and the original comparison definition.
        oo=z[z.name.eq(p.older_player)&z.league.eq(p.league)&z.role.eq(p.role)&z.age.eq(p.older_age)]
        yy=z[z.name.eq(p.younger_player)&z.league.eq(p.league)&z.role.eq(p.role)&z.age.eq(p.younger_age)]
        if len(oo)!=1 or len(yy)!=1:raise ValueError('Ambiguous83pair identity '+p.older_player+'/'+p.younger_player)
        old=oo.iloc[0];young=yy.iloc[0]
        resolved=bool(old.score>young.score) if np.isfinite(old.score) and np.isfinite(young.score) else False
        pairrows.append(dict(alternative=name,older_player=p.older_player,younger_player=p.younger_player,role=p.role,previously_resolved=bool(p.resolved),older_score=old.score,younger_score=young.score,older_rank=old['rank'],younger_rank=young['rank'],resolved_now=resolved,reintroduced=bool(p.resolved and not resolved),missing_estimate=not(np.isfinite(old.score) and np.isfinite(young.score)),comparison_note='Legacy pair uses latest-season OPS/FIP; multi-year ordering measures a different performance window'))
    for league,role in itertools.product(['NPB','KBO'],['batting','pitching']):
        ids=d[(d.source_league==league)&(d.source_role==role)&d.evidence_reliability.ge(1-1e-8)&d.acquisition_age.between(24,34)].index
        for oldid,youngid in itertools.permutations(ids,2):
            older=d.loc[oldid];younger=d.loc[youngid]
            if older.acquisition_age-younger.acquisition_age not in (1,2):continue
            if role=='pitching' and older.position_group!=younger.position_group:continue
            met='source_ops' if role=='batting' else 'source_fip'
            gap=(older[met]-younger[met])*(1 if role=='batting' else -1)
            if not np.isfinite(gap) or gap<(.1 if role=='batting' else .75):continue
            oi=zz.loc[oldid];yi=zz.loc[youngid]
            oldbaseline=ar.loc[oldid,'new_score']>ar.loc[youngid,'new_score']
            if oldbaseline and oi.score<yi.score and (older.player_name,younger.player_name) not in oldpairset:
                newpairs.append(dict(alternative=name,older_player=older.player_name,younger_player=younger.player_name,role=role,league=league,older_age=older.acquisition_age,younger_age=younger.acquisition_age,metric=met,latest_performance_advantage=gap,older_new_score=oi.score,younger_new_score=yi.score,older_window_metric=oi.metric,younger_window_metric=yi.metric))
long=pd.concat(ranks,ignore_index=True)
save(long,'candidate_joint_alternatives_707.csv')
save(long[long['rank'].le(30)],'top30_joint_sanity.csv')
save(pd.DataFrame(composition),'top30_age_composition.csv')
save(pd.DataFrame(cases),'okamoto_tatsumi_new_structure.csv')
save(pd.DataFrame(pairrows),'inversion_pairs_recheck.csv')
save(pd.DataFrame(newpairs,columns=['alternative','older_player','younger_player','role','league','older_age','younger_age','metric','latest_performance_advantage','older_new_score','younger_new_score','older_window_metric','younger_window_metric']),'newly_created_inversions.csv')
save(pd.DataFrame(validation),'time_ordered_validation.csv')
save(pd.DataFrame(validation)[~pd.DataFrame(validation).alternative.isin(['incumbent','three_year_only'])],'combination_form_comparison.csv')

# The adopted board remains the incumbent because lifetime/entry validity and the
# requested career split cannot be established. New experiments remain inspectable.
adopted=long[long.alternative.eq('incumbent')].copy();adopted['adoption_status']='Incumbent retained: joint model validation incomplete'
save(adopted,'research_board_707_retained.csv')
summary=dict(window_batting_AP=float(pd.DataFrame(validation).query("alternative=='three_year_only' and period=='evaluation' and role=='batting'").AP.iloc[0]),incumbent_batting_AP=float(pd.DataFrame(validation).query("alternative=='incumbent' and period=='evaluation' and role=='batting'").AP.iloc[0]),pair_reintroductions=pd.DataFrame(pairrows).groupby('alternative').reintroduced.sum().astype(int).to_dict(),new_inversions=pd.DataFrame(newpairs).groupby('alternative').size().to_dict() if len(newpairs) else {},joint_adopted=False,reason='Lifetime and Asian-entry career not defensible; mandated career development split unavailable; experimental pair/age checks recorded')
(O/'joint_summary.json').write_text(json.dumps(summary,indent=2));print(pd.DataFrame(composition).to_string(index=False));print(json.dumps(summary,indent=2))

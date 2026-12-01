
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;ROOT=_config.ROOT
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
before=json.loads((O/'integrity_before.json').read_text())
after={p:sha(ROOT/p) if (ROOT/p).is_file() else None for p in before}
changed=[p for p in before if before[p]!=after[p]]
integrity={'checked_files':len(before),'changed_count':len(changed),'changed_files':changed,'passed':not changed,'scope':'All pre-existing files under outputs, three cleaning stages, pipeline, workbook_work, site app and raw_extract; excluding git, node_modules, __pycache__; research folder excluded. Remote site not changed or redeployed.'}
(O/'integrity_after.json').write_text(json.dumps(after,indent=2))
(O/'integrity_verification.json').write_text(json.dumps(integrity,indent=2))
d=pd.read_csv(ROOT/'outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=lambda c:c not in {'risk_flags','contract_comps','contract_comp_details'} and not c.startswith('contract_'),low_memory=False).set_index('target_id')
r=pd.read_csv(O/'ranking_change_707.csv').set_index('target_id').loc[d.index]
checks=[]
def check(name,value,detail=''):
    checks.append(dict(check=name,passed=bool(value),detail=detail))
check('existing_file_hashes',not changed,str(len(before)))
check('707_exact_ids',len(r)==707 and r.index.is_unique and set(r.index)==set(d.index))
base=(.7*d.domestic_performance_score+.3*d.elite_trait_score)*d.league_strength_factor*d.evidence_reliability
check('old_score_reproduced',np.allclose((base*d.acquisition_age_factor).fillna(0),r.old_score,atol=1e-8))
check('old_rank_reproduced',np.array_equal(r.old_rank,d.opportunity_rank))
for col in ['domestic_performance_score','elite_trait_score','league_strength_factor','evidence_reliability','source_age_actual','acquisition_age']:
    check('unchanged_'+col,np.allclose(r[col],d[col],equal_nan=True,atol=1e-8))
mc=pd.read_csv(O/'method_comparison.csv');b=mc.query('league=="MLB" and role=="shared" and method=="player_FE"').iloc[0]
ages=np.arange(18,46);g=lambda a:b.beta_linear*(a-28)+b.beta_quadratic*(a-28)**2
expected=np.exp(g(r.acquisition_age.clip(18,45))-g(ages).max())
check('coefficient_recomputed_from_fitted_parameters',np.allclose(expected,r.new_age_factor,equal_nan=True,atol=1e-8))
check('new_score_only_age_changed',np.allclose((base*expected).fillna(0),r.new_score,atol=1e-8))
check('known_age_positive_factor',r.loc[r.acquisition_age.notna(),'new_age_factor'].gt(0).all())
check('age35plus_no_zero_age_factor',r.loc[r.acquisition_age.ge(35),'new_age_factor'].gt(0).all())
sort=r.reset_index().sort_values(['new_score','domestic_performance_score','target_id'],ascending=[False,False,True])
check('new_rank_sort_unchanged',np.array_equal(sort.new_rank.to_numpy(),np.arange(1,708)))
inv=pd.read_csv(O/'inversion_resolution_83pairs.csv')
original_inv=pd.read_csv(ROOT/'outputs/okamoto_tatsumi_diagnosis_20261002/similar_rank_inversions.csv')
check('all83pairs_preserved',len(inv)==83)
for col in original_inv:
    if pd.api.types.is_numeric_dtype(original_inv[col]):
        check('pair_input_unchanged_'+col,np.allclose(inv[col],original_inv[col],equal_nan=True,atol=1e-8))
    else:
        check('pair_input_unchanged_'+col,inv[col].fillna('').equals(original_inv[col].fillna('')))
check('resolved_flags',np.array_equal(inv.resolved,inv.older_new_score>inv.younger_new_score))
check('expected81resolved',inv.resolved.sum()==81)
check('seven_requested_outputs',all((O/n).is_file() for n in ['aging_curve_estimation.md','aging_curve_by_role.csv','age_coefficient_old_vs_new.csv','inversion_resolution_83pairs.csv','ranking_change_707.csv','age_coefficient_deviations.csv','conclusion.md']))
pd.DataFrame(checks).to_csv(O/'validation_checks.csv',index=False)
print(json.dumps(integrity,indent=2));print(pd.DataFrame(checks).to_string(index=False))
assert all(x['passed'] for x in checks)

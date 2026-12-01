
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Package decision evidence without changing any production artifact."""
from pathlib import Path
import pandas as pd
import json,hashlib,zipfile
O=Path(__file__).resolve().parent;R=_config.ROOT
rows=[
('cohort','verified76 vs valid68 vs expanded118 domestic subset','24/52 vs22/46; 118=89 domestic+29 foreign imports','verified76 primary; other groups sensitivity','Preserves requested cohort; current707 are censored candidates, not permanent negatives'),
('outcome','total guarantee vs AAV','Both targets estimated in contract_category_relationship.csv; first contract22 hitters/41 pitchers','Report both; total primary','Total mixes term and annual price; AAV checks direction without changing production target'),
('age_missing','missing-age indicator vs known-age-only','MLB hitter1350 vs359; power beta .910 vs.709, running .183 vs.286','Report both','Missing age is material; neither proves missingness ignorable'),
('uncertainty','normal cluster CI vs player bootstrap','First-contract power bootstrap CI [-1.393,1.448]; n22','Bootstrap primary for small first-contract sample; cluster CI for MLB market','Normal approximation alone overstates precision'),
('B_weights','A equal vs nonnegative market weights','B31.549/34.046/29.037/5.367; test MAE .883017 vs A .835510','B research only; A provisionally retained','Empirically learned direction does not establish acquisition predictive superiority'),
('C_running','21 shares from0 to.10 in.005 steps','Historical inner validation chooses .10; final test MAE .882460','Use .10 only as constrained experimental C','Boundary optimum does not support the <=10% constraint as globally optimal'),
('D_exclusion','A includes running vs D excludes running','Awards63/64 vs64/64; test MAE .835510 vs.893700','Do not adopt D','Case improvement trades off with heldout MLB price accuracy'),
('E_asymmetry','training10th vs25th percentile severe-deficit thresholds','thresholds -.472018/-.212348; fitted nonnegative penalties both0','Both collapse to D; no invented penalty','Unconstrained severe-deficit sign opposes the proposed penalty; selection/confounding possible'),
('F_cap','symmetric +/-2z vs +/-3z vs no cap','test MAE .835248/.833242/.835510; both paired improvement CI include0','Keep uncapped baseline','2 and3 are transparent stress-test settings, not data-estimated optimum; extreme power also clipped'),
('evidence_priority','small direct transfer contracts vs large MLB internal market','Direct22; MLB1350 with273 temporal holdout; conflicting running signals','No definitive replacement','Relevance favors direct sample but precision insufficient; large market cannot erase domain shift'),
('validation','first-contract LOOCV vs MLB temporal holdout','C .925024 vs A .950690 on22; C .882460 vs A .835510 on273','Report conflict; no universal winner','Two populations and different controls; no causal or externally validated posting model'),
('domestic_validation','legacy64 award pools vs v4.3 candidate pools','Legacy A63/64 reproduced; affected cases45, fixed cases19','Original pools for awards; v4.3 pools for ranking','Different estimands should not be silently conflated'),
('recommendation_review','all707 score rank vs eligibility-filtered recommendation','A eligible52; B56; C54; D/E55; all top30 age35+0','Keep existing gates and label both','High score is not verified availability; Kim age22 remains prospect watch'),
('pitcher','retain weights vs consider K-prioritized redesign','K g.886; first-contract beta .586 CI [.042,1.066]; IP FA beta .567','Retain and report evidence; no pitcher retune','Review requested; no externally validated pitcher replacement is established'),
('source_snapshot','freeze Hong stored season vs replace with final official season','Stored G140 PA638 SB23 CS22; official G141 PA643 SB23 CS23','Freeze for weights-only comparison; flag source limitation','Do not combine weights experiment with source-data changes'),
]
pd.DataFrame(rows,columns=['decision','alternatives_tried_or_assessed','quantitative_results','choice','reason']).to_csv(O/'weighting_deviations.csv',index=False)
required=['posted_vs_unposted_category_analysis.csv','contract_category_relationship.csv','weighting_alternatives_comparison.csv','okamoto_tatsumi_by_alternative.csv','hong_changki_case.csv','award_concordance_by_alternative.csv','remaining_2pairs_analysis.csv','top30_by_alternative.csv','pitcher_category_review.md','weighting_deviations.csv','conclusion.md']
checks=pd.read_csv(O/'validation_checks.csv')
checks=pd.concat([checks,pd.DataFrame([dict(check='all_requested_files_present',passed=all((O/n).is_file() for n in required),detail=f'{len(required)} requested files')])],ignore_index=True)
checks.to_csv(O/'validation_checks.csv',index=False)
before=json.loads((O/'integrity_before.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(1048576),b''):h.update(v)
    return h.hexdigest()
assert all((R/p).is_file() and sha(R/p)==v for p,v in before.items())
assert checks.passed.all(),checks.to_string(index=False)
out=O/'category_weighting_research_results.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.iterdir()):
        if p.is_file() and p!=out:z.write(p,p.name)
print(checks.to_string(index=False));print(out)

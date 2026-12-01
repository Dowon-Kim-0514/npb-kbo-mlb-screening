from pathlib import Path
import argparse,json,subprocess,sys
import numpy as np
import pandas as pd
from repro_config import INPUTS,PACKAGE
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise SystemExit('Output directory must be empty')
s=pd.read_csv(INPUTS/'screen_subjects.csv').query("window=='three_year' and variant=='S3' and not transfer").copy()
s['league_factor']=np.where(s.league.eq('NPB'),1,.9)
calculated=((.7*s.domestic+.3*s.trait)*s.league_factor*s.age_factor*s.evidence).fillna(0)
if not np.allclose(calculated,s.score,atol=1e-8):raise SystemExit('Frozen score components do not reconcile')
# Retain original serialized precision after independently checking the formula.
s=s.sort_values(['score','domestic','key'],ascending=[False,False,True]);s['rank']=np.arange(1,len(s)+1)
old=pd.read_json(INPUTS/'previous_display.json').set_index('id')
ref=pd.read_csv(INPUTS/'candidate_metadata.csv',usecols=['target_id','source_tier_percentile','mlb_acquisition_trait_gate','farm_primary_proxy','sample_reliability_score','evidence_seasons']).set_index('target_id')
board=[]
for t in s.itertuples():
    z=old.loc[t.key];f=ref.loc[t.key];known=pd.notna(t.age);eligible=known and 24<=t.age<35 and f.evidence_seasons>=3 and f.source_tier_percentile<30 and f.mlb_acquisition_trait_gate and not f.farm_primary_proxy and f.sample_reliability_score>=45 and t.evidence>=.65 and t.score>=60
    status='Age unverified' if not known else 'Veteran review' if t.age>=35 else 'Prospect watch' if t.age<24 or f.evidence_seasons<3 else 'Recommended' if eligible else 'Watchlist'
    board.append(dict(id=t.key,rank=t.rank,name=t.name,league=t.league,role=t.group,team=z.firstTeamTeam,position=z.position,age2025=z.age,moveAge=t.age,tier=z.performanceTier,domestic2025=z.domesticScore,sourceWAR=z.sourceWar,projectedWAR=round(z.predictedWar3yr,1) if pd.notna(z.predictedWar3yr) else None,score=t.score if known else None,screenPercentile=t.domestic,trait=t.trait,ageFactor=t.age_factor,leagueFactor=t.league_factor,reliability=t.evidence,seasons=t.window_n,similarity=z.moveProfileScore,status=status,pricing='Not enough evidence to price'))
assert len(board)==707 and len({p['id'] for p in board})==707
(out/'board.json').write_text(pd.DataFrame(board).to_json(orient='records',force_ascii=False,double_precision=10))
# Canonical JSON generation follows the original JavaScript archive serializer.
subprocess.run(['node',str(PACKAGE/'rebuild_archive.mjs'),str(INPUTS/'archive_processed.json'),str(out/'archive.json')],check=True)
for name in ['index.html','style.css','board.js','methodology.txt']:(out/name).write_bytes((PACKAGE/'release_assets'/name).read_bytes())


# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import csv,json,re,hashlib,zipfile
O=Path(__file__).resolve().parent;D=O/'checkout/dist'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dest=O/'release_validation.csv'
with dest.open() as f:rows=[r for r in csv.DictReader(f) if not r['check'].startswith('bundle:')]
def check(k,ok,e):rows.append(dict(check='bundle:'+k,passed=str(bool(ok)),evidence=str(e)))
files={p.name:p for p in D.iterdir()};required={'board.json','archive.json','index.html','style.css','board.js','methodology.txt'}
check('exact static-file allowlist',set(files)==required,sorted(files))
blob='\n'.join(p.read_text() for p in files.values())
from restricted_content import load_patterns, contains_match

terms = load_patterns(_config.PACKAGE)
check('no restricted terms', not contains_match(blob, terms), 'generated bundle text checked')
check('zero monetary values or pricing fields',not re.search(r'(?:[$€£¥]\s*\d|\bUSD\b|\bAAV\b|contract(?:Point|Low|High|Years|Range|Term|Amount)|\d\s*(?:million|dollars))',blob,re.I),'data, HTML, methodology, script and CSS scanned')
b=json.loads(files['board.json'].read_text());a=json.loads(files['archive.json'].read_text())
bk=set('id rank name league role team position age2025 moveAge tier domestic2025 sourceWAR projectedWAR score screenPercentile trait ageFactor leagueFactor reliability seasons similarity status pricing'.split());ak=set('playerName league role season team performanceTier seasonLeagueFitScore careerLeagueFitScore careerSeasonsUsed'.split())
check('processed output field allowlists',all(set(p)==bk for p in b) and all(set(p)==ak for p in a),f'{len(b)} board rows and {len(a)} derived archive rows; no source tables, raw stat JSON, source files or legacy money fields')
check('every candidate unpriced',all(p['pricing']=='Not enough evidence to price' for p in b),len(b))
check('unknown ages not shown as zero scores',all(p['score'] is None for p in b if p['moveAge'] is None),sum(p['moveAge'] is None for p in b))
check('recommended subset retained',sum(p['status']=='Recommended' for p in b)==48 and len(b)==707,'48 of 707')
check('prior served payload matches retained source backup',sha(O/'v13_served_board.enc')==sha(O/'checkout/public/data/board.enc'),sha(O/'v13_served_board.enc'))
check('source backup readable',zipfile.ZipFile(O/'v13_source_backup.zip').testzip() is None,sha(O/'v13_source_backup.zip'))
with dest.open('w') as f:w=csv.DictWriter(f,fieldnames=['check','passed','evidence']);w.writeheader();w.writerows(rows)
(O/'release_bundle_hashes.json').write_text(json.dumps({k:sha(v) for k,v in files.items()},indent=2))
print([(r['check'],r['evidence']) for r in rows if r['passed'].lower()!='true']);assert all(r['passed'].lower()=='true' for r in rows)

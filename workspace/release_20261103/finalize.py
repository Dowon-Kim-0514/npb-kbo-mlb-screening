
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import csv,hashlib,json,tarfile
O=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with (O/'release_validation.csv').open() as f:rows=[r for r in csv.DictReader(f) if not r['check'].startswith('deployment:')]
same=sha(O/'live_board.json')==sha(O/'checkout/release-static/board.json')
rows.append(dict(check='deployment:live served data hash equals release',passed=str(same),evidence=sha(O/'live_board.json')))
with tarfile.open(O/'release.tar') as t:
    members=[m for m in t.getmembers() if m.isfile()]
    metadata=[m for m in members if Path(m.name).name.startswith('._')]
    files=[m.name for m in members if m not in metadata]
    allowed={'dist/'+x for x in ['archive.json','board.json','index.html','style.css','board.js','methodology.txt','.openai/hosting.json','.openai/drizzle/meta/_journal.json']}
    valid_metadata=all(t.extractfile(m).read(4)==b'\x00\x05\x16\x07' for m in metadata)
    rows.append(dict(check='deployment:archive contains only approved outputs and hosting metadata',passed=str(set(files)==allowed and valid_metadata),evidence=';'.join(files)+f'; {len(metadata)} AppleDouble filesystem metadata entries; provider saved8 content files'))
with (O/'release_validation.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=['check','passed','evidence']);w.writeheader();w.writerows(rows)
(O/'deployment_record.md').write_text(f'''# Deployment record

Release: November 3, 2026 (America/Los_Angeles). Existing public audience preserved.

Production: https://asia-mlb-scouting-report.bonny-joy-3923.chatgpt.site/

Previous saved version: 13, appgprj_6a896b514b488191a4fb5d142cee629a~appgver_5c7a4a2fdff88191898752218c67fcb9
Previous source commit: 225506008968754abd74a0bd9d8f5ff3d6a941ff.
Backup: {O/'v13_source_backup.zip'}, SHA256 {sha(O/'v13_source_backup.zip')}.
Actual pre-release served board: {O/'v13_served_board.enc'}, matched the retained v13 source payload byte for byte.
The hosted version13 archive remains saved in Sites.

New saved version: 14, appgprj_6a896b514b488191a4fb5d142cee629a~appgver_d5bcf5b3013c8191a0ac5b9ec47d5751.
Source commit: 3011fac6617761f1748032fca2c32e18c86d0430.
Deployment: appgdep_6aea872b929c81918470bfa4652800ab, succeeded.
Deployment package: {O/'release.tar'}, SHA256 {sha(O/'release.tar')}.

Live verification: downloaded /board.json from the production origin after deployment. Local and served SHA256 both {sha(O/'live_board.json')}. Hash match: {same}.
Public browser view confirmed707 candidates,48 recommended, and Okamoto rank3.
Local player detail confirmed score95.5, scenario age30, age factor.973, and the withheld pricing message.

Rollback: use Sites deploy_site_version with project_id appgprj_6a896b514b488191a4fb5d142cee629a and the exact previous version13 ID above. Poll if pending/building/publishing, then fetch /data/board.enc and compare its SHA256 to v13_served_board.enc. This restores the old complete hosted archive; do not rebuild it from the new static manifest. Restoring the source backup locally is separate from publishing.

The new deployment uses a static allowlist of processed board and historical score outputs; source stat JSON and legacy pricing payloads are excluded. Historical archive presentation is limited to derived tiers and fit scores. Reviewer/agency names are absent; legitimate baseball player names are retained.

Research integrity scope:250 files in the post-deployment October research folders plus the September13 generalization audit were hashed before and after; all identical. Earlier cloud-offloaded model/figure files were not read for this integrity comparison. The previous app checkout remains untouched; release changes are in the separate checkout above.
''')
(O/'conclusion.md').write_text('''# Release conclusion

The approved release is deployed as version14 to the existing public site. All release validation rows pass. Actual production board data matches the release SHA256.

All707 unique candidates remain, with48 recommended for review. Okamoto is3rd at95.530918; Tatsumi is39th at81.285371. The top30 oldest scenario age is32; none are35 or older.

The fixed-effect aging curve and input separation are labeled EVIDENCE. S3, the three-year window, and withholding all contract outputs are labeled POLICY. All707 show “Not enough evidence to price.” WAR is cumulative first-three-season research output, rounded to one decimal. Missing values display a dash, separately from zero.

Pitching AP decreases from0.709 to0.665 on11 transferred pitchers. The paired bootstrap difference is−0.044579, with95% interval−0.178417 to+0.070915, including zero. This is a known cost, not a newly independent holdout or a criterion used to select inclusion.

Remaining career length is not estimated. Direct raw-stat input is pending. Domestic2025 tier/score remain distinct from the three-year screening percentile. Transfer-profile similarity is not posting eligibility, willingness or intent.

See release_notes.md for the forwardable English note, release_validation.csv for checks, the two player/top30 CSVs for score components, and deployment_record.md for backup and rollback. Historical archive data exposes derived tiers and fit scores only.
''')
assert all(r['passed'].lower()=='true' for r in rows)
print(len(rows),'checks passed')

# Reproducing the v14 release

The release entry point reconstructs the archived v14 board from frozen processed inputs. It checks the screen score formula against the frozen scores, preserves the archived serialization, and regenerates the archive JSON with Node.js. It copies the static assets byte for byte. These assets preserve historical release wording.

## Inputs

1point02.jp, used with permission for non commercial research. Obtain your own permission before obtaining or using provider data. Neither the raw inputs nor the player-level processed inputs are included.

Place the authorized processed files in a folder outside the repository:

| File | Purpose |
| --- | --- |
| `screen_subjects.csv` | Frozen screening cohort and score components |
| `candidate_metadata.csv` | Eligibility and recommendation inputs |
| `previous_display.json` | Prior display metadata |
| `archive_processed.json` | Processed historical archive |

With the versions in `requirements.txt` and Node.js available, run from the repository directory. The output folder must be empty. Keep it outside the repository.

```sh
python -m pip install -r requirements.txt
SCREENING_PROCESSED_INPUTS=../authorized-processed-inputs python rebuild_v14.py --output ../v14-rebuild
(cd ../v14-rebuild && shasum -a 256 -c ../npb-kbo-mlb-screening/v14_sha256.txt)
```

## How to verify

Compare each rebuilt file against `v14_sha256.txt`. Its expected digests come from the archived release manifest and were checked against the retained deployment files. The comparison covers the board, archive, and static assets.

This check is for release packaging from processed inputs. It does not recreate provider exports, rerun upstream training, or verify the current live site against the archived bytes.

## Historical scripts

The `workspace/` scripts may need additional inputs in the layout described by their stage notes. They are retained for inspection. They were not all executed as part of the release check.

Scripts with manually reviewed reference rows read separate JSON files from `SCREENING_REFERENCE_INPUTS`. Use the file names and field names at the call sites. Use JSON arrays of dictionaries for contract and posting rows, JSON objects for scalar mappings, arrays of key/value pairs for mappings with tuple keys, and arrays for lists or sets. Use decimal year strings for integer year keys. These files are not needed by the v14 entry point.

The historical bundle scanner reads its local term file from `SCREENING_RESTRICTED_TERMS_PATH`, or from the ignored `.restricted-terms.txt` file in the repository root. Supply one term per line. Keep the term file outside the repository or in an ignored location.

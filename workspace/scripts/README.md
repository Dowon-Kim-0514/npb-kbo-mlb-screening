# scripts

Snapshot updated 2026-11-13. Stage scripts: add_stage_code_to_snapshot.py, archive_scouting_data.py, build_all_confirmed_asian_transfers.py, build_non_posted_contracts.py, build_npb_age_patch_v2.py, format_cots_contracts.py, retry_archive_missing.py.

Inputs: workspace-relative processed/source artifacts named in the scripts. Outputs: the corresponding workspace stage directory. Paths resolve through the top-level config.json. Historical research programs are archived for audit; run them only with their documented upstream inputs. They are not all executed by the v14 entry point. Dates encoded in stage names identify research dates; unversioned stages predate the post-September research.

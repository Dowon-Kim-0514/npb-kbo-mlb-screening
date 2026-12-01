# pipeline

Snapshot updated 2026-11-13. Stage scripts: build_validation_workbook.mjs, common.py, final_qa.py, inventory_sources.py, stage1_integration.py, stage2_tiering.py.

Inputs: workspace-relative processed/source artifacts named in the scripts. Outputs: the corresponding workspace stage directory. Paths resolve through the top-level config.json. Historical research programs are archived for audit; run them only with their documented upstream inputs. They are not all executed by the v14 entry point. Dates encoded in stage names identify research dates; unversioned stages predate the post-September research.

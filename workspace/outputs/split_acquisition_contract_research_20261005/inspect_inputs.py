
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import pandas as pd

R=_config.ROOT
paths = {
    "contracts": R / "Data_cleaning_2(with_fee)/_reference/contract_units_original.csv",
    "formatted": R / "outputs/npb_kbo_to_mlb_contracts_cots_20260810/npb_kbo_to_mlb_contracts_formatted.csv",
    "hist": R / "outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv",
    "rank": R / "outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv",
    "age": R / "outputs/aging_curve_research_20261002/ranking_change_707.csv",
    "oof": R / "outputs/Model_4(acquisition_opportunity_v4)/contract_model_oof_v4.csv",
    "params": R / "outputs/Model_4(acquisition_opportunity_v4)/contract_interval_parameters_v4.csv",
}

for key, path in paths.items():
    frame = pd.read_csv(path, low_memory=False)
    print(f"\n## {key}: {frame.shape}")
    print(frame.columns.tolist())
    if key == "contracts":
        core = frame[frame.contract_source.eq("core_91_first_mlb")]
        print("core counts", len(core), core.contract_guarantee_usd.notna().sum(), core.contract_years.notna().sum(), core.contract_aav_usd.notna().sum())
        cols = ["player_name", "contract_start_year", "contract_guarantee_usd", "contract_years", "contract_aav_usd", "contract_term", "source_file"]
        print(core[cols].sort_values("contract_start_year").to_string(index=False, max_rows=100))
    elif key == "formatted":
        print(frame.head(5).to_string(index=False))
    elif key == "hist":
        show = [c for c in frame.columns if any(token in c.lower() for token in ["player", "source_", "predict", "target_war", "age", "volume"])]
        print(frame[show].head(8).to_string(index=False))
    elif key == "oof":
        print(frame.head(10).to_string(index=False))

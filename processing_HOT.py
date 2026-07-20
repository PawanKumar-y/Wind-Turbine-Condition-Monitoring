import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "federated_learning"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

from data.Data import data_farm

if __name__ == "__main__":

    # Make sure output folders exist
    for path in ["data_normalisation", "data_prep"]:
        os.makedirs(path, exist_ok=True)

    # ── HOT config ────────────────────────────────────────────────────────────
    cols_HOT = [
        "Timestamp", "Power", "Wind_speed", "Wind_dir", "Amb_temp",
        "Rotor_speed", "Gen_speed", "Nacelle_position",
        "Gear_bear_temp_avg", "Gen_bear_temp_avg",
        "Wind_dir_cos", "Wind_dir_sin",
        "Nacelle_position_cos", "Nacelle_position_sin"
    ]
    rename_HOT = {
        "Power(kW)": "Power"
    }
    list_names_HOT = [
        "WT_01", "WT_02", "WT_03", "WT_04", "WT_05", "WT_06",
        "WT_07", "WT_08", "WT_09", "WT_10", "WT_11", "WT_12"
    ]

    in_cols  = ["Wind_speed", "Wind_dir_cos", "Wind_dir_sin", "Amb_temp"]
    out_cols = ["Power", "Gear_bear_temp_avg", "Rotor_speed", "Gen_speed",
                "Gen_bear_temp_avg", "Nacelle_position_cos", "Nacelle_position_sin"]

    # ── PHASE 5: Initialize & process HOT ────────────────────────────────────
    print("=" * 50)
    print("PHASE 5 — Processing HOT")
    print("=" * 50)
    farm_HOT = data_farm(
        cols=cols_HOT,
        name="HOT",
        list_turbine_name=list_names_HOT,
        DATA_PATH="HOT",
        rename=rename_HOT,
        time_name="Timestamp",
        initialize=True
    )

    # ── PHASE 6: Create time windows ──────────────────────────────────────────
    print("\n" + "=" * 50)
    print("PHASE 6 — Creating time windows")
    print("=" * 50)

    print("\nHOT windows ...")
    farm_HOT.get_window_data(
        in_shift=24*6,
        in_cols=in_cols,
        out_cols=out_cols,
        PATH="data_prep",
        RESET=True
    )

    print("\n✅ All done!")
    print("   Cleaned CSVs      →  data/data_prep/")
    print("   Norm parameters   →  data/data_normalisation/")
    print("   Window tensors    →  data/data_prep/*.pt")
    print("   Timestamps        →  data/data_prep/*.pkl")

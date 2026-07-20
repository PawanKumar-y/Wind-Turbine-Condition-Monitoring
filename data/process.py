import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "federated_learning"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

from data.Data import data_farm

if __name__ == "__main__":

    # Make sure output folders exist
    for path in ["data_normalisation", "data_prep"]:
        os.makedirs(path, exist_ok=True)

    # -- Penmanshiel config ----------------------------------------------------
    cols_penmanshiel = [
        "Timestamp", "Power", "Power_std", "Wind_speed", "Wind_speed_std",
        "Wind_dir", "Wind_dir_std", "Amb_temp", "Amb_temp_std",
        "Gear_oil_temp", "Gear_oil_temp_std", "Front_bear_temp",
        "Front_bear_temp_std", "Rotor_speed", "Rotor_speed_std",
        "Gen_speed", "Gen_speed_std", "Transf_temp", "Transf_temp_std",
        "Blade_pitch", "Blade_pitch_std", "Nacelle_position",
        "Nacelle_position_std", "Rotor_bear_temp", "Rotor_bear_temp_std",
        "Rear_bear_temp", "Rear_bear_temp_std", "Gen_bear_rear_temp",
        "Gen_bear_rear_temp_std", "Gen_bear_front_temp",
        "Gen_bear_front_temp_std",
        "Blade angle (pitch position) A (°)",
        "Blade angle (pitch position) B (°)",
        "Blade angle (pitch position) C (°)"
    ]
    rename_penmanshiel = {
        "# Date and time":                              "Timestamp",
        "Power (kW)":                                   "Power",
        "Power, Standard deviation (kW)":               "Power_std",
        "Wind speed (m/s)":                             "Wind_speed",
        "Wind speed, Standard deviation (m/s)":         "Wind_speed_std",
        "Wind direction (°)":                           "Wind_dir",
        "Wind direction, Standard deviation (°)":       "Wind_dir_std",
        "Nacelle ambient temperature (°C)":             "Amb_temp",
        "Nacelle ambient temperature, StdDev (°C)":     "Amb_temp_std",
        "Gear oil temperature (°C)":                    "Gear_oil_temp",
        "Gear oil temperature, Standard deviation (°C)":"Gear_oil_temp_std",
        "Front bearing temperature (°C)":               "Front_bear_temp",
        "Front bearing temperature, Standard deviation (°C)": "Front_bear_temp_std",
        "Rotor speed (RPM)":                            "Rotor_speed",
        "Rotor speed, Standard deviation (RPM)":        "Rotor_speed_std",
        "Generator RPM (RPM)":                          "Gen_speed",
        "Generator RPM, Standard deviation (RPM)":      "Gen_speed_std",
        "Generator bearing rear temperature (°C)":      "Gen_bear_rear_temp",
        "Generator bearing rear temperature, Std (°C)": "Gen_bear_rear_temp_std",
        "Generator bearing front temperature (°C)":     "Gen_bear_front_temp",
        "Generator bearing front temperature, Std (°C)":"Gen_bear_front_temp_std",
        "Transformer temperature (°C)":                 "Transf_temp",
        "Transformer temperature, StdDev (°C)":         "Transf_temp_std",
        "Blade angle (pitch position) (°)":             "Blade_pitch",
        "Blade angle (pitch position), Standard deviation (°)": "Blade_pitch_std",
        "Nacelle position (°)":                         "Nacelle_position",
        "Nacelle position, Standard deviation (°)":     "Nacelle_position_std",
        "Rotor bearing temp (°C)":                      "Rotor_bear_temp",
        "Rotor bearing temp, StdDev (°C)":              "Rotor_bear_temp_std",
        "Rear bearing temperature (°C)":                "Rear_bear_temp",
        "Rear bearing temperature, Standard deviation (°C)": "Rear_bear_temp_std"
    }
    list_names_penmanshiel = [
        "WT_01", "WT_02", "WT_15", "WT_04", "WT_05", "WT_06",
        "WT_07", "WT_08", "WT_09", "WT_10", "WT_11", "WT_12", "WT_13", "WT_14"
    ]

    # -- Kelmarsh config -------------------------------------------------------
    cols_kelmarsh = [
        "Timestamp", "Power", "Power_std", "Wind_speed", "Wind_speed_std",
        "Wind_dir", "Wind_dir_std", "Amb_temp", "Amb_temp_std",
        "Gear_oil_temp", "Gear_oil_temp_std", "Front_bear_temp",
        "Front_bear_temp_std", "Rotor_speed", "Rotor_speed_std",
        "Gen_speed", "Gen_speed_std", "Transf_temp", "Transf_temp_std",
        "Blade_pitch", "Blade_pitch_std", "Nacelle_position",
        "Nacelle_position_std", "Rotor_bear_temp", "Rotor_bear_temp_std",
        "Rear_bear_temp", "Rear_bear_temp_std", "Gen_bear_rear_temp",
        "Gen_bear_rear_temp_std", "Gen_bear_front_temp",
        "Gen_bear_front_temp_std",
        "Blade angle (pitch position) A (°)",
        "Blade angle (pitch position) B (°)",
        "Blade angle (pitch position) C (°)"
    ]
    rename_kelmarsh = {
        "# Date and time":                              "Timestamp",
        "Power (kW)":                                   "Power",
        "Power, Standard deviation (kW)":               "Power_std",
        "Wind speed (m/s)":                             "Wind_speed",
        "Wind speed, Standard deviation (m/s)":         "Wind_speed_std",
        "Wind direction (°)":                           "Wind_dir",
        "Wind direction, Standard deviation (°)":       "Wind_dir_std",
        "Nacelle ambient temperature (°C)":             "Amb_temp",
        "Nacelle ambient temperature, StdDev (°C)":     "Amb_temp_std",
        "Gear oil temperature (°C)":                    "Gear_oil_temp",
        "Gear oil temperature, Standard deviation (°C)":"Gear_oil_temp_std",
        "Front bearing temperature (°C)":               "Front_bear_temp",
        "Front bearing temperature, Standard deviation (°C)": "Front_bear_temp_std",
        "Rotor speed (RPM)":                            "Rotor_speed",
        "Rotor speed, Standard deviation (RPM)":        "Rotor_speed_std",
        "Generator RPM (RPM)":                          "Gen_speed",
        "Generator RPM, Standard deviation (RPM)":      "Gen_speed_std",
        "Generator bearing rear temperature (°C)":      "Gen_bear_rear_temp",
        "Generator bearing rear temperature, Std (°C)": "Gen_bear_rear_temp_std",
        "Generator bearing front temperature (°C)":     "Gen_bear_front_temp",
        "Generator bearing front temperature, Std (°C)":"Gen_bear_front_temp_std",
        "Transformer temperature (°C)":                 "Transf_temp",
        "Transformer temperature, StdDev (°C)":         "Transf_temp_std",
        "Blade angle (pitch position) (°)":             "Blade_pitch",
        "Blade angle (pitch position), Standard deviation (°)": "Blade_pitch_std",
        "Nacelle position (°)":                         "Nacelle_position",
        "Nacelle position, Standard deviation (°)":     "Nacelle_position_std",
        "Rotor bearing temp (°C)":                      "Rotor_bear_temp",
        "Rotor bearing temp, StdDev (°C)":              "Rotor_bear_temp_std",
        "Rear bearing temperature (°C)":                "Rear_bear_temp",
        "Rear bearing temperature, Standard deviation (°C)": "Rear_bear_temp_std"
    }
    list_names_kelmarsh = ["WT_01", "WT_02", "WT_03", "WT_04", "WT_05", "WT_06"]

    # -- Features of interest (same for both farms) ----------------------------
    in_cols  = ["Wind_speed", "Wind_dir_cos", "Wind_dir_sin", "Amb_temp"]
    out_cols = ["Power", "Gear_bear_temp_avg", "Rotor_speed", "Gen_speed",
                "Gen_bear_temp_avg", "Nacelle_position_cos", "Nacelle_position_sin"]

    # -- PHASE 5: Initialize & process Penmanshiel -----------------------------
    print("=" * 50)
    print("PHASE 5  Processing Penmanshiel")
    print("=" * 50)
    farm_penmanshiel = data_farm(
        cols=cols_penmanshiel,
        name="Penmanshiel",
        list_turbine_name=list_names_penmanshiel,
        DATA_PATH="Penmanshiel",
        rename=rename_penmanshiel,
        time_name="# Date and time",
        initialize=True
    )

    # -- PHASE 5: Initialize & process Kelmarsh --------------------------------
    print("\n" + "=" * 50)
    print("PHASE 5  Processing Kelmarsh")
    print("=" * 50)
    farm_kelmarsh = data_farm(
        cols=cols_kelmarsh,
        name="Kelmarsh",
        list_turbine_name=list_names_kelmarsh,
        DATA_PATH="Kelmarsh",
        rename=rename_kelmarsh,
        time_name="# Date and time",
        initialize=True
    )

    # -- PHASE 6: Create time windows ------------------------------------------
    print("\n" + "=" * 50)
    print("PHASE 6  Creating time windows")
    print("=" * 50)

    print("\nPenmanshiel windows ...")
    farm_penmanshiel.get_window_data(
        in_shift=24*6,
        in_cols=in_cols,
        out_cols=out_cols,
        PATH="data_prep",
        RESET=True
    )

    print("\nKelmarsh windows ...")
    farm_kelmarsh.get_window_data(
        in_shift=24*6,
        in_cols=in_cols,
        out_cols=out_cols,
        PATH="data_prep",
        RESET=True
    )

    print("\n? All done!")
    print("   Cleaned CSVs      ?  data/data_prep/")
    print("   Norm parameters   ?  data/data_normalisation/")
    print("   Window tensors    ?  data/data_prep/*.pt")
    print("   Timestamps        ?  data/data_prep/*.pkl")

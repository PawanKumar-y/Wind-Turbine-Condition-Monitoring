# -*- coding: utf-8 -*-
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "data"))
sys.path.append(os.path.join(os.path.dirname(__file__), "federated_learning"))

from data.Data import data_farm

# -- HillOfTowie config ----------------------------------------------------

# All columns to load from the raw CSVs (post-rename).
# Source bearing cols are kept here so Data.py can compute derived averages
# before and after resampling. They are dropped automatically after resample.
cols_hilloftowie = [
    "Timestamp",
    # -- Primary signals ---------------------------------------------------
    "Power",
    "Wind_speed",
    "Wind_dir",
    "Amb_temp",
    "Rotor_speed",
    "Gen_speed",
    "Nacelle_position",
    # -- Source bearing temps (used to compute derived averages) -----------
    "Front_bear_temp",       # -> Gear_bear_temp_avg
    "Rotor_bear_temp",       # -> Gear_bear_temp_avg
    "Rear_bear_temp",        # -> Gear_bear_temp_avg
    "Gen_bear_front_temp",   # -> Gen_bear_temp_avg
    "Gen_bear_rear_temp",    # -> Gen_bear_temp_avg
]

# Keys must exactly match the raw CSV headers (including the degree symbol).
# The utf-8 declaration on line 1 makes Python accept them without error.
rename_hilloftowie = {
    "# Date and time":                                        "Timestamp",
    "Power (kW)":                                             "Power",
    "Power, Standard deviation (kW)":                         "Power_std",
    "Wind speed (m/s)":                                       "Wind_speed",
    "Wind speed, Standard deviation (m/s)":                   "Wind_speed_std",
    "Wind direction (\xb0)":                                  "Wind_dir",
    "Wind direction, Standard deviation (\xb0)":              "Wind_dir_std",
    "Nacelle ambient temperature (\xb0C)":                    "Amb_temp",
    "Nacelle ambient temperature, StdDev (\xb0C)":            "Amb_temp_std",
    "Gear oil temperature (\xb0C)":                           "Gear_oil_temp",
    "Gear oil temperature, Standard deviation (\xb0C)":       "Gear_oil_temp_std",
    "Front bearing temperature (\xb0C)":                      "Front_bear_temp",
    "Front bearing temperature, Standard deviation (\xb0C)":  "Front_bear_temp_std",
    "Rotor speed (RPM)":                                      "Rotor_speed",
    "Rotor speed, Standard deviation (RPM)":                  "Rotor_speed_std",
    "Generator RPM (RPM)":                                    "Gen_speed",
    "Generator RPM, Standard deviation (RPM)":                "Gen_speed_std",
    "Generator bearing rear temperature (\xb0C)":             "Gen_bear_rear_temp",
    "Generator bearing rear temperature, Std (\xb0C)":        "Gen_bear_rear_temp_std",
    "Generator bearing front temperature (\xb0C)":            "Gen_bear_front_temp",
    "Generator bearing front temperature, Std (\xb0C)":       "Gen_bear_front_temp_std",
    "Transformer temperature (\xb0C)":                        "Transf_temp",
    "Transformer temperature, StdDev (\xb0C)":                "Transf_temp_std",
    "Nacelle position (\xb0)":                                "Nacelle_position",
    "Nacelle position, Standard deviation (\xb0)":            "Nacelle_position_std",
    "Rotor bearing temp (\xb0C)":                             "Rotor_bear_temp",
    "Rotor bearing temp, StdDev (\xb0C)":                     "Rotor_bear_temp_std",
    "Rear bearing temperature (\xb0C)":                       "Rear_bear_temp",
    "Rear bearing temperature, Standard deviation (\xb0C)":   "Rear_bear_temp_std",
}

# -- Only 4 turbines -------------------------------------------------------
list_names_hilloftowie = [
    "WT_09", "WT_10", "WT_11", "WT_12",
]

# -- Input / output feature cols -------------------------------------------
# These must match the column names Data.py produces AFTER processing
# (i.e. after circ_embedding replaces Wind_dir -> Wind_dir_cos / Wind_dir_sin)
in_cols = ["Wind_speed", "Wind_dir_cos", "Wind_dir_sin", "Amb_temp"]

out_cols = [
    "Power",
    "Gear_bear_temp_avg",
    "Rotor_speed",
    "Gen_speed",
    "Gen_bear_temp_avg",
    "Nacelle_position_cos",
    "Nacelle_position_sin",
]

# -- PHASE 5: Initialize & process HillOfTowie -----------------------------
print("\n" + "=" * 50)
print("PHASE 5 -- Processing HillOfTowie (4 turbines)")
print("=" * 50)

farm_hilloftowie = data_farm(
    cols=cols_hilloftowie,
    name="HillOfTowie",
    list_turbine_name=list_names_hilloftowie,
    DATA_PATH=os.path.join(os.path.dirname(__file__), "data", "HillOfTowie"),
    rename=rename_hilloftowie,
    time_name="Timestamp",   # after rename, the column is called "Timestamp"
    initialize=True,
)

# -- PHASE 6: Create time windows ------------------------------------------
print("\nHillOfTowie windows ...")
farm_hilloftowie.get_window_data(
    in_shift=24 * 6,
    in_cols=in_cols,
    out_cols=out_cols,
    PATH=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_prep"),
    RESET=True,
)
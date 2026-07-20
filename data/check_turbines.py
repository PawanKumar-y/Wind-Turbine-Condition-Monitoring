import os, pandas as pd

data_dir = "/nfsshare/users/P127003185/FL-Wind-NBM/data/Penmanshiel"
FEATURE_COLS = ["Wind speed (m/s)", "Wind direction (°)", "Rotor speed (RPM)", "Nacelle position (°)"]
TARGET_COL = "Power (kW)"
SEQ_LEN = 145

for csv_file in sorted(os.listdir(data_dir)):
    if not csv_file.endswith(".csv"):
        continue
    df = pd.read_csv(os.path.join(data_dir, csv_file), low_memory=False)
    needed = FEATURE_COLS + [TARGET_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"{csv_file}: SKIP  missing columns: {missing}")
        continue
    df = df.dropna(subset=needed)
    df = df[df[TARGET_COL] >= 0]
    status = "OK" if len(df) >= SEQ_LEN + 1 else f"SKIP  only {len(df)} rows after cleaning"
    print(f"{csv_file}: {status}  (clean rows: {len(df)})")
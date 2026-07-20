import pandas as pd
import os
import sys

farm_path = "/nfsshare/users/P127003185/FL-Wind-NBM/data/HillOfTowie"
first_file = os.path.join(farm_path, "WT_01.csv")

print(f"Reading: {first_file}")
df = pd.read_csv(first_file, nrows=5)

print("\n" + "="*60)
print("COLUMNS:")
print("="*60)
for i, col in enumerate(df.columns):
    print(f"  {i:2d}: {repr(col)}")

print("\n" + "="*60)
print("FIRST 3 ROWS:")
print("="*60)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
print(df.head(3).to_string())
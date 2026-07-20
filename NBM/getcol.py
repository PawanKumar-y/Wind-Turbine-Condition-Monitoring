import pandas as pd

path = "/nfsshare/users/P127003185/FL-Wind-NBM/data/data_prep/Penmanshiel_WT_01.csv"
df = pd.read_csv(path, nrows=5)
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
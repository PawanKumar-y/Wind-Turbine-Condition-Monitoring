import pandas as pd

df = pd.read_pickle("results/Exp_1/inter_farm_results.pkl")

print("Per-farm HFL+FT MAE:")
for farm in ["Penmanshiel", "Kelmarsh", "HillOfTowie"]:
    mae = df[df["farm"]==farm]["mae_finetuned"].mean()
    print(f"  {farm}: {mae:.2f}")

print("\nOverall average:", round(df["mae_finetuned"].mean(), 2))
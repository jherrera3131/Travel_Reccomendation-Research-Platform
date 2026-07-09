import pandas as pd

df = pd.read_csv("results/results_grid.csv")

print("Average constraint satisfaction")
print("S1:", df["s1_constraint_acc"].mean())
print("S2:", df["s2_constraint_acc"].mean())
if "s3_constraint_acc" in df:
    print("S3:", df["s3_constraint_acc"].mean())

print()

print("Average preference alignment")
print("S1:", df["s1_pref_avg"].mean())
print("S2:", df["s2_pref_avg"].mean())
if "s3_pref_avg" in df:
    print("S3:", df["s3_pref_avg"].mean())

print()

print("Average stability")
print("S1:", df["s1_stability_minus_overlap"].mean())
print("S2:", df["s2_stability_minus_overlap"].mean())
if "s3_stability_minus_overlap" in df:
    print("S3:", df["s3_stability_minus_overlap"].mean())

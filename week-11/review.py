import pandas as pd

df = pd.read_csv("sweep_raw.csv")

if "reviewed_label" not in df.columns:
    df["reviewed_label"] = ""

reviewed = df[df["reviewed_label"].notna() & (df["reviewed_label"] != "")]

if len(reviewed) == 0:
    print("No manually reviewed answers found.")
    print("Open sweep_raw.csv and fill in the reviewed_label column.")
else:
    print("\nReviewer agreement:")
    print(
        (reviewed["pass"].astype(str) == reviewed["reviewed_label"].astype(str))
        .mean()
    )

    print("\nReview comparison:")
    print(pd.crosstab(
        reviewed["pass"],
        reviewed["reviewed_label"],
        rownames=["Automatic label"],
        colnames=["Reviewed label"]
    ))
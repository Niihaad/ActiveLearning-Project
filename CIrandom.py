import pandas as pd
import numpy as np

df = pd.read_csv("random_sampling_log.csv")

summary = []

for ratio in sorted(df["ratio"].unique()):
    accs = df[df["ratio"] == ratio]["accuracy"].values

    mean = accs.mean()
    std = accs.std()
    ci = 1.96 * std / np.sqrt(len(accs))

    summary.append({
        "ratio": ratio,
        "mean_accuracy": mean,
        "std": std,
        "ci_lower": mean - ci,
        "ci_upper": mean + ci
    })

summary_df = pd.DataFrame(summary)
print(summary_df)

summary_df.to_csv("random_sampling_summary.csv", index=False)

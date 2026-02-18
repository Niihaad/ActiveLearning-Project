from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

dataset = load_dataset("ELS4NTA/food_reviews", split="train")  # train contient tout
df = dataset.to_pandas()

print("Distribution initiale des classes :")
print(df["label"].value_counts())

df = df[df["label"] != 1]

df["label"] = df["label"].map({0: 0, 2: 1})

print("\nDistribution après nettoyage et remapping :")
print(df["label"].value_counts())

train_df, test_df = train_test_split(
    df, 
    test_size=0.2,   # 20% pour test
    stratify=df["label"], 
    random_state=42
)

# 5️ AL_data = 80% restant (train_df) ; test_data = 20% (test_df)
AL_DATA_FILE = "food_AL_data.csv"
TEST_DATA_FILE = "food_test_data.csv"

train_df.to_csv(AL_DATA_FILE, index=False)
test_df.to_csv(TEST_DATA_FILE, index=False)

print(f"\nAL_data samples: {len(train_df)}")
print(f"Test_data samples: {len(test_df)}")

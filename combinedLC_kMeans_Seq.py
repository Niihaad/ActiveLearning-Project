#prendre 2× le budget avec uncertainty
#puis réduire au budget final avec K-means

import pandas as pd
import pickle
import time
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from sklearn.cluster import KMeans

# =========================
# PATHS
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_PATH = os.path.join(BASE_PATH, "food_AL.csv")
TEST_DATA_PATH = os.path.join(BASE_PATH, "food_test.csv")

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "combined_uncertainty_diversity_log.csv"

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 2
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-2

UNCERTAINTY_MULTIPLIER = 1  

# =========================
# LOAD TF-IDF
# =========================
with open(TFIDF_PATH, "rb") as f:
    tfidf = pickle.load(f)

# =========================
# LOAD DATA
# =========================
al_df = pd.read_csv(AL_DATA_PATH)
test_df = pd.read_csv(TEST_DATA_PATH)

X_al_tfidf = tfidf.transform(al_df["text"])
X_test_tfidf = tfidf.transform(test_df["text"])
y_test = test_df["label"]

# =========================
# LOG
# =========================
log_df = pd.DataFrame(
    columns=["run", "ratio", "num_samples", "accuracy", "train_time_sec"]
)

# =========================
# ACTIVE LEARNING LOOP
# =========================
for run in range(N_RUNS):
    print(f"\n===== COMBINED RUN {run+1}/{N_RUNS} =====")

    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for ratio in AL_RATIOS:
        budget = int(len(al_df) * ratio)
        preselect = min(len(al_df), budget * UNCERTAINTY_MULTIPLIER)

        # ===== STEP 1: UNCERTAINTY =====
        preds = model.predict(X_al_tfidf.toarray(), verbose=0)
        uncertainty = np.abs(preds.flatten() - 0.5)

        uncertain_indices = np.argsort(uncertainty)[:preselect]

        X_uncertain = X_al_tfidf[uncertain_indices]
        y_uncertain = al_df["label"].iloc[uncertain_indices].values

        # ===== STEP 2: DIVERSITY (K-MEANS) =====
        n_clusters = max(1, budget)  # au moins 1 cluster, proportionnel au nombre d’échantillons

        kmeans = KMeans(n_clusters=n_clusters, random_state=run)
        cluster_ids = kmeans.fit_predict(X_uncertain)

        selected_indices = []

        samples_per_cluster = max(1, budget // n_clusters)

        for c in range(n_clusters):
            cluster_idx = np.where(cluster_ids == c)[0]
            if len(cluster_idx) == 0:
                continue

            chosen = np.random.choice(
                cluster_idx,
                size=min(samples_per_cluster, len(cluster_idx)),
                replace=False
            )
            selected_indices.extend(chosen)

        selected_indices = selected_indices[:budget]

        X_new = X_uncertain[selected_indices]
        y_new = y_uncertain[selected_indices]

        # ===== FINE-TUNING =====
        start = time.time()

        if X_new.shape[0] > 2:
            model.fit(
                X_new.toarray(),
                y_new,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0
            )

        train_time = time.time() - start

        # ===== EVALUATION =====
        _, acc = model.evaluate(
            X_test_tfidf.toarray(),
            y_test,
            verbose=0
        )

        print(
            f"Run {run+1} | Ratio {ratio*100:.0f}% | "
            f"Samples {len(selected_indices)} | Acc {acc:.4f}"
        )

        log_df = pd.concat([log_df, pd.DataFrame({
            "run": [run+1],
            "ratio": [ratio],
            "num_samples": [len(selected_indices)],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })], ignore_index=True)

# =========================
# SAVE
# =========================
log_df.to_csv(LOG_CSV, index=False)
print("\nCombined uncertainty + diversity results saved.")

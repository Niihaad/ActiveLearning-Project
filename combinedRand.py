import pandas as pd
import pickle
import time
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# =========================
# PATHS
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_FILE = os.path.join(BASE_PATH, "food_AL.csv")
TEST_DATA_FILE = os.path.join(BASE_PATH, "food_test.csv")

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "combined_integrated_random_fraction_log.csv"

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 3
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-2
ALPHA = 0.5   # poids pour l'incertitude
BETA = 0.5    # poids pour la diversité
OVERSAMPLE_RATIO = 0.10  # on prend X% + 10% pour la pré-sélection

# =========================
# LOAD TF-IDF
# =========================
with open(TFIDF_PATH, "rb") as f:
    tfidf = pickle.load(f)

# =========================
# LOAD DATA
# =========================
al_df = pd.read_csv(AL_DATA_FILE)
test_df = pd.read_csv(TEST_DATA_FILE)

X_al_tfidf = tfidf.transform(al_df["text"])
X_test_tfidf = tfidf.transform(test_df["text"])
y_test = test_df["label"]

# =========================
# LOG
# =========================
log_df = pd.DataFrame(columns=["run", "ratio", "num_samples", "accuracy", "train_time_sec"])

# =========================
# ACTIVE LEARNING LOOP (INTEGRATED + RANDOM FRACTION)
# =========================
for run in range(N_RUNS):
    print(f"\n===== INTEGRATED-RANDOM FRACTION RUN {run+1}/{N_RUNS} =====")

    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for ratio in AL_RATIOS:
        final_budget = int(len(al_df) * ratio)
        oversample_budget = min(len(al_df), int(final_budget * (1 + OVERSAMPLE_RATIO)))

        # ---- Nombre de clusters proportionnel au budget
        N_CLUSTERS = max(1, final_budget)
        kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=run)
        cluster_ids = kmeans.fit_predict(X_al_tfidf)
        centroids = kmeans.cluster_centers_

        # ===== Uncertainty score =====
        preds = model.predict(X_al_tfidf.toarray(), verbose=0).flatten()
        uncertainty_scores = 1 - np.abs(0.5 - preds) * 2

        # ===== Diversity score =====
        diversity_scores = np.zeros(len(al_df))
        for i in range(len(al_df)):
            cluster_idx = cluster_ids[i]
            centroid = centroids[cluster_idx]
            diversity_scores[i] = np.linalg.norm(X_al_tfidf[i].toarray() - centroid)

        # Normalisation
        scaler = MinMaxScaler()
        uncertainty_scores = scaler.fit_transform(uncertainty_scores.reshape(-1, 1)).flatten()
        diversity_scores = scaler.fit_transform(diversity_scores.reshape(-1, 1)).flatten()

        # ===== Score combiné =====
        combined_score = ALPHA * uncertainty_scores + BETA * diversity_scores

        # Pré-sélection + Random
        preselected_indices = np.argsort(combined_score)[-oversample_budget:]
        final_indices = np.random.choice(preselected_indices, size=final_budget, replace=False)

        X_new = X_al_tfidf[final_indices]
        y_new = al_df["label"].iloc[final_indices].values

        # Fine-tuning
        start_time = time.time()
        if X_new.shape[0] > 2:
            model.fit(X_new.toarray(), y_new, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
        train_time = time.time() - start_time

        # Evaluation
        _, acc = model.evaluate(X_test_tfidf.toarray(), y_test, verbose=0)
        print(f"Run {run+1} | Ratio {ratio*100:.0f}% | Samples {len(final_indices)} | Acc {acc:.4f} | Time {train_time:.2f}s")

        # Logging
        log_df = pd.concat([log_df, pd.DataFrame({
            "run": [run+1],
            "ratio": [ratio],
            "num_samples": [len(final_indices)],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })], ignore_index=True)

# =========================
# SAVE RESULTS
# =========================
log_df.to_csv(LOG_CSV, index=False)
print("\nIntegrated + Random Fraction results saved.")

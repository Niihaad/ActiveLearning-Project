import pandas as pd
import pickle
import time
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics.pairwise import euclidean_distances

# =========================
# PATHS
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_PATH = os.path.join(BASE_PATH, "food_AL.csv")
TEST_DATA_PATH = os.path.join(BASE_PATH, "food_test.csv")

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "diversity_representative_simple.csv"

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 1
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-2
N_SELECT = 500  # nombre d'échantillons à sélectionner max pour chaque ratio

# =========================
# LOAD DATA & MODEL
# =========================
with open(TFIDF_PATH, "rb") as f:
    tfidf = pickle.load(f)

al_df = pd.read_csv(AL_DATA_PATH)
test_df = pd.read_csv(TEST_DATA_PATH)

X_al_tfidf = tfidf.transform(al_df["text"])
X_test_tfidf = tfidf.transform(test_df["text"])
y_test = test_df["label"]

X_al_array = X_al_tfidf.toarray()
X_test_array = X_test_tfidf.toarray()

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
    print(f"\n===== REPRESENTATIVE SAMPLING RUN {run+1}/{N_RUNS} =====")

    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for ratio in AL_RATIOS:
        num_samples = int(len(al_df) * ratio)
        num_samples = min(num_samples, N_SELECT)  # pour limiter et ne pas surcharger le PC

        # ---- Sélection initiale : quelques points annotés aléatoires
        annotated_indices = np.random.choice(len(al_df), size=max(5, num_samples//10), replace=False)
        unlabeled_indices = np.array([i for i in range(len(al_df)) if i not in annotated_indices])

        # ---- Calcul des centroïdes
        centroid_annotated = X_al_array[annotated_indices].mean(axis=0)
        centroid_unlabeled = X_al_array[unlabeled_indices].mean(axis=0)

        # ---- Calcul score delta / delta'
        delta = np.linalg.norm(X_al_array[unlabeled_indices] - centroid_annotated, axis=1)
        delta_prime = np.linalg.norm(X_al_array[unlabeled_indices] - centroid_unlabeled, axis=1)
        score = delta / (delta_prime + 1e-8)  # éviter division par zéro

        # ---- Choisir les meilleurs
        best_indices = unlabeled_indices[np.argsort(-score)[:num_samples]]

        X_new = X_al_array[best_indices]
        y_new = al_df["label"].iloc[best_indices].values

        # ---- Fine-tuning
        start = time.time()
        model.fit(
            X_new,
            y_new,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0
        )
        train_time = time.time() - start

        # ---- Evaluation
        _, acc = model.evaluate(X_test_array, y_test, verbose=0)

        print(
            f"Run {run+1} | Ratio {ratio*100:.0f}% | "
            f"Samples {len(best_indices)} | Acc {acc:.4f} | "
            f"Time {train_time:.2f}s"
        )

        log_df = pd.concat([log_df, pd.DataFrame({
            "run": [run+1],
            "ratio": [ratio],
            "num_samples": [len(best_indices)],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })], ignore_index=True)

# =========================
# SAVE RESULTS
# =========================
log_df.to_csv(LOG_CSV, index=False)
print("Representative sampling (simple) results saved.")

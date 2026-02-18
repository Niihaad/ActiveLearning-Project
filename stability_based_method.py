import pandas as pd
import pickle
import time
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# =========================
# PATHS
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_PATH = os.path.join(BASE_PATH, "food_AL.csv")
TEST_DATA_PATH = os.path.join(BASE_PATH, "food_test.csv")

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "stability_based_sampling_log.csv"

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 1
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-2

# Stability-specific
N_NOISE = 5       # Nombre de passes avec bruit
NOISE_LEVEL = 0.01  # amplitude du bruit gaussien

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
X_al_array = X_al_tfidf.toarray()  # converti en array pour manipuler le bruit

X_test_tfidf = tfidf.transform(test_df["text"])
y_test = test_df["label"].values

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
    print(f"\n===== STABILITY-BASED SAMPLING RUN {run+1}/{N_RUNS} =====")

    # Charger le modèle de base
    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for ratio in AL_RATIOS:
        num_samples = int(len(al_df) * ratio)

        # ===== CALCUL RAPIDE DES SCORES DE STABILITÉ =====

        all_preds = []

        for _ in range(N_NOISE):
            noise = np.random.normal(0, NOISE_LEVEL, X_al_array.shape)
            noisy_data = X_al_array + noise

            preds = model.predict(noisy_data, batch_size=256, verbose=0)
            all_preds.append(preds.flatten())

        all_preds = np.stack(all_preds, axis=0)

        # std sur les N_NOISE passes
        stability_scores = np.std(all_preds, axis=0)

        # ===== SÉLECTION DES ÉCHANTILLONS LES PLUS INSTABLES =====
        selected_indices = np.argsort(-stability_scores)[:num_samples]  # top instables

        X_new = X_al_tfidf[selected_indices]
        y_new = al_df["label"].iloc[selected_indices].values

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
            f"Samples {len(selected_indices)} | Acc {acc:.4f} | "
            f"Time {train_time:.2f}s"
        )

        # ===== LOGGING =====
        log_df = pd.concat([log_df, pd.DataFrame({
            "run": [run+1],
            "ratio": [ratio],
            "num_samples": [len(selected_indices)],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })], ignore_index=True)

# =========================
# SAVE RESULTS
# =========================
log_df.to_csv(LOG_CSV, index=False)
print("\nStability-based sampling results saved.")

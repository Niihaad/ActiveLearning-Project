import pandas as pd
import pickle
import time
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PATHS
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_PATH = os.path.join(BASE_PATH, "food_AL.csv")
TEST_DATA_PATH = os.path.join(BASE_PATH, "food_test.csv")

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "diversity_cosine_log.csv"

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 3
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-2

# =========================
# LOAD
# =========================
with open(TFIDF_PATH, "rb") as f:
    tfidf = pickle.load(f)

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
    print(f"\n===== COSINE DIVERSITY RUN {run+1}/{N_RUNS} =====")

    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    for ratio in AL_RATIOS:
        num_samples = int(len(al_df) * ratio)

        # =========================
        # COSINE SIMILARITY DIVERSITY
        # =========================

        # 1. Compute centroid of AL data
        # Compute centroid and convert to numpy array
        centroid = np.asarray(X_al_tfidf.mean(axis=0))

        # Cosine similarity needs 2D arrays
        similarities = cosine_similarity(
            X_al_tfidf,
            centroid
        ).flatten()


        # 3. Select most dissimilar samples
        selected_indices = np.argsort(similarities)[:num_samples]

        X_new = X_al_tfidf[selected_indices]
        y_new = al_df["label"].iloc[selected_indices].values

        # =========================
        # FINE-TUNING
        # =========================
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

        # =========================
        # EVALUATION
        # =========================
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
print("Diversity (Cosine similarity) results saved.")

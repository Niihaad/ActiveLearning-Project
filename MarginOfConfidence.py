import pandas as pd
import pickle
import time
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# =========================
# PATHS & FILES
# =========================
BASE_PATH = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

AL_DATA_FILE = "food_AL.csv"
TEST_DATA_FILE = "food_test.csv"

AL_DATA_PATH = os.path.join(BASE_PATH, AL_DATA_FILE)
TEST_DATA_PATH = os.path.join(BASE_PATH, TEST_DATA_FILE)

MODEL_PATH = "baseline_mlp_imdb.h5"
TFIDF_PATH = "tfidf.pkl"
LOG_CSV = "active_learning_log_margin.csv"

# =========================
# ACTIVE LEARNING SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 3  
EPOCHS = 10
BATCH_SIZE = 16
LR_FINE_TUNE = 1e-2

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

X_test = test_df["text"]
y_test = test_df["label"]
X_test_tfidf = tfidf.transform(X_test)

# =========================
# LOG FILE
# =========================
log_df = pd.DataFrame(
    columns=["run", "ratio", "num_samples", "accuracy", "train_time_sec"]
)

# =========================
# MARGIN CONFIDENCE SAMPLING
# =========================
def margin_confidence_sampling(preds, n):
    """
    preds: numpy array shape (N, 1) with sigmoid outputs
    n: number of samples to select
    """
    probs = preds.flatten()
    margins = np.abs(2 * probs - 1)   # |p - (1-p)|
    return np.argsort(margins)[:n]    # smallest margin = most uncertain


# =========================
# ACTIVE LEARNING LOOP
# =========================
for run in range(N_RUNS):
    print(f"\n========== RUN {run + 1}/{N_RUNS} ==========")

    # Reload baseline model for each run
    model = load_model(MODEL_PATH)
    model.compile(
        optimizer=Adam(learning_rate=LR_FINE_TUNE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Vectorize AL set once
    X_al_tfidf = tfidf.transform(al_df["text"])

    for ratio in AL_RATIOS:
        num_samples = int(len(al_df) * ratio)

        # ===== MARGIN CONFIDENCE SAMPLING =====
        preds = model.predict(X_al_tfidf.toarray(), verbose=0)
        selected_indices = margin_confidence_sampling(preds, num_samples)

        X_new = X_al_tfidf[selected_indices]
        y_new = al_df["label"].iloc[selected_indices].values

        # ===== FINE-TUNING =====
        start_time = time.time()

        if X_new.shape[0] > 2:
            model.fit(
                X_new.toarray(),
                y_new,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0
            )

        train_time = time.time() - start_time

        # ===== EVALUATION =====
        loss, acc = model.evaluate(
            X_test_tfidf.toarray(),
            y_test,
            verbose=0
        )

        print(
            f"Run {run+1} | Ratio {ratio*100:.0f}% | "
            f"Samples {num_samples} | Acc {acc:.4f} | "
            f"Time {train_time:.2f}s"
        )

        # ===== LOGGING =====
        log_df = pd.concat([log_df, pd.DataFrame({
            "run": [run + 1],
            "ratio": [ratio],
            "num_samples": [num_samples],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })], ignore_index=True)

# =========================
# SAVE RESULTS
# =========================
log_df.to_csv(LOG_CSV, index=False)
print(f"\nActive learning log saved to {LOG_CSV}")

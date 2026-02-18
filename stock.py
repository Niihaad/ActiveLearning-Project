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
SAMPLES_LOG_CSV = "selected_samples_analysis.csv" # Fichier pour l'analyse des textes

# =========================
# SETTINGS
# =========================
AL_RATIOS = [0.10, 0.25, 0.5, 0.75, 1.0]
N_RUNS = 1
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
# LOGGING SETUP
# =========================
log_df = pd.DataFrame(columns=["run", "ratio", "num_samples", "accuracy", "train_time_sec"])
all_selected_data = [] # Liste pour stocker les textes choisis

# =========================
# ACTIVE LEARNING LOOP
# =========================
for run in range(N_RUNS):
    print(f"\n===== COSINE DIVERSITY RUN {run+1}/{N_RUNS} =====")

    # On recharge le modèle à chaque run pour l'équité des tests
    model = load_model(MODEL_PATH)
    model.compile(optimizer=Adam(learning_rate=LR), loss="binary_crossentropy", metrics=["accuracy"])

    for ratio in AL_RATIOS:
        num_samples = int(len(al_df) * ratio)

        # 1. Calcul du centroïde (Moyenne TF-IDF)
        centroid = np.asarray(X_al_tfidf.mean(axis=0))

        # 2. Similarité Cosinus entre chaque texte et le centroïde
        similarities = cosine_similarity(X_al_tfidf, centroid).flatten()

        # 3. Sélection des plus DISSEMBLABLES (indices avec les plus petites similarités)
        selected_indices = np.argsort(similarities)[:num_samples]

        # --- SAUVEGARDE DES TEXTES POUR ANALYSE (Longueur, etc.) ---
        selected_texts = al_df.iloc[selected_indices].copy()
        selected_texts['run'] = run + 1
        selected_texts['ratio'] = ratio
        selected_texts['text_len'] = selected_texts['text'].str.len()
        all_selected_data.append(selected_texts)

        # Préparation des données d'entraînement
        X_new = X_al_tfidf[selected_indices]
        y_new = al_df["label"].iloc[selected_indices].values

        # --- FINE-TUNING ---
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

        # --- EVALUATION ---
        _, acc = model.evaluate(X_test_tfidf.toarray(), y_test, verbose=0)

        print(f"Run {run+1} | Ratio {ratio*100:.0f}% | Acc {acc:.4f}")

        # Log des performances
        new_row = pd.DataFrame({
            "run": [run+1],
            "ratio": [ratio],
            "num_samples": [len(selected_indices)],
            "accuracy": [acc],
            "train_time_sec": [train_time]
        })
        log_df = pd.concat([log_df, new_row], ignore_index=True)

# =========================
# SAVE EVERYTHING
# =========================
# 1. Sauvegarde des performances globales
log_df.to_csv(LOG_CSV, index=False)

# 2. Sauvegarde des échantillons choisis pour l'analyse des longueurs
analysis_df = pd.concat(all_selected_data, ignore_index=True)
analysis_df.to_csv(SAMPLES_LOG_CSV, index=False)

print("\n" + "="*30)
print(f"TERMINÉ !")
print(f"Fichier de performance : {LOG_CSV}")
print(f"Fichier d'analyse des textes : {SAMPLES_LOG_CSV}")
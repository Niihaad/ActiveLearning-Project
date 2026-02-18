import pandas as pd
import os 
from sklearn.feature_extraction.text import TfidfVectorizer
from ArchitectureModel import build_mlp
import time
import pickle

filepathDA = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DA"

print(os.listdir(filepathDA)) 
 
train_df = pd.read_csv(os.path.join(filepathDA, "IMDB_train.csv"))
val_df   = pd.read_csv(os.path.join(filepathDA, "IMDB_validation.csv"))
test_df  = pd.read_csv(os.path.join(filepathDA, "IMDB_test.csv"))

X_train, y_train = train_df["text"], train_df["label"]
X_val, y_val     = val_df["text"], val_df["label"]
X_test, y_test   = test_df["text"], test_df["label"]

tfidf = TfidfVectorizer(
    max_features=300,
    ngram_range=(1, 1),
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf   = tfidf.transform(X_val)
X_test_tfidf  = tfidf.transform(X_test)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

model = build_mlp(X_train_tfidf.shape[1])

start_time = time.time()

history = model.fit(
    X_train_tfidf.toarray(),
    y_train,
    validation_data=(X_val_tfidf.toarray(), y_val),
    epochs=8,
    batch_size=64
)

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Temps total d'entraînement : {elapsed_time/60:.2f} minutes")

model.save("baseline_mlp_imdb.h5")
model.save_weights("baseline_mlp_imdb.weights.h5")


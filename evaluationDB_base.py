import pandas as pd
import pickle
from tensorflow.keras.models import load_model
import os 
from sklearn.metrics import classification_report, confusion_matrix

filepathDA = r"C:\Users\nihad\Desktop\Ecole\AL\TD\DB"

print(os.listdir(filepathDA)) 
 
test_df  = pd.read_csv(os.path.join(filepathDA, "food_test.csv"))
X_test, y_test = test_df["text"], test_df["label"]

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

X_test_tfidf = tfidf.transform(X_test)

model = load_model("baseline_mlp_imdb.h5")

loss, acc = model.evaluate(X_test_tfidf.toarray(), y_test)
print(f"Test foodReviews (IMDb): {acc:.4f}")


y_pred_proba = model.predict(X_test_tfidf.toarray())
y_pred = (y_pred_proba > 0.5).astype(int)

print("Classification report :")
print(classification_report(y_test, y_pred))

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

from tensorflow.keras.models import load_model

model = load_model("baseline_mlp_imdb.h5")
print(f"Nombre de paramètres du modèle : {model.count_params()}")

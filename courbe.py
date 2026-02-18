import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

# =========================
# CONFIGURATION
# =========================
RESULTS_FOLDER = r"C:\Users\nihad\Desktop\Ecole\AL\TD\results"
BASELINE_ACC = 0.69
CONFIDENCE_LEVEL = 0.95

# Liste des modèles à tracer : (Nom, Nom du fichier, Marqueur, Afficher l'IC ?)
MODELS_CONFIG = [
    {"name": "Random", "file": "random_sampling_log.csv", "marker": "o", "show_ci": True},
    {"name": "Least Confidence", "file": "leastConfidenceSampling.csv", "marker": "s", "show_ci": False},
     {"name": "Diversity K-means", "file": "diversity_kmeans_log_correct.csv", "marker": "^", "show_ci": False},
     {"name": "Margin Confidence", "file": "active_learning_log_margin.csv", "marker": "^", "show_ci": False},
    {"name": "diversity_cosine", "file": "diversity_cosine_log.csv", "marker": "s", "show_ci": False},
    {"name": "diversity_representative", "file": "diversity_representative_simple.csv", "marker": "^", "show_ci": False},
    {"name": "Stability Based sampling", "file": "stability_based_sampling_log.csv", "marker": "^", "show_ci": False},
    {"name": "combined_integrated", "file": "combined_integrated_log.csv", "marker": "s", "show_ci": False},
    {"name": "combined_integrated_random_fraction", "file": "combined_integrated_random_fraction_log.csv", "marker": "^", "show_ci": False},
   {"name": "combined_uncertainty_diversity", "file": "combined_uncertainty_diversity_log.csv", "marker": "^", "show_ci": False},
]

def get_stats(df, baseline, show_ci=False):
    """Calcule les moyennes et les intervalles de confiance."""
    ratios = sorted(df['ratio'].unique())
    x_axis = [0] + [r * 100 for r in ratios]
    
    means = [baseline]
    ci_low = [baseline]
    ci_high = [baseline]
    
    for r in ratios:
        accs = df[df['ratio'] == r]['accuracy'].values
        mean = np.mean(accs)
        means.append(mean)
        
        if show_ci and len(accs) > 1:
            se = stats.sem(accs)
            h = se * stats.t.ppf((1 + CONFIDENCE_LEVEL) / 2, len(accs) - 1)
            ci_low.append(mean - h)
            ci_high.append(mean + h)
        else:
            ci_low.append(mean)
            ci_high.append(mean)
            
    return x_axis, np.array(means)*100, np.array(ci_low)*100, np.array(ci_high)*100

# =========================
# PLOT
# =========================
plt.figure(figsize=(11, 7))

for config in MODELS_CONFIG:
    path = os.path.join(RESULTS_FOLDER, config["file"])
    
    if not os.path.exists(path):
        print(f"⚠️ Fichier introuvable : {config['file']}")
        continue
        
    df = pd.read_csv(path)
    x, y_mean, y_low, y_high = get_stats(df, BASELINE_ACC, show_ci=config["show_ci"])
    
    # Tracer la ligne principale
    line = plt.plot(x, y_mean, marker=config["marker"], label=config["name"], linewidth=2)
    
    # Tracer l'intervalle de confiance si demandé
    if config["show_ci"]:
        plt.fill_between(x, y_low, y_high, color=line[0].get_color(), alpha=0.2, 
                         label=f"{config['name']} {int(CONFIDENCE_LEVEL*100)}% CI")

# Ligne de base
plt.axhline(BASELINE_ACC * 100, color='red', linestyle='--', alpha=0.6, label=f'Baseline ({BASELINE_ACC*100}%)')

# Cosmétique
plt.title("Active Learning Performance Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Percentage of labeled data (%)", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)
plt.xticks([0, 10, 25, 50, 75, 100])
plt.ylim(BASELINE_ACC*100 - 1, 79) # Ajuste le max selon tes résultats
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='lower right', frameon=True)

plt.tight_layout()
plt.show()
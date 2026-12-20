"""04_evaluation.py - évaluation du système complet : détection par famille,
faux positifs, attaques manquées, temps de réponse. Lancer après 01_modelisation."""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import outils
from detecteur import Detecteur

det = Detecteur()
X, y, famille, label = outils.charger_test(det.colonnes)
proba, ratio = det.analyser(X)
pred_sup = (proba >= 0.5).astype(int)                  # modèle supervisé seul
pred_hyb = ((proba >= 0.5) | (ratio >= 1)).astype(int)  # + autoencodeur

# 1. Résultats globaux
rapport = []
for nom, p in [("Supervisé seul", pred_sup), ("Hybride (supervisé + AE)", pred_hyb)]:
    rapport.append({"Système": nom, "Accuracy": accuracy_score(y, p),
                    "Précision": precision_score(y, p), "Rappel": recall_score(y, p),
                    "F1": f1_score(y, p),
                    "Faux positifs (%)": 100 * ((y == 0) & (p == 1)).sum() / (y == 0).sum(),
                    "Faux négatifs (%)": 100 * ((y == 1) & (p == 0)).sum() / (y == 1).sum()})
rapport = pd.DataFrame(rapport).round(3)
print(rapport.to_string(index=False))
rapport.to_csv("rapport_evaluation.csv", index=False)

# 2. Détection par famille d'attaque
print("\nDétection par famille :")
for fam in ["DoS", "Probe", "R2L", "U2R"]:
    m = (famille == fam).values
    print(f"{fam:6s} ({m.sum():5d} connexions)  supervisé={pred_sup[m].mean():.2f}"
          f"  hybride={pred_hyb[m].mean():.2f}")

# 3. Attaques les plus souvent manquées par le système hybride
manquees = label[(y == 1) & (pred_hyb == 0)].value_counts().head(10)
print("\nAttaques les plus manquées (hybride) :\n", manquees.to_string())

# 4. Temps de réponse
echantillon = X.sample(min(300, len(X)), random_state=1)
durees = []
for i in range(len(echantillon)):
    debut = time.perf_counter()
    det.analyser(echantillon.iloc[[i]])
    durees.append((time.perf_counter() - debut) * 1000)
print("\nLatence par connexion : moyenne %.1f ms | 95e centile %.1f ms | max %.1f ms"
      % (np.mean(durees), np.percentile(durees, 95), np.max(durees)))
lot = X.iloc[:10000]
debut = time.perf_counter()
det.analyser(lot)
total = time.perf_counter() - debut
print("Débit en lot : %d connexions en %.2f s (%.0f connexions/s)"
      % (len(lot), total, len(lot) / total))

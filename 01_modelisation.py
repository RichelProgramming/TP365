"""01_modelisation.py - groupes A et B : baselines, modèles avancés, optimisation,
choix du meilleur modèle, sauvegarde. Remplace la 'suite de nls.py'.
Prérequis : pip install xgboost matplotlib joblib
Durée : 30 à 60 minutes sur un vieux PC -> mettre RAPIDE = True pour tester."""
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")              # enregistre les images sans ouvrir de fenêtre
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import outils

warnings.filterwarnings("ignore", category=FutureWarning)
RAPIDE = False                     # True = version allégée pour tester le code
PERCENTILE_SEUIL = 95   # seuil des détecteurs d'anomalies : 95 = ~5 % de fausses
                        # alertes sur le normal ; 99 = plus strict

X_train, y_train, X_test, y_test, famille_test = outils.charger_jeu()
print("Entraînement :", X_train.shape, "| Test :", X_test.shape)

modeles, preds, scores, temps, experiences = {}, {}, {}, {}, []


def noter(nom, params, p):
    """Ajoute une ligne au tableau d'expériences (modèle, paramètres, métriques)."""
    experiences.append({
        "Modèle": nom, "Hyperparamètres": str(params),
        "Accuracy": accuracy_score(y_test, p),
        "Rappel attaque": recall_score(y_test, p),
        "F1 attaque": f1_score(y_test, p)})


def entrainer(nom, modele, params="défaut"):
    """Entraîne sur le train, teste sur le test, mémorise prédictions et scores."""
    debut = time.time()
    modele.fit(X_train, y_train)
    temps[nom] = round(time.time() - debut, 1)
    preds[nom] = modele.predict(X_test)
    if hasattr(modele, "predict_proba"):
        scores[nom] = modele.predict_proba(X_test)[:, 1]
    else:
        scores[nom] = modele.decision_function(X_test)
    modeles[nom] = modele
    noter(nom, params, preds[nom])
    print(f"{nom:22s} accuracy={accuracy_score(y_test, preds[nom]):.3f}  "
          f"rappel={recall_score(y_test, preds[nom]):.3f}  ({temps[nom]} s)")


def rappel_par_famille(p):
    """Part des attaques détectées pour chaque famille (DoS, Probe, R2L, U2R)."""
    resultat = {}
    for fam in ["DoS", "Probe", "R2L", "U2R"]:
        masque = (famille_test == fam).values
        resultat[fam] = round(float(np.mean(p[masque])), 3) if masque.any() else None
    return resultat


def tableau():
    lignes = []
    for nom, p in preds.items():
        lignes.append({
            "Modèle": nom,
            "Accuracy": accuracy_score(y_test, p),
            "Précision attaque": precision_score(y_test, p, zero_division=0),
            "Rappel attaque": recall_score(y_test, p),
            "F1 attaque": f1_score(y_test, p),
            "AUC": roc_auc_score(y_test, scores[nom]),
            "Faux négatifs": int(((y_test == 1) & (p == 0)).sum()),
            "Faux positifs": int(((y_test == 0) & (p == 1)).sum()),
            "Temps (s)": temps.get(nom)})
    return pd.DataFrame(lignes)


# ===================== JOUR 4 : baselines =====================
print("\n--- Baselines (groupe A) ---")
nb_arbres = 50 if RAPIDE else 100
entrainer("RANDOM FOREST",
          RandomForestClassifier(n_estimators=nb_arbres, random_state=42, n_jobs=-1))
# Les modèles qui ont besoin de normalisation l'intègrent dans un pipeline :
# le scaler apprend sur l'entraînement seulement et se sauvegarde avec le modèle.
entrainer("REGRESSION LOGISTIQUE",
          make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
entrainer("ARBRE", DecisionTreeClassifier(random_state=42))

print("\n--- Baselines (groupe B) ---")
entrainer("MLP", make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,
                  early_stopping=True, random_state=42)))

# Isolation Forest : non supervisé, appris sur le trafic NORMAL seulement.
# Seuil = percentile PERCENTILE_SEUIL des scores du trafic normal d'entraînement.
X_normal = X_train[y_train.values == 0]
iso = IsolationForest(n_estimators=100 if RAPIDE else 200, random_state=42,
                      n_jobs=-1).fit(X_normal)
seuil_iso = np.percentile(-iso.score_samples(X_normal), PERCENTILE_SEUIL)
scores["ISOLATION FOREST"] = -iso.score_samples(X_test)
preds["ISOLATION FOREST"] = (scores["ISOLATION FOREST"] > seuil_iso).astype(int)
modeles["ISOLATION FOREST"] = iso
noter("ISOLATION FOREST", f"seuil = P{PERCENTILE_SEUIL} du normal",
      preds["ISOLATION FOREST"])
print("ISOLATION FOREST        rappel=%.3f" %
      recall_score(y_test, preds["ISOLATION FOREST"]))

# ===================== JOUR 5 : modèles avancés =====================
print("\n--- Modèles avancés ---")
entrainer("XGBOOST", XGBClassifier(n_estimators=100 if RAPIDE else 200,
                                   random_state=42, eval_metric="logloss",
                                   n_jobs=-1))
entrainer("SVM", make_pipeline(StandardScaler(),
                               LinearSVC(max_iter=5000, random_state=42)))

# Autoencodeur : apprend à reconstruire le trafic normal ; une grande erreur de
# reconstruction signale une anomalie. MinMaxScaler(clip=True) borne les valeurs.
sc_ae = MinMaxScaler(clip=True).fit(X_normal)
Z_normal = sc_ae.transform(X_normal)
ae = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=300,
                  early_stopping=True, random_state=42).fit(Z_normal, Z_normal)


def erreur_reconstruction(Z):
    return np.mean((Z - ae.predict(Z)) ** 2, axis=1)


seuil_ae = np.percentile(erreur_reconstruction(Z_normal), PERCENTILE_SEUIL)
err_test = erreur_reconstruction(sc_ae.transform(X_test))
scores["AUTOENCODEUR"] = err_test
preds["AUTOENCODEUR"] = (err_test > seuil_ae).astype(int)
modeles["AUTOENCODEUR"] = ae
noter("AUTOENCODEUR", f"seuil = P{PERCENTILE_SEUIL} du normal",
      preds["AUTOENCODEUR"])
print("AUTOENCODEUR            rappel=%.3f" %
      recall_score(y_test, preds["AUTOENCODEUR"]))

entrainer("MLP AMELIORE", make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=300,
                  early_stopping=True, random_state=42)))
print("\nTableau comparatif provisoire :")
print(tableau().round(3).to_string(index=False))

# ===================== JOUR 6 : optimisation =====================
print("\n--- Recherche d'hyperparamètres (sur un échantillon de 30 000 lignes) ---")
taille = min(30000, int(0.8 * len(X_train)))
X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=taille,
                                      stratify=y_train, random_state=42)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
N_ITER = 2 if RAPIDE else 5


def chercher(base, grille):
    rs = RandomizedSearchCV(base, grille, n_iter=N_ITER, cv=cv3, scoring="f1",
                            random_state=42, n_jobs=1, refit=False)
    rs.fit(X_sub, y_sub)
    return rs.best_params_, rs.best_score_


grille_rf = {"n_estimators": [100, 200], "max_depth": [None, 20, 40],
             "min_samples_leaf": [1, 2, 4]}
p_rf, f1_rf = chercher(RandomForestClassifier(random_state=42, n_jobs=-1), grille_rf)
print("Meilleurs paramètres RF :", p_rf, "| F1 validation croisée : %.3f" % f1_rf)
entrainer("RF OPTIMISE", RandomForestClassifier(random_state=42, n_jobs=-1, **p_rf),
          p_rf)

grille_xgb = {"n_estimators": [100, 200, 300], "max_depth": [3, 6, 9],
              "learning_rate": [0.05, 0.1, 0.2], "subsample": [0.8, 1.0]}
p_xgb, f1_xgb = chercher(XGBClassifier(random_state=42, eval_metric="logloss",
                                       n_jobs=-1), grille_xgb)
print("Meilleurs paramètres XGB :", p_xgb, "| F1 validation croisée : %.3f" % f1_xgb)
entrainer("XGB OPTIMISE", XGBClassifier(random_state=42, eval_metric="logloss",
                                        n_jobs=-1, **p_xgb), p_xgb)

# Comparaison de deux prétraitements (régression logistique)
for nom_sc, sc in [("StandardScaler", StandardScaler()),
                   ("MinMaxScaler", MinMaxScaler())]:
    m = make_pipeline(sc, LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    noter("LOGREG + " + nom_sc, {"scaler": nom_sc}, m.predict(X_test))

# Approche hybride : supervisé (RF optimisé) OU autoencodeur (anomalie)
ratio_ae = err_test / seuil_ae
preds["HYBRIDE RF+AE"] = ((preds["RF OPTIMISE"] == 1) | (ratio_ae > 1)).astype(int)
scores["HYBRIDE RF+AE"] = np.maximum(scores["RF OPTIMISE"],
                                     np.clip(ratio_ae / 2, 0, 1))
noter("HYBRIDE RF+AE", "RF optimisé OU autoencodeur", preds["HYBRIDE RF+AE"])

table_exp = pd.DataFrame(experiences)
table_exp.round(4).to_csv("tableau_experiences.csv", index=False)
final = tableau().round(3)
final.to_csv("tableau_final.csv", index=False)
print("\nTableau final (trié par rappel des attaques) :")
print(final.sort_values("Rappel attaque", ascending=False).to_string(index=False))

# Courbes ROC
plt.figure(figsize=(8, 6))
for nom in scores:
    fpr, tpr, _ = roc_curve(y_test, scores[nom])
    plt.plot(fpr, tpr, label=f"{nom} (AUC={roc_auc_score(y_test, scores[nom]):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs (rappel)")
plt.title("Courbes ROC")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("courbes_roc.png", dpi=150)
plt.close()

# Matrices de confusion
noms = list(preds.keys())
lignes_fig = int(np.ceil(len(noms) / 4))
fig, axes = plt.subplots(lignes_fig, 4, figsize=(16, 3.8 * lignes_fig))
for ax, nom in zip(axes.ravel(), noms):
    ConfusionMatrixDisplay(confusion_matrix(y_test, preds[nom]),
                           display_labels=["normal", "attaque"]).plot(
        ax=ax, colorbar=False)
    ax.set_title(nom, fontsize=9)
for ax in axes.ravel()[len(noms):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig("matrices_confusion.png", dpi=150)
plt.close()

# Importance des variables
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, nom in zip(axes, ["RF OPTIMISE", "XGB OPTIMISE"]):
    imp = pd.Series(modeles[nom].feature_importances_, index=X_train.columns)
    imp.sort_values().tail(15).plot.barh(ax=ax, title=nom)
plt.tight_layout()
plt.savefig("importance_variables.png", dpi=150)
plt.close()

# ===================== JOUR 7 : choix du meilleur modèle =====================
print("\n--- Analyse des erreurs ---")
for nom in preds:
    fn = int(((y_test == 1) & (preds[nom] == 0)).sum())
    fp = int(((y_test == 0) & (preds[nom] == 1)).sum())
    print(f"{nom:22s} faux négatifs : {fn:5d} | faux positifs : {fp:5d}")
print("\nRappel par famille d'attaque :")
for nom in ["RF OPTIMISE", "XGB OPTIMISE", "AUTOENCODEUR", "HYBRIDE RF+AE"]:
    print(f"{nom:22s}", rappel_par_famille(preds[nom]))

# Le choix se fait par validation croisée sur le jeu d'ENTRAÎNEMENT
# (jamais sur le test, sinon les résultats du rapport seraient trop optimistes).
candidats = ["RANDOM FOREST", "ARBRE", "XGBOOST", "MLP AMELIORE",
             "RF OPTIMISE", "XGB OPTIMISE"]
cv_res = {}
for nom in candidats:
    r = cross_validate(clone(modeles[nom]), X_sub, y_sub, cv=cv3,
                       scoring=["recall", "f1"], n_jobs=1)
    cv_res[nom] = (r["test_recall"].mean(), r["test_f1"].mean())
    print(f"{nom:22s} CV rappel={cv_res[nom][0]:.3f}  CV F1={cv_res[nom][1]:.3f}")
meilleur = max(cv_res, key=lambda n: cv_res[n][1])
print("\nModèle retenu (meilleur F1 en validation croisée) :", meilleur)

joblib.dump(modeles[meilleur], "modele_final.joblib", compress=3)
joblib.dump(list(X_train.columns), "colonnes.joblib")
joblib.dump({"scaler": sc_ae, "ae": ae, "seuil": seuil_ae},
            "detecteur_anomalies.joblib", compress=3)
print("Fichiers sauvegardés : modele_final.joblib, colonnes.joblib, "
      "detecteur_anomalies.joblib")

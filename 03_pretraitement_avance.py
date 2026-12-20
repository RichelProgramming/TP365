"""03_pretraitement_avance.py - déséquilibre, sélection de variables, deux versions
de prétraitement à comparer (rôle data engineer). Tout est appris sur le TRAIN."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import outils

X_train, y_train, X_test, y_test, _ = outils.charger_jeu()

# 1. Déséquilibre des classes
repartition = y_train.value_counts(normalize=True).round(3)
print("Répartition (0 = normal, 1 = attaque) :\n", repartition)
ratio = y_train.value_counts().min() / y_train.value_counts().max()
print("Ratio minoritaire / majoritaire : %.2f" % ratio)
print("-> classes proches de l'équilibre : SMOTE inutile ici. Si le ratio était "
      "< 0.2 : pip install imbalanced-learn, SMOTE sur le TRAIN seulement.")

resultats = []


def evaluer(nom, modele, Xtr, Xte):
    debut = time.time()
    modele.fit(Xtr, y_train)
    duree = time.time() - debut
    p = modele.predict(Xte)
    resultats.append({"Version": nom, "Variables": Xtr.shape[1],
                      "Accuracy": accuracy_score(y_test, p),
                      "Rappel attaque": recall_score(y_test, p),
                      "F1 attaque": f1_score(y_test, p),
                      "Temps (s)": round(duree, 1)})
    print(nom, "->", {k: round(v, 3) for k, v in resultats[-1].items()
                      if k in ("Accuracy", "Rappel attaque", "F1 attaque")})


rf = lambda **kw: RandomForestClassifier(n_estimators=100, random_state=42,
                                         n_jobs=-1, **kw)
evaluer("RF sans pondération", rf(), X_train, X_test)
evaluer("RF class_weight=balanced", rf(class_weight="balanced"), X_train, X_test)

# 2. Sélection de variables : les 30 meilleures (test statistique, sur le train)
selecteur = SelectKBest(f_classif, k=30).fit(X_train, y_train)
col30 = list(X_train.columns[selecteur.get_support()])
print("\n30 variables retenues :", col30)
evaluer("RF 30 variables", rf(), X_train[col30], X_test[col30])

# 3. Deux versions de prétraitement, comparées avec la régression logistique
# V1 : toutes les variables + StandardScaler
# V2 : log(1+x) sur les variables très étalées + 30 variables + MinMaxScaler
A_LOG = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
         "dst_host_count", "dst_host_srv_count"]


def version2(X):
    X = X.copy()
    for c in [c for c in A_LOG if c in X.columns]:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X[col30]


evaluer("LogReg V1 (Standard, toutes variables)",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X_train, X_test)
evaluer("LogReg V2 (log + 30 var. + MinMax)",
        make_pipeline(MinMaxScaler(), LogisticRegression(max_iter=1000)),
        version2(X_train), version2(X_test))

tableau = pd.DataFrame(resultats).round(3)
print("\n", tableau.to_string(index=False))
tableau.to_csv("comparaison_pretraitements.csv", index=False)

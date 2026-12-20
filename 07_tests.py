"""07_tests.py - campagne de tests (jour de test). Produit tableau_tests.csv
avec : test, résultat attendu, résultat obtenu, statut."""
import os
import time
import numpy as np
import pandas as pd
import alertes
import outils
from detecteur import Detecteur

det = Detecteur()
X, y, famille, _ = outils.charger_test(det.colonnes)
resultats = []


def tester(nom, attendu, fonction):
    try:
        obtenu, ok = fonction()
    except Exception as e:                      # un plantage = un test échoué
        obtenu, ok = f"ERREUR {type(e).__name__}: {e}", False
    resultats.append({"Test": nom, "Attendu": attendu, "Obtenu": obtenu,
                      "Statut": "OK" if ok else "ECHEC"})


# 1. Détection par type d'attaque (seuils à ajuster avec l'équipe)
def test_famille(fam, minimum):
    def f():
        m = (famille == fam).values
        proba, ratio = det.analyser(X[m])
        taux = float(np.mean((proba >= 0.5) | (ratio >= 1)))
        return f"{taux:.2f}", taux >= minimum
    return f


for fam, minimum in [("DoS", 0.80), ("Probe", 0.70), ("R2L", 0.20), ("U2R", 0.20)]:
    tester(f"Détection {fam}", f"taux >= {minimum}", test_famille(fam, minimum))


# 2. Faux positifs sur le trafic normal
def test_faux_positifs():
    m = (y == 0).values
    proba, ratio = det.analyser(X[m])
    taux = float(np.mean((proba >= 0.5) | (ratio >= 1)))
    return f"{taux:.3f}", taux <= 0.15


tester("Faux positifs (trafic normal)", "taux <= 0.15", test_faux_positifs)


# 3. Temps réel et performance
def test_latence():
    echantillon = X.sample(100, random_state=3)
    d = []
    for i in range(len(echantillon)):
        t = time.perf_counter()
        det.analyser(echantillon.iloc[[i]])
        d.append((time.perf_counter() - t) * 1000)
    return f"{np.mean(d):.1f} ms", np.mean(d) <= 100


def test_debit():
    t = time.perf_counter()
    det.analyser(X.iloc[:10000])
    duree = time.perf_counter() - t
    return f"{duree:.1f} s", duree <= 10


tester("Latence moyenne par connexion", "<= 100 ms", test_latence)
tester("Flux volumineux (10 000 connexions)", "<= 10 s", test_debit)


# 4. Journalisation et alertes
def test_journal():
    fichier = "alertes_test.log"
    if os.path.exists(fichier):
        os.remove(fichier)
    alertes.journaliser(1, 0.95, "CRITIQUE", "INTRUSION_CONNUE", 12.3, fichier)
    alertes.journaliser(2, 0.75, "ELEVEE", "INTRUSION_CONNUE", 10.1, fichier)
    lues = alertes.lire_journal(fichier)
    os.remove(fichier)
    cles = {"horodatage", "type_alerte", "niveau", "connexion_id", "probabilite"}
    return f"{len(lues)} lignes", len(lues) == 2 and cles <= set(lues[0])


def test_niveaux():
    obtenus = [alertes.niveau_alerte(p) for p in (0.95, 0.75, 0.55, 0.2)]
    return str(obtenus), obtenus == ["CRITIQUE", "ELEVEE", "MOYENNE", None]


tester("Journal complet et horodaté", "2 lignes, clés présentes", test_journal)
tester("Niveaux de gravité cohérents", "CRITIQUE/ELEVEE/MOYENNE/aucune", test_niveaux)


# 5. Robustesse : le système ne doit jamais planter
def verifie(donnees):
    proba, ratio = det.analyser(donnees)
    ok = np.all(np.isfinite(proba)) and np.all((proba >= 0) & (proba <= 1))
    return "pas de plantage", bool(ok and np.all(np.isfinite(ratio)))


def donnees_manquantes():
    d = X.iloc[:5].copy()
    d.iloc[:, :10] = np.nan
    return verifie(d)


def colonnes_manquantes():
    return verifie(X.iloc[:5].drop(columns=list(X.columns[:20])))


def valeurs_extremes():
    d = X.iloc[:5].copy()
    d.iloc[:, :5] = 1e12
    return verifie(d)


def texte_inattendu():
    d = X.iloc[:5].astype(object).copy()
    d.iloc[0, 0] = "abc"
    return verifie(d)


def colonnes_inconnues():
    d = X.iloc[:5].copy()
    d["colonne_en_trop"] = 7
    return verifie(d)


tester("Robustesse : valeurs manquantes", "pas de plantage", donnees_manquantes)
tester("Robustesse : colonnes manquantes", "pas de plantage", colonnes_manquantes)
tester("Robustesse : valeurs extrêmes", "pas de plantage", valeurs_extremes)
tester("Robustesse : texte à la place d'un nombre", "pas de plantage", texte_inattendu)
tester("Robustesse : colonne inconnue", "pas de plantage", colonnes_inconnues)

resultats.append({"Test": "Installation propre (README)", "Attendu": "suivre le README",
                  "Obtenu": "à faire à la main sur une autre machine",
                  "Statut": "A VERIFIER"})
tableau = pd.DataFrame(resultats)
print(tableau.to_string(index=False))
tableau.to_csv("tableau_tests.csv", index=False)

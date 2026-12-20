"""detecteur.py - charge le modèle final et analyse des connexions.

Approche hybride : le modèle supervisé repère les attaques connues, l'autoencodeur
signale les connexions anormales (attaques jamais vues à l'entraînement).
"""
import joblib
import numpy as np
import outils
import os
from alertes import niveau_alerte


class Detecteur:
    def __init__(self):
        dossier = os.path.dirname(os.path.abspath(__file__))
        self.modele = joblib.load(os.path.join(dossier, "modele_final.joblib"))
        self.colonnes = joblib.load(os.path.join(dossier, "colonnes.joblib"))
        lot = joblib.load(os.path.join(dossier, "detecteur_anomalies.joblib"))
        self.scaler, self.ae, self.seuil = lot["scaler"], lot["ae"], lot["seuil"]
        if hasattr(self.modele, "n_jobs"):
            self.modele.n_jobs = 1      # plus rapide pour une connexion à la fois

    def analyser(self, X):
        """Retourne (proba d'attaque, erreur AE / seuil) pour chaque ligne de X."""
        X = outils.securiser(X, self.colonnes)
        proba = self.modele.predict_proba(X)[:, 1]
        Z = self.scaler.transform(X)
        erreur = np.mean((Z - self.ae.predict(Z)) ** 2, axis=1)
        return proba, erreur / self.seuil

    @staticmethod
    def decider(proba, ratio):
        """Retourne (niveau, type d'alerte) ou (None, None) si tout est normal."""
        niveau = niveau_alerte(proba)
        if niveau:
            return niveau, "INTRUSION_CONNUE"
        if ratio >= 1:
            return ("ELEVEE" if ratio >= 2 else "MOYENNE"), "ANOMALIE"
        return None, None

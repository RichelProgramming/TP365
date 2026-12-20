"""alertes.py - niveaux de gravité et journalisation (rôle Application)."""
import json
from datetime import datetime

SEUILS = [(0.9, "CRITIQUE"), (0.7, "ELEVEE"), (0.5, "MOYENNE")]


def niveau_alerte(proba):
    """Niveau de gravité à partir de la probabilité d'attaque (None = pas d'alerte)."""
    for seuil, niveau in SEUILS:
        if proba >= seuil:
            return niveau
    return None


def journaliser(connexion_id, proba, niveau, type_alerte, latence_ms=None,
                fichier="alertes.log"):
    """Ajoute une alerte au journal (une ligne JSON par alerte, horodatée)."""
    entree = {
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "type_alerte": type_alerte,
        "niveau": niveau,
        "connexion_id": int(connexion_id),
        "probabilite": round(float(proba), 4),
        "latence_ms": None if latence_ms is None else round(float(latence_ms), 2),
    }
    with open(fichier, "a", encoding="utf-8") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")
    return entree


def lire_journal(fichier="alertes.log", dernieres=200):
    """Relit les dernières alertes du journal (liste de dictionnaires)."""
    try:
        with open(fichier, encoding="utf-8") as f:
            lignes = f.readlines()[-dernieres:]
    except FileNotFoundError:
        return []
    return [json.loads(ligne) for ligne in lignes if ligne.strip()]

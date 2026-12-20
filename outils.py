"""outils.py - fonctions communes à tout le projet IDS (NSL-KDD).

Rôle data engineer : chargement, nettoyage, encodage, protection contre les
données invalides. Tous les autres scripts importent ce fichier.
"""
import os
import numpy as np
import pandas as pd

# >>> Dossier des fichiers NSL-KDD.
# NSL_DONNEES permet de choisir un dossier. Sinon, le projet puis les dossiers
# courants de l'utilisateur sont recherchés automatiquement.
DOSSIER_BASE = os.path.dirname(os.path.abspath(__file__))
DOSSIERS_CANDIDATS = [
    os.environ.get("NSL_DONNEES"),
    DOSSIER_BASE,
    os.path.join(DOSSIER_BASE, "data"),
    os.path.join(os.path.expanduser("~"), "Downloads"),
]
DOSSIER = next(
    (chemin for chemin in DOSSIERS_CANDIDATS
     if chemin and os.path.isfile(os.path.join(chemin, "KDDTrain+.txt"))
     and os.path.isfile(os.path.join(chemin, "KDDTest+.txt"))),
    os.environ.get("NSL_DONNEES", os.path.join(DOSSIER_BASE, "data")),
)
FICHIER_TRAIN = os.path.join(DOSSIER, "KDDTrain+.txt")
FICHIER_TEST = os.path.join(DOSSIER, "KDDTest+.txt")

COLONNES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORIES_TEXTE = ["protocol_type", "service", "flag"]

# Famille de chaque attaque (classification classique de NSL-KDD)
FAMILLES = {
    "DoS": ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
            "udpstorm", "processtable", "worm", "mailbomb"],
    "Probe": ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"],
    "R2L": ["guess_passwd", "ftp_write", "imap", "phf", "multihop",
            "warezmaster", "warezclient", "spy", "xlock", "xsnoop",
            "snmpguess", "snmpgetattack", "httptunnel", "sendmail", "named"],
    "U2R": ["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack",
            "xterm", "ps"],
}
FAMILLE_DE = {a: f for f, liste in FAMILLES.items() for a in liste}


def charger_brut(chemin):
    """Lit un fichier NSL-KDD, nettoie, ajoute 'attaque' (0/1) et 'famille'."""
    df = pd.read_csv(chemin, header=None, names=COLONNES)
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["attaque"] = (df["label"] != "normal").astype(int)
    df["famille"] = df["label"].map(
        lambda a: "normal" if a == "normal" else FAMILLE_DE.get(a, "autre"))
    return df


def securiser(X, colonnes):
    """Rend n'importe quel tableau utilisable par le modèle : mêmes colonnes,
    que des nombres, pas de NaN ni d'infini, valeurs extrêmes limitées."""
    X = X.reindex(columns=colonnes, fill_value=0.0)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.clip(-1e9, 1e9)


def encoder(df, colonnes_ref=None):
    """Transforme le texte en 0/1 (get_dummies). Le test reprend les colonnes
    de l'entraînement (colonnes_ref) pour avoir exactement la même structure."""
    X = df.drop(columns=["label", "difficulty", "attaque", "famille"],
                errors="ignore")
    cats = [c for c in CATEGORIES_TEXTE if c in X.columns]
    X = pd.get_dummies(X, columns=cats)
    if colonnes_ref is None:
        colonnes_ref = list(X.columns)
    return securiser(X, colonnes_ref)


def charger_test(colonnes_ref):
    """Retourne X_test, y_test, famille, label (nom exact de l'attaque)."""
    test = charger_brut(FICHIER_TEST)
    return (encoder(test, colonnes_ref), test["attaque"], test["famille"],
            test["label"])


def charger_jeu():
    """Retourne X_train, y_train, X_test, y_test, famille_test."""
    train = charger_brut(FICHIER_TRAIN)
    X_train = encoder(train)
    X_test, y_test, famille, _ = charger_test(list(X_train.columns))
    return X_train, train["attaque"], X_test, y_test, famille

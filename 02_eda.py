"""02_eda.py - analyse exploratoire (rôle analyste). Produit des images PNG."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import outils

train = outils.charger_brut(outils.FICHIER_TRAIN)
test = outils.charger_brut(outils.FICHIER_TEST)
print("Train :", train.shape, "| Test :", test.shape)

# 1. Répartition normal / attaque, et familles d'attaques
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (nom, df) in zip(axes[:2], [("Entraînement", train), ("Test", test)]):
    df["famille"].value_counts().plot.bar(ax=ax, title=f"Familles - {nom}")
    ax.set_ylabel("Nombre de connexions")
top = train.loc[train["attaque"] == 1, "label"].value_counts().head(10)
top.sort_values().plot.barh(ax=axes[2], title="10 attaques les plus fréquentes (train)")
plt.tight_layout()
plt.savefig("eda_classes.png", dpi=150)
plt.close()

# 2. Attaques présentes dans le test mais absentes de l'entraînement
nouvelles = sorted(set(test["label"]) - set(train["label"]))
print("Attaques inconnues à l'entraînement :", nouvelles)
print("Part des attaques du test qui sont nouvelles : %.1f %%" %
      (100 * test["label"].isin(nouvelles).sum() / (test["attaque"] == 1).sum()))

# 3. Protocole et classe
croise = pd.crosstab(train["protocol_type"], train["famille"], normalize="index")
print("\nFamille selon le protocole (en %) :")
print((croise * 100).round(1))
croise.plot.bar(stacked=True, figsize=(7, 4), title="Familles par protocole")
plt.tight_layout()
plt.savefig("eda_protocole.png", dpi=150)
plt.close()

# 4. Variables numériques les plus liées à la présence d'une attaque
X = outils.encoder(train)
corr = X.corrwith(train["attaque"]).dropna().sort_values()
selection = pd.concat([corr.head(8), corr.tail(8)])
selection.plot.barh(figsize=(7, 6), title="Corrélation avec 'attaque'")
plt.tight_layout()
plt.savefig("eda_correlations.png", dpi=150)
plt.close()
print("\nVariables les plus corrélées à l'attaque :")
print(corr.abs().sort_values(ascending=False).head(10).round(3))

# 5. Volume d'octets : normal vs attaque (échelle logarithmique)
fig, ax = plt.subplots(figsize=(7, 4))
for etiquette, df in train.groupby("attaque"):
    ax.hist(np.log1p(df["src_bytes"]), bins=40, alpha=0.6,
            label="attaque" if etiquette else "normal")
ax.set_xlabel("log(1 + src_bytes)")
ax.legend()
ax.set_title("Octets envoyés par la source")
plt.tight_layout()
plt.savefig("eda_src_bytes.png", dpi=150)
plt.close()
print("\nImages créées : eda_classes, eda_protocole, eda_correlations, eda_src_bytes")

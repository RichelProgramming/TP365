"""06_dashboard.py - tableau de bord Streamlit.
Installation : pip install streamlit   |   Lancement : streamlit run 06_dashboard.py"""
import time
import pandas as pd
import streamlit as st
import alertes
import outils
from detecteur import Detecteur

st.set_page_config(page_title="IDS - détection d'intrusion", layout="wide")
st.title("Système de détection d'intrusion basé sur l'IA")


@st.cache_resource
def charger():
    det = Detecteur()
    X, y, famille, _ = outils.charger_test(det.colonnes)
    return det, X, y, famille


det, X, y, famille = charger()

with st.sidebar:
    st.header("Simulation")
    scenario = st.selectbox("Scénario", ["mixte", "normal", "DoS", "Probe", "R2L", "U2R"])
    n = st.slider("Nombre de connexions", 50, 2000, 300, 50)
    delai = st.slider("Délai entre connexions (s)", 0.0, 0.3, 0.02, 0.01)
    lancer = st.button("Lancer la simulation")

kpi = st.columns(4)
zone_graphe, zone_tableau = st.empty(), st.empty()

if lancer:
    pool = pd.Series(X.index if scenario == "mixte"
                     else famille[famille == scenario].index)
    indices = pool.sample(min(n, len(pool))).tolist()
    compte = {"CRITIQUE": 0, "ELEVEE": 0, "MOYENNE": 0}
    lignes, evolution = [], []
    for k, i in enumerate(indices, start=1):
        debut = time.perf_counter()
        proba, ratio = det.analyser(X.loc[[i]])
        latence = (time.perf_counter() - debut) * 1000
        niveau, type_alerte = det.decider(proba[0], ratio[0])
        if niveau:
            compte[niveau] += 1
            alertes.journaliser(i, proba[0], niveau, type_alerte, latence)
            lignes.append({"connexion": i, "niveau": niveau, "type": type_alerte,
                           "probabilité": round(float(proba[0]), 3),
                           "réel": famille[i], "latence (ms)": round(latence, 1)})
        evolution.append(sum(compte.values()))
        if k % 5 == 0 or k == len(indices):
            kpi[0].metric("Connexions analysées", k)
            kpi[1].metric("Alertes critiques", compte["CRITIQUE"])
            kpi[2].metric("Alertes élevées", compte["ELEVEE"])
            kpi[3].metric("Alertes moyennes", compte["MOYENNE"])
            zone_graphe.line_chart(pd.Series(evolution, name="Alertes cumulées"))
            if lignes:
                zone_tableau.dataframe(pd.DataFrame(lignes).tail(15))
        time.sleep(delai)

st.subheader("Journal des alertes (alertes.log)")
journal = alertes.lire_journal(dernieres=50)
if journal:
    st.dataframe(pd.DataFrame(journal).iloc[::-1])
else:
    st.info("Aucune alerte enregistrée pour le moment.")

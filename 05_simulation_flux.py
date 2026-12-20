"""05_simulation_flux.py - rejoue le trafic de test comme un flux en direct.
Usage : python 05_simulation_flux.py [mixte|normal|DoS|Probe|R2L|U2R] [nombre]"""
import sys
import time
import pandas as pd
import alertes
import outils
from detecteur import Detecteur


def simuler(scenario="mixte", n=200, delai=0.02, graine=42):
    det = Detecteur()
    X, y, famille, _ = outils.charger_test(det.colonnes)
    if scenario == "mixte":
        pool = pd.Series(X.index)
    else:
        pool = pd.Series(famille[famille == scenario].index)
    indices = pool.sample(min(n, len(pool)), random_state=graine).tolist()
    if not indices:
        raise ValueError(
            f"Aucune connexion disponible pour le scénario « {scenario} ». "
            "Choisissez : mixte, normal, DoS, Probe, R2L ou U2R."
        )

    compte, bons, latences = {}, 0, []
    for i in indices:
        debut = time.perf_counter()
        proba, ratio = det.analyser(X.loc[[i]])
        latence = (time.perf_counter() - debut) * 1000
        niveau, type_alerte = det.decider(proba[0], ratio[0])
        latences.append(latence)
        if niveau:
            e = alertes.journaliser(i, proba[0], niveau, type_alerte, latence)
            compte[niveau] = compte.get(niveau, 0) + 1
            print(f"[{e['horodatage']}] {niveau:8s} {type_alerte:16s} "
                  f"connexion {i:6d}  p={proba[0]:.2f}  réel : {famille[i]}")
        bons += int((niveau is not None) == bool(y[i]))
        time.sleep(delai)

    print(f"\n{len(indices)} connexions - alertes : {compte}")
    print(f"Décisions correctes : {100 * bons / len(indices):.1f} %")
    print(f"Latence moyenne : {sum(latences) / len(latences):.1f} ms")


if __name__ == "__main__":
    simuler(sys.argv[1] if len(sys.argv) > 1 else "mixte",
            int(sys.argv[2]) if len(sys.argv) > 2 else 200)

"""Preparazione dati, clustering K-Means e valutazione (silhouette, gomito).

Esecuzione:  python clustering.py
Input:       dati/clienti_sintetici.csv
Output:      risultati/clienti_segmentati.csv, risultati/metriche_k.csv,
             risultati/modello.joblib, immagini/gomito_silhouette.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE = Path(__file__).resolve().parent   
SEED = 42
K_FINALE = 4                      # scelto dopo gomito + silhouette
K_CONFRONTO = [3, 4, 5]           # configurazioni confrontate
K_RANGE = range(2, 9)             # intervallo esplorato per il gomito
FEATURES = ["n_richieste", "importo_medio", "giorni_ultima_richiesta"]


def prepara(df):
    """Pulizia di base e creazione delle variabili di clustering."""
    df = df.drop_duplicates(subset="id_cliente").copy()
    df["data_iscrizione"] = pd.to_datetime(df["data_iscrizione"])
    # valori mancanti: imputazione con la mediana (robusta agli outlier).
    # L'importo totale mancante si ricostruisce come n_richieste x importo medio
    # mediano per richiesta: imputare direttamente la mediana del totale darebbe
    # importi medi irrealistici ai clienti con una sola richiesta.
    for col in ["n_richieste", "giorni_ultima_richiesta"]:
        df[col] = df[col].fillna(df[col].median())
    medio_noto = (df["importo_totale"] / df["n_richieste"]).median()
    df["importo_totale"] = df["importo_totale"].fillna((df["n_richieste"] * medio_noto).round(2))
    df["importo_medio"] = (df["importo_totale"] / df["n_richieste"]).round(2)
    return df


def nome_cluster(centroidi):
    """Etichetta leggibile per ogni cluster, in base ai centroidi (unità originali).

    Regole semplici e dichiarate: il gruppo con più giorni dall'ultima richiesta
    (oltre 90) è "Inattivi"; quello con più richieste e importo più alto è "Molto
    attivi"; tra i rimanenti, quello con più richieste è "Regolari", gli altri
    "Occasionali". In caso di nomi duplicati si aggiunge un numero progressivo.
    """
    nomi = {}
    resto = list(centroidi.index)
    inatt = centroidi.loc[resto, "giorni_ultima_richiesta"].idxmax()
    if centroidi.loc[inatt, "giorni_ultima_richiesta"] > 90:
        nomi[inatt] = "Inattivi / a rischio abbandono"; resto.remove(inatt)
    top = centroidi.loc[resto, "n_richieste"].idxmax()
    nomi[top] = "Molto attivi (fedeli)"; resto.remove(top)
    resto.sort(key=lambda c: -centroidi.loc[c, "n_richieste"])
    for i, c in enumerate(resto):
        nomi[c] = "Regolari" if i == 0 else "Occasionali"
    visti = {}
    for c in sorted(nomi):
        visti[nomi[c]] = visti.get(nomi[c], 0) + 1
        if list(nomi.values()).count(nomi[c]) > 1:
            nomi[c] += f" {visti[nomi[c]]}"
    return nomi


def main():
    (BASE / "risultati").mkdir(exist_ok=True); (BASE / "immagini").mkdir(exist_ok=True)
    df = prepara(pd.read_csv(BASE / "dati" / "clienti_sintetici.csv", sep=";", decimal=","))
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])

    # --- gomito + silhouette per k = 2..8
    righe = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        righe.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))
    met = pd.DataFrame(righe)
    met.round({"inertia": 2, "silhouette": 4}).to_csv(BASE / "risultati" / "metriche_k.csv", index=False, sep=";", decimal=",")
    print(met.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(met.k, met.inertia, "o-", color="#1f77b4"); ax[0].set_title("Metodo del gomito")
    ax[0].set_xlabel("Numero di gruppi k"); ax[0].set_ylabel("Inerzia (WCSS)")
    ax[1].plot(met.k, met.silhouette, "o-", color="#d62728"); ax[1].set_title("Indice di silhouette")
    ax[1].set_xlabel("Numero di gruppi k"); ax[1].set_ylabel("Silhouette media")
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(BASE / "immagini" / "gomito_silhouette.png", dpi=150); plt.close()

    # --- modello finale
    km = KMeans(n_clusters=K_FINALE, n_init=10, random_state=SEED).fit(X)
    df["cluster"] = km.labels_
    cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    nomi = nome_cluster(cent)
    df["segmento"] = df["cluster"].map(nomi)
    df.to_csv(BASE / "risultati" / "clienti_segmentati.csv", index=False, sep=";", decimal=",")
    joblib.dump(dict(scaler=scaler, kmeans=km, features=FEATURES, nomi=nomi), BASE / "risultati" / "modello.joblib")

    print("\nConfronto configurazioni:")
    for k in K_CONFRONTO:
        m = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        print(f"k={k}: silhouette={silhouette_score(X, m.labels_):.3f}  dimensioni={np.bincount(m.labels_).tolist()}")
    prof = df.groupby("segmento").agg(clienti=("id_cliente", "count"),
        n_richieste=("n_richieste", "mean"), importo_medio=("importo_medio", "mean"),
        importo_totale=("importo_totale", "mean"), giorni_ultima=("giorni_ultima_richiesta", "mean"))
    print("\nProfili:\n", prof.round(1).to_string())


if __name__ == "__main__":
    main()

"""Generatore di dati sintetici sulla clientela di una startup digitale di servizi.

Nessun dato personale: gli identificativi sono codici progressivi (es. C0001).
Esecuzione:  python genera_dati.py
Output:      dati/clienti_sintetici.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
SEED = 42                      # seme fisso 
N_CLIENTI = 480               
DATA_RIFERIMENTO = pd.Timestamp("2026-06-30")   
INIZIO_ATTIVITA = pd.Timestamp("2025-12-01")

ZONE = ["Nord", "Centro", "Sud", "Isole"]
PESO_ZONE = [0.40, 0.25, 0.25, 0.10]
CATEGORIE = ["Consulenza", "Assistenza", "Formazione", "Manutenzione", "Altro"]

# Profili comportamentali: quota di clienti e distribuzioni dei comportamenti.
# (richieste_media, importo_medio_per_richiesta_media, giorni_ultima_media, quota)
PROFILI = {
    "molto_attivi": dict(quota=0.18, rich=(14, 3), imp=(62, 12), gu=(8, 5)),
    "regolari":     dict(quota=0.32, rich=(6, 2),  imp=(38, 9),  gu=(22, 10)),
    "occasionali":  dict(quota=0.22, rich=(2, 1),  imp=(30, 8),  gu=(60, 25)),
    "recenti":      dict(quota=0.10, rich=(2, 1),  imp=(33, 9),  gu=(10, 6)),
    "inattivi":     dict(quota=0.18, rich=(3, 1.5), imp=(35, 10), gu=(140, 35)),
}
# Preferenze di categoria leggermente diverse per profilo
PREF_CAT = {
    "molto_attivi": [0.30, 0.30, 0.15, 0.20, 0.05],
    "regolari":     [0.20, 0.30, 0.20, 0.20, 0.10],
    "occasionali":  [0.15, 0.25, 0.20, 0.20, 0.20],
    "recenti":      [0.20, 0.25, 0.30, 0.15, 0.10],
    "inattivi":     [0.15, 0.30, 0.15, 0.25, 0.15],
}


def genera(n=N_CLIENTI, seed=SEED):
    rng = np.random.default_rng(seed)
    nomi = list(PROFILI)
    quote = np.array([PROFILI[p]["quota"] for p in nomi])
    profilo = rng.choice(nomi, size=n, p=quote / quote.sum())
    righe = []
    for i, p in enumerate(profilo, start=1):
        c = PROFILI[p]
        zona = rng.choice(ZONE, p=PESO_ZONE)
        # data di iscrizione: i "recenti" si sono iscritti negli ultimi 45 giorni
        if p == "recenti":
            giorni_iscr = int(rng.integers(5, 45))
        else:
            giorni_iscr = int(rng.integers(30, (DATA_RIFERIMENTO - INIZIO_ATTIVITA).days))
        data_iscr = DATA_RIFERIMENTO - pd.Timedelta(days=giorni_iscr)
        n_rich = max(1, int(round(rng.normal(*c["rich"]))))
        imp_medio = max(8.0, rng.normal(*c["imp"]))
        importo_tot = round(n_rich * imp_medio * rng.uniform(0.9, 1.1), 2)
        gu = int(round(max(1, rng.normal(*c["gu"]))))
        gu = min(gu, giorni_iscr)          
        cat = rng.choice(CATEGORIE, p=PREF_CAT[p])
        righe.append(dict(
            id_cliente=f"C{i:04d}", zona=zona,
            data_iscrizione=data_iscr.date().isoformat(),
            n_richieste=n_rich, importo_totale=importo_tot,
            giorni_ultima_richiesta=gu, categoria_preferita=cat))
    df = pd.DataFrame(righe)
    # Un po' di valori mancanti (circa 2%) per esercitare la pulizia dei dati
    for col in ["importo_totale", "giorni_ultima_richiesta"]:
        idx = rng.choice(df.index, size=int(0.02 * n), replace=False)
        df.loc[idx, col] = np.nan
    return df


if __name__ == "__main__":
    (BASE / "dati").mkdir(exist_ok=True)
    df = genera()
    percorso = BASE / "dati" / "clienti_sintetici.csv"
    df.to_csv(percorso, index=False, sep=";", decimal=",")
    print(f"Creati {len(df)} clienti -> {percorso}")
    print(df.head())

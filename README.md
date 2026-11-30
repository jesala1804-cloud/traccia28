# traccia28
# Segmentazione automatica della clientela — Project Work (Tema 6, traccia PW 28)

Prototipo minimale e riproducibile: genera dati **sintetici** (nessun dato personale) su una startup digitale di servizi,
li raggruppa con **K-Means** (apprendimento non supervisionato) e mostra i risultati in una **dashboard Streamlit**.

## Contenuto

| File | Scopo |
|---|---|
| `genera_dati.py` | Genera 480 clienti sintetici → `dati/clienti_sintetici.csv` |
| `clustering.py` | Pulizia, normalizzazione, gomito, silhouette, K-Means → `risultati/` e `immagini/gomito_silhouette.png` |
| `dashboard.py` | Dashboard interattiva (scatter, profili, filtri, nuovo cliente) |
| `dati/clienti_sintetici.csv` | Dati inventati (una riga per cliente, con qualche valore mancante voluto) |
| `risultati/clienti_segmentati.csv` | Dati puliti + `cluster` e `segmento` per ogni cliente |
| `risultati/metriche_k.csv` | Inerzia e silhouette per k = 2…8 |
| `risultati/modello.joblib` | Scaler + K-Means addestrati (usati dalla dashboard per i nuovi clienti) |

## Esecuzione (3 comandi, pochi minuti)

Richiede Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib streamlit altair joblib
python genera_dati.py        # 1) crea i dati sintetici
python clustering.py         # 2) clustering e valutazione
streamlit run dashboard.py   # 3) apre la dashboard su http://localhost:8501
```

## Parametri principali

- Seme casuale: `SEED = 42` (in `genera_dati.py` e `clustering.py`) → risultati identici a ogni esecuzione.
- Clienti: `N_CLIENTI = 480`; data di riferimento fittizia 30/06/2026.
- Variabili di clustering: `n_richieste`, `importo_medio` (= importo totale / richieste), `giorni_ultima_richiesta`.
- Normalizzazione: `StandardScaler` (media 0, deviazione standard 1).
- K-Means: `n_init=10`, `random_state=42`; k esplorato da 2 a 8; confronto k = 3, 4, 5; **k finale = 4** (`K_FINALE`).

## Uso della dashboard

- **Filtri** (barra laterale): zona, categoria preferita, periodo di iscrizione.
- **Mappa dei gruppi**: scatter plot con assi selezionabili.
- **Profilo dei gruppi**: numerosità, medie, quota, categoria prevalente.
- **Nuovo cliente**: inserire richieste, importo totale e giorni dall'ultima richiesta → gruppo di appartenenza.

Se la dashboard mostra «File dei risultati non trovati», eseguire prima i passi 1 e 2.

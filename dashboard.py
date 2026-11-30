"""Dashboard Streamlit per la segmentazione della clientela.

Esecuzione:  streamlit run dashboard.py
Richiede aver eseguito prima genera_dati.py e clustering.py.
"""
from pathlib import Path
import joblib
import pandas as pd
import altair as alt
import streamlit as st

BASE = Path(__file__).resolve().parent   # cartella dello script
st.set_page_config(page_title="Segmentazione clientela", layout="wide")


@st.cache_data
def carica():
    df = pd.read_csv(BASE / "risultati" / "clienti_segmentati.csv", sep=";", decimal=",", parse_dates=["data_iscrizione"])
    return df


@st.cache_resource
def carica_modello():
    return joblib.load(BASE / "risultati" / "modello.joblib")


try:
    df = carica(); modello = carica_modello()
except FileNotFoundError:
    st.error("File dei risultati non trovati: eseguire prima `python genera_dati.py` e `python clustering.py`.")
    st.stop()

FEAT = modello["features"]
ETICHETTE = {"n_richieste": "Numero di richieste", "importo_medio": "Importo medio per richiesta (€)",
             "giorni_ultima_richiesta": "Giorni dall'ultima richiesta", "importo_totale": "Importo totale (€)"}

st.title("Segmentazione automatica della clientela")
st.caption("Dati sintetici, privi di informazioni personali. Clustering K-Means non supervisionato.")

# ---------------- Filtri ----------------
st.sidebar.header("Filtri")
zone = st.sidebar.multiselect("Zona", sorted(df.zona.unique()), default=sorted(df.zona.unique()))
cats = st.sidebar.multiselect("Categoria preferita", sorted(df.categoria_preferita.unique()),
                              default=sorted(df.categoria_preferita.unique()))
d_min, d_max = df.data_iscrizione.min().date(), df.data_iscrizione.max().date()
periodo = st.sidebar.date_input("Periodo di iscrizione", (d_min, d_max), min_value=d_min, max_value=d_max)
if isinstance(periodo, tuple) and len(periodo) == 2:
    inizio, fine = periodo
else:
    inizio, fine = d_min, d_max

f = df[df.zona.isin(zone) & df.categoria_preferita.isin(cats)
       & (df.data_iscrizione.dt.date >= inizio) & (df.data_iscrizione.dt.date <= fine)]
if f.empty:
    st.warning("Nessun cliente corrisponde ai filtri selezionati."); st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Clienti selezionati", len(f))
c2.metric("Numero di gruppi", f.segmento.nunique())
c3.metric("Importo totale medio (€)", f"{f.importo_totale.mean():.0f}")

# ---------------- Scatter plot ----------------
st.subheader("Mappa dei gruppi")
a, b = st.columns(2)
x = a.selectbox("Asse X", FEAT, index=0, format_func=ETICHETTE.get)
y = b.selectbox("Asse Y", FEAT, index=2, format_func=ETICHETTE.get)
grafico = alt.Chart(f).mark_circle(size=60, opacity=.75).encode(
    x=alt.X(x, title=ETICHETTE[x]), y=alt.Y(y, title=ETICHETTE[y]),
    color=alt.Color("segmento:N", title="Gruppo", scale=alt.Scale(scheme="category10")),
    tooltip=["id_cliente", "zona", "categoria_preferita", "n_richieste", "importo_medio",
             "giorni_ultima_richiesta", "segmento"]).interactive().properties(height=420)
st.altair_chart(grafico, width="stretch")

# ---------------- Profili ----------------
st.subheader("Profilo di ciascun gruppo")
prof = f.groupby("segmento").agg(
    clienti=("id_cliente", "count"), richieste_medie=("n_richieste", "mean"),
    importo_medio=("importo_medio", "mean"), importo_totale_medio=("importo_totale", "mean"),
    giorni_ultima_richiesta=("giorni_ultima_richiesta", "mean")).round(1)
prof["quota_%"] = (100 * prof.clienti / prof.clienti.sum()).round(1)
cat_top = f.groupby("segmento").categoria_preferita.agg(lambda s: s.value_counts().idxmax())
prof["categoria_prevalente"] = cat_top
st.dataframe(prof, width="stretch")
st.bar_chart(prof["clienti"])

# ---------------- Nuovo cliente ----------------
st.subheader("Assegna un nuovo cliente a un gruppo")
with st.form("nuovo"):
    n1, n2, n3 = st.columns(3)
    n_r = n1.number_input("Numero di richieste", 1, 100, 5)
    imp = n2.number_input("Importo totale speso (€)", 1.0, 100000.0, 200.0)
    gg = n3.number_input("Giorni dall'ultima richiesta", 0, 1000, 20)
    ok = st.form_submit_button("Assegna gruppo")
if ok:
    nuovo = pd.DataFrame([{"n_richieste": n_r, "importo_medio": imp / n_r, "giorni_ultima_richiesta": gg}])[FEAT]
    c = int(modello["kmeans"].predict(modello["scaler"].transform(nuovo))[0])
    st.success(f"Il cliente appartiene al gruppo: **{modello['nomi'][c]}**")
st.caption("Il nuovo cliente viene trasformato con lo stesso StandardScaler del training e assegnato al centroide più vicino.")

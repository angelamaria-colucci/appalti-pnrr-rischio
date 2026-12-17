"""Dashboard interattiva sugli indicatori di rischio.

    streamlit run app/dashboard.py

Legge data/processed/gare_red_flag.parquet: esegui prima `python -m appalti.pipeline tutto`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from appalti.eda import ETICHETTE_FLAG  # noqa: E402
from appalti.features import FLAG  # noqa: E402

DATI = ROOT / "data" / "processed" / "gare_red_flag.parquet"
BLU = "#257de0"

st.set_page_config(page_title="Rischio appalti PNRR", layout="wide")


@st.cache_data
def carica() -> pd.DataFrame:
    g = pd.read_parquet(DATI)
    g["provincia"] = g["provincia"].fillna("n.d.")
    g["urgenza"] = g["urgenza"].astype("boolean")
    g["anno"] = g["anno"].astype("Int64")
    if "tipo_ente" not in g:
        g["tipo_ente"] = "n.d."
    return g


if not DATI.exists():
    st.error("Dati non trovati: esegui prima `python -m appalti.pipeline tutto`.")
    st.stop()

g = carica()

st.title("Indicatori di rischio negli appalti PNRR")
st.caption("Fonte: open data ANAC. Gli indicatori segnalano **rischi**, non irregolarità accertate.")

# ------------------------------------------------------------------ filtri (una riga sopra i grafici)
c0, c5, c1, c2, c3, c4 = st.columns(6)
anni = c0.multiselect("Anno", sorted(g["anno"].dropna().unique()), placeholder="Tutti")
enti = c5.multiselect("Tipo di ente", sorted(g["tipo_ente"].unique()), placeholder="Tutti")
settori = c1.multiselect("Settore", sorted(g["settore_cat"].unique()), placeholder="Tutti")
procedure = c2.multiselect("Procedura", sorted(g["procedura"].unique()), placeholder="Tutte")
province = c3.multiselect("Provincia", sorted(g["provincia"].unique()), placeholder="Tutte")
urgenza = c4.selectbox("Urgenza", ["Tutte", "Solo urgenti", "Solo non urgenti"])

f = g
if anni:
    f = f[f["anno"].isin(anni)]
if enti:
    f = f[f["tipo_ente"].isin(enti)]
if settori:
    f = f[f["settore_cat"].isin(settori)]
if procedure:
    f = f[f["procedura"].isin(procedure)]
if province:
    f = f[f["provincia"].isin(province)]
if urgenza != "Tutte":
    f = f[f["urgenza"].fillna(False) == (urgenza == "Solo urgenti")]

if f.empty:
    st.warning("Nessuna gara con questi filtri.")
    st.stop()

# ------------------------------------------------------------------ numeri chiave
k1, k2, k3, k4 = st.columns(4)
k1.metric("Gare", f"{len(f):,}".replace(",", "."))
k2.metric("Valore a base di gara", f"{f['importo_base'].sum() / 1e6:,.1f} mln €".replace(",", "X").replace(".", ",").replace("X", "."))
k3.metric("Con almeno un red flag", f"{(f['indice_rischio'] > 0).mean():.0%}")
k4.metric("Anomale (modello)", f"{(f['anomalia'] == True).mean():.1%}".replace(".", ","))  # noqa: E712

tab1, tab2, tab4, tab3 = st.tabs(["Soglie e red flag", "Stazioni appaltanti", "Esiti dei contratti", "Gare"])

with tab1:
    a, b = st.columns(2)
    with a:
        st.subheader("Importi vicino alla soglia di affidamento diretto")
        d = f[f["soglia_diretto"].notna()].copy()
        d["rapporto"] = d["importo_base"] / d["soglia_diretto"]
        d = d[(d["rapporto"] > 0) & (d["rapporto"] < 2)]
        base = alt.Chart(d).mark_bar(color=BLU, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("rapporto:Q", bin=alt.Bin(step=0.05), title="Importo / soglia (1 = soglia)"),
            y=alt.Y("count():Q", title="N. gare"),
            tooltip=[alt.Tooltip("count():Q", title="Gare")])
        regola = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[4, 3], color="#191919").encode(x="x:Q")
        st.altair_chart(base + regola, width="stretch")
        st.caption("Un picco subito a sinistra della linea indica gare con importo fissato appena sotto la soglia.")
    with b:
        st.subheader("Quota di gare con ciascun red flag")
        prev = pd.DataFrame({
            "flag": [ETICHETTE_FLAG[x] for x in FLAG],
            "quota": [f[x].mean() for x in FLAG],
            "valutabili": [int(f[x].notna().sum()) for x in FLAG],
        }).dropna()
        ch = alt.Chart(prev).mark_bar(color=BLU, cornerRadiusTopRight=2, cornerRadiusBottomRight=2).encode(
            x=alt.X("quota:Q", axis=alt.Axis(format="%"), title=None),
            y=alt.Y("flag:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=[alt.Tooltip("flag:N", title="Flag"), alt.Tooltip("quota:Q", format=".1%", title="Quota"),
                     alt.Tooltip("valutabili:Q", title="Gare valutabili")])
        st.altair_chart(ch, width="stretch")

with tab2:
    min_gare = st.slider("Numero minimo di gare per stazione", 3, 30, 10)
    s = (f.dropna(subset=["indice_rischio"]).groupby(["nome_stazione", "tipo_ente"])
          .agg(gare=("cig", "size"), indice_medio=("indice_rischio", "mean"),
               anomale=("anomalia", lambda x: (x == True).sum()),  # noqa: E712
               valore_aggiudicato=("importo_aggiudicazione", "sum"))
          .reset_index())
    s = s[s["gare"] >= min_gare].sort_values("indice_medio", ascending=False)
    st.dataframe(s, width="stretch", hide_index=True, column_config={
        "indice_medio": st.column_config.ProgressColumn("Indice medio", min_value=0.0, max_value=1.0, format="%.2f"),
        "valore_aggiudicato": st.column_config.NumberColumn("Valore aggiudicato (€)", format="%.0f"),
    })

with tab4:
    st.caption("Esiti osservati dopo l'aggiudicazione. Molti contratti 2024-2025 sono ancora in corso: "
               "l'assenza di eventi non significa che il contratto sia andato bene.")
    agg = f[f["aggiudicata"]]
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Contratti conclusi", f"{int(agg['contratto_concluso'].sum()):,}".replace(",", "."))
    e2.metric("Con variante non prevista", int((agg["n_varianti_non_previste"] > 0).sum()))
    e3.metric("In ritardo (tra i conclusi)", int(agg["ritardo"].astype("boolean").fillna(False).sum()))
    e4.metric("Interruzione anticipata", int(agg["interruzione_anticipata"].sum()))
    d = agg.dropna(subset=["indice_rischio"]).copy()
    d["classe"] = pd.cut(d["indice_senza_varianti"], [-0.01, 0, 0.25, 0.5, 1],
                         labels=["0", "0–0,25", "0,25–0,5", "> 0,5"])
    v = (d.groupby("classe", observed=True)
          .agg(gare=("cig", "size"), eventi=("esito_problematico", "sum"))
          .reset_index())
    v["quota"] = v["eventi"] / v["gare"]
    ch = alt.Chart(v).mark_bar(color=BLU, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("classe:N", title="Indice di rischio (senza varianti)", sort=None),
        y=alt.Y("quota:Q", axis=alt.Axis(format="%"), title="Gare con esito problematico"),
        tooltip=[alt.Tooltip("classe:N", title="Classe"), alt.Tooltip("gare:Q", title="Gare"),
                 alt.Tooltip("eventi:Q", title="Eventi"), alt.Tooltip("quota:Q", format=".1%", title="Quota")])
    st.altair_chart(ch, width="stretch")

with tab3:
    st.caption("Ordinate per indice di rischio, poi per punteggio di anomalia.")
    colonne = ["cig", "anno", "oggetto", "nome_stazione", "tipo_ente", "nome_impresa", "settore_cat", "procedura",
               "importo_base", "importo_aggiudicazione", "ribasso_pct", "n_offerenti", "fonte_offerenti", "urgenza",
               "indice_rischio", "anomalia_score", "motivo_anomalia"] + FLAG + [
               "esito_problematico", "ritardo", "interruzione_anticipata"]
    tab = f[[c for c in colonne if c in f]].sort_values(["indice_rischio", "anomalia_score"], ascending=False)
    st.dataframe(tab, width="stretch", hide_index=True, height=520)
    st.download_button("Scarica CSV filtrato", tab.to_csv(index=False, sep=";").encode("utf-8"),
                       "gare_filtrate.csv", "text/csv")

"""Rete stazioni appaltanti – imprese aggiudicatarie.

Un arco collega una stazione a un'impresa che ha vinto almeno una sua gara (peso = valore e
numero di gare). Dalla rete si ricavano:
- concentrazione dei vincitori per stazione (indice di Herfindahl-Hirschman, HHI);
- imprese che lavorano quasi solo per una stazione;
- "coppie esclusive": rapporti ripetuti in cui stazione e impresa dipendono molto l'una dall'altra.

I dettagli con i nomi delle imprese vanno in data/processed (non versionato); il report mostra
solo aggregati.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd

from .config import DATA_PROCESSED, Config

MIN_GARE_STAZIONE = 5
MIN_GARE_COPPIA = 3
QUOTA_IMPRESA = 0.8     # l'impresa ottiene >= 80% delle sue gare da quella stazione
QUOTA_STAZIONE = 0.5    # e vince >= 50% del valore della stazione


def costruisci(g: pd.DataFrame, cfg: Config) -> tuple[nx.Graph, pd.DataFrame]:
    m = g["aggiudicata"] & g["cf_impresa"].notna() & g["cf_stazione"].notna()
    if cfg.escludi_settori_speciali:
        m &= ~g["settore_speciale"]
    archi = (g[m].groupby(["cf_stazione", "cf_impresa"])
              .agg(n_gare=("cig", "size"), valore=("importo_aggiudicazione", "sum"))
              .reset_index())
    G = nx.Graph()
    for r in archi.itertuples():
        G.add_node(("S", r.cf_stazione), tipo="stazione")
        G.add_node(("I", r.cf_impresa), tipo="impresa")
        G.add_edge(("S", r.cf_stazione), ("I", r.cf_impresa), n_gare=r.n_gare, valore=r.valore)
    return G, archi


def analizza(g: pd.DataFrame, cfg: Config) -> dict:
    G, archi = costruisci(g, cfg)
    nomi_s = g.drop_duplicates("cf_stazione").set_index("cf_stazione")["nome_stazione"]
    nomi_i = g.dropna(subset=["cf_impresa"]).drop_duplicates("cf_impresa").set_index("cf_impresa")["nome_impresa"]

    a = archi.copy()
    a["quota_valore_stazione"] = a["valore"] / a.groupby("cf_stazione")["valore"].transform("sum")
    a["quota_gare_impresa"] = a["n_gare"] / a.groupby("cf_impresa")["n_gare"].transform("sum")

    stazioni = (a.groupby("cf_stazione")
                 .agg(n_gare=("n_gare", "sum"), n_imprese=("cf_impresa", "nunique"),
                      valore=("valore", "sum"),
                      hhi=("quota_valore_stazione", lambda q: (q ** 2).sum()),
                      quota_top=("quota_valore_stazione", "max"))
                 .reset_index())
    stazioni["nome_stazione"] = stazioni["cf_stazione"].map(nomi_s)

    imprese = (a.groupby("cf_impresa")
                .agg(n_gare=("n_gare", "sum"), n_stazioni=("cf_stazione", "nunique"),
                     valore=("valore", "sum"), quota_stazione_principale=("quota_gare_impresa", "max"))
                .reset_index())
    imprese["nome_impresa"] = imprese["cf_impresa"].map(nomi_i)

    coppie = a[(a["n_gare"] >= MIN_GARE_COPPIA) & (a["quota_gare_impresa"] >= QUOTA_IMPRESA)
               & (a["quota_valore_stazione"] >= QUOTA_STAZIONE)].copy()
    coppie["nome_stazione"] = coppie["cf_stazione"].map(nomi_s)
    coppie["nome_impresa"] = coppie["cf_impresa"].map(nomi_i)
    coppie = coppie.sort_values(["n_gare", "valore"], ascending=False)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    stazioni.to_csv(DATA_PROCESSED / "grafo_stazioni.csv", sep=";", index=False)
    imprese.to_csv(DATA_PROCESSED / "grafo_imprese.csv", sep=";", index=False)
    coppie.to_csv(DATA_PROCESSED / "grafo_coppie_esclusive.csv", sep=";", index=False)

    componenti = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    st5 = stazioni[stazioni["n_gare"] >= MIN_GARE_STAZIONE]
    return {
        "nodi_stazioni": int(sum(1 for _, t in G.nodes(data="tipo") if t == "stazione")),
        "nodi_imprese": int(sum(1 for _, t in G.nodes(data="tipo") if t == "impresa")),
        "archi": G.number_of_edges(),
        "componenti": len(componenti),
        "componente_maggiore": componenti[0] if componenti else 0,
        "quota_imprese_una_stazione": float((imprese["n_stazioni"] == 1).mean()),
        "stazioni_5": st5,
        "coppie": coppie,
        "imprese": imprese,
    }

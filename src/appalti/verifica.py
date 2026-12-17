"""Campione di gare da verificare a mano, con un gruppo di controllo per il confronto alla cieca.

Si generano due file:
- campione_verifica.csv: le gare in ordine casuale, SENZA punteggi, con le colonne
  `giudizio` e `note` da compilare leggendo gli atti di gara;
- campione_chiave.csv: per ogni CIG il gruppo di provenienza (alto rischio, anomalia, controllo).

Compilando il primo senza guardare il secondo si evita di farsi influenzare dal punteggio.
Poi `python -m appalti.pipeline verifica` confronta i giudizi tra i gruppi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REPORTS, Config

COLONNE = ["cig", "oggetto", "nome_stazione", "nome_impresa", "settore_cat", "procedura",
           "importo_base", "importo_aggiudicazione", "ribasso_pct", "n_offerenti",
           "data_pubblicazione", "urgenza"]
FILE_CAMPIONE = REPORTS / "campione_verifica.csv"
FILE_CHIAVE = REPORTS / "campione_chiave.csv"
GIUDIZI = ("ok", "dubbio", "anomalo")


def crea_campione(g: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if FILE_CAMPIONE.exists() and pd.read_csv(FILE_CAMPIONE, sep=";")["giudizio"].notna().any():
        print("  campione già compilato: non lo sovrascrivo")
        return pd.read_csv(FILE_CHIAVE, sep=";")
    v = cfg.verifica
    rng = np.random.default_rng(cfg.modello["seed"])
    base = g[g["indice_rischio"].notna()]

    alto = base.sort_values(["indice_rischio", "importo_base"], ascending=False).head(v["n_alto_rischio"])
    resto = base[~base["cig"].isin(alto["cig"])]
    anom = (resto[resto.get("anomalia", False) == True]  # noqa: E712
            .sort_values("anomalia_score", ascending=False).head(v["n_anomalie"]))
    usati = set(alto["cig"]) | set(anom["cig"])
    bassi = base[(base["indice_rischio"] == 0) & ~base["cig"].isin(usati)]
    if "anomalia" in bassi:
        bassi = bassi[bassi["anomalia"] != True]  # noqa: E712
    ctrl = bassi.sample(min(v["n_controllo"], len(bassi)), random_state=cfg.modello["seed"])

    chiave = pd.concat([alto.assign(gruppo="alto_rischio"), anom.assign(gruppo="anomalia"),
                        ctrl.assign(gruppo="controllo")])
    campione = chiave[[c for c in COLONNE if c in chiave]].copy()
    campione = campione.iloc[rng.permutation(len(campione))]
    campione["giudizio"] = pd.NA
    campione["note"] = pd.NA

    REPORTS.mkdir(parents=True, exist_ok=True)
    campione.to_csv(FILE_CAMPIONE, sep=";", index=False)
    chiave[["cig", "gruppo", "indice_rischio"] + (["anomalia_score"] if "anomalia_score" in chiave else [])
           ].to_csv(FILE_CHIAVE, sep=";", index=False)
    return chiave[["cig", "gruppo"]]


def confronta_giudizi() -> pd.DataFrame:
    """Dopo la compilazione: quota di giudizi 'dubbio'/'anomalo' per gruppo."""
    c = pd.read_csv(FILE_CAMPIONE, sep=";", dtype={"cig": str})
    k = pd.read_csv(FILE_CHIAVE, sep=";", dtype={"cig": str})
    d = c.merge(k, on="cig")
    d["giudizio"] = d["giudizio"].astype("string").str.strip().str.lower()
    d = d[d["giudizio"].isin(GIUDIZI)]
    if d.empty:
        raise ValueError(f"Nessun giudizio valido in {FILE_CAMPIONE.name} (usa: {', '.join(GIUDIZI)})")
    return (d.assign(problematica=d["giudizio"].isin(["dubbio", "anomalo"]))
             .groupby("gruppo").agg(gare=("cig", "size"), quota_problematiche=("problematica", "mean"))
             .reset_index())

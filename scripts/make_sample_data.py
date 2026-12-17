"""Genera dati SINTETICI nel formato dei file ANAC, per provare la pipeline senza scaricare nulla.

    python scripts/make_sample_data.py            # crea data/raw/<tabella>/sintetico_*.zip
    python scripts/make_sample_data.py --pulisci  # rimuove i file sintetici

I dati imitano la struttura (nomi di colonne, separatore ';', importi con la virgola, ZIP),
NON la realtà: le distribuzioni sono inventate e c'è un effetto "bunching" inserito apposta.
Il report generato su questi dati riporta un avviso ben visibile.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MARCATORE = RAW / "SINTETICO.txt"
RNG = np.random.default_rng(42)

REGIONI = ["LOMBARDIA", "VENETO", "PIEMONTE", "LAZIO"]
PROCEDURE = ["PROCEDURA APERTA", "PROCEDURA NEGOZIATA SENZA PREVIA PUBBLICAZIONE",
             "AFFIDAMENTO DIRETTO", "PROCEDURA RISTRETTA"]
SETTORI = ["LAVORI", "SERVIZI", "FORNITURE"]
SOGLIA = {"LAVORI": 150_000, "SERVIZI": 140_000, "FORNITURE": 140_000}


def _it(x: float) -> str:
    return "" if pd.isna(x) else f"{x:.2f}".replace(".", ",")


def _cf(prefisso: str, i: int) -> str:
    return f"{prefisso}{i:09d}"


def genera(n: int = 12_000) -> dict[str, pd.DataFrame]:
    n_staz, n_imp = 180, 900
    staz = RNG.integers(0, n_staz, n)
    settore = RNG.choice(SETTORI, n, p=[0.45, 0.35, 0.20])
    proc = RNG.choice(PROCEDURE, n, p=[0.25, 0.25, 0.45, 0.05])
    importo = np.round(np.exp(RNG.normal(11.6, 1.1, n)), 2)
    # Effetto bunching inserito apposta: una parte degli affidamenti diretti viene
    # "spostata" appena sotto la soglia.
    soglia = np.array([SOGLIA[s] for s in settore])
    sposta = (proc == "AFFIDAMENTO DIRETTO") & (importo > soglia * 0.7) & (RNG.random(n) < 0.5)
    importo[sposta] = np.round(soglia[sposta] * RNG.uniform(0.92, 0.999, sposta.sum()), 2)

    pubbl = pd.Timestamp("2023-01-01") + pd.to_timedelta(RNG.integers(0, 3 * 365, n), unit="D")
    giorni = np.where(np.isin(proc, ["PROCEDURA APERTA", "PROCEDURA RISTRETTA"]),
                      RNG.integers(7, 45, n), RNG.integers(3, 20, n))
    cig = [f"Z{i:09X}" for i in range(n)]

    gare = pd.DataFrame({
        "CIG": cig,
        "OGGETTO_LOTTO": [f"Intervento {i}" for i in range(n)],
        "IMPORTO_LOTTO": [_it(x) for x in importo],
        "OGGETTO_PRINCIPALE_CONTRATTO": settore,
        "TIPO_SCELTA_CONTRAENTE": proc,
        "SEZIONE_REGIONALE": ["SEZIONE REGIONALE " + REGIONI[s % 4] for s in staz],
        "PROVINCIA": "XX",
        "DATA_PUBBLICAZIONE": pubbl.strftime("%Y-%m-%d"),
        "DATA_SCADENZA_OFFERTA": (pubbl + pd.to_timedelta(giorni, unit="D")).strftime("%Y-%m-%d"),
        "CF_AMMINISTRAZIONE_APPALTANTE": [_cf("8", s) for s in staz],
        "DENOMINAZIONE_AMMINISTRAZIONE_APPALTANTE": [f"ENTE SINTETICO {s:03d}" for s in staz],
        "COD_CPV": "45000000-7",
        "FLAG_PNRR_PNC": np.where(RNG.random(n) < 0.55, "1", "0"),
    })

    agg_mask = RNG.random(n) < 0.85
    idx = np.flatnonzero(agg_mask)
    competitiva = proc[idx] != "AFFIDAMENTO DIRETTO"
    offerenti = np.where(competitiva, RNG.poisson(3.0, len(idx)) + 1, 1)
    ribasso = np.where(competitiva, np.clip(RNG.normal(14, 9, len(idx)), 0, 55),
                       np.clip(RNG.normal(3, 3, len(idx)), 0, 20))
    ribasso = np.where(offerenti == 1, np.clip(ribasso * 0.15, 0, 5), ribasso)
    importo_agg = importo[idx] * (1 - ribasso / 100)
    aggiudicazioni = pd.DataFrame({
        "cig": [cig[i] for i in idx],
        "id_aggiudicazione": np.arange(len(idx)),
        "data_aggiudicazione_definitiva": (pubbl[idx] + pd.to_timedelta(60, unit="D")).strftime("%Y-%m-%d"),
        "importo_aggiudicazione": [_it(x) for x in importo_agg],
        "ribasso_aggiudicazione": [_it(x) for x in ribasso],
        "num_imprese_offerenti": offerenti,
        "criterio_aggiudicazione": "OFFERTA ECONOMICAMENTE PIU' VANTAGGIOSA",
        "esito": "AGGIUDICATA",
    })

    # Alcune stazioni hanno un "fornitore preferito" che vince spesso.
    preferito = RNG.integers(0, n_imp, n_staz)
    usa_pref = RNG.random(len(idx)) < np.where(staz[idx] % 9 == 0, 0.7, 0.05)
    impresa = np.where(usa_pref, preferito[staz[idx]], RNG.integers(0, n_imp, len(idx)))
    aggiudicatari = pd.DataFrame({
        "cig": aggiudicazioni["cig"], "id_aggiudicazione": aggiudicazioni["id_aggiudicazione"],
        "codice_fiscale": [_cf("0", i) for i in impresa],
        "denominazione": [f"IMPRESA SINTETICA {i:04d} SRL" for i in impresa],
        "ruolo": "", "tipo_soggetto": "IMPRESA",
    })

    var_mask = RNG.random(len(idx)) < 0.12
    vidx = np.flatnonzero(var_mask)
    varianti = pd.DataFrame({
        "cig": aggiudicazioni["cig"].iloc[vidx].values,
        "id_aggiudicazione": aggiudicazioni["id_aggiudicazione"].iloc[vidx].values,
        "cod_motivo_variante": RNG.choice([8, 15, 18, 22, 99], len(vidx)),
        "motivo_variante": "MOTIVO SINTETICO",
        "data_approvazione_variante": "2025-06-01",
    })
    return {"cig": gare, "aggiudicazioni": aggiudicazioni,
            "aggiudicatari": aggiudicatari, "varianti": varianti}


def scrivi(tabelle: dict[str, pd.DataFrame]) -> None:
    for nome, df in tabelle.items():
        cartella = RAW / nome
        cartella.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        df.to_csv(buf, sep=";", index=False)
        with zipfile.ZipFile(cartella / f"sintetico_{nome}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"sintetico_{nome}.csv", buf.getvalue())
        print(f"{nome}: {len(df):,} righe -> data/raw/{nome}/sintetico_{nome}.zip")
    MARCATORE.write_text("I file sintetico_*.zip in data/raw sono dati inventati.\n")


def pulisci() -> None:
    for p in RAW.glob("*/sintetico_*.zip"):
        p.unlink()
        print(f"rimosso {p.relative_to(RAW.parent.parent)}")
    MARCATORE.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulisci", action="store_true")
    if ap.parse_args().pulisci:
        pulisci()
    else:
        scrivi(genera())

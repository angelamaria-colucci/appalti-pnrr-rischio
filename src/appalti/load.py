"""Lettura dei file grezzi ANAC, normalizzazione delle colonne e filtro per regione/PNRR.

I file ANAC sono grandi (centinaia di MB per anno): vengono letti a blocchi e si tiene
solo ciò che serve. Il risultato è salvato in data/interim/<tabella>.parquet.
"""
from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from .config import DATA_INTERIM, DATA_RAW, Config

CHUNK = 200_000
VALORI_VERI = {"1", "S", "SI", "SÌ", "Y", "YES", "TRUE", "T"}

COLONNE_NUMERICHE = {"importo_base", "importo_aggiudicazione", "ribasso_pct",
                     "n_offerenti", "n_offerte_ammesse", "cod_motivo_variante",
                     "anno", "durata_prevista", "riserve"}
COLONNE_DATA = {"data_pubblicazione", "data_scadenza_offerta", "data_aggiudicazione",
                "data_variante", "data_conclusione_anticipata", "data_ultimazione",
                "data_collaudo"}


# ---------------------------------------------------------------- lettura grezza
def _apri_csv(path: Path) -> Iterator[tuple[str, io.BufferedIOBase]]:
    """Restituisce (nome, file binario) per un CSV o per ogni CSV dentro uno ZIP."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for nome in z.namelist():
                if nome.lower().endswith(".csv"):
                    with z.open(nome) as f:
                        yield nome, f
                elif not nome.endswith("/"):
                    print(f"  ignoro {nome} (supportati solo CSV)")
    else:
        with open(path, "rb") as f:
            yield path.name, f


def _separatore(prima_riga: str) -> str:
    return max([";", ",", "|", "\t"], key=prima_riga.count)


def leggi_a_blocchi(path: Path) -> Iterator[pd.DataFrame]:
    for nome, fbin in _apri_csv(path):
        testo = io.TextIOWrapper(fbin, encoding="utf-8-sig", errors="replace")
        prima = testo.readline()
        sep = _separatore(prima)
        intestazione = [c.strip().strip('"').lower() for c in prima.rstrip("\r\n").split(sep)]
        reader = pd.read_csv(testo, sep=sep, names=intestazione, header=None, dtype=str,
                             chunksize=CHUNK, on_bad_lines="warn", low_memory=False)
        for blocco in reader:
            yield blocco


def file_tabella(tabella: str) -> list[Path]:
    cartella = DATA_RAW / tabella
    if not cartella.exists():
        return []
    # Il portale aggiunge file di log (es. cig-2024_csv_logCsv.csv) che non contengono dati.
    return sorted(p for p in cartella.iterdir()
                  if p.suffix.lower() in (".csv", ".zip") and "logcsv" not in p.name.lower())


# ---------------------------------------------------------------- normalizzazione
def mappa_colonne(colonne_presenti: list[str], alias: dict[str, list[str]]) -> tuple[dict, list]:
    """Trova, per ogni nome interno, il primo alias presente nel file."""
    presenti = set(colonne_presenti)
    rinomina, mancanti = {}, []
    for interno, candidati in alias.items():
        trovato = next((c.lower() for c in candidati if c.lower() in presenti), None)
        if trovato:
            rinomina[trovato] = interno
        else:
            mancanti.append(interno)
    return rinomina, mancanti


def a_numero(s: pd.Series) -> pd.Series:
    """Converte importi in formato italiano ('1.234,56') o inglese ('1234.56')."""
    s = s.astype("string").str.strip().str.replace(r"[€\s]", "", regex=True)
    entrambi = s.str.contains(",", na=False) & s.str.contains(r"\.", na=False)
    s = s.mask(entrambi, s.str.replace(".", "", regex=False))
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce").astype("float64")


def tipizza(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c in COLONNE_NUMERICHE:
            df[c] = a_numero(df[c])
        elif c in COLONNE_DATA:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=False, format="mixed")
    for flag in ("flag_pnrr", "urgenza"):
        if flag in df:
            v = df[flag].astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
            df[flag] = v.isin(VALORI_VERI)
    if "cig" in df:
        df["cig"] = df["cig"].astype("string").str.strip().str.upper()
    return df


# ---------------------------------------------------------------- pipeline di caricamento
def _carica(tabella: str, cfg: Config, filtro) -> pd.DataFrame:
    files = file_tabella(tabella)
    if not files:
        raise FileNotFoundError(f"Nessun file in data/raw/{tabella}/")
    alias = cfg.colonne(tabella)
    pezzi, avvisato = [], False
    for path in files:
        print(f"  leggo {path.name}")
        for blocco in leggi_a_blocchi(path):
            rinomina, mancanti = mappa_colonne(list(blocco.columns), alias)
            if mancanti and not avvisato:
                print(f"  ATTENZIONE [{tabella}] colonne non trovate: {mancanti}\n"
                      f"    colonne nel file: {list(blocco.columns)}\n"
                      f"    -> aggiungi il nome giusto in config.toml [colonne.{tabella}]")
                avvisato = True
            blocco = tipizza(blocco[list(rinomina)].rename(columns=rinomina))
            blocco = filtro(blocco)
            if len(blocco):
                pezzi.append(blocco)
    if not pezzi:
        return pd.DataFrame(columns=list(alias))
    return pd.concat(pezzi, ignore_index=True)


def prepara(cfg: Config) -> dict[str, pd.DataFrame]:
    """Filtra le gare della regione (e PNRR) e le tabelle collegate; salva in parquet."""
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    def filtro_gare(df: pd.DataFrame) -> pd.DataFrame:
        if "sezione_regionale" not in df:
            raise KeyError("Serve la colonna sezione_regionale per filtrare la regione")
        m = df["sezione_regionale"].astype("string").str.upper().str.contains(cfg.regione, na=False)
        if cfg.solo_pnrr:
            if "flag_pnrr" not in df:
                raise KeyError("solo_pnrr=true ma manca la colonna flag_pnrr")
            m &= df["flag_pnrr"]
        if "anno" in df:
            m &= df["anno"].isin(cfg.anni)
        else:
            m &= df["data_pubblicazione"].dt.year.isin(cfg.anni)
        return df[m]

    print("[cig]")
    gare = _carica("cig", cfg, filtro_gare).drop_duplicates("cig")
    cig_set = set(gare["cig"])
    print(f"  gare selezionate: {len(gare):,}")
    if "anno" in gare:
        print("  per anno: " + ", ".join(f"{int(a)}: {n:,}" for a, n in gare["anno"].value_counts().sort_index().items()))

    tabelle = {"cig": gare}
    for t in ("aggiudicazioni", "aggiudicatari", "varianti", "partecipanti",
              "fine_contratto", "collaudo"):
        print(f"[{t}]")
        try:
            tabelle[t] = _carica(t, cfg, lambda df: df[df["cig"].isin(cig_set)])
        except FileNotFoundError as e:
            print(f"  {e}: tabella saltata")
            tabelle[t] = pd.DataFrame(columns=list(cfg.colonne(t)))
        print(f"  righe collegate: {len(tabelle[t]):,}")

    # Anagrafica delle stazioni appaltanti: una riga per codice fiscale.
    print("[stazioni_appaltanti]")
    cf_set = set(gare["cf_stazione"].dropna().astype(str).str.strip())
    try:
        sa = _carica("stazioni_appaltanti", cfg,
                     lambda df: df[df["cf_stazione"].astype("string").str.strip().isin(cf_set)])
        sa["cf_stazione"] = sa["cf_stazione"].astype("string").str.strip()
        tabelle["stazioni_appaltanti"] = sa.drop_duplicates("cf_stazione")
    except FileNotFoundError as e:
        print(f"  {e}: tabella saltata")
        tabelle["stazioni_appaltanti"] = pd.DataFrame(columns=list(cfg.colonne("stazioni_appaltanti")))
    print(f"  stazioni trovate in anagrafica: {len(tabelle['stazioni_appaltanti']):,} su {len(cf_set):,}")

    for nome, df in tabelle.items():
        df.to_parquet(DATA_INTERIM / f"{nome}.parquet", index=False)
    return tabelle


def leggi_interim() -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in DATA_INTERIM.glob("*.parquet")}

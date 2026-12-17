"""Download degli open data ANAC tramite l'API CKAN del portale.

Ogni tabella (cig, aggiudicazioni, ...) finisce in data/raw/<tabella>/.
Se l'API non risponde (il portale a volte blocca i client automatici), lo script
spiega come scaricare i file a mano: il resto della pipeline funziona uguale.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

from .config import DATA_RAW, TABELLE, Config

FORMATI_OK = (".csv", ".zip")


def _session(cfg: Config) -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = cfg.download["user_agent"]
    return s


def _risorse(session: requests.Session, api: str, dataset_id: str) -> list[dict]:
    r = session.get(f"{api}/package_show", params={"id": dataset_id}, timeout=60)
    r.raise_for_status()
    try:
        payload = r.json()
    except ValueError:
        # Il portale ANAC risponde con una pagina HTML ("Request Rejected") ai client
        # automatici: lo diciamo chiaramente invece di un errore JSON incomprensibile.
        inizio = r.text[:200].lower()
        motivo = ("il portale ha bloccato la richiesta automatica"
                  if "rejected" in inizio or "<html" in inizio
                  else "la risposta non è in formato JSON")
        raise RuntimeError(f"{motivo} (HTTP {r.status_code})") from None
    if not payload.get("success"):
        raise RuntimeError(f"Dataset '{dataset_id}' non trovato")
    risorse = payload["result"]["resources"]
    return [x for x in risorse if x.get("url", "").lower().endswith(FORMATI_OK)]


def _scarica(session: requests.Session, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  già presente: {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    print(f"  scaricato: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def _dataset_ids(cfg: Config, tabella: str) -> list[str]:
    ids = []
    for modello in cfg.download["dataset"][tabella]:
        if "{anno}" in modello:
            ids += [modello.format(anno=a) for a in cfg.anni]
        else:
            ids.append(modello)
    return ids


def istruzioni_manuali(cfg: Config) -> str:
    righe = [
        "",
        "Download automatico non riuscito: di solito il portale ANAC blocca gli script",
        "e accetta solo il browser. Scarica i file a mano dal browser da",
        "  https://dati.anticorruzione.it/opendata",
        "e mettili (CSV o ZIP, senza rinominarli) in queste cartelle:",
    ]
    for t in TABELLE:
        righe.append(f"  data/raw/{t}/   <- dataset: {', '.join(_dataset_ids(cfg, t))}")
    righe.append("Poi esegui:  python -m appalti.pipeline prepara")
    return "\n".join(righe)


def scarica_tutto(cfg: Config) -> bool:
    """Scarica tutte le tabelle. Restituisce True se non ci sono stati errori."""
    session = _session(cfg)
    api = cfg.download["ckan_api"]
    ok = True
    for tabella in TABELLE:
        cartella = DATA_RAW / tabella
        cartella.mkdir(parents=True, exist_ok=True)
        for ds in _dataset_ids(cfg, tabella):
            print(f"[{tabella}] dataset {ds}")
            try:
                risorse = _risorse(session, api, ds)
                if not risorse:
                    print("  nessun file CSV/ZIP nel dataset")
                for ris in risorse:
                    nome = Path(ris["url"].split("?")[0]).name
                    _scarica(session, ris["url"], cartella / nome)
            except (requests.RequestException, RuntimeError, ValueError) as e:
                print(f"  ERRORE: {e}", file=sys.stderr)
                ok = False
    if not ok:
        print(istruzioni_manuali(cfg))
    return ok

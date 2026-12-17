"""Riga di comando del progetto.

    python -m appalti.pipeline scarica     # download open data ANAC in data/raw/
    python -m appalti.pipeline prepara     # filtro regione/PNRR -> data/interim/
    python -m appalti.pipeline analizza    # red flag + EDA -> data/processed/, reports/
    python -m appalti.pipeline tutto       # prepara + analizza
    python -m appalti.pipeline verifica    # confronta i giudizi della verifica manuale
"""
from __future__ import annotations

import argparse
import sys

from .config import DATA_PROCESSED, DATA_RAW, load_config


def _analizza(cfg) -> None:
    from .eda import report
    from .features import aggiungi_red_flag, tabella_gare
    from .load import leggi_interim

    t = leggi_interim()
    if "cig" not in t:
        sys.exit("Mancano i dati preparati: esegui prima 'prepara'.")
    from .grafo import analizza as analizza_grafo
    from .modello import rileva_anomalie
    from .validazione import valida
    from .verifica import crea_campione

    g = aggiungi_red_flag(tabella_gare(t, cfg), cfg)
    print("Modello Isolation Forest...")
    g, sintesi_modello = rileva_anomalie(g, cfg)
    print("Rete stazioni-imprese...")
    sintesi_grafo = analizza_grafo(g, cfg)
    print("Validazione...")
    sintesi_valid = valida(g, cfg)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    g.to_parquet(DATA_PROCESSED / "gare_red_flag.parquet", index=False)
    crea_campione(g, cfg)
    sintetici = (DATA_RAW / "SINTETICO.txt").exists()
    report(g, t, cfg, dati_sintetici=sintetici, modello=sintesi_modello,
           grafo=sintesi_grafo, valid=sintesi_valid)
    print(f"Gare analizzate: {len(g):,}")
    print("Tabella: data/processed/gare_red_flag.parquet")
    print("Report:  reports/report_eda.md (grafici in reports/figures/)")
    print("Campione da verificare: reports/campione_verifica.csv")


def _verifica() -> None:
    from .verifica import confronta_giudizi
    print(confronta_giudizi().to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["scarica", "prepara", "analizza", "tutto", "verifica"])
    args = p.parse_args(argv)
    cfg = load_config()

    if args.comando == "verifica":
        _verifica()
        return
    if args.comando == "scarica":
        from .download import scarica_tutto
        sys.exit(0 if scarica_tutto(cfg) else 1)
    if args.comando in ("prepara", "tutto"):
        from .load import prepara
        prepara(cfg)
    if args.comando in ("analizza", "tutto"):
        _analizza(cfg)


if __name__ == "__main__":
    main()

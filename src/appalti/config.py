"""Caricamento della configurazione e percorsi del progetto."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TABELLE = ("cig", "aggiudicazioni", "aggiudicatari", "varianti", "partecipanti",
           "fine_contratto", "collaudo", "stazioni_appaltanti")


@dataclass(frozen=True)
class Config:
    raw: dict

    @property
    def regione(self) -> str:
        return self.raw["progetto"]["regione"].upper()

    @property
    def anni(self) -> list[int]:
        return list(self.raw["progetto"]["anni"])

    @property
    def solo_pnrr(self) -> bool:
        return bool(self.raw["progetto"]["solo_pnrr"])

    @property
    def soglie(self) -> dict:
        return self.raw["soglie"]

    @property
    def red_flag(self) -> dict:
        return self.raw["red_flag"]

    @property
    def download(self) -> dict:
        return self.raw["download"]

    @property
    def escludi_settori_speciali(self) -> bool:
        return bool(self.raw["progetto"].get("escludi_settori_speciali", True))

    @property
    def indice(self) -> dict:
        return self.raw["indice"]

    @property
    def qualita(self) -> dict:
        return self.raw.get("qualita", {"importo_max_assoluto": 1e9, "importo_max_diretto": 25e6})

    @property
    def esecuzione(self) -> dict:
        return self.raw["esecuzione"]

    @property
    def modello(self) -> dict:
        return self.raw["modello"]

    @property
    def verifica(self) -> dict:
        return self.raw["verifica"]

    def colonne(self, tabella: str) -> dict[str, list[str]]:
        return self.raw["colonne"][tabella]


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.toml"
    with open(path, "rb") as f:
        return Config(tomllib.load(f))

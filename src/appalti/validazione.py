"""Validazione indiretta: le gare con più rischio hanno più spesso esiti problematici?

Non esistono etichette "gara irregolare". Si usano esiti osservabili DOPO l'aggiudicazione:
- variante con motivo non previsto (lavori supplementari, cause impreviste, errori progettuali...);
- ritardo: contratto concluso oltre la durata prevista (con tolleranza, vedi config.toml);
- interruzione anticipata (risoluzione, recesso, revoca);
- collaudo negativo o riserve iscritte dall'impresa.
L'esito principale è "esito problematico" = almeno uno dei precedenti. Per evitare circolarità
si usa l'indice senza il flag sulle varianti, e il modello non vede questi esiti tra le feature.

Limite: le gare 2024-2025 sono in gran parte ancora in esecuzione, quindi gli eventi sono pochi
e un contratto senza eventi non è necessariamente "andato bene": si riportano gli IC al 95%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .config import Config

CLASSI = [(-0.01, 0.0, "0 (nessun flag)"), (0.0, 0.25, "0–0,25"), (0.25, 0.5, "0,25–0,5"), (0.5, 1.0, "> 0,5")]


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervallo di confidenza di Wilson per una proporzione (stabile anche con pochi eventi)."""
    p = k / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    margine = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, centro - margine), min(1.0, centro + margine)


def _proporzione(esito: pd.Series) -> tuple[int, int, float, float, float]:
    n, k = len(esito), int(esito.sum())
    if n == 0:
        return 0, 0, np.nan, np.nan, np.nan
    lo, hi = _wilson(k, n)
    return n, k, k / n, lo, hi


ESITI = {
    "esito_problematico": "Almeno un esito problematico",
    "variante": "Variante con motivo non previsto",
    "ritardo": "Ritardo (solo contratti conclusi)",
    "interruzione_anticipata": "Interruzione anticipata",
}
SOGLIA_ALTO = 0.25


def _confronto(d: pd.DataFrame, esito: str) -> dict:
    """Indice > 0,25 contro <= 0,25 per un esito: quote, odds ratio e test esatto di Fisher."""
    e = d[esito].dropna().astype(bool)
    alto = d.loc[e.index, "indice_senza_varianti"] > SOGLIA_ALTO
    tab = [[int(e[alto].sum()), int((~e[alto]).sum())], [int(e[~alto].sum()), int((~e[~alto]).sum())]]
    odds, p = fisher_exact(tab) if e.any() and alto.any() and (~alto).any() else (np.nan, np.nan)
    return {"gare": len(e), "eventi": int(e.sum()),
            "quota_indice_alto": e[alto].mean() if alto.any() else np.nan,
            "quota_indice_basso": e[~alto].mean() if (~alto).any() else np.nan,
            "odds_ratio": odds, "p_fisher": p}


def valida(g: pd.DataFrame, cfg: Config) -> dict:
    d = g[g["aggiudicata"] & g["indice_senza_varianti"].notna()].copy()
    d["variante"] = d["n_varianti_non_previste"] > 0
    d["esito_problematico"] = d["esito_problematico"].astype(bool)
    d["ritardo"] = d["ritardo"].astype("boolean").where(d["contratto_concluso"])

    righe = []
    for lo, hi, nome in CLASSI:
        sub = d[(d["indice_senza_varianti"] > lo) & (d["indice_senza_varianti"] <= hi)]
        n, k, p, ci_lo, ci_hi = _proporzione(sub["esito_problematico"])
        righe.append({"classe_indice": nome, "gare": n, "con_esito_problematico": k,
                      "quota": p, "ic95_basso": ci_lo, "ic95_alto": ci_hi,
                      "con_variante": int(sub["variante"].sum())})
    per_classe = pd.DataFrame(righe)

    esiti = pd.DataFrame([{"esito": nome, **_confronto(d, col)} for col, nome in ESITI.items()])
    principale = esiti.iloc[0]

    anomalie = None
    if "anomalia" in d:
        a = d[d["anomalia"].notna()]
        anomalie = pd.DataFrame([
            {"gruppo": nome, **dict(zip(["gare", "con_esito_problematico", "quota", "ic95_basso", "ic95_alto"],
                                        _proporzione(a.loc[m, "esito_problematico"])))}
            for nome, m in (("anomale", a["anomalia"] == True), ("non anomale", a["anomalia"] == False))  # noqa: E712
        ])
    return {"per_classe": per_classe, "esiti": esiti,
            "odds_ratio": principale["odds_ratio"], "p_fisher": principale["p_fisher"],
            "eventi_totali": int(principale["eventi"]), "gare": int(principale["gare"]),
            "contratti_conclusi": int(d["contratto_concluso"].sum()), "anomalie": anomalie}

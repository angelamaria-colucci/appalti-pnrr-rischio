"""Rilevamento di anomalie non supervisionato (Isolation Forest) sulle gare aggiudicate.

I red flag sono regole scritte a mano; il modello cerca invece gare "strane" nella combinazione
delle caratteristiche, senza regole a priori. Confrontare i due approcci dice se misurano la
stessa cosa. Il numero di varianti NON è tra le feature: è l'esito usato nella validazione.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .config import Config

NUMERICHE = {
    "log_importo": "importo a base di gara",
    "rapporto_soglia": "importo rispetto alla soglia",
    "ribasso_pct": "ribasso",
    "giorni_offerta": "giorni per presentare l'offerta",
    "n_offerenti": "numero di offerenti",
    "quota_vincitore_stazione": "quota del vincitore sulla stazione",
    "log_gare_stazione": "n. gare della stazione",
    "log_gare_impresa": "n. gare vinte dall'impresa",
}


def _matrice(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.DataFrame(index=d.index)
    x["log_importo"] = np.log1p(d["importo_base"].clip(lower=0))
    x["rapporto_soglia"] = (d["importo_base"] / d["soglia_diretto"]).clip(0, 5)
    x["ribasso_pct"] = d["ribasso_pct"]
    x["giorni_offerta"] = d["giorni_offerta"].clip(0, 180)
    x["n_offerenti"] = d["n_offerenti"].clip(0, 30)
    x["quota_vincitore_stazione"] = d["quota_vincitore_stazione"]
    x["log_gare_stazione"] = np.log1p(d.groupby("cf_stazione")["cig"].transform("size"))
    x["log_gare_impresa"] = np.log1p(d.groupby("cf_impresa")["cig"].transform("size"))
    numeriche = x.copy()
    for c in list(x.columns):
        if x[c].isna().any():
            x[f"{c}_mancante"] = x[c].isna().astype(float)
            x[c] = x[c].fillna(x[c].median())
    x["urgenza"] = d["urgenza"].astype("boolean").fillna(False).astype(float)
    x = x.join(pd.get_dummies(d["procedura"], prefix="proc", dtype=float))
    x = x.join(pd.get_dummies(d["settore_cat"], prefix="sett", dtype=float))
    return x.fillna(0.0), numeriche


def _motivo(numeriche: pd.DataFrame) -> pd.Series:
    """Le due feature più lontane dalla mediana (z robusto): spiegano in parole l'anomalia."""
    med = numeriche.median()
    iqr = (numeriche.quantile(0.75) - numeriche.quantile(0.25)).replace(0, np.nan)
    z = ((numeriche - med) / iqr).abs()

    def descrivi(riga: pd.Series) -> str:
        top = riga.dropna().sort_values(ascending=False).head(2)
        return "; ".join(NUMERICHE[c] for c, v in top.items() if v > 1.5) or "combinazione di categorie"
    return z.apply(descrivi, axis=1)


def rileva_anomalie(g: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    m = cfg.modello
    mask = g["aggiudicata"] & ~(g["settore_speciale"] & cfg.escludi_settori_speciali)
    d = g[mask]
    x, numeriche = _matrice(d)
    xs = RobustScaler().fit_transform(x)
    iso = IsolationForest(n_estimators=400, contamination=m["contaminazione"],
                          random_state=m["seed"]).fit(xs)

    g = g.copy()
    g["anomalia_score"] = np.nan
    g["anomalia"] = pd.NA
    g["motivo_anomalia"] = pd.NA
    g.loc[d.index, "anomalia_score"] = -iso.score_samples(xs)   # più alto = più anomala
    g.loc[d.index, "anomalia"] = iso.predict(xs) == -1
    top = g.loc[d.index][g.loc[d.index, "anomalia"] == True].index  # noqa: E712
    g.loc[top, "motivo_anomalia"] = _motivo(numeriche).loc[top]

    both = g.loc[d.index, ["anomalia_score", "indice_rischio"]].dropna()
    rho, p = spearmanr(both["anomalia_score"], both["indice_rischio"]) if len(both) > 10 else (np.nan, np.nan)
    gd = g.loc[d.index]
    anom = gd[gd["anomalia"] == True]  # noqa: E712
    normali = gd[gd["anomalia"] == False]  # noqa: E712
    sintesi = {
        "gare_modello": int(len(d)),
        "anomalie": int(len(anom)),
        "spearman": float(rho), "p_value": float(p),
        # Quota di gare con almeno un red flag nell'indice: tra le anomale e tra le altre.
        "flag_tra_anomale": float((anom["indice_rischio"].dropna() > 0).mean()) if len(anom) else np.nan,
        "flag_tra_normali": float((normali["indice_rischio"].dropna() > 0).mean()) if len(normali) else np.nan,
        "motivi": anom["motivo_anomalia"].str.split("; ").explode().value_counts().head(6),
    }
    return g, sintesi

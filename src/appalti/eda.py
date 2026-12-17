"""Analisi esplorativa: grafici in reports/figures e un report in reports/report_eda.md.

Grafici e report sono in INGLESE (il progetto è presentato in inglese); il codice e i nomi delle
colonne restano in italiano, come nei dati ANAC. ETICHETTE_FLAG (italiano) serve alla dashboard.
"""
from __future__ import annotations

from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FIGURES, REPORTS, Config  # noqa: E402
from .features import FLAG, flag_indice, test_bunching  # noqa: E402

BLU = "#257de0"
ARANCIO = "#f47230"
TESTO = "#191919"
TESTO_2 = "#666666"
GRIGLIA = "#e6e6e6"

ETICHETTE_FLAG = {
    "rf_procedura_non_competitiva": "Procedura non competitiva",
    "rf_offerta_unica": "Una sola offerta",
    "rf_tempi_brevi": "Tempi di offerta brevi",
    "rf_sotto_soglia": "Importo appena sotto soglia",
    "rf_ribasso_basso": "Ribasso < 1%",
    "rf_concentrazione": "Vincitore dominante sulla stazione",
    "rf_variante_non_prevista": "Variante con motivo non previsto",
    "rf_frazionamento": "Possibile frazionamento",
}


# English labels for the categories produced by the pipeline
FLAG_EN = {
    "rf_procedura_non_competitiva": "Non-competitive procedure",
    "rf_offerta_unica": "Single bid",
    "rf_tempi_brevi": "Short bidding time",
    "rf_sotto_soglia": "Amount just below threshold",
    "rf_ribasso_basso": "Discount < 1%",
    "rf_concentrazione": "Dominant winner at the body",
    "rf_variante_non_prevista": "Variant for an unforeseen reason",
    "rf_frazionamento": "Possible contract splitting",
}
SECTOR_EN = {"lavori": "Works", "servizi": "Services", "forniture": "Supplies", "altro": "Other"}
PROC_EN = {"diretto": "direct award", "accordo_quadro": "framework call-off", "negoziata": "negotiated",
           "aperta": "open", "ristretta": "restricted", "in_house": "in-house", "altro": "other"}
BODY_EN = {"comune": "municipality", "sanità": "health", "società pubblica": "public company",
           "altro ente": "other body", "regione/provincia": "region/province",
           "edilizia popolare": "public housing", "scuola": "school", "università": "university"}
FEATURE_EN = {"importo a base di gara": "base amount", "importo rispetto alla soglia": "amount vs threshold",
              "ribasso": "discount", "giorni per presentare l'offerta": "bidding days",
              "numero di offerenti": "number of bids",
              "quota del vincitore sulla stazione": "winner's share of the body",
              "n. gare della stazione": "body size (tenders)",
              "n. gare vinte dall'impresa": "company size (awards)",
              "combinazione di categorie": "unusual combination of categories"}
CLASS_EN = {"0 (nessun flag)": "0 (no flag)", "0–0,25": "0–0.25", "0,25–0,5": "0.25–0.5", "> 0,5": "> 0.5"}
OUTCOME_EN = {"Almeno un esito problematico": "Any problematic outcome",
              "Variante con motivo non previsto": "Variant for an unforeseen reason",
              "Ritardo (solo contratti conclusi)": "Delay (completed contracts only)",
              "Interruzione anticipata": "Early termination"}
SOURCE_EN = {"dichiarato": "declared", "offerte ammesse": "accepted bids",
             "elenco partecipanti": "participants list"}


def _stile() -> None:
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRIGLIA, "axes.labelcolor": TESTO_2, "axes.titlecolor": TESTO,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRIGLIA, "grid.linewidth": 0.8,
        "xtick.color": TESTO_2, "ytick.color": TESTO_2, "text.color": TESTO,
    })


def _n(x) -> str:
    return f"{x:,.0f}"


def _euro(x, _pos=None) -> str:
    return f"€{x / 1000:,.0f}k"


def _barre_orizzontali(ax, etichette, valori, fmt, colore=BLU):
    y = range(len(valori))
    ax.barh(y, valori, color=colore, height=0.6)
    ax.set_yticks(list(y), etichette)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(valori):
        ax.text(v, i, f" {fmt(v)}", va="center", fontsize=9, color=TESTO)
    ax.margins(x=0.15)


# ---------------------------------------------------------------- grafici
def fig_bunching(g: pd.DataFrame, cfg: Config) -> None:
    settori = [s for s in ("lavori", "servizi", "forniture") if (g["settore_cat"] == s).any()]
    if not settori:
        return
    fig, axes = plt.subplots(len(settori), 1, figsize=(8, 2.6 * len(settori)), squeeze=False)
    for ax, s in zip(axes[:, 0], settori):
        d = g[(g["settore_cat"] == s) & g["soglia_diretto"].notna()]
        if d.empty:
            continue
        soglia = d["soglia_diretto"].iloc[0]
        # Finestra 30%-170% della soglia: fuori la massa di gare piccole schiaccia la scala.
        lo, hi = 0.3 * soglia, 1.7 * soglia
        x = d["importo_base"][(d["importo_base"] >= lo) & (d["importo_base"] < hi)]
        ax.hist(x, bins=np.arange(lo, hi + 1, 0.025 * soglia), color=BLU, edgecolor="white", linewidth=0.8)
        ax.axvline(soglia, color=TESTO, linestyle="--", linewidth=1.2)
        ax.text(soglia, ax.get_ylim()[1] * 0.95, f"  direct-award threshold {_euro(soglia)}",
                va="top", fontsize=9, color=TESTO)
        ax.set_title(SECTOR_EN.get(s, s), fontsize=11)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_euro))
        ax.set_ylabel("Tenders")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Tender base amount around the threshold (bins of 2.5% of the threshold)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_bunching_soglie.png")
    plt.close(fig)


def fig_procedure(g: pd.DataFrame) -> None:
    c = g["procedura"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(c) + 1))
    tot = c.sum()
    _barre_orizzontali(ax, [PROC_EN.get(i, i) for i in c.index], c.values, lambda v: f"{v:,.0f} ({v / tot:.0%})")
    ax.set_title("Tenders by procedure type")
    ax.set_xlabel("Tenders")
    fig.savefig(FIGURES / "02_procedure.png")
    plt.close(fig)


def prevalenza_flag(g: pd.DataFrame, nel_indice: list[str]) -> pd.DataFrame:
    r = pd.DataFrame({
        "flag": FLAG,
        "description": [FLAG_EN[f] + ("" if f in nel_indice else " (not in index)") for f in FLAG],
        "evaluable_tenders": [int(g[f].notna().sum()) for f in FLAG],
        "share_flagged": [g[f].mean() for f in FLAG],
    })
    return r.sort_values("share_flagged", ascending=False)


def fig_red_flag(prev: pd.DataFrame) -> None:
    p = prev.dropna(subset=["share_flagged"])
    if p.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(p) + 1))
    _barre_orizzontali(ax, p["description"], p["share_flagged"].values, lambda v: f"{v:.0%}")
    for i, n in enumerate(p["evaluable_tenders"]):
        ax.text(0, i + 0.42, f"out of {n:,} evaluable tenders",
                fontsize=7.5, color=TESTO_2, va="center")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Share of tenders with each red flag on")
    fig.savefig(FIGURES / "03_red_flag.png")
    plt.close(fig)


def fig_ribasso(g: pd.DataFrame) -> None:
    d = g.loc[g["procedura"].isin(["aperta", "ristretta", "negoziata"]), "ribasso_pct"].dropna()
    d = d[(d >= 0) & (d <= 60)]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(d, bins=60, color=BLU, edgecolor="white", linewidth=0.8)
    ax.axvline(d.median(), color=TESTO, linestyle="--", linewidth=1.2)
    ax.text(d.median(), ax.get_ylim()[1] * 0.95, f"  median {d.median():.1f}%", va="top", fontsize=9)
    ax.set_title("Winning discount in competitive procedures")
    ax.set_xlabel("Discount (%)")
    ax.set_ylabel("Tenders")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "04_ribasso.png")
    plt.close(fig)


def rischio_per_stazione(g: pd.DataFrame, min_gare: int = 10) -> pd.DataFrame:
    s = (g.dropna(subset=["indice_rischio"])
          .groupby(["cf_stazione", "nome_stazione", "tipo_ente"])
          .agg(gare=("cig", "size"), indice_medio=("indice_rischio", "mean"),
               valore_aggiudicato=("importo_aggiudicazione", "sum"))
          .reset_index())
    return s[s["gare"] >= min_gare].sort_values("indice_medio", ascending=False)


def etichette_anonime(staz: pd.DataFrame) -> list[str]:
    """Etichette per gli output pubblici: posizione in classifica e tipo di ente, mai il nome."""
    return [f"#{i} · {BODY_EN.get(t, t)}" for i, t in enumerate(staz["tipo_ente"], start=1)]


def fig_stazioni(staz: pd.DataFrame, min_gare: int = 10, top: int = 15) -> None:
    s = staz.head(top)
    if s.empty:
        return
    nomi = etichette_anonime(s)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.2))
    _barre_orizzontali(ax, nomi, s["indice_medio"].values, lambda v: f"{v:.2f}")
    for i, n in enumerate(s["gare"]):
        ax.text(0.005, i, f"n={n}", fontsize=7.5, color="white", va="center")
    ax.set_title(f"Contracting bodies with the highest mean risk index (≥ {min_gare} tenders)")
    ax.set_xlabel("Mean risk index (0–1)")
    fig.savefig(FIGURES / "05_stazioni_rischio.png")
    plt.close(fig)


# ---------------------------------------------------------------- report
def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    righe = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        celle = [fmt[c](r[c]) if c in fmt and pd.notna(r[c]) else ("" if pd.isna(r[c]) else str(r[c]))
                 for c in df.columns]
        righe.append("| " + " | ".join(celle) + " |")
    return "\n".join(righe)


def qualita_dati(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    righe = []
    for nome, df in t.items():
        for c in df.columns:
            righe.append({"tabella": nome, "colonna": c, "righe": len(df),
                          "mancanti": df[c].isna().mean() if len(df) else 1.0})
    return pd.DataFrame(righe)


def fig_validazione(v: dict) -> None:
    pc = v["per_classe"].dropna(subset=["quota"])
    if pc.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = range(len(pc))
    err = [(pc["quota"] - pc["ic95_basso"]).clip(lower=0), (pc["ic95_alto"] - pc["quota"]).clip(lower=0)]
    ax.bar(x, pc["quota"], color=BLU, width=0.55)
    ax.errorbar(x, pc["quota"], yerr=err, fmt="none", ecolor=TESTO, capsize=4, linewidth=1)
    ax.set_xticks(list(x), [CLASS_EN.get(c, c) for c in pc["classe_indice"]])
    for i, r in enumerate(pc.itertuples()):
        ax.text(i, r.ic95_alto, f"{r.quota:.1%}\n{r.con_esito_problematico}/{_n(r.gare)}",
                ha="center", va="bottom", fontsize=8.5)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(pc["ic95_alto"].max() * 1.35, 0.01))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Risk index (without the variant flag)")
    ax.set_ylabel("Tenders with a problematic outcome")
    ax.set_title("Validation: problematic outcomes by risk class (95% CI)")
    fig.savefig(FIGURES / "06_validazione.png")
    plt.close(fig)


def fig_grafo(gr: dict) -> None:
    c = gr["imprese"]["n_stazioni"].clip(upper=5).value_counts().sort_index()
    etichette = [str(i) if i < 5 else "5+" for i in c.index]
    fig, ax = plt.subplots(figsize=(7, 3))
    tot = c.sum()
    ax.bar(etichette, c.values, color=BLU, width=0.6)
    for i, v in enumerate(c.values):
        ax.text(i, v, f"{v / tot:.0%}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Number of contracting bodies the company won from")
    ax.set_ylabel("Companies")
    ax.set_title("How many contracting bodies each winning company works for")
    fig.savefig(FIGURES / "07_imprese_per_stazioni.png")
    plt.close(fig)


def rischio_per_ente(g: pd.DataFrame) -> pd.DataFrame:
    d = g.dropna(subset=["indice_rischio"])
    r = (d.groupby("tipo_ente")
          .agg(gare=("cig", "size"), stazioni=("cf_stazione", "nunique"),
               indice_medio=("indice_rischio", "mean"),
               quota_con_flag=("indice_rischio", lambda s: (s > 0).mean()))
          .reset_index())
    return r[r["gare"] >= 20].sort_values("indice_medio", ascending=False)


def fig_enti(ente: pd.DataFrame) -> None:
    if ente.empty:
        return
    ente = ente.sort_values("quota_con_flag", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ente) + 1.2))
    _barre_orizzontali(ax, [BODY_EN.get(e, e) for e in ente["tipo_ente"]], ente["quota_con_flag"].values,
                       lambda v: f"{v:.0%}")
    for i, n in enumerate(ente["gare"]):
        ax.text(0.003, i, f"n={n:,}", fontsize=7.5, color="white", va="center")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Tenders with at least one red flag, by type of contracting body")
    ax.set_xlabel("Share of tenders (types with ≥ 20 tenders)")
    fig.savefig(FIGURES / "09_rischio_tipo_ente.png")
    plt.close(fig)


def fig_anomalie(g: pd.DataFrame) -> None:
    d = g.dropna(subset=["anomalia_score", "indice_rischio"])
    if d.empty:
        return
    classi = pd.cut(d["indice_rischio"], [-0.01, 0, 0.25, 0.5, 1], labels=["0", "0–0.25", "0.25–0.5", "> 0.5"])
    q = d.groupby(classi, observed=True)["anomalia"].apply(lambda s: (s == True).mean())  # noqa: E712
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(q.index.astype(str), q.values, color=BLU, width=0.55)
    for i, v in enumerate(q.values):
        ax.text(i, v, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Risk index (red flags)")
    ax.set_ylabel("Share anomalous (model)")
    ax.set_title("Red flags vs Isolation Forest: how much they overlap")
    fig.savefig(FIGURES / "08_anomalie_vs_indice.png")
    plt.close(fig)


def report(g: pd.DataFrame, t: dict[str, pd.DataFrame], cfg: Config, dati_sintetici: bool,
           modello: dict | None = None, grafo: dict | None = None, valid: dict | None = None) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    _stile()
    nel_indice = flag_indice(cfg)
    prev = prevalenza_flag(g, nel_indice)
    bunch = test_bunching(g, cfg.soglie["finestra_bunching"])
    staz = rischio_per_stazione(g)
    fig_bunching(g, cfg)
    fig_procedure(g)
    fig_red_flag(prev)
    fig_ribasso(g)
    fig_stazioni(staz)

    q = qualita_dati(t)
    q = q[q["mancanti"] > 0.05].sort_values("mancanti", ascending=False)
    pct = lambda v: f"{v:.1%}"  # noqa: E731
    eur = lambda v: f"€{v:,.0f}"  # noqa: E731
    dec = lambda v: f"{v:.2f}"  # noqa: E731

    avviso = ("> ⚠️ **Report generated on SYNTHETIC DATA** (scripts/make_sample_data.py): "
              "it only tests the pipeline. No number here describes real contracts.\n\n"
              if dati_sintetici else "")
    agg = g["aggiudicata"]
    per_anno = ", ".join(f"{int(a)}: {_n(n)}" for a, n in g["anno"].value_counts().sort_index().items())
    comp = g["aggiudicata"] & g["procedura"].isin(["aperta", "ristretta", "negoziata"])
    fonti = g.loc[comp, "fonte_offerenti"].value_counts(normalize=True)
    fonti_txt = ", ".join(f"{SOURCE_EN.get(k, k)} {pct(v)}" for k, v in fonti.items())
    mancano_off = g.loc[comp, "n_offerenti"].isna().mean()
    ente = rischio_per_ente(g)
    fig_enti(ente)
    urg = g["urgenza"].astype("boolean")

    q = q.rename(columns={"tabella": "table", "colonna": "column", "righe": "rows", "mancanti": "missing"})
    bunch = bunch.assign(settore=bunch["settore"].map(SECTOR_EN)).rename(columns={
        "settore": "sector", "soglia": "threshold", "gare_sotto": "just_below", "gare_sopra": "just_above",
        "rapporto_sotto_sopra": "ratio_below_above"})
    staz_md = staz.head(15).drop(columns=["cf_stazione", "nome_stazione", "tipo_ente"])
    staz_md.insert(0, "contracting_body", etichette_anonime(staz.head(15)))
    staz_md = staz_md.rename(columns={
        "gare": "tenders", "indice_medio": "mean_index",
        "valore_aggiudicato": "awarded_value"})
    ente_md = ente.assign(tipo_ente=ente["tipo_ente"].map(BODY_EN)).rename(columns={
        "tipo_ente": "body_type", "gare": "tenders", "stazioni": "bodies", "indice_medio": "mean_index",
        "quota_con_flag": "share_with_a_flag"})
    regione = cfg.regione.title()
    testo = f"""# Analysis — {'PNRR ' if cfg.solo_pnrr else ''}public contracts, {'Lombardy' if regione == 'Lombardia' else regione}

{avviso}Generated on {date.today():%Y-%m-%d}. Years: {', '.join(map(str, cfg.anni))}.

## Data
- Tenders (CIG) selected: **{_n(len(g))}** ({per_anno})
- Awarded tenders: **{_n(int(agg.sum()))}** ({agg.mean():.0%})
- Base value: **{eur(g['importo_base'].sum())}**
- Contracting bodies: **{_n(g['cf_stazione'].nunique())}** · Winning companies: **{_n(g['cf_impresa'].nunique())}**
- Special-sector tenders: **{_n(int(g['settore_speciale'].sum()))}**{' (excluded from thresholds, index and rankings)' if cfg.escludi_settori_speciali else ''}
- Tenders flagged as urgent: **{urg.mean():.0%}** (urgent procedures legitimately have shorter deadlines)
- Number of bids in awarded competitive procedures: missing in **{pct(mancano_off)}** of cases.
  Source: {fonti_txt}. When the figure declared to ANAC is missing, bids are counted from the
  participants list (a consortium counts as a single bid).
- Contracts already completed (completion date known): **{_n(int(g['contratto_concluso'].sum()))}**
- Implausible amounts set to missing (data-entry errors, e.g. direct awards above
  {eur(cfg.qualita['importo_max_diretto'])}): **{_n(int(g['importo_sospetto'].sum()))}**

### Columns with more than 5% missing values (raw tables, before filling)
{_md(q, {'missing': pct}) if len(q) else 'None.'}

## Procedure types
![procedures](figures/02_procedure.png)

## Bunching below the direct-award thresholds
Tenders with an amount in the {cfg.soglie['finestra_bunching']:.0%} just below the threshold versus the {cfg.soglie['finestra_bunching']:.0%} just above (ordinary sectors only).
A ratio well above 1 suggests amounts "adjusted" or split to avoid a tender; part of it may be legitimate
(bodies setting the amount at the maximum allowed for a direct award).

{_md(bunch, {'threshold': eur, 'ratio_below_above': dec})}

![bunching](figures/01_bunching_soglie.png)

## Red flags
Flags in the index: {', '.join(FLAG_EN[f] for f in nel_indice)}.

{_md(prev, {'share_flagged': pct})}

![red flags](figures/03_red_flag.png)

![discount](figures/04_ribasso.png)

## Contracting bodies with the highest mean risk index
The index is the mean of the evaluable red flags of each tender (0 = no flag, 1 = all flags). It is a **risk
indicator**, not evidence of wrongdoing: read it in context (size of the body, sector, PNRR urgency).

{_md(staz_md, {'mean_index': dec, 'awarded_value': eur})}

![bodies](figures/05_stazioni_rischio.png)

## Risk by type of contracting body
The body type is derived from the name and the legal form in the ANAC registry. Comparing bodies of the same
type is fairer than putting them all in one ranking.

{_md(ente_md, {'mean_index': dec, 'share_with_a_flag': pct})}

![body type](figures/09_rischio_tipo_ente.png)
"""
    if modello:
        fig_anomalie(g)
        mot = (modello["motivi"].rename(index=FEATURE_EN)
               .rename_axis("feature").reset_index(name="anomalous_tenders"))
        testo += f"""
## Unsupervised model (Isolation Forest)
Trained on {_n(modello['gare_modello'])} awarded tenders; flags the {_n(modello['anomalie'])} most isolated ones as anomalous
({cfg.modello['contaminazione']:.0%}). Variants are not among the features, because they are used for validation.

- Spearman correlation between anomaly score and risk index: **{dec(modello['spearman'])}**
- Tenders with at least one red flag: **{modello['flag_tra_anomale']:.0%}** among the anomalous vs **{modello['flag_tra_normali']:.0%}** among the others

A moderate correlation is the expected result: the two methods partly look at different things
(the model also finds tenders that are "odd" for their size or timing, not only for red flags).

Features that most often make a tender anomalous (among its top two):

{_md(mot)}

![anomalies](figures/08_anomalie_vs_indice.png)
"""
    if grafo:
        fig_grafo(grafo)
        st = grafo["stazioni_5"]
        testo += f"""
## Network of contracting bodies and companies
- Nodes: **{_n(grafo['nodi_stazioni'])}** bodies and **{_n(grafo['nodi_imprese'])}** companies, **{_n(grafo['archi'])}** relationships (edges)
- Connected components: **{_n(grafo['componenti'])}**; the largest has **{_n(grafo['componente_maggiore'])}** nodes
- Companies that won from **a single** body: **{grafo['quota_imprese_una_stazione']:.0%}**
- Bodies with at least 5 awards: **{_n(len(st))}**, median winner HHI **{dec(st['hhi'].median()) if len(st) else '–'}**
  (1 = one winner takes everything; close to 0 = value spread over many companies)
- **Exclusive pairs** (≥ 3 awards, the company gets ≥ 80% of its awards from that body and ≥ 50% of the
  body's value): **{_n(len(grafo['coppie']))}**. The list with names is in `data/processed/grafo_coppie_esclusive.csv`
  and is not published in the report.

Many companies working for a single body is normal at local level (small works, local firms):
what matters are the pairs where the dependence is **mutual and repeated**.

![companies per body](figures/07_imprese_per_stazioni.png)
"""
    if valid:
        fig_validazione(valid)
        pc = valid["per_classe"].assign(classe_indice=lambda d: d["classe_indice"].map(CLASS_EN)).rename(columns={
            "classe_indice": "index_class", "gare": "tenders", "con_esito_problematico": "with_problem",
            "quota": "share", "ic95_basso": "ci95_low", "ic95_alto": "ci95_high", "con_variante": "with_variant"})
        esiti = valid["esiti"].assign(esito=lambda d: d["esito"].map(OUTCOME_EN)).rename(columns={
            "esito": "outcome", "gare": "tenders", "eventi": "events", "quota_indice_alto": "share_high_index",
            "quota_indice_basso": "share_low_index"})
        testo += f"""
## Indirect validation
Outcomes observed after the award: variant for an unforeseen reason, completion later than planned
(+{cfg.esecuzione['tolleranza_ritardo_pct']:.0%}, at least {cfg.esecuzione['tolleranza_ritardo_giorni']} days), early termination, failed inspection or contractor claims.
"Problematic outcome" = at least one of these. Events: **{valid['eventi_totali']}** out of {_n(valid['gare'])} awarded tenders;
contracts already completed: {_n(valid['contratti_conclusi'])}. Many contracts are still running, so the estimate is uncertain.

{_md(pc, {'share': pct, 'ci95_low': pct, 'ci95_high': pct})}

Index > 0.25 vs ≤ 0.25, for each outcome:

{_md(esiti, {'share_high_index': pct, 'share_low_index': pct, 'odds_ratio': dec, 'p_fisher': dec})}

![validation](figures/06_validazione.png)
"""
        if valid.get("anomalie") is not None:
            an = valid["anomalie"].assign(gruppo=lambda d: d["gruppo"].map(
                {"anomale": "anomalous", "non anomale": "not anomalous"})).rename(columns={
                "gruppo": "group", "gare": "tenders", "con_esito_problematico": "with_problem", "quota": "share",
                "ic95_basso": "ci95_low", "ic95_alto": "ci95_high"})
            testo += "\nSame comparison for the model:\n\n" + _md(
                an, {"share": pct, "ci95_low": pct, "ci95_high": pct}) + "\n"
    testo += """
## Manual review
`reports/campione_verifica.csv` lists the tenders to check against the tender documents, in random order and
without scores (high-risk tenders, model anomalies and a low-risk control group).
Fill in `giudizio` (ok / dubbio / anomalo = fine / doubtful / anomalous) and `note`, then run
`python -m appalti.pipeline verifica`.
"""
    (REPORTS / "report_eda.md").write_text(testo, encoding="utf-8")
    return testo

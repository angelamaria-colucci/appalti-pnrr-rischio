"""Tabella a livello di gara e red flag di rischio.

Ogni red flag è 1/0, oppure NaN quando non è calcolabile o non ha senso per quella gara
(es. "offerta unica" non si applica a un affidamento diretto). L'indice di rischio è la
media dei flag valutabili, sul modello del Corruption Risk Index di Fazekas et al.

Sono INDICATORI di rischio, non prove: un flag acceso non dice che una gara sia irregolare.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

FLAG = [
    "rf_procedura_non_competitiva",
    "rf_offerta_unica",
    "rf_tempi_brevi",
    "rf_sotto_soglia",
    "rf_ribasso_basso",
    "rf_concentrazione",
    "rf_variante_non_prevista",
    "rf_frazionamento",
]

CPV_GENERICO = "9999999"   # codice segnaposto "non specificato"


def categoria_procedura(tipo: pd.Series) -> pd.Series:
    t = tipo.astype("string").str.upper().fillna("")
    return pd.Series(
        np.select(
            # L'ordine conta: "affidamento diretto in adesione ad accordo quadro" e "in house"
            # vanno riconosciuti prima del generico "affidamento diretto".
            [t.str.contains("ACCORDO QUADRO") | t.str.contains("CONVENZIONE"),
             t.str.contains("IN HOUSE"),
             t.str.contains("AFFIDAMENTO DIRETTO"), t.str.contains("NEGOZIATA"),
             t.str.contains("APERTA"), t.str.contains("RISTRETTA")],
            ["accordo_quadro", "in_house", "diretto", "negoziata", "aperta", "ristretta"],
            default="altro"),
        index=tipo.index)


def categoria_settore(settore: pd.Series) -> pd.Series:
    s = settore.astype("string").str.upper().fillna("")
    return pd.Series(
        np.select([s.str.startswith("LAV"), s.str.startswith("SERV"), s.str.startswith("FORN")],
                  ["lavori", "servizi", "forniture"], default="altro"),
        index=settore.index)


def soglia_diretto(settore_cat: pd.Series, speciale: pd.Series, cfg: Config) -> pd.Series:
    """Soglia di affidamento diretto (settori ordinari). NaN per i settori speciali se esclusi."""
    soglie = {"lavori": cfg.soglie["affidamento_diretto_lavori"],
              "servizi": cfg.soglie["affidamento_diretto_servizi_forniture"],
              "forniture": cfg.soglie["affidamento_diretto_servizi_forniture"]}
    s = settore_cat.map(soglie).astype(float)
    return s.mask(speciale) if cfg.escludi_settori_speciali else s


def flag_indice(cfg: Config) -> list[str]:
    return [f for f in FLAG if f not in cfg.indice["flag_esclusi"]]


# ---------------------------------------------------------------- tabella per gara
def _ultima_aggiudicazione(agg: pd.DataFrame) -> pd.DataFrame:
    if agg.empty:
        return agg
    return (agg.sort_values("data_aggiudicazione", na_position="first")
               .drop_duplicates("cig", keep="last"))


def _vincitore(aggiudicatari: pd.DataFrame) -> pd.DataFrame:
    """Un'impresa per gara: la mandataria se c'è un raggruppamento, altrimenti la prima."""
    if aggiudicatari.empty:
        return pd.DataFrame(columns=["cig", "cf_impresa", "nome_impresa", "n_imprese_aggiudicatarie"])
    a = aggiudicatari.copy()
    ruolo = a.get("ruolo", pd.Series("", index=a.index)).astype("string").str.upper().fillna("")
    a["_priorita"] = np.where(ruolo.str.contains("MANDATARIA"), 0, 1)
    n = a.groupby("cig")["cf_impresa"].nunique().rename("n_imprese_aggiudicatarie")
    v = a.sort_values(["cig", "_priorita"]).drop_duplicates("cig")[["cig", "cf_impresa", "nome_impresa"]]
    return v.merge(n, on="cig", how="left")


def _varianti(varianti: pd.DataFrame, codici_esclusi: list[int]) -> pd.DataFrame:
    """Numero di varianti per gara e quante hanno un motivo 'non previsto'."""
    if varianti.empty:
        return pd.DataFrame(columns=["cig", "n_varianti", "n_varianti_non_previste"])
    v = varianti.assign(non_prevista=varianti["cod_motivo_variante"].notna()
                        & ~varianti["cod_motivo_variante"].isin(codici_esclusi))
    return (v.groupby("cig")
            .agg(n_varianti=("cig", "size"), n_varianti_non_previste=("non_prevista", "sum"))
            .reset_index())


# Ruoli di chi partecipa DENTRO un raggruppamento o consorzio: non è un'offerta a sé.
RUOLI_MEMBRO = ("MANDANTE", "ASSOCIATA", "AUSILIARIA", "CONSORZIAT", "COOPTATA")


def _partecipanti(partecipanti: pd.DataFrame) -> pd.DataFrame:
    """Numero di offerte per gara ricavato dall'elenco dei partecipanti.

    Un raggruppamento (mandataria + mandanti) o un consorzio con le sue consorziate conta come
    UNA offerta: si contano i codici fiscali distinti dei soggetti "capofila".
    """
    if partecipanti.empty:
        return pd.DataFrame(columns=["cig", "n_partecipanti"])
    p = partecipanti.copy()
    # Negli accordi quadro l'elenco include anche la stazione appaltante: non è un offerente.
    if "tipo_soggetto" in p:
        p = p[~p["tipo_soggetto"].astype("string").str.upper().eq("STAZIONE APPALTANTE")]
    ruolo = p["ruolo"].astype("string").str.upper().fillna("")
    p["capofila"] = ~ruolo.str.contains("|".join(RUOLI_MEMBRO))
    capofila = p[p["capofila"]].groupby("cig")["cf_partecipante"].nunique()
    tutti = p.groupby("cig")["cf_partecipante"].nunique()
    # Se una gara ha solo membri di raggruppamento (dato incompleto) conta almeno un'offerta.
    n = capofila.reindex(tutti.index).fillna(0).clip(lower=1).where(tutti > 0)
    return n.rename("n_partecipanti").reset_index()


def _esecuzione(fine: pd.DataFrame, collaudo: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Esiti dell'esecuzione del contratto: interruzione anticipata, data di fine, collaudo."""
    escluse = {m.upper() for m in cfg.esecuzione["interruzioni_escluse"]}
    parti = []
    if not fine.empty:
        f = fine.copy()
        motivo = f["motivo_interruzione"].astype("string").str.upper().str.strip()
        f["interruzione_anticipata"] = (
            (motivo.notna() & ~motivo.isin(escluse)) | f["motivo_risoluzione"].notna())
        parti.append(f.groupby("cig").agg(
            interruzione_anticipata=("interruzione_anticipata", "max"),
            motivo_interruzione=("motivo_interruzione", "last"),
            data_ultimazione=("data_ultimazione", "max")))
    if not collaudo.empty:
        c = collaudo.copy()
        c["collaudo_negativo"] = c["esito_collaudo"].astype("string").str.upper().eq("NEGATIVO")
        c["riserve_positive"] = c["riserve"].fillna(0) > 0
        parti.append(c.groupby("cig").agg(
            collaudo_negativo=("collaudo_negativo", "max"),
            riserve_impresa=("riserve_positive", "max"),
            data_collaudo=("data_collaudo", "max")))
    if not parti:
        return pd.DataFrame(columns=["cig"])
    out = parti[0]
    for altra in parti[1:]:
        out = out.join(altra, how="outer")
    return out.reset_index()


def tipo_ente(nome: pd.Series, natura: pd.Series) -> pd.Series:
    """Categoria della stazione appaltante, dal nome e dalla natura giuridica ANAC."""
    n = nome.astype("string").str.upper().fillna("")
    nat = natura.astype("string").str.upper().fillna("")
    regole = [
        ("università", r"UNIVERSIT|POLITECNICO"),
        ("sanità", r"\bASST\b|\bATS\b|AGENZIA DI TUTELA DELLA SALUTE|AZIENDA SOCIO|OSPEDAL|IRCCS|"
                   r"\bAREU\b|SANITARI"),
        ("edilizia popolare", r"\bALER\b|EDILIZIA RESIDENZIALE"),
        ("comune", r"^COMUNE|\bCOMUNE DI\b|^CITT[AÀ]'? DI|AMMINISTRAZIONE COMUNALE|"
                   r"UNIONE (?:DEI |DI )?COMUNI|COMUNIT[AÀ]'? MONTANA"),
        ("regione/provincia", r"^REGIONE|PROVINCIA|PROVINCIALE|CITT[AÀ]'? METROPOLITANA"),
        ("scuola", r"ISTITUTO COMPRENSIVO|ISTITUTO (?:DI ISTRUZIONE|TECNICO|PROFESSIONALE|STATALE)|"
                   r"\bLICEO\b|SCUOLA|DIREZIONE DIDATTICA|CIRCOLO DIDATTICO|\bCPIA\b|CONVITTO"),
    ]
    condizioni = [n.str.contains(r) for _, r in regole] + [nat.str.contains("SOCIETA")]
    etichette = [e for e, _ in regole] + ["società pubblica"]
    return pd.Series(np.select(condizioni, etichette,
                               default="altro ente"), index=nome.index)


COLONNE_AGGIUDICAZIONE = ["data_aggiudicazione", "importo_aggiudicazione", "ribasso_pct",
                          "n_offerenti", "criterio", "cf_impresa", "nome_impresa",
                          "n_imprese_aggiudicatarie"]


def tabella_gare(t: dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    g = t["cig"].copy()
    g = g.merge(_ultima_aggiudicazione(t["aggiudicazioni"]).drop(columns=["id_aggiudicazione"], errors="ignore"),
                on="cig", how="left")
    g = g.merge(_vincitore(t["aggiudicatari"]), on="cig", how="left")
    g = g.merge(_varianti(t["varianti"], cfg.red_flag["codici_variante_esclusi"]), on="cig", how="left")
    vuota = lambda nome: t.get(nome, pd.DataFrame())  # noqa: E731
    g = g.merge(_partecipanti(vuota("partecipanti")), on="cig", how="left")
    g = g.merge(_esecuzione(vuota("fine_contratto"), vuota("collaudo"), cfg), on="cig", how="left")
    sa = vuota("stazioni_appaltanti")
    if not sa.empty:
        g["cf_stazione"] = g["cf_stazione"].astype("string").str.strip()
        g = g.merge(sa, on="cf_stazione", how="left")
    if "natura_giuridica" not in g:
        g["natura_giuridica"] = pd.NA
    g["tipo_ente"] = tipo_ente(g["nome_stazione"], g["natura_giuridica"])
    if "anno" not in g:
        g["anno"] = g["data_pubblicazione"].dt.year

    g["procedura"] = categoria_procedura(g["tipo_procedura"])
    # Un contratto con cig_accordo_quadro deriva da un accordo quadro già messo a gara,
    # anche se il tipo di procedura dichiarato è "affidamento diretto".
    if "cig_accordo_quadro" in g:
        deriva = g["cig_accordo_quadro"].astype("string").str.strip().fillna("").ne("")
        g.loc[deriva & g["procedura"].isin(["diretto", "altro"]), "procedura"] = "accordo_quadro"

    # Importi implausibili (errori di compilazione): a mancante, ma restano segnalati.
    q = cfg.qualita
    g["importo_sospetto"] = (g["importo_base"] > q["importo_max_assoluto"]) | (
        (g["procedura"] == "diretto") & (g["importo_base"] > q["importo_max_diretto"]))
    g.loc[g["importo_sospetto"], ["importo_base", "importo_aggiudicazione"]] = np.nan
    g["settore_cat"] = categoria_settore(g["settore"])
    tipo = g.get("tipo_settore", pd.Series("", index=g.index)).astype("string").str.upper()
    g["settore_speciale"] = tipo.str.contains("SPECIAL", na=False)
    if "urgenza" not in g:
        g["urgenza"] = pd.NA
    g["soglia_diretto"] = soglia_diretto(g["settore_cat"], g["settore_speciale"], cfg)

    # Offerenti: numero dichiarato ad ANAC; se manca, offerte ammesse; se manca ancora,
    # conteggio dall'elenco dei partecipanti. La fonte resta tracciata.
    g["fonte_offerenti"] = np.where(g["n_offerenti"].notna(), "dichiarato", None)
    if "n_offerte_ammesse" in g:
        nuovi = g["n_offerenti"].isna() & g["n_offerte_ammesse"].notna()
        g.loc[nuovi, "fonte_offerenti"] = "offerte ammesse"
        g["n_offerenti"] = g["n_offerenti"].fillna(g["n_offerte_ammesse"])
    if "n_partecipanti" in g:
        nuovi = g["n_offerenti"].isna() & g["n_partecipanti"].notna()
        g.loc[nuovi, "fonte_offerenti"] = "elenco partecipanti"
        g["n_offerenti"] = g["n_offerenti"].fillna(g["n_partecipanti"])
    # Ribassi fuori da 0-100% sono errori di compilazione.
    g["ribasso_pct"] = g["ribasso_pct"].where(g["ribasso_pct"].between(0, 100))

    # "Aggiudicata" solo con esito AGGIUDICATA e importo positivo: gare in corso, deserte o
    # revocate non devono pesare su ribassi, concentrazione e varianti.
    esito = g.get("esito", pd.Series("AGGIUDICATA", index=g.index)).astype("string").str.upper()
    g["aggiudicata"] = esito.str.startswith("AGGIUDICATA", na=False) & (g["importo_aggiudicazione"] > 0)
    cols = [c for c in COLONNE_AGGIUDICAZIONE if c in g]
    g[cols] = g[cols].where(g["aggiudicata"], axis=0)

    g["giorni_offerta"] = (g["data_scadenza_offerta"] - g["data_pubblicazione"]).dt.days
    g["n_varianti"] = g["n_varianti"].fillna(0)
    g["n_varianti_non_previste"] = g["n_varianti_non_previste"].fillna(0)
    return _esiti(g, cfg)


def _esiti(g: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Esiti problematici osservabili dopo l'aggiudicazione (servono solo alla validazione)."""
    for c in ("interruzione_anticipata", "collaudo_negativo", "riserve_impresa"):
        g[c] = g[c].astype("boolean").fillna(False).astype(bool) if c in g else False
    for c in ("data_ultimazione", "durata_prevista"):
        if c not in g:
            g[c] = pd.NaT if c.startswith("data") else np.nan
    e = cfg.esecuzione
    durata = g["durata_prevista"].where(g["durata_prevista"].between(1, 3650))
    # Stessa unità per le due date: alcune date ANAC sono fuori scala (es. anno 4835).
    fine = pd.to_datetime(g["data_ultimazione"]).astype("datetime64[us]")
    inizio = pd.to_datetime(g["data_aggiudicazione"]).astype("datetime64[us]")
    effettiva = (fine - inizio).dt.days
    g["giorni_ritardo"] = (effettiva - durata).where(effettiva >= 0)
    tolleranza = np.maximum(durata * e["tolleranza_ritardo_pct"], e["tolleranza_ritardo_giorni"])
    g["ritardo"] = (g["giorni_ritardo"] > tolleranza).where(g["giorni_ritardo"].notna())
    g["contratto_concluso"] = g["data_ultimazione"].notna()
    g["esito_problematico"] = (
        (g["n_varianti_non_previste"] > 0) | g["interruzione_anticipata"]
        | g["ritardo"].astype("boolean").fillna(False).astype(bool)
        | g["collaudo_negativo"] | g["riserve_impresa"])
    blank = ~g["aggiudicata"]
    g.loc[blank, ["esito_problematico", "interruzione_anticipata", "collaudo_negativo",
                  "riserve_impresa", "contratto_concluso"]] = False
    g.loc[blank, ["ritardo", "giorni_ritardo"]] = np.nan
    return g


# ---------------------------------------------------------------- red flag
def _flag(condizione: pd.Series, valutabile: pd.Series) -> pd.Series:
    return condizione.astype(float).where(valutabile)


def _quota_vincitore(g: pd.DataFrame, min_gare: int) -> pd.Series:
    """Quota del valore aggiudicato da una stazione appaltante vinta da quell'impresa."""
    ok = g["aggiudicata"] & g["cf_impresa"].notna() & g["cf_stazione"].notna()
    d = g.loc[ok, ["cf_stazione", "cf_impresa", "importo_aggiudicazione"]]
    tot = d.groupby("cf_stazione")["importo_aggiudicazione"].transform("sum")
    n = d.groupby("cf_stazione")["importo_aggiudicazione"].transform("size")
    per_coppia = d.groupby(["cf_stazione", "cf_impresa"])["importo_aggiudicazione"].transform("sum")
    quota = (per_coppia / tot).where((n >= min_gare) & (tot > 0))
    return quota.reindex(g.index)


# ---------------------------------------------------------------- frazionamento
def diretta_di_fatto(g: pd.DataFrame) -> pd.Series:
    """Procedure negoziate con un solo offerente: nella pratica sono affidamenti diretti."""
    return (g["procedura"] == "negoziata") & (g["n_offerenti"] == 1)


def candidati_frazionamento(g: pd.DataFrame) -> pd.DataFrame:
    """Affidamenti (diretti o diretti di fatto) su cui si può cercare il frazionamento.

    Esclusi i CPV segnaposto ("99999999"): raggrupparli unirebbe acquisti che non c'entrano.
    """
    m = ((g["procedura"].eq("diretto") | diretta_di_fatto(g)) & g["aggiudicata"]
         & g["cf_impresa"].notna() & g["soglia_diretto"].notna() & g["importo_base"].notna()
         & g["cpv"].notna() & ~g["cpv"].astype(str).str.startswith(CPV_GENERICO))
    d = g[m].copy()
    d["cpv_gruppo"] = d["cpv"].astype(str).str[:3]
    return d.sort_values("data_pubblicazione")


def trova_frazionamenti(d: pd.DataFrame, finestra_giorni: int) -> list[list]:
    """Gruppi di affidamenti dello stesso ente alla stessa impresa, stesso gruppo CPV e settore,
    ciascuno entro `finestra_giorni` dal precedente, sotto soglia uno per uno ma sopra soglia in totale.
    Restituisce liste di indici di `d`."""
    gruppi = []
    for _, grp in d.groupby(["cf_stazione", "cf_impresa", "cpv_gruppo", "settore_cat"], sort=False):
        if len(grp) < 2:
            continue
        serie = (grp["data_pubblicazione"].diff().dt.days > finestra_giorni).cumsum()
        for _, sub in grp.groupby(serie):
            if len(sub) >= 2 and sub["importo_base"].sum() > sub["soglia_diretto"].iloc[0]:
                gruppi.append(sub.index.tolist())
    return gruppi


def aggiungi_red_flag(g: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rf = cfg.red_flag
    w = cfg.soglie["finestra_bunching"]
    competitiva = g["procedura"].isin(["aperta", "ristretta", "negoziata"])

    # Accordi quadro (gara già fatta a monte) e in house (regime proprio) non si valutano.
    g["rf_procedura_non_competitiva"] = _flag(
        g["procedura"].isin(["diretto", "negoziata"]),
        ~g["procedura"].isin(["altro", "accordo_quadro", "in_house"]))
    g["rf_offerta_unica"] = _flag(
        g["n_offerenti"] == 1, competitiva & g["n_offerenti"].notna())
    g["rf_tempi_brevi"] = _flag(
        g["giorni_offerta"] < rf["giorni_minimi_offerta"],
        g["procedura"].isin(["aperta", "ristretta"]) & g["giorni_offerta"].notna())
    g["rf_sotto_soglia"] = _flag(
        (g["importo_base"] >= g["soglia_diretto"] * (1 - w)) & (g["importo_base"] < g["soglia_diretto"]),
        g["soglia_diretto"].notna() & g["importo_base"].notna())
    # Con un solo offerente un ribasso minimo è la conseguenza dell'offerta unica, non un segnale in
    # più: il ribasso si valuta solo se c'è stata concorrenza (o il numero di offerte non è noto).
    g["rf_ribasso_basso"] = _flag(
        g["ribasso_pct"] < rf["ribasso_basso_pct"],
        competitiva & g["ribasso_pct"].notna() & (g["n_offerenti"] != 1))
    g["quota_vincitore_stazione"] = _quota_vincitore(g, rf["min_gare_concentrazione"])
    g["rf_concentrazione"] = _flag(
        g["quota_vincitore_stazione"] > rf["quota_concentrazione"], g["quota_vincitore_stazione"].notna())
    g["rf_variante_non_prevista"] = _flag(g["n_varianti_non_previste"] > 0, g["aggiudicata"])

    candidati = candidati_frazionamento(g)
    gruppi = trova_frazionamenti(candidati, rf["finestra_frazionamento_giorni"])
    nei_gruppi = g.index.isin([i for gr in gruppi for i in gr])
    g["gruppo_frazionamento"] = pd.Series(pd.NA, index=g.index, dtype="Int64")
    for n, gr in enumerate(gruppi, start=1):
        g.loc[gr, "gruppo_frazionamento"] = n
    g["rf_frazionamento"] = _flag(pd.Series(nei_gruppi, index=g.index), g.index.isin(candidati.index))

    nel_indice = flag_indice(cfg)
    minimo = cfg.indice["min_flag_valutati"]
    g["n_flag_valutati"] = g[nel_indice].notna().sum(axis=1)
    g["n_flag_accesi"] = g[nel_indice].sum(axis=1, min_count=1)
    # Indice solo se abbastanza flag sono valutabili, altrimenti è troppo rumoroso.
    g["indice_rischio"] = g[nel_indice].mean(axis=1).where(g["n_flag_valutati"] >= minimo)
    # Stesso indice senza il flag sulle varianti: serve alla validazione, dove le varianti
    # sono l'esito da prevedere e non possono stare anche tra i predittori.
    senza_var = [f for f in nel_indice if f != "rf_variante_non_prevista"]
    g["indice_senza_varianti"] = g[senza_var].mean(axis=1).where(
        g[senza_var].notna().sum(axis=1) >= minimo - 1)
    if cfg.escludi_settori_speciali:
        g.loc[g["settore_speciale"], ["indice_rischio", "indice_senza_varianti"]] = np.nan
    return g


def test_bunching(g: pd.DataFrame, finestra: float) -> pd.DataFrame:
    """Confronta quante gare cadono appena sotto e appena sopra la soglia di affidamento diretto.

    Senza manipolazione i due conteggi dovrebbero essere simili (la distribuzione degli
    importi è decrescente, quindi semmai sopra < sotto di poco). Un rapporto molto > 1
    è un segnale di frazionamento o di importi "aggiustati".
    """
    righe = []
    for settore, d in g[g["soglia_diretto"].notna()].groupby("settore_cat"):
        s = d["soglia_diretto"].iloc[0]
        sotto = ((d["importo_base"] >= s * (1 - finestra)) & (d["importo_base"] < s)).sum()
        sopra = ((d["importo_base"] >= s) & (d["importo_base"] < s * (1 + finestra))).sum()
        righe.append({"settore": settore, "soglia": s, "gare_sotto": int(sotto),
                      "gare_sopra": int(sopra),
                      "rapporto_sotto_sopra": sotto / sopra if sopra else np.nan})
    return pd.DataFrame(righe)

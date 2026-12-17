# Analysis — PNRR public contracts, Lombardy

Generated on 2026-12-17. Years: 2024, 2025.

## Data
- Tenders (CIG) selected: **8,427** (2024: 3,421, 2025: 5,006)
- Awarded tenders: **7,639** (91%)
- Base value: **€1,847,408,142**
- Contracting bodies: **1,177** · Winning companies: **3,228**
- Special-sector tenders: **68** (excluded from thresholds, index and rankings)
- Tenders flagged as urgent: **61%** (urgent procedures legitimately have shorter deadlines)
- Number of bids in awarded competitive procedures: missing in **4.6%** of cases.
  Source: declared 91.0%, participants list 9.0%. When the figure declared to ANAC is missing, bids are counted from the
  participants list (a consortium counts as a single bid).
- Contracts already completed (completion date known): **397**
- Implausible amounts set to missing (data-entry errors, e.g. direct awards above
  €25,000,000): **2**

### Columns with more than 5% missing values (raw tables, before filling)
| table | column | rows | missing |
|---|---|---|---|
| fine_contratto | motivo_risoluzione | 402 | 99.0% |
| fine_contratto | motivo_interruzione | 402 | 98.5% |
| fine_contratto | data_conclusione_anticipata | 402 | 98.0% |
| aggiudicazioni | criterio | 7737 | 95.0% |
| collaudo | riserve | 234 | 94.0% |
| cig | durata_prevista | 8427 | 93.8% |
| aggiudicazioni | n_offerenti | 7737 | 90.1% |
| aggiudicazioni | n_offerte_ammesse | 7737 | 90.0% |
| cig | cig_accordo_quadro | 8427 | 69.3% |
| collaudo | data_collaudo | 234 | 69.2% |
| varianti | data_variante | 88 | 28.4% |

## Procedure types
![procedures](figures/02_procedure.png)

## Bunching below the direct-award thresholds
Tenders with an amount in the 10% just below the threshold versus the 10% just above (ordinary sectors only).
A ratio well above 1 suggests amounts "adjusted" or split to avoid a tender; part of it may be legitimate
(bodies setting the amount at the maximum allowed for a direct award).

| sector | threshold | just_below | just_above | ratio_below_above |
|---|---|---|---|---|
| Supplies | €140,000 | 52 | 17 | 3.06 |
| Works | €150,000 | 72 | 15 | 4.80 |
| Services | €140,000 | 119 | 16 | 7.44 |

![bunching](figures/01_bunching_soglie.png)

## Red flags
Flags in the index: Single bid, Short bidding time, Amount just below threshold, Discount < 1%, Dominant winner at the body, Variant for an unforeseen reason, Possible contract splitting.

| flag | description | evaluable_tenders | share_flagged |
|---|---|---|---|
| rf_procedura_non_competitiva | Non-competitive procedure (not in index) | 5606 | 94.0% |
| rf_offerta_unica | Single bid | 543 | 41.4% |
| rf_ribasso_basso | Discount < 1% | 301 | 20.9% |
| rf_tempi_brevi | Short bidding time | 325 | 16.6% |
| rf_concentrazione | Dominant winner at the body | 6011 | 4.0% |
| rf_sotto_soglia | Amount just below threshold | 8357 | 2.9% |
| rf_frazionamento | Possible contract splitting | 4126 | 2.4% |
| rf_variante_non_prevista | Variant for an unforeseen reason | 7639 | 0.6% |

![red flags](figures/03_red_flag.png)

![discount](figures/04_ribasso.png)

## Contracting bodies with the highest mean risk index
The index is the mean of the evaluable red flags of each tender (0 = no flag, 1 = all flags). It is a **risk
indicator**, not evidence of wrongdoing: read it in context (size of the body, sector, PNRR urgency).

| contracting_body | tenders | mean_index | awarded_value |
|---|---|---|---|
| #1 · other body | 15 | 0.27 | €2,139,051 |
| #2 · public company | 14 | 0.23 | €5,398,093 |
| #3 · municipality | 49 | 0.22 | €1,722,808 |
| #4 · public company | 16 | 0.21 | €4,795,244 |
| #5 · public company | 13 | 0.21 | €1,580,337 |
| #6 · municipality | 10 | 0.17 | €435,451 |
| #7 · public company | 29 | 0.11 | €351,295 |
| #8 · health | 19 | 0.10 | €1,562,031 |
| #9 · other body | 31 | 0.10 | €2,177,622 |
| #10 · health | 119 | 0.08 | €43,336,638 |
| #11 · municipality | 10 | 0.07 | €2,209,122 |
| #12 · public company | 47 | 0.07 | €14,062,583 |
| #13 · health | 49 | 0.07 | €26,890,989 |
| #14 · municipality | 33 | 0.07 | €5,868,110 |
| #15 · municipality | 16 | 0.07 | €3,651,958 |

![bodies](figures/05_stazioni_rischio.png)

## Risk by type of contracting body
The body type is derived from the name and the legal form in the ANAC registry. Comparing bodies of the same
type is fairer than putting them all in one ranking.

| body_type | tenders | bodies | mean_index | share_with_a_flag |
|---|---|---|---|---|
| public company | 796 | 42 | 0.06 | 20.4% |
| other body | 329 | 60 | 0.06 | 17.9% |
| public housing | 83 | 5 | 0.05 | 13.3% |
| municipality | 3108 | 857 | 0.03 | 11.0% |
| region/province | 296 | 16 | 0.03 | 11.8% |
| health | 2618 | 35 | 0.02 | 5.2% |
| school | 70 | 29 | 0.01 | 4.3% |

![body type](figures/09_rischio_tipo_ente.png)

## Unsupervised model (Isolation Forest)
Trained on 7,579 awarded tenders; flags the 379 most isolated ones as anomalous
(5%). Variants are not among the features, because they are used for validation.

- Spearman correlation between anomaly score and risk index: **0.34**
- Tenders with at least one red flag: **45%** among the anomalous vs **8%** among the others

A moderate correlation is the expected result: the two methods partly look at different things
(the model also finds tenders that are "odd" for their size or timing, not only for red flags).

Features that most often make a tender anomalous (among its top two):

| feature | anomalous_tenders |
|---|---|
| amount vs threshold | 322 |
| winner's share of the body | 146 |
| base amount | 118 |
| unusual combination of categories | 36 |

![anomalies](figures/08_anomalie_vs_indice.png)

## Network of contracting bodies and companies
- Nodes: **1,138** bodies and **3,220** companies, **5,076** relationships (edges)
- Connected components: **233**; the largest has **3,629** nodes
- Companies that won from **a single** body: **83%**
- Bodies with at least 5 awards: **286**, median winner HHI **0.32**
  (1 = one winner takes everything; close to 0 = value spread over many companies)
- **Exclusive pairs** (≥ 3 awards, the company gets ≥ 80% of its awards from that body and ≥ 50% of the
  body's value): **9**. The list with names is in `data/processed/grafo_coppie_esclusive.csv`
  and is not published in the report.

Many companies working for a single body is normal at local level (small works, local firms):
what matters are the pairs where the dependence is **mutual and repeated**.

![companies per body](figures/07_imprese_per_stazioni.png)

## Indirect validation
Outcomes observed after the award: variant for an unforeseen reason, completion later than planned
(+20%, at least 30 days), early termination, failed inspection or contractor claims.
"Problematic outcome" = at least one of these. Events: **40** out of 7,304 awarded tenders;
contracts already completed: 362. Many contracts are still running, so the estimate is uncertain.

| index_class | tenders | with_problem | share | ci95_low | ci95_high | with_variant |
|---|---|---|---|---|---|---|
| 0 (no flag) | 6580 | 36 | 0.5% | 0.4% | 0.8% | 24 |
| 0–0.25 | 171 | 2 | 1.2% | 0.3% | 4.2% | 1 |
| 0.25–0.5 | 505 | 2 | 0.4% | 0.1% | 1.4% | 1 |
| > 0.5 | 48 | 0 | 0.0% | 0.0% | 7.4% | 0 |

Index > 0.25 vs ≤ 0.25, for each outcome:

| outcome | tenders | events | share_high_index | share_low_index | odds_ratio | p_fisher |
|---|---|---|---|---|---|---|
| Any problematic outcome | 7304 | 40 | 0.4% | 0.6% | 0.64 | 0.77 |
| Variant for an unforeseen reason | 7304 | 26 | 0.2% | 0.4% | 0.49 | 0.72 |
| Delay (completed contracts only) | 21 | 7 | 100.0% | 30.0% | inf | 0.33 |
| Early termination | 7304 | 7 | 0.0% | 0.1% | 0.00 | 1.00 |

![validation](figures/06_validazione.png)

Same comparison for the model:

| group | tenders | with_problem | share | ci95_low | ci95_high |
|---|---|---|---|---|---|
| anomalous | 347 | 3 | 0.9% | 0.3% | 2.5% |
| not anomalous | 6957 | 37 | 0.5% | 0.4% | 0.7% |

## Manual review
`reports/campione_verifica.csv` lists the tenders to check against the tender documents, in random order and
without scores (high-risk tenders, model anomalies and a low-risk control group).
Fill in `giudizio` (ok / dubbio / anomalo = fine / doubtful / anomalous) and `note`, then run
`python -m appalti.pipeline verifica`.

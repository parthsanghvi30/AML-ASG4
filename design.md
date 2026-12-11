# HW4 design

## 1. Data and cutoffs

**Holdings.** Only `holdings.csv` rows filed before 2026-03-02 (all four 2025 quarters qualify). Quarters get recency weights 1, 0.6, 0.36, 0.22 (newest first): December dominates, but a recently dropped position leaves a trace, which helps predict re-entries.

**Outside data (`external.parquet`, 197 rows, ~108 KB).** For every company I pulled from SEC EDGAR:
- its SIC code (from `data.sec.gov/submissions/CIK##########.json`);
- a ~1,200-character business overview from one dated filing: the latest 10-K/20-F filed before 2026-03-02 for established stocks; the latest S-1/F-1 (or amendment) filed **before the listing date** for every 2025 and 2026 listing. Form, filing date, accession and URL are stored per row; no filing date is on or after its cutoff.

No pretrained language model is used (the approved models could not be downloaded in my environment); text enters through TF-IDF (unigrams and bigrams) and a 40-component LSA.

## 2. Collaborative dimensions (15 of 16)

Let R be the 200 × 197 recency-weighted holdings matrix (presence, not dollar value, because the tests score presence). I damp popular stocks and large books before factorising:

X_is = R_is / ((pop_s + 5)^0.5 · (n_i + 1)^0.5)

and take a rank-15 SVD X ≈ U Σ Vᵀ. Stocks get V Σ^½, investors get U Σ^½, so their dot product reproduces X. Without damping the first factors just encode "owns mega-caps"; with it, they pick up sector and style tilts. Singular-vector signs are fixed so results do not depend on the LAPACK build.

## 3. Cold start: how a new listing gets a vector

Stocks with no holdings (all 2026 listings, and unheld 2025 listings) cannot be placed by the SVD. I fit a ridge regression (λ = 1) from content features to the 15 collaborative coordinates on the ~130 held stocks, then apply it to the cold ones. Content features are hierarchical SIC one-hots (1-, 2-, 3- and 4-digit levels, so "3674 semiconductors" is close to "3600 electrical equipment") plus the L2-normalised LSA vector (weight 0.5). A new semiconductor IPO lands near held semiconductor names, so investors tilted that way score it higher. A k-nearest-neighbour alternative was consistently worse in backtests.

## 4. The new-listing dimension (1 of 16)

Who buys IPOs at all is a stronger signal than what they buy. Stocks get 1 on this axis if they are a 2025H2 or 2026 listing and 0 otherwise. Investors get a standardised appetite score:

appetite = z(−share of book in the 197 stocks) + 0.3·z(log total positions) + z(share of held 2025H2 listings)

The first two come from `manager_info.csv` (December 2025, public before the cutoff): broad books not dominated by mega-caps own more new issues. The third is learned from actual 2025H2 IPO holdings. Established stocks have 0 here, so Test 3 rankings among them are barely affected, and all listings share the same value, so Test 2 is affected only through vector norms.

## 5. How I tested and reached 16 dimensions

Each backtest mimics a handout test on 2025 data, refitting everything (TF-IDF/LSA only on documents public by then) at a simulated decision date:

| Backtest | Decision date | Train on | Scored on |
|---|---|---|---|
| A (Tests 1, 2) | 2025-07-01 | holdings filed before then | 22 H2 listings with ≥3 holders, first quarter-end after listing |
| A′ (Tests 1, 2) | 2025-11-15 | holdings incl. September, so Jul–Sep listings are warm | 6 Oct–Dec listings |
| B (Test 3) | 2025-08-15 | Mar + Jun holdings | new holdings in Dec among stocks trading in June, by popularity quartile |

Results for the final model: A T1 0.673 / T2 0.677; A′ T1 0.838 / T2 0.683; B T3 0.605. Ablations: removing the new-listing axis drops T1 to 0.52 (A) and 0.63 (A′); removing the text drops T2 to 0.66 (A) and 0.66 (A′); the new-listing axis alone reaches T1 0.67/0.84 but T2 = T3 = 0.5. T1 is mostly IPO appetite; T2 and T3 need the other dimensions.

**Choosing 16 = 15 + 1.** I swept 8–15 collaborative dimensions (with and without a constant axis). The mean of the five backtest numbers stayed within 0.01 (0.69–0.70); fewer dimensions helped A′ T2 slightly and hurt A T2. With a flat sweep I kept 15, the richest description of each book, plus the appetite axis. Other settings (decay 0.6, damping exponents 0.5, ridge 1, text weight 0.5) came from the same sweeps; gaps under 0.01 are noise with 6–22 listings, so ties went to the simpler choice.

## 6. Known limitations

- Backtest A uses some 10-Ks and the December `manager_info.csv` dated after its simulated date: a small leak in the test, not in the final tables.
- With 6–22 scored listings, Test 1/2 estimates are noisy (± a few points).

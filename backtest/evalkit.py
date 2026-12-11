"""Backtest harness for HW4: simulated versions of Tests 1-3 using only 2025 data.

Backtest A (Tests 1 & 2): decision date 2025-07-01. Fit on holdings filed before then.
  New listings = the 53 ipo_2025H2 stocks; outcome = held at the first quarter-end on/after listing,
  among investors who filed for that quarter.
Backtest B (Test 3): decision date 2025-08-15. Fit on holdings filed before then.
  Candidates = stocks trading at 2025-06-30 not held by the investor at 2025-06-30;
  outcome = held at 2025-12-31. Popularity groups by June-2025 holder counts.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

D = "data"
H = pd.read_csv(f"{D}/holdings.csv")
F = pd.read_csv(f"{D}/filings.csv")
C = pd.read_csv(f"{D}/companies.csv")
M = pd.read_csv(f"{D}/manager_info.csv")
SIDS = C.stock_id.tolist()
MIDS = M.manager_id.tolist()
QE = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]


def cos(U, V):
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return U @ V.T


def first_qe(d):
    for q in QE:
        if q >= d:
            return q
    return None


def outcomes_new_listings(stocks):
    """dict stock -> (filers list, set of holders) for each listing, first QE on/after listing."""
    out = {}
    for s in stocks:
        ld = C.set_index("stock_id").loc[s, "listing_date"]
        q = first_qe(ld)
        if q is None:
            continue
        filers = F[F.quarter_end == q].manager_id.unique().tolist()
        holders = set(H[(H.quarter_end == q) & (H.stock_id == s)].manager_id)
        holders &= set(filers)
        if len(holders) >= 3:
            out[s] = (filers, holders)
    return out


def test1(S, Mv, outc):
    si = {s: i for i, s in enumerate(SIDS)}
    mi = {m: i for i, m in enumerate(MIDS)}
    Cm = cos(Mv, S)
    aucs = []
    for s, (filers, holders) in outc.items():
        y = np.array([m in holders for m in filers])
        sc = np.array([Cm[mi[m], si[s]] for m in filers])
        aucs.append(roc_auc_score(y, sc))
    return float(np.mean(aucs)), len(aucs)


def test2(S, Mv, outc):
    si = {s: i for i, s in enumerate(SIDS)}
    mi = {m: i for i, m in enumerate(MIDS)}
    Cm = cos(Mv, S)
    res = []
    for A, B in itertools.combinations(list(outc), 2):
        fa, ha = outc[A]
        fb, hb = outc[B]
        onlyA = [m for m in ha - hb]
        onlyB = [m for m in hb - ha]
        if not onlyA or not onlyB:
            continue
        a, b = si[A], si[B]
        I = np.array([mi[m] for m in onlyA])
        J = np.array([mi[m] for m in onlyB])
        d_i = Cm[I, a] - Cm[I, b]  # cos(i,A)-cos(i,B)
        d_j = Cm[J, b] - Cm[J, a]
        tot = d_i[:, None] + d_j[None, :]
        res.append(((tot > 0).sum() + 0.5 * (tot == 0).sum()) / tot.size)
    return float(np.mean(res)), len(res)


def test3(S, Mv, base_q="2025-06-30", out_q="2025-12-31", traded=None):
    si = {s: i for i, s in enumerate(SIDS)}
    mi = {m: i for i, m in enumerate(MIDS)}
    Cm = cos(Mv, S)
    base = H[H.quarter_end == base_q]
    outh = H[H.quarter_end == out_q]
    held0 = base.groupby("manager_id").stock_id.apply(set).to_dict()
    held1 = outh.groupby("manager_id").stock_id.apply(set).to_dict()
    filers = F[F.quarter_end == out_q].manager_id.unique()
    pop = base.groupby("stock_id").manager_id.nunique().reindex(traded).fillna(0)
    # new holders per stock
    newh = {s: 0 for s in traded}
    for m in filers:
        for s in held1.get(m, set()) - held0.get(m, set()):
            if s in newh:
                newh[s] += 1
    cand_stocks = [s for s in traded if newh[s] >= 3]
    p = pop.loc[cand_stocks]
    grp = pd.qcut(p.rank(method="first"), 4, labels=False)
    res = []
    for m in filers:
        h0 = held0.get(m, set())
        h1 = held1.get(m, set())
        cs = [s for s in cand_stocks if s not in h0]
        ga = []
        for g in range(4):
            cg = [s for s in cs if grp[s] == g]
            if len(cg) < 3:
                continue
            y = np.array([s in h1 for s in cg])
            if y.all() or (~y).all():
                continue
            sc = np.array([Cm[mi[m], si[s]] for s in cg])
            ga.append(roc_auc_score(y, sc))
        if ga:
            res.append(np.mean(ga))
    return float(np.mean(res)), len(res)


def avail(cutoff):
    return H[H.filing_date < cutoff]


def run_all(build, verbose=True):
    """build(holdings_df, cold_stocks, asof) -> (S[197x16], M[200x16]) aligned to SIDS, MIDS."""
    h2 = C[C.status == "ipo_2025H2"].stock_id.tolist()
    ipo26 = C[C.status == "ipo_2026"].stock_id.tolist()
    # Backtest A
    S, Mv = build(avail("2025-07-01"), cold=h2 + ipo26, asof="2025-07-01")
    oc = outcomes_new_listings(h2)
    t1 = test1(S, Mv, oc)
    t2 = test2(S, Mv, oc)
    # Backtest B: stocks trading at 2025-06-30
    traded = C[(C.status == "established") | (C.listing_date <= "2025-06-30")].stock_id.tolist()
    S, Mv = build(avail("2025-08-15"), cold=h2 + ipo26, asof="2025-08-15")
    t3 = test3(S, Mv, traded=traded)
    if verbose:
        print(f"T1 {t1[0]:.4f} (n={t1[1]})  T2 {t2[0]:.4f} (pairs={t2[1]})  T3 {t3[0]:.4f} (inv={t3[1]})")
    return t1[0], t2[0], t3[0]


def run_A2(build, verbose=True):
    """Backtest A': decision 2025-11-15 (Sep-quarter 13Fs public).  Jul-Sep listings are warm
    (their Sep holdings are known); Oct-Dec listings are cold and scored on Dec holdings."""
    ld = C.set_index("stock_id").listing_date
    h2 = C[C.status == "ipo_2025H2"].stock_id.tolist()
    ipo26 = C[C.status == "ipo_2026"].stock_id.tolist()
    q4 = [s for s in h2 if ld[s] > "2025-09-30"]
    S, Mv = build(avail("2025-11-15"), cold=q4 + ipo26, asof="2025-11-15")
    oc = outcomes_new_listings(q4)
    t1 = test1(S, Mv, oc)
    t2 = test2(S, Mv, oc)
    if verbose:
        print(f"A' T1 {t1[0]:.4f} (n={t1[1]})  T2 {t2[0]:.4f} (pairs={t2[1]})")
    return t1[0], t2[0]

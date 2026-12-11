"""HW4 - make_vectors.py

Reproduces stocks.csv and managers.csv offline from data/*.csv and external.parquet.
Deterministic: no random initialisation except TruncatedSVD (arpack, fixed seed); SVD signs are fixed.

Usage:  python make_vectors.py            (run from the folder that holds data/ and external.parquet)

Design (see design.md):
  * 15 collaborative dims: SVD of a recency-weighted, popularity-damped investor x stock holdings matrix
    built only from 13F reports filed before 2026-03-02.
  * Stocks without holdings (all 2026 listings and the never-held 2025 listings) get their 15 dims from a
    ridge map: content features (SIC hierarchy + TF-IDF/LSA of the filing's business overview) -> CF dims,
    fitted on the held stocks.
  * 1 new-listing dim: stocks = 1 if they listed in 2025H2/2026, else 0; investors = standardised appetite
    for new listings (share of recent-IPO holdings, breadth of the whole 13F book, low share of mega-caps).
"""
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

K = 16
CUTOFF = "2026-03-02"
P = dict(decay=0.6, pop_smooth=5.0, pop_alpha=0.5, row_alpha=0.5, k_cf=15, sv_pow=0.5,
         w_sic2=1.0, w_sic3=1.0, w_sic4=1.0, w_text=0.5, k_lsa=40, ridge=1.0,
         b_share=1.0, b_breadth=0.3, b_ipo=1.0, g_new=1.0)

BOILER = (r"\b(company|companies|inc|corporation|our|we|us|including|products|services|business|customers|"
          r"global|leading|provide|provides|million|billion|approximately|december|march|june|september|year|"
          r"years|ended|fiscal|form|annual|report|prospectus|offering|shares|stock|common)\b")


def clean(t):
    t = re.sub(r"[^a-z\s-]", " ", str(t).lower())
    return re.sub(r"\s+", " ", re.sub(BOILER, " ", t))


def lsa(overviews, fit_mask, k, seed=0):
    docs = overviews.map(clean)
    vec = TfidfVectorizer(min_df=2, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X_fit = vec.fit_transform(docs[fit_mask])
    svd = TruncatedSVD(n_components=min(k, X_fit.shape[0] - 1), random_state=seed, algorithm="arpack")
    svd.fit(X_fit)
    Z = svd.transform(vec.transform(docs))
    return pd.DataFrame(Z, index=overviews.index)


def holdings_matrix(h, sids, mids, decay):
    si = {s: i for i, s in enumerate(sids)}
    mi = {m: i for i, m in enumerate(mids)}
    R = np.zeros((len(mids), len(sids)))
    wsum = 0.0
    for k, q in enumerate(sorted(h.quarter_end.unique(), reverse=True)):
        w = decay ** k
        hq = h[h.quarter_end == q]
        R[hq.manager_id.map(mi).values, hq.stock_id.map(si).values] += w
        wsum += w
    return R / wsum


def content_matrix(ext, sids, T, p):
    sic = ext.set_index("stock_id").loc[sids].sic.astype(str).str.zfill(4)
    blocks = []
    for lvl, w in ((1, 0.7), (2, p["w_sic2"]), (3, p["w_sic3"]), (4, p["w_sic4"])):
        blocks.append(w * pd.get_dummies(sic.str[:lvl]).to_numpy(float) / np.sqrt(lvl))
    Tm = T.loc[sids].to_numpy(float)
    blocks.append(p["w_text"] * Tm / (np.linalg.norm(Tm, axis=1, keepdims=True) + 1e-12))
    return np.hstack(blocks)


def build(h, C, M, ext, T, cold, p):
    sids, mids = C.stock_id.tolist(), M.manager_id.tolist()
    R = holdings_matrix(h, sids, mids, p["decay"])
    held = (R.sum(0) > 0) & ~C.stock_id.isin(cold).to_numpy()
    R[:, ~held] = 0.0

    # collaborative dims
    X = R / (np.power(R.sum(0) + p["pop_smooth"], p["pop_alpha"]) + 1e-12)
    X = X / np.power(R.sum(1, keepdims=True) + 1.0, p["row_alpha"])
    U, sv, Vt = np.linalg.svd(X[:, held], full_matrices=False)
    flip = np.sign(Vt[np.arange(Vt.shape[0]), np.abs(Vt).argmax(1)])
    flip[flip == 0] = 1
    U, Vt = U * flip, Vt * flip[:, None]
    k = p["k_cf"]
    S_cf = np.zeros((len(sids), k))
    S_cf[held] = Vt[:k].T * np.power(sv[:k], p["sv_pow"])
    M_cf = U[:, :k] * np.power(sv[:k], 1 - p["sv_pow"])

    # cold stocks: ridge map content -> CF dims, fitted on held stocks
    Xc = content_matrix(ext, sids, T, p)
    A = Xc[held]
    W = np.linalg.solve(A.T @ A + p["ridge"] * np.eye(A.shape[1]), A.T @ S_cf[held])
    S_cf[~held] = (Xc @ W)[~held]

    # new-listing dim
    newl = (C.status != "established").to_numpy()
    recent = newl & held
    mi = M.set_index("manager_id").loc[mids]
    share197 = (mi.positions_in_197_stocks_dec2025 / mi.total_positions_dec2025).to_numpy()
    breadth = np.log(mi.total_positions_dec2025.to_numpy())
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    prop = p["b_share"] * z(-share197) + p["b_breadth"] * z(breadth)
    if recent.sum() >= 3:
        prop = prop + p["b_ipo"] * z((R[:, recent] > 0).mean(1))

    S = np.zeros((len(sids), K))
    Mv = np.zeros((len(mids), K))
    S[:, :k] = S_cf / np.sqrt(np.mean(np.sum(S_cf[held] ** 2, 1)))
    Mv[:, :k] = M_cf / np.sqrt(np.mean(np.sum(M_cf ** 2, 1)))
    S[:, k] = p["g_new"] * newl.astype(float)
    Mv[:, k] = p["g_new"] * prop
    return S, Mv


def main():
    C = pd.read_csv("data/companies.csv")
    M = pd.read_csv("data/manager_info.csv")
    H = pd.read_csv("data/holdings.csv")
    ext = pd.read_parquet("external.parquet")
    ext["sic"] = ext.sic.astype(str)
    h = H[H.filing_date < CUTOFF]                       # holdings public before the cutoff
    cold = C[C.status == "ipo_2026"].stock_id.tolist()  # no holdings exist for these
    ov = ext.set_index("stock_id").overview.loc[C.stock_id]
    T = lsa(ov, np.ones(len(C), bool), P["k_lsa"])
    S, Mv = build(h, C, M, ext, T, cold, P)
    cols = [f"d{j}" for j in range(1, K + 1)]
    s = pd.DataFrame(np.round(S, 8), columns=cols)
    s.insert(0, "stock_id", C.stock_id)
    m = pd.DataFrame(np.round(Mv, 8), columns=cols)
    m.insert(0, "manager_id", M.manager_id)
    s.to_csv("stocks.csv", index=False)
    m.to_csv("managers.csv", index=False)
    print("wrote stocks.csv", s.shape, "managers.csv", m.shape)


if __name__ == "__main__":
    main()

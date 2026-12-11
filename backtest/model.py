"""Core embedding construction, shared by make_vectors.py and the backtests."""
import numpy as np
import pandas as pd

K = 16


def holdings_matrix(h, sids, mids, quarters=None, decay=0.5):
    """Investor x stock matrix: recency-weighted presence over the quarters available."""
    si = {s: i for i, s in enumerate(sids)}
    mi = {m: i for i, m in enumerate(mids)}
    qs = sorted(h.quarter_end.unique()) if quarters is None else quarters
    R = np.zeros((len(mids), len(sids)))
    wsum = 0.0
    for k, q in enumerate(reversed(qs)):
        w = decay ** k
        hq = h[h.quarter_end == q]
        R[hq.manager_id.map(mi).values, hq.stock_id.map(si).values] += w
        wsum += w
    return R / wsum, qs[-1]


def content_matrix(ext, sids, text_emb=None, w_sic2=1.0, w_sic3=1.0, w_sic4=1.0, w_text=1.0):
    """Stock content features from SIC codes (hierarchical one-hots) and optional text embedding."""
    e = ext.set_index("stock_id").loc[sids]
    sic = e.sic.astype(str).str.zfill(4)
    blocks = []
    for lvl, w in ((1, 0.7), (2, w_sic2), (3, w_sic3), (4, w_sic4)):
        if w == 0:
            continue
        d = pd.get_dummies(sic.str[:lvl]).to_numpy(float)
        blocks.append(w * d / np.sqrt(lvl))
    if text_emb is not None and w_text > 0:
        T = text_emb.loc[sids].to_numpy(float)
        T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
        blocks.append(w_text * T)
    return np.hstack(blocks)


def build_vectors(h, C, mids, ext, text_emb=None, cold=(), p=None):
    """Return (S, M) arrays of shape (n_stocks, 16), (n_investors, 16).

    h: holdings rows usable at the decision date.  cold: stock ids treated as having no holdings.
    """
    p = dict(DEFAULT if p is None else p)
    sids = C.stock_id.tolist()
    n_s, n_m = len(sids), len(mids)
    R, lastq = holdings_matrix(h, sids, mids, decay=p["decay"])
    cold_mask = np.array([s in set(cold) for s in sids])
    held = (R.sum(0) > 0) & ~cold_mask
    R[:, ~held] = 0.0

    # --- collaborative part: weighted SVD of the centred/normalised holdings matrix
    pop = R.sum(0)
    X = R.copy()
    X = X / (np.power(pop + p["pop_smooth"], p["pop_alpha"]) + 1e-12)          # damp popular stocks
    rown = np.power(R.sum(1, keepdims=True) + 1.0, p["row_alpha"])
    X = X / rown
    U, sv, Vt = np.linalg.svd(X[:, held], full_matrices=False)
    # fix the sign of each singular pair so results do not depend on the LAPACK build
    flip = np.sign(Vt[np.arange(Vt.shape[0]), np.abs(Vt).argmax(1)])
    flip[flip == 0] = 1
    U, Vt = U * flip, Vt * flip[:, None]
    k = p["k_cf"]
    Sw = np.zeros((n_s, k))
    Sw[held] = Vt[:k].T * np.power(sv[:k], p["sv_pow"])
    Mi = U[:, :k] * np.power(sv[:k], 1 - p["sv_pow"])

    # --- content -> CF factors (ridge), used for cold stocks and blended for warm ones
    Xc = content_matrix(ext, sids, text_emb, p["w_sic2"], p["w_sic3"], p["w_sic4"], p["w_text"])
    A = Xc[held]
    W = np.linalg.solve(A.T @ A + p["ridge"] * np.eye(A.shape[1]), A.T @ Sw[held])
    pred = Xc @ W
    if p.get("knn", 0) > 0:
        # content-neighbour average of warm stocks' CF vectors
        Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
        sim = Xn @ Xn[held].T
        kk = int(p["knn"])
        thr = -np.sort(-sim, 1)[:, kk - 1:kk]
        wts = np.where(sim >= thr, np.exp(sim / p.get("tau", 0.1)), 0.0)
        wts = wts / wts.sum(1, keepdims=True)
        pk = wts @ Sw[held]
        pred = p.get("knn_mix", 1.0) * pk + (1 - p.get("knn_mix", 1.0)) * pred
    S_cf = Sw.copy()
    S_cf[~held] = pred[~held]
    S_cf[held] = (1 - p["blend"]) * Sw[held] + p["blend"] * pred[held]

    # --- new-listing dimension: investors' appetite for recent listings
    newl = (C.status != "established").to_numpy()
    recent = newl & held
    mi_tot = M_INFO.set_index("manager_id").loc[mids]
    share197 = (mi_tot.positions_in_197_stocks_dec2025 / mi_tot.total_positions_dec2025).to_numpy()
    breadth = np.log(mi_tot.total_positions_dec2025.to_numpy())
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    prop = p["b_share"] * z(-share197) + p["b_breadth"] * z(breadth)
    if recent.sum() >= 3:
        ipo_rate = (R[:, recent] > 0).mean(1)
        prop = prop + p["b_ipo"] * z(ipo_rate)
    inv_new = prop
    stk_new = np.where(newl, 1.0, -p["est_neg"])

    # --- assemble 16 dims: k_cf CF dims + 1 new-listing dim + 1 constant dim (+ zero pad)
    S = np.zeros((n_s, K))
    Mv = np.zeros((n_m, K))
    scale = np.sqrt(np.mean(np.sum(S_cf[held] ** 2, 1)))
    S[:, :k] = S_cf / scale
    Mv[:, :k] = Mi / np.sqrt(np.mean(np.sum(Mi ** 2, 1)))
    S[:, k] = p["g_new"] * stk_new
    Mv[:, k] = p["g_new"] * inv_new
    if p["g_const"] > 0:
        S[:, k + 1] = p["g_const"]
        Mv[:, k + 1] = p["g_const"]
    return S, Mv


M_INFO = pd.read_csv("data/manager_info.csv")

DEFAULT = dict(decay=0.6, pop_smooth=5.0, pop_alpha=0.5, row_alpha=0.5, k_cf=14, sv_pow=0.5,
               w_sic2=1.0, w_sic3=1.0, w_sic4=1.0, w_text=0.5, ridge=1.0, blend=0.0,
               b_share=1.0, b_breadth=0.3, b_ipo=1.0, est_neg=0.0, g_new=1.0, g_const=0.3)

import sys, json
import numpy as np, pandas as pd
from evalkit import *
from model import build_vectors, DEFAULT
from textfeat import lsa
ext = pd.read_csv("ext/sic.csv", dtype={"sic": str})
OV = pd.read_csv("ext/overviews.csv").set_index("stock_id").overview.loc[SIDS]
def mk(p, k_lsa=40):
    T = lsa(OV, (C.status != "ipo_2026").values, k=k_lsa) if p.get("w_text", 0) > 0 else None
    def b(h, cold, asof):
        return build_vectors(h, C, MIDS, ext, T, cold=cold, p=p)
    return b
if __name__ == "__main__":
    p = dict(DEFAULT); p.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    run_all(mk(p, p.pop("k_lsa", 40)))
    run_A2(mk(p, 40) if False else mk(p))

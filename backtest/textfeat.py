"""Text features from filing overviews: TF-IDF + truncated SVD (LSA). No pretrained model."""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BOILER = r"\b(company|companies|inc|corporation|our|we|us|including|products|services|business|customers|global|leading|provide|provides|million|billion|approximately|december|march|june|september|year|years|ended|fiscal|form|annual|report|prospectus|offering|shares|stock|common)\b"


def clean(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z\s-]", " ", t)
    t = re.sub(BOILER, " ", t)
    return re.sub(r"\s+", " ", t)


def lsa(overviews, fit_mask, k=40, seed=0):
    """overviews: Series indexed by stock_id.  fit_mask: bool array of documents used to fit."""
    docs = overviews.map(clean)
    vec = TfidfVectorizer(min_df=2, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    X_fit = vec.fit_transform(docs[fit_mask])
    svd = TruncatedSVD(n_components=min(k, X_fit.shape[0] - 1), random_state=seed, algorithm="arpack")
    svd.fit(X_fit)
    Z = svd.transform(vec.transform(docs))
    return pd.DataFrame(Z, index=overviews.index)

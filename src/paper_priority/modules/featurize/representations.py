"""Biểu diễn không giám sát: TF-IDF, SVD + phân cụm (Pillar 2), ma trận đồng tác giả, giao dịch (Pillar 1)."""

import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from paper_priority.shared.config import SEED


def _incidence(key_sets: list[set[str]]) -> csr_matrix:
    """Ma trận nhị phân bài × khoá; cột đánh số theo thứ tự khoá xuất hiện lần đầu."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, keys in enumerate(key_sets):
        for key in keys:
            rows.append(i)
            cols.append(vocab.setdefault(key, len(vocab)))
    return csr_matrix(
        (np.ones(len(rows), dtype=float), (rows, cols)), shape=(len(key_sets), len(vocab))
    )


def _norm_author_keys(authors: list[str]) -> set[str]:
    """Khoá tên chuẩn hoá của các tác giả: "<chữ đầu tên>_<họ>" và "<tên>_<họ>"."""
    keys = set()
    for author in authors:
        parts = [p for p in re.split(r"[\s.\-]+", author) if len(p) > 1]
        if len(parts) >= 2:
            keys.add(f"{parts[0][0]}_{parts[-1]}")
            keys.add(f"{parts[0]}_{parts[-1]}")
    return keys


def build_unsupervised_representations(full: pd.DataFrame) -> dict[str, object]:
    """
    Build multi-modal TF-IDF representations, SVD + Clustering (Pillar 2),
    exact & normalized co-authorship bipartite matrices, and Transaction matrix (Pillar 1).
    """
    a_mat = _incidence([set(alist) for alist in full["author_list"]])
    c_mat = (a_mat.T @ a_mat).tocsr()
    c_mat.setdiag(0)
    c_mat.eliminate_zeros()

    a_norm = _incidence([_norm_author_keys(alist) for alist in full["author_list"]])

    vec_word = TfidfVectorizer(
        ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=25000, stop_words="english"
    )
    x_word = vec_word.fit_transform(
        full["clean_title"] + " " + full["venue"] + " " + full["doi_prefix"]
    )
    vec_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000
    )
    x_char = vec_char.fit_transform(full["clean_title"])
    vec_auth = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
    x_auth = vec_auth.fit_transform(full["author_text"])

    x_text = hstack([x_word, x_char * 0.65, x_auth * 0.85]).tocsr()
    x_text_norm = normalize(x_text, norm="l2")
    s_text = (x_text_norm @ x_text_norm.T).toarray()
    np.fill_diagonal(s_text, 0.0)

    svd = TruncatedSVD(n_components=32, random_state=SEED)
    x_svd = svd.fit_transform(x_text)
    full["cluster_km12"] = KMeans(n_clusters=12, random_state=SEED, n_init=10).fit(x_svd).labels_
    full["cluster_km25"] = KMeans(n_clusters=25, random_state=SEED, n_init=10).fit(x_svd).labels_
    full["cluster_agg15"] = AgglomerativeClustering(n_clusters=15).fit(x_svd).labels_

    vec_items = CountVectorizer(
        ngram_range=(1, 2), min_df=8, binary=True, stop_words="english", max_features=600
    )
    x_items_title = vec_items.fit_transform(full["clean_title"])
    venue_dummies_df = pd.get_dummies(full["venue"], prefix="venue")
    doi_dummies_df = pd.get_dummies(full["doi_prefix"], prefix="doi")

    x_trans = hstack(
        [
            x_items_title,
            csr_matrix(venue_dummies_df.values.astype(int)),
            csr_matrix(doi_dummies_df.values.astype(int)),
        ]
    ).tocsr()

    trans_item_names = (
        list(vec_items.get_feature_names_out())
        + list(venue_dummies_df.columns)
        + list(doi_dummies_df.columns)
    )
    return {
        "A_mat": a_mat,
        "A_norm": a_norm,
        "C_mat": c_mat,
        "X_text": x_text,
        "S_text": s_text,
        "X_svd": x_svd,
        "X_trans": x_trans,
        "trans_item_names": trans_item_names,
        "vec_word": vec_word,
        "x_word": x_word,
    }

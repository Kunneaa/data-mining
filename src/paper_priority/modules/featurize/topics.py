"""Pillar 2 (chủ đề): phân cụm trên tiêu đề thuần — không token venue/DOI.

Cụm của `build_unsupervised_representations` dùng TF-IDF có cả venue và tiền tố DOI nên nhiều cụm là nhóm
venue/nhà xuất bản; ở đây chỉ nhìn chữ trong tiêu đề để cụm phản ánh chủ đề.
Cụm này chỉ để mô tả (REPORT §4.2, `scripts/build_dm_tables.py`); pipeline dự đoán không dùng.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from paper_priority.shared.config import SEED

TOPIC_KS = (12, 25)


def build_topic_clusters(
    titles: pd.Series, seed: int = SEED
) -> tuple[np.ndarray, TfidfVectorizer, csr_matrix]:
    """Nhãn cụm (n, len(TOPIC_KS)) từ TF-IDF 1–2-gram tiêu đề -> LSA 32 chiều chuẩn hoá L2 -> KMeans."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    x_title = vec.fit_transform(titles)
    z = normalize(TruncatedSVD(n_components=32, random_state=seed).fit_transform(x_title))
    labels = np.column_stack(
        [KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(z) for k in TOPIC_KS]
    )
    return labels, vec, x_title

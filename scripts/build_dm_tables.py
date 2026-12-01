"""Bảng và hình báo cáo cho tập phổ biến 2–3 item và cụm chủ đề trên tiêu đề (REPORT §4.1, §4.2).

Chạy từ gốc repo:  uv run python scripts/build_dm_tables.py
Ghi reports/tables/itemset_rules.csv (luật 2–3 item có ích, confidence/lift thô trên toàn bộ train),
reports/tables/topic_cluster_profiles.csv (KMeans 12 cụm trên TF-IDF tiêu đề thuần) và
reports/figures/fig5_topics_and_itemsets.png (hai bảng trên dưới dạng hình). Không đụng bài nộp:
pipeline dự đoán không gọi các hàm này.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from paper_priority.modules.featurize import (
    build_topic_clusters,
    build_unsupervised_representations,
    itemset_rule_table,
)
from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.modules.reporting import (
    export_cluster_profiles,
    export_dm_figure,
    export_itemset_rules,
)
from paper_priority.shared.config import DATA_DIR, FIGURES_DIR, TABLES_DIR

MIN_COUNT = 10  # như bảng association_rules


def main() -> None:
    data = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(data / "train.csv"), str(data / "Test.csv"), str(data / "Submission.csv")
    )
    reps = build_unsupervised_representations(full)
    train = np.where(full["is_test"] == 0)[0]
    labels = full.loc[train, "Label"].to_numpy(dtype=float)
    names = reps["trans_item_names"]
    tables = Path(TABLES_DIR)
    tables.mkdir(parents=True, exist_ok=True)

    rules = itemset_rule_table(reps["X_trans"][train], labels, MIN_COUNT, item_names=names)
    top = export_itemset_rules(rules, names, labels, str(tables / "itemset_rules.csv"))
    sizes = rules["size"].value_counts().sort_index().to_dict()
    print(f"frequent itemsets (count >= {MIN_COUNT}) by size: {sizes}; exported {len(top)} rules")

    topic_labels, vec_title, x_title = build_topic_clusters(full["clean_title"])
    with_topics = full.assign(topic_km12=topic_labels[:, 0])
    profiles = export_cluster_profiles(
        with_topics,
        vec_title,
        x_title,
        str(tables / "topic_cluster_profiles.csv"),
        cluster_col="topic_km12",
    )
    figures = Path(FIGURES_DIR)
    figures.mkdir(parents=True, exist_ok=True)
    export_dm_figure(profiles, top, str(figures / "fig5_topics_and_itemsets.png"))
    for col in ("cluster_km12", "topic_km12"):
        nmi = normalized_mutual_info_score(full["venue"], with_topics[col])
        print(f"NMI(venue, {col}) = {nmi:.3f}")


if __name__ == "__main__":
    main()

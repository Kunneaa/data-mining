"""Package V2: đặc trưng tác giả, đồng tác giả và phiên họp, dùng nhãn của các fold khác.

Tập kỷ yếu (`is_proceedings`) không góp nhãn cho tác giả hay phiên.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from papers import Papers

AUTHOR_PRIOR, SENIOR_PRIOR, HOP_PRIOR, SESSION_PRIOR = 3.0, 2.5, 2.0, 2.0

AUTHOR_COLUMNS = [
    "auth_seen_cnt", "auth_seen_frac", "auth_max_papers", "auth_total_papers",
    "auth_mean_gain", "auth_max_gain", "auth_min_gain", "auth_wmean_gain",
    "auth_mean_worth", "auth_max_worth", "auth_min_worth", "auth_wmean_worth",
    "auth_mean_hi45", "auth_max_hi45",
    "coauth1_mean_gain", "coauth1_mean_worth", "coauth1_n_seen_neighbors",
]  # fmt: skip
SENIOR_COLUMNS = [
    "pi_gain", "pi_worth", "pi_count", "first_auth_gain", "first_auth_worth", "last_auth_gain", "last_auth_worth",
    "same_venue_auth_gain", "same_venue_auth_worth", "coauth_2hop_gain", "coauth_2hop_worth", "auth_gain_spread",
]  # fmt: skip
SESSION_COLUMNS = [
    "sess_nb1_gain", "sess_nb1_worth", "sess_nb2_gain", "sess_nb2_worth", "sess_nb3_gain", "sess_nb3_worth",
    "sess_sim_nb1", "sess_sim_nb2", "sess_sim_weighted_gain", "sess_sim_weighted_worth",
]  # fmt: skip

Counts = dict[str, dict[str, int]]


@dataclass(frozen=True)
class Known:
    """Nhãn đã biết của một vòng: mục tiêu từng bài (n, 3), TB theo venue, tổng và số bài theo khoá."""

    goals: np.ndarray  # cột: gain, worthwhile, nhãn >= 4
    venue_mean: dict[str, np.ndarray]
    total: dict  # khoá: tác giả hoặc (tác giả, venue)
    count: dict

    def smoothed(self, key, prior: np.ndarray, mass: float) -> np.ndarray:
        n = self.count.get(key, 0)
        return (self.total.get(key, 0.0) + mass * prior) / (n + mass)


def known_labels(papers: Papers, known: np.ndarray) -> Known:
    goals = np.column_stack([papers.gain, papers.worth, papers.high])
    table = papers.table
    venue = table["venue"].to_numpy()[known]
    overall = _column_means(goals[known])
    venue_mean = defaultdict(lambda: overall)
    venue_mean.update({v: _column_means(goals[known][venue == v]) for v in np.unique(venue)})
    total, count = defaultdict(float), defaultdict(int)
    for i in known[table["is_proceedings"].to_numpy()[known] == 0]:
        for author in table["authors"].iloc[i]:
            for key in (author, (author, table["venue"].iloc[i])):
                total[key] = total[key] + goals[i]
                count[key] += 1
    return Known(goals, venue_mean, total, count)


def _column_means(values: np.ndarray) -> np.ndarray:
    """TB từng cột trên vùng nhớ liền, để tổng theo cặp của NumPy giống khi tính riêng từng mảng."""
    return np.array([column.copy().mean() for column in values.T])


def coauthor_counts(papers: Papers) -> Counts:
    """Số bài chung của từng cặp tác giả trên mọi bài (không nhãn)."""
    graph: Counts = defaultdict(lambda: defaultdict(int))
    for authors in papers.table["authors"]:
        for i, a in enumerate(authors):
            for b in authors[i + 1 :]:
                graph[a][b] += 1
                graph[b][a] += 1
    return graph


def author_features(papers: Papers) -> pd.DataFrame:
    """Mã hoá tác giả làm trơn về venue, và TB của đồng tác giả ngoài bài."""
    graph = coauthor_counts(papers)
    out = np.zeros((len(papers.table), len(AUTHOR_COLUMNS)))
    for known, rows in papers.label_rounds():
        labels = known_labels(papers, known)
        for i in rows:
            row = papers.table.iloc[i]
            out[i] = _author_row(row["authors"], labels.venue_mean[row["venue"]], labels, graph)
    return pd.DataFrame(out, columns=AUTHOR_COLUMNS)


def _author_row(authors: list[str], prior: np.ndarray, labels: Known, graph: Counts) -> list[float]:
    gain, worth, high = prior
    if not authors:
        return [0, 0, 0, 0, *[gain] * 4, *[worth] * 4, high, high, gain, worth, 0]
    scores = np.array([labels.smoothed(a, prior, AUTHOR_PRIOR) for a in authors])
    counts = [labels.count.get(a, 0) for a in authors]
    seen = sum(c > 0 for c in counts)
    stats = []
    for column in (0, 1):
        s = scores[:, column].copy()
        stats += [s.mean(), s.max(), s.min(), np.average(s, weights=np.array(counts) + 0.5)]
    hi = scores[:, 2].copy()
    # đồng tác giả đã có nhãn; một người chung nhiều tác giả của bài được đếm nhiều lần
    near = [
        labels.smoothed(b, prior, AUTHOR_PRIOR)
        for a in authors
        for b in graph.get(a, ())
        if b not in authors and labels.count.get(b, 0) > 0
    ]
    near_mean = np.mean(near, axis=0) if near else prior
    head = [seen, seen / len(authors), max(counts), sum(counts)]
    return [*head, *stats, hi.mean(), hi.max(), near_mean[0], near_mean[1], len(near)]


def senior_features(papers: Papers) -> pd.DataFrame:
    """Tác giả nhiều bài nhất, đầu, cuối; lịch sử cùng venue; lan truyền hai bước qua đồng tác giả."""
    graph = coauthor_counts(papers)
    out = np.zeros((len(papers.table), len(SENIOR_COLUMNS)))
    for known, rows in papers.label_rounds():
        labels = known_labels(papers, known)
        hop = _one_hop_scores(graph, labels, _column_means(labels.goals[known]))
        for i in rows:
            row = papers.table.iloc[i]
            prior = labels.venue_mean[row["venue"]]
            out[i] = _senior_row(row, prior, labels, (graph, hop))
    return pd.DataFrame(out, columns=SENIOR_COLUMNS)


def _one_hop_scores(graph: Counts, labels: Known, overall: np.ndarray) -> dict[str, np.ndarray]:
    """Điểm mỗi tác giả từ bài của mình và TB của đồng tác giả (trọng số 0.5 · min(số bài chung, 3))."""
    out = {}
    for author, partners in graph.items():
        total, mass = np.zeros(3), 0.0
        if labels.count.get(author, 0) > 0:
            total, mass = total + labels.total[author], float(labels.count[author])
        for partner, shared in partners.items():
            if labels.count.get(partner, 0) > 0:
                weight = min(shared, 3) * 0.5
                total = total + weight * (labels.total[partner] / labels.count[partner])
                mass += weight
        if mass > 0:
            out[author] = (total + HOP_PRIOR * overall) / (mass + HOP_PRIOR)
    return out


def _senior_row(
    row: pd.Series, prior: np.ndarray, labels: Known, network: tuple[Counts, dict[str, np.ndarray]]
) -> list[float]:
    authors, (graph, hop) = row["authors"], network
    gain, worth = prior[0], prior[1]
    if not authors:
        return [gain, worth, 0, *[gain, worth] * 4, 0]
    scores = np.array([labels.smoothed(a, prior, SENIOR_PRIOR) for a in authors])
    counts = [labels.count.get(a, 0) for a in authors]
    senior = max(range(len(authors)), key=lambda j: (counts[j], j))
    venue = [labels.smoothed((a, row["venue"]), prior, SENIOR_PRIOR) for a in authors]
    same_venue = np.max(venue, axis=0)
    near = [hop[b] for a in authors for b in (a, *graph.get(a, ())) if b in hop]
    near_mean = np.mean(near, axis=0) if near else prior
    people = [*scores[senior, :2], counts[senior], *scores[0, :2], *scores[-1, :2]]
    return [*people, *same_venue[:2], *near_mean[:2], np.ptp(scores[:, 0])]


def session_features(papers: Papers, vectors: np.ndarray, prefix: str = "") -> pd.DataFrame:
    """Nhãn và độ giống của các bài có id liền kề trong cùng (venue, year): bài cạnh nhau thường cùng phiên.

    `vectors`: vector chuẩn hoá L2 của mọi bài.
    """
    t = papers.table
    row_of = {paper_id: i for i, paper_id in enumerate(t["id"])}
    block = list(zip(t["venue"], t["year"], strict=True))
    research = t["is_proceedings"].to_numpy() == 0
    near = [  # (khoảng cách id, hàng) trong bán kính 3, cùng khối
        [
            (d, row_of[paper_id + d])
            for d in (-3, -2, -1, 1, 2, 3)
            if paper_id + d in row_of and block[row_of[paper_id + d]] == block[i]
        ]
        for i, paper_id in enumerate(t["id"])
    ]
    out = np.zeros((len(t), len(SESSION_COLUMNS)))
    for known, rows in papers.label_rounds():
        labels = known_labels(papers, known)
        usable = np.zeros(len(t), dtype=bool)
        usable[known] = research[known]
        for i in rows:
            prior = labels.venue_mean[block[i][0]][:2]
            for radius in (1, 2, 3):
                found = [labels.goals[j, :2] for d, j in near[i] if abs(d) <= radius and usable[j]]
                mean = (sum(found) + SESSION_PRIOR * prior) / (len(found) + SESSION_PRIOR)
                out[i, 2 * radius - 2 : 2 * radius] = mean
            sims = [(d, j, float(vectors[i] @ vectors[j])) for d, j in near[i] if research[j]]
            out[i, 6:] = _session_similarity(
                [s for s in sims if abs(s[0]) <= 2], prior, labels, usable
            )
    return pd.DataFrame(out, columns=[prefix + c for c in SESSION_COLUMNS])


def _session_similarity(
    sims: list[tuple[int, int, float]], prior: np.ndarray, labels: Known, usable: np.ndarray
) -> list[float]:
    """TB độ giống ở bán kính 1 và 2, rồi TB nhãn hàng xóm theo trọng số độ giống / khoảng cách."""
    total, mass = np.zeros(2), 0.0
    for d, j, sim in sims:
        if usable[j]:
            weight = max(sim, 0.05) / abs(d)
            total, mass = total + weight * labels.goals[j, :2], mass + weight
    adjacent = [sim for d, _, sim in sims if abs(d) == 1]
    both = [sim for _, _, sim in sims]
    mean = (total + 0.5 * prior) / (mass + 0.5)
    return [np.mean(adjacent) if adjacent else 0.0, np.mean(both) if both else 0.0, *mean]

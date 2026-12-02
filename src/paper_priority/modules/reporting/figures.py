"""Bốn hình của báo cáo, dựng từ kết quả validation thật."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.evaluation import (
    compute_competition_metric,
    cutoff_priority,
    evaluate_private_splits,
    shifted_gain,
)
from paper_priority.shared.config import FIGURES_DIR, SELECT_EMS

FIG1_VENUE_ORDER = ["iclp", "lpnmr", "kr", "cav", "lics"]
FIG1_LABELS = [1.0, 2.0, 3.0, 4.0, 5.0]


@dataclass(frozen=True)
class PoolPredictions:
    """Pool đánh giá (id >= 713): nhãn, id, dự đoán gain/worthwhile, cờ frontmatter, (beta, keep) đã chọn."""

    y: np.ndarray
    ids: np.ndarray
    g: np.ndarray
    w: np.ndarray
    is_fm: np.ndarray
    beta: float
    keep: float


def _label_share_by_venue(train_df: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ nhãn theo venue cho hình 1: venue cuộc thi theo thứ tự cố định (vắng thì bỏ), venue lạ
    xếp cuối, nhãn vắng = 0. Đủ 5 venue và 5 nhãn thì ra đúng bảng cũ."""
    ct = pd.crosstab(train_df["venue"], train_df["Label"], normalize="index")
    order = [v for v in FIG1_VENUE_ORDER if v in ct.index]
    order += sorted(set(ct.index) - set(order))
    return ct.reindex(index=order, columns=FIG1_LABELS, fill_value=0.0)


def _fig1_labels(full: pd.DataFrame) -> None:
    """Label Distribution & id<713 Domain Shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    train_df = full[full["is_test"] == 0]
    ct = _label_share_by_venue(train_df)
    venues_order = list(ct.index)
    colors_lbl = ["#d95f02", "#fc8d62", "#fee08b", "#91cf60", "#1a9850"]
    bottom = np.zeros(len(venues_order))
    for i, lbl in enumerate(FIG1_LABELS):
        vals = ct[lbl].values * 100.0
        ax1.bar(
            venues_order,
            vals,
            bottom=bottom,
            label=f"Label {int(lbl)}",
            color=colors_lbl[i],
            edgecolor="white",
        )
        for idx, v in enumerate(vals):
            if v >= 7.0:
                ax1.text(
                    idx,
                    bottom[idx] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
        bottom += vals
    ax1.set_title("(A) Reading-Preference Label Distribution by Venue", fontweight="bold")
    ax1.set_ylabel("Percentage of Papers (%)")
    ax1.set_xlabel("Conference Venue")
    ax1.legend(loc="upper center", ncol=5, fontsize=7.5, frameon=True)
    ax1.set_ylim(0, 114)

    early = (
        train_df[train_df["id"] < TARGET_MIN_ID]["Label"].value_counts(normalize=True).sort_index()
        * 100.0
    )
    target = (
        train_df[train_df["id"] >= TARGET_MIN_ID]["Label"].value_counts(normalize=True).sort_index()
        * 100.0
    )
    x_pos, w = np.arange(5), 0.36
    b1 = ax2.bar(
        x_pos - w / 2,
        [early.get(float(k), 0.0) for k in range(1, 6)],
        w,
        label="Train id < 713 (n=713, no test)",
        color="#4c72b0",
    )
    b2 = ax2.bar(
        x_pos + w / 2,
        [target.get(float(k), 0.0) for k in range(1, 6)],
        w,
        label="Train id >= 713 (n=1,781, matches Test)",
        color="#dd8452",
    )
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Label {k}" for k in range(1, 6)])
    ax2.set_title("(B) Domain Shift: id < 713 vs Target Pool id >= 713", fontweight="bold")
    ax2.set_ylabel("Percentage of Papers (%)")
    ax2.set_ylim(0, 48)
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "fig1_label_venue_distribution.png", dpi=160)
    plt.close(fig)


def _fig2_keep_curve(pool: PoolPredictions) -> None:
    """Honest Metric Tradeoff Curve on id >= 713 & Private 298-Paper Splits.

    Không vẽ khi PAPER_PRIORITY_SELECT=ems: số bài giữ do EMS quyết định, quét `keep` cho mọi điểm
    cùng một kết quả."""
    if SELECT_EMS:
        return
    ratios = np.round(np.arange(0.30, 1.001, 0.02), 2)
    raw_scores_c, raw_qs_c, raw_rs_c, priv_scores_c = [], [], [], []
    for kr in ratios:
        prio = (
            shifted_gain(pool.g, pool.g.min())
            if kr >= 0.999
            else cutoff_priority(pool.g, pool.w, pool.is_fm, pool.beta, kr)
        )
        s_raw, q_raw, r_raw = compute_competition_metric(pool.y, prio, pool.ids)
        priv_m, _, _, _ = evaluate_private_splits(pool.y, prio, pool.ids)
        raw_scores_c.append(s_raw)
        raw_qs_c.append(q_raw)
        raw_rs_c.append(r_raw)
        priv_scores_c.append(priv_m)

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(
        ratios * 100,
        raw_qs_c,
        label="Relevance (Q)",
        color="#2b83ba",
        linewidth=1.8,
        linestyle="--",
    )
    ax.plot(
        ratios * 100,
        raw_rs_c,
        label="Coverage / Recall (R)",
        color="#74c476",
        linewidth=2.0,
        linestyle="-.",
    )
    ax.plot(
        ratios * 100,
        raw_scores_c,
        label="Full Validation Score (id >= 713, n=1,781)",
        color="#d7191c",
        linewidth=2.6,
    )
    ax.plot(
        ratios * 100,
        priv_scores_c,
        label="Private-Split Sim Mean (298 papers x 200)",
        color="#1a9850",
        linewidth=2.2,
        linestyle=":",
    )

    best_idx = int(np.argmin(np.abs(ratios - pool.keep)))
    ax.scatter([ratios[best_idx] * 100], [raw_scores_c[best_idx]], color="#d7191c", s=85, zorder=5)
    ax.scatter([ratios[best_idx] * 100], [priv_scores_c[best_idx]], color="#1a9850", s=70, zorder=5)
    ax.annotate(
        f"Calibrated Keep: {pool.keep:.0%}\nVal={raw_scores_c[best_idx]:.4f} (Q={raw_qs_c[best_idx]:.3f}, R={raw_rs_c[best_idx]:.3f})\nPrivate-298 Sim={priv_scores_c[best_idx]:.4f}",
        xy=(ratios[best_idx] * 100, raw_scores_c[best_idx]),
        xytext=(min(63.0, ratios[best_idx] * 100 + 6), raw_scores_c[best_idx] + 0.13),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=8.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff8dc", ec="#cc9900"),
    )
    ax.set_title(
        "Relevance-Coverage Tradeoff Across Keep Ratios (3x5 Repeated CV)", fontweight="bold"
    )
    ax.set_xlabel("Percentage of Papers Recommended (priority > 0) (%)")
    ax.set_ylabel("Metric Value")
    ax.set_xlim(30, 102)
    ax.set_ylim(0.32, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "fig2_metric_sensitivity_curve.png", dpi=160)
    plt.close(fig)


def _fig3_ablation(summary_df: pd.DataFrame) -> None:
    """Clean Ablation Bar Chart."""
    df_ab = summary_df.sort_values("val_score_raw", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    y_pos = np.arange(len(df_ab))
    bar_colors = [
        "#1a9850"
        if "Calibrated" in m
        else ("#fdae61" if "No_Cutoff" in m or "Baseline" in m else "#4575b4")
        for m in df_ab["model"]
    ]
    ax.barh(
        y_pos,
        df_ab["val_score_raw"],
        height=0.62,
        color=bar_colors,
        edgecolor="#333333",
        linewidth=0.5,
    )
    ax.errorbar(
        df_ab["priv_298_mean"],
        y_pos,
        xerr=df_ab["priv_298_std"],
        fmt="o",
        color="#222222",
        markersize=4.0,
        capsize=3,
        label="298-Paper Private Split Sim (Mean ± Std)",
    )
    for idx, row_ab in enumerate(df_ab.itertuples()):
        right_edge = max(row_ab.val_score_raw, row_ab.priv_298_mean + row_ab.priv_298_std)
        ax.text(
            right_edge + 0.004,
            idx,
            f"{row_ab.val_score_raw:.4f} (AUC={row_ab.worth_roc_auc:.3f})",
            va="center",
            ha="left",
            color="#222222",
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_ab["model"], fontsize=8.5)
    ax.set_xlabel("Competition Metric Score (2QR / (Q + R)) on Target Pool id >= 713")
    ax.set_title(
        "Ablation Study: Streamlined Data Mining Pillars (3x5 Repeated CV)", fontweight="bold"
    )
    ax.set_xlim(0.42, 0.735)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "fig3_pillars_ablation.png", dpi=160)
    plt.close(fig)


def _fig4_clusters_rules(cluster_df: pd.DataFrame, rules_df: pd.DataFrame) -> None:
    """Topic Cluster Profiles & Association Rules."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    cl_sorted = cluster_df.sort_values("mean_label", ascending=True)
    c_labels = [
        f"C{int(r.cluster_id)}: {r.top_terms.split(',')[0].strip()} ({int(r.train_papers)})"
        for _, r in cl_sorted.iterrows()
    ]
    ax1.barh(np.arange(len(cl_sorted)), cl_sorted["mean_label"], color="#3288bd", alpha=0.85)
    for idx, r in enumerate(cl_sorted.itertuples()):
        ax1.text(
            r.mean_label + 0.05,
            idx,
            f"{r.mean_label:.2f} (W={r.worthwhile_rate:.0%})",
            va="center",
            fontsize=8,
        )
    ax1.set_yticks(np.arange(len(cl_sorted)))
    ax1.set_yticklabels(c_labels, fontsize=8.5)
    ax1.set_xlim(0, 5.1)
    ax1.set_xlabel("Mean Reading-Preference Label (1-5)")
    ax1.set_title("(A) K-Means (k=12) Topic Cluster Priority Profiles", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    top_pos_r = (
        rules_df[rules_df["rule_group"] == "top_high_priority_4_5"]
        .drop_duplicates("itemset")
        .head(6)
    )
    top_neg_r = (
        rules_df[rules_df["rule_group"] == "top_do_not_read_1"].drop_duplicates("itemset").head(6)
    )
    r_names = list(top_neg_r["itemset"])[::-1] + list(top_pos_r["itemset"])[::-1]
    r_lifts = list(-top_neg_r["lift_do_not_read"])[::-1] + list(top_pos_r["lift_high_4_5"])[::-1]
    y_r = np.arange(len(r_names))
    ax2.barh(y_r, r_lifts, color=["#d73027" if v < 0 else "#1a9850" for v in r_lifts], alpha=0.85)
    ax2.axvline(0, color="#333333", linewidth=0.8)
    for idx, val in enumerate(r_lifts):
        ax2.text(
            val + (0.08 if val > 0 else -0.08),
            idx,
            f"{abs(val):.2f}x",
            va="center",
            ha=("left" if val > 0 else "right"),
            fontsize=8,
            fontweight="bold",
        )
    ax2.set_yticks(y_r)
    ax2.set_yticklabels(r_names, fontsize=8.5)
    ax2.set_xlim(-3.85, 4.7)
    ax2.set_xlabel("Association Lift (<- Do Not Read Y=1  |  High Priority Y>=4 ->)")
    ax2.set_title("(B) Top Mined Association Rules by Lift", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(FIGURES_DIR) / "fig4_clusters_and_rules.png", dpi=160)
    plt.close(fig)


def generate_report_figures(
    full: pd.DataFrame,
    pool: PoolPredictions,
    summary_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    rules_df: pd.DataFrame,
) -> None:
    """Bốn hình vào FIGURES_DIR: phân bố nhãn, đường cong keep, ablation trụ cột, cụm + luật."""
    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    _fig1_labels(full)
    _fig2_keep_curve(pool)
    _fig3_ablation(summary_df)
    _fig4_clusters_rules(cluster_df, rules_df)

"""Hình 5: cụm chủ đề tiêu đề thuần và luật 2–3 item có ích (từ bảng của scripts/build_dm_tables.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# ô 1, 2, 3 của bảng màu tham chiếu (dataviz): qua kiểm CVD mọi cặp; aqua < 3:1 nên mọi thanh có nhãn chữ
TOPIC_COLOR, NEG_COLOR, HIGH_COLOR = "#2a78d6", "#eb6834", "#1baf7a"


def _short_terms(top_terms: str, k: int = 3) -> str:
    """k term đầu, bỏ term mà mọi từ đã có trong các term đã chọn (vd "answer set" sau "answer", "set")."""
    chosen: list[str] = []
    seen: set[str] = set()
    for term in (t.strip() for t in top_terms.split(",")):
        words = set(term.split())
        if term and not words <= seen:
            chosen.append(term)
            seen |= words
        if len(chosen) == k:
            break
    return ", ".join(chosen)


def _bar_panel(ax, rows: pd.DataFrame, color: str, ref: tuple[float, str], title: str) -> None:
    """Thanh ngang `value` (%) theo `label`, nhãn `n` ở đầu thanh, vạch tham chiếu `ref` (giá trị, chữ)."""
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK)
    if rows.empty:
        ax.text(0.5, 0.5, "no productive rule", ha="center", va="center", color=INK_MUTED)
        ax.set_axis_off()
        return
    pos = range(len(rows))
    ax.barh(pos, rows["value"], height=0.55, color=color, zorder=2)
    backing = {
        "facecolor": SURFACE,
        "edgecolor": "none",
        "pad": 0.6,
    }  # nhãn nổi trên vạch tham chiếu
    for y, (value, n) in enumerate(zip(rows["value"], rows["n"], strict=True)):
        ax.text(
            value + 1.0,
            y,
            f"n={n}",
            va="center",
            fontsize=8,
            color=INK_MUTED,
            bbox=backing,
            zorder=4,
        )
    ax.axvline(ref[0], color=INK_MUTED, linestyle=(0, (3, 3)), linewidth=1, zorder=3)
    ax.text(ref[0], -0.95, f" {ref[1]} {ref[0]:.0f}%", va="center", fontsize=8, color=INK_MUTED)
    ax.set_yticks(list(pos), rows["label"], fontsize=8.5, color=INK)
    ax.set_ylim(-1.3, len(rows) - 0.5)
    ax.set_xlim(0, 112)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8.5)


def _rule_rows(rules: pd.DataFrame, group: str, col: str, top: int) -> tuple[pd.DataFrame, float]:
    """`top` luật đầu của nhóm (bảng đã xếp theo lift) và tỷ lệ nền của lớp (= confidence / lift)."""
    sel = rules[rules["rule_group"] == group].head(top)
    lift = rules[f"lift_{col}"]
    base = rules.loc[lift > 0, f"conf_{col}"] / lift[lift > 0]
    rows = pd.DataFrame(
        {"label": sel["itemset"], "value": 100 * sel[f"conf_{col}"], "n": sel["count"]}
    )
    return rows.iloc[::-1].reset_index(drop=True), 100 * float(base.median())


def export_dm_figure(
    topic_profiles: pd.DataFrame, itemset_rules: pd.DataFrame, out_path: str, top: int = 6
) -> None:
    """Ghi hình 3 khung: (A) tỷ lệ đáng đọc theo cụm chủ đề, (B, C) luật có ích -> nhãn 4–5 / nhãn 1.

    `topic_profiles` = export_cluster_profiles(cluster_col="topic_km12"); `itemset_rules` = export_itemset_rules.
    """
    topics = topic_profiles.sort_values("worthwhile_rate")
    overall = (topics["worthwhile_rate"] * topics["train_papers"]).sum() / topics[
        "train_papers"
    ].sum()
    topic_rows = pd.DataFrame(
        {
            "label": [_short_terms(t) for t in topics["top_terms"]],
            "value": 100 * topics["worthwhile_rate"].to_numpy(),
            "n": topics["train_papers"].to_numpy(),
        }
    )
    fig = plt.figure(figsize=(13, 9.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.35, wspace=0.55)
    _bar_panel(
        fig.add_subplot(grid[0, :]),
        topic_rows,
        TOPIC_COLOR,
        (100 * overall, "all training papers"),
        "(A) Title-only topic clusters (KMeans, k = 12): worthwhile rate (Label ≥ 2, % of train papers)",
    )
    high, high_base = _rule_rows(itemset_rules, "top_high_priority_4_5", "high_4_5", top)
    _bar_panel(
        fig.add_subplot(grid[1, 0]),
        high,
        HIGH_COLOR,
        (high_base, "base rate"),
        "(B) Productive 2–3-item rules → Label 4–5 (% of matching papers)",
    )
    neg, neg_base = _rule_rows(itemset_rules, "top_do_not_read_1", "do_not_read", top)
    _bar_panel(
        fig.add_subplot(grid[1, 1]),
        neg,
        NEG_COLOR,
        (neg_base, "base rate"),
        "(C) Productive 2–3-item rules → Label 1 (% of matching papers)",
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

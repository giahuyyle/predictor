from __future__ import annotations

import os
from pathlib import Path

from .data import PROJECT_ROOT

_CACHE_DIR = PROJECT_ROOT / ".cache"
_MPL_CACHE_DIR = _CACHE_DIR / "matplotlib"
_FONTCONFIG_CACHE_DIR = _CACHE_DIR / "fontconfig"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_FONTCONFIG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROUND_LABELS = {
    "round_of_32": "Round of 32",
    "round_of_16": "Round of 16",
    "quarterfinal": "Quarterfinals",
    "semifinal": "Semifinals",
    "final": "Final",
}


def plot_group_stage_odds(team_odds: pd.DataFrame, groups: pd.DataFrame, path: Path) -> None:
    ordered = groups.merge(team_odds, on=["team", "group"], how="left").sort_values(["group", "position"])
    labels = [f"{row.group} - {row.team}" for row in ordered.itertuples(index=False)]
    values = ordered["round_of_32"].fillna(0).to_numpy()
    colors = ["#146C94" if i % 4 < 2 else "#19A7CE" for i in range(len(values))]

    fig_height = max(10, len(values) * 0.22)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Round of 32 qualification probability")
    ax.set_title("2026 World Cup Group Stage Qualification Odds")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    for index, value in enumerate(values):
        ax.text(min(value + 0.01, 0.98), index, f"{value:.0%}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_group_stage_matches(group_matches: pd.DataFrame, path: Path) -> None:
    groups = sorted(group_matches["group"].unique())
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    axes_flat = axes.ravel()

    for axis, group in zip(axes_flat, groups):
        group_df = group_matches[group_matches["group"] == group].sort_values("date")
        axis.axis("off")
        axis.set_title(f"Group {group}", loc="left", fontweight="bold")
        rows = []
        for row in group_df.itertuples(index=False):
            probability = max(
                row.home_win_probability,
                row.draw_probability,
                row.away_win_probability,
            )
            rows.append(
                [
                    row.date[5:],
                    f"{row.home_team} vs {row.away_team}",
                    f"{row.predicted_home_score}-{row.predicted_away_score}",
                    f"H {row.home_win_probability:.0%} / D {row.draw_probability:.0%} / A {row.away_win_probability:.0%}",
                    f"{probability:.0%}",
                ]
            )
        table = axis.table(
            cellText=rows,
            colLabels=["Date", "Fixture", "Pred", "Odds", "Top"],
            loc="center",
            cellLoc="left",
            colWidths=[0.12, 0.38, 0.12, 0.28, 0.10],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1, 1.55)

    for axis in axes_flat[len(groups) :]:
        axis.axis("off")

    fig.suptitle("2026 World Cup Group Stage Match Predictions", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_playoff_bracket(knockout_matches: pd.DataFrame, path: Path) -> None:
    round_order = ["round_of_32", "round_of_16", "quarterfinal", "semifinal", "final"]
    match_counts = {
        round_name: len(knockout_matches[knockout_matches["round"] == round_name])
        for round_name in round_order
    }
    y_positions: dict[tuple[str, int], float] = {}

    for round_name in round_order:
        count = match_counts[round_name]
        spacing = 32 / count
        y_positions.update({(round_name, i + 1): (i + 0.5) * spacing for i in range(count)})

    fig, ax = plt.subplots(figsize=(18, 12))
    ax.axis("off")
    x_positions = {round_name: index * 3.4 for index, round_name in enumerate(round_order)}

    for round_name in round_order:
        round_df = knockout_matches[knockout_matches["round"] == round_name].sort_values("match")
        x = x_positions[round_name]
        ax.text(x, 33.2, ROUND_LABELS[round_name], ha="center", va="bottom", fontweight="bold", fontsize=12)

        for row in round_df.itertuples(index=False):
            y = y_positions[(round_name, row.match)]
            label = (
                f"{row.home_team} ({row.home_participant_probability:.0%})\n"
                f"{row.away_team} ({row.away_participant_probability:.0%})\n"
                f"Winner: {row.likely_winner} {row.winner_probability:.0%}"
            )
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
            )

    for left_round, right_round in zip(round_order[:-1], round_order[1:]):
        left_count = match_counts[left_round]
        x1 = x_positions[left_round] + 1.15
        x2 = x_positions[right_round] - 1.15
        for index in range(1, left_count + 1):
            right_index = (index + 1) // 2
            y1 = y_positions[(left_round, index)]
            y2 = y_positions[(right_round, right_index)]
            ax.plot([x1, x2], [y1, y2], color="#64748B", linewidth=1.1)

    final_row = knockout_matches[knockout_matches["round"] == "final"].iloc[0]
    ax.text(
        x_positions["final"] + 2.6,
        y_positions[("final", 1)],
        f"Champion\n{final_row.likely_winner}\n{final_row.winner_probability:.0%}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#DBEAFE", "edgecolor": "#2563EB"},
    )
    ax.set_ylim(0, 34)
    ax.set_xlim(-1.5, x_positions["final"] + 4.5)
    fig.suptitle("Most Likely 2026 World Cup Playoff Bracket", fontsize=18, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

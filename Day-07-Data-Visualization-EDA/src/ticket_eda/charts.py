"""Create labeled, deterministic static charts for ticket EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator

from ticket_eda.profile import DataProfile
from ticket_wrangling.schema import CATEGORY_ORDER

FIGURE_NAMES = (
    "category_counts",
    "resolution_distribution",
    "rating_distribution",
    "resolution_by_category",
    "hours_vs_rating",
    "missingness",
)


def _finish(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _empty_axis(ax: plt.Axes, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()


def create_charts(
    frame: pd.DataFrame,
    profile: DataProfile,
    output_dir: Path,
) -> Dict[str, Path]:
    """Save six charts; always close figures so repeated runs do not leak them."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    outputs: Dict[str, Path] = {}

    categories = profile.categorical_counts.query("field == 'category'")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if categories.empty or not len(frame):
        _empty_axis(ax, "No cleaned tickets to count")
    else:
        sns.barplot(
            data=categories,
            x="value",
            y="tickets",
            order=list(CATEGORY_ORDER),
            color="#4c78a8",
            ax=ax,
        )
        ax.set_title(f"Tickets by category (n={len(frame)})")
        ax.set_xlabel("Category")
        ax.set_ylabel("Tickets")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    path = output_dir / "category_counts.png"
    _finish(fig, path)
    outputs["category_counts"] = path

    hours = frame["resolution_time_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if hours.empty:
        _empty_axis(ax, "No recorded resolution times")
    else:
        sns.histplot(x=hours.astype(float), bins="auto", color="#4c78a8", ax=ax)
        ax.set_title(f"Resolution-time distribution (n={len(hours)})")
        ax.set_xlabel("Resolution time (hours)")
        ax.set_ylabel("Tickets")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    path = output_dir / "resolution_distribution.png"
    _finish(fig, path)
    outputs["resolution_distribution"] = path

    ratings = profile.rating_distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if not len(frame):
        _empty_axis(ax, "No cleaned tickets to rate")
    else:
        sns.barplot(
            data=ratings,
            x="rating",
            y="tickets",
            order=["1", "2", "3", "4", "5", "unrated"],
            color="#72b7b2",
            ax=ax,
        )
        ax.set_title(f"Customer-rating distribution (n={len(frame)})")
        ax.set_xlabel("Rating")
        ax.set_ylabel("Tickets")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    path = output_dir / "rating_distribution.png"
    _finish(fig, path)
    outputs["rating_distribution"] = path

    by_category = frame.dropna(subset=["resolution_time_hours"])
    order = [category for category in CATEGORY_ORDER if category in set(by_category["category"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if by_category.empty:
        _empty_axis(ax, "No recorded resolution times")
    else:
        sns.boxplot(
            data=by_category,
            x="category",
            y="resolution_time_hours",
            order=order,
            color="#b8cce4",
            showfliers=True,
            ax=ax,
        )
        sns.stripplot(
            data=by_category,
            x="category",
            y="resolution_time_hours",
            order=order,
            color="#333333",
            size=5,
            jitter=False,
            ax=ax,
        )
        ax.set_title(f"Resolution time by category (n={len(by_category)})")
        ax.set_xlabel("Category")
        ax.set_ylabel("Resolution time (hours)")
        ax.set_ylim(bottom=0)
    path = output_dir / "resolution_by_category.png"
    _finish(fig, path)
    outputs["resolution_by_category"] = path

    pairs = frame.dropna(subset=["resolution_time_hours", "customer_rating"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if pairs.empty:
        _empty_axis(ax, "No complete rating / resolution-time pairs")
    else:
        sns.scatterplot(
            data=pairs,
            x="customer_rating",
            y="resolution_time_hours",
            hue="category",
            hue_order=[category for category in CATEGORY_ORDER if category in set(pairs["category"])],
            s=80,
            ax=ax,
        )
        ax.set_title(f"Rating and resolution time (n={len(pairs)})")
        ax.set_xlabel("Customer rating (1–5)")
        ax.set_ylabel("Resolution time (hours)")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(bottom=0)
        ax.legend(title="Category", frameon=True)
    path = output_dir / "hours_vs_rating.png"
    _finish(fig, path)
    outputs["hours_vs_rating"] = path

    missing = profile.missingness.sort_values(
        ["missing", "column"], ascending=[False, True], kind="stable"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    if missing.empty:
        _empty_axis(ax, "No columns to profile")
    else:
        sns.barplot(
            data=missing,
            x="missing",
            y="column",
            color="#f58518",
            ax=ax,
        )
        ax.set_title(f"Missing values by field (n={len(frame)})")
        ax.set_xlabel("Missing tickets")
        ax.set_ylabel("Field")
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    path = output_dir / "missingness.png"
    _finish(fig, path)
    outputs["missingness"] = path

    return outputs

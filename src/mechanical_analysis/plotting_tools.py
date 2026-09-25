"""Plotting helpers for curves and grouped summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_curve(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    output_path: str | Path | None = None,
    fit_region: pd.DataFrame | None = None,
):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot(data[x_col], data[y_col], color="black", linewidth=1.5)
    if fit_region is not None:
        ax.scatter(fit_region[x_col], fit_region[y_col], color="#c1121f", s=18, zorder=3)
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(alpha=0.25)
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_group_summary(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    title: str,
    ylabel: str,
    colors: dict[str, str] | None = None,
    output_path: str | Path | None = None,
):
    groups = list(df[group_col].dropna().unique())
    values = [df.loc[df[group_col] == group, value_col].dropna().to_numpy() for group in groups]
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 1.3), 4.5), dpi=150)
    box = ax.boxplot(values, tick_labels=groups, patch_artist=True, showmeans=True)
    for patch, group in zip(box["boxes"], groups):
        patch.set_facecolor((colors or {}).get(group, "#ffffff"))
        patch.set_edgecolor("black")
    rng = np.random.default_rng(7)
    for idx, group_values in enumerate(values, start=1):
        ax.scatter(
            np.full(len(group_values), idx) + rng.normal(0, 0.035, len(group_values)),
            group_values,
            color="black",
            alpha=0.75,
            s=25,
            zorder=3,
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelrotation=25)
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_facets_same_and_free_scale(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str,
    output_dir: str | Path,
    base_name: str,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = list(df[group_col].dropna().unique())
    y_limits = (df[y_col].min(), df[y_col].max())

    for same_scale in (True, False):
        fig, axes = plt.subplots(len(groups), 1, figsize=(7, max(3, 2.2 * len(groups))), dpi=150)
        if len(groups) == 1:
            axes = [axes]
        for ax, group in zip(axes, groups):
            subset = df[df[group_col] == group]
            ax.plot(subset[x_col], subset[y_col], linewidth=1.2)
            ax.set_title(str(group))
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            if same_scale:
                ax.set_ylim(*y_limits)
            ax.grid(alpha=0.25)
        suffix = "same_scale" if same_scale else "free_scale"
        fig.tight_layout()
        fig.savefig(output_dir / f"{base_name}_{suffix}.png", dpi=300)
        plt.close(fig)

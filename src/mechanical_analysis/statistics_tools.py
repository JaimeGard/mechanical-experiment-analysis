"""Reusable statistical analysis helpers."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def descriptive_statistics(df: pd.DataFrame, value_col: str, group_col: str) -> pd.DataFrame:
    return (
        df.groupby(group_col)[value_col]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )


def one_way_anova_tukey(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    groups = [group[value_col].dropna().to_numpy() for _, group in df.groupby(group_col)]
    labels = [label for label, _ in df.groupby(group_col)]
    valid = [(label, group) for label, group in zip(labels, groups) if len(group) >= 2]
    if len(valid) < 2:
        raise ValueError("ANOVA requiere al menos dos grupos con dos o mas valores.")
    labels, groups = zip(*valid)
    f_value, p_value = stats.f_oneway(*groups)
    tukey = stats.tukey_hsd(*groups)
    rows = []
    for i, j in combinations(range(len(labels)), 2):
        rows.append(
            {
                "group_a": labels[i],
                "group_b": labels[j],
                "p_value": float(tukey.pvalue[i, j]),
            }
        )
    return {
        "omnibus": {"test": "one-way ANOVA", "statistic": float(f_value), "p_value": float(p_value)},
        "posthoc": pd.DataFrame(rows),
    }


def welch_anova_pairwise(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    labels = [label for label, _ in df.groupby(group_col)]
    groups = [group[value_col].dropna().to_numpy() for _, group in df.groupby(group_col)]
    valid = [(label, group) for label, group in zip(labels, groups) if len(group) >= 2]
    if len(valid) < 2:
        raise ValueError("Welch ANOVA requiere al menos dos grupos con dos o mas valores.")
    labels, groups = zip(*valid)
    groups = list(groups)
    labels = list(labels)
    omnibus = welch_anova(groups)
    rows = []
    raw_p = []
    for i, j in combinations(range(len(labels)), 2):
        t_stat, p_value = stats.ttest_ind(groups[i], groups[j], equal_var=False, nan_policy="omit")
        raw_p.append(float(p_value))
        rows.append({"group_a": labels[i], "group_b": labels[j], "t": float(t_stat), "p_raw": float(p_value)})
    adjusted = holm_adjust(raw_p)
    for row, p_adj in zip(rows, adjusted):
        row["p_value"] = p_adj
    return {"omnibus": omnibus, "posthoc": pd.DataFrame(rows)}


def welch_anova(groups: list[np.ndarray]) -> dict:
    means = np.array([np.mean(group) for group in groups], dtype=float)
    variances = np.array([np.var(group, ddof=1) for group in groups], dtype=float)
    sizes = np.array([len(group) for group in groups], dtype=float)
    if len(groups) < 2 or np.any(sizes < 2):
        raise ValueError("Welch ANOVA requiere al menos dos grupos con dos o mas valores.")
    if np.any(variances <= 0):
        raise ValueError("Welch ANOVA no es valido con varianza cero en uno o mas grupos.")
    weights = sizes / variances
    weighted_mean = np.sum(weights * means) / np.sum(weights)
    k = len(groups)
    numerator = np.sum(weights * (means - weighted_mean) ** 2) / (k - 1)
    correction = 1 + (2 * (k - 2) / (k**2 - 1)) * np.sum((1 / (sizes - 1)) * (1 - weights / np.sum(weights)) ** 2)
    f_value = numerator / correction
    df_num = k - 1
    df_den = (k**2 - 1) / (3 * np.sum((1 / (sizes - 1)) * (1 - weights / np.sum(weights)) ** 2))
    p_value = stats.f.sf(f_value, df_num, df_den)
    return {"test": "Welch ANOVA", "statistic": float(f_value), "p_value": float(p_value), "df_num": float(df_num), "df_den": float(df_den)}


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running_max = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted.tolist()

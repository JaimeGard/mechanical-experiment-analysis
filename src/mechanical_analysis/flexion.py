"""Flexion/bending analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
except ImportError:  # pragma: no cover
    sm = None
    ols = None


@dataclass
class ThreePointBendingGeometry:
    """Rectangular specimen geometry for three-point bending.

    Units:
    - span_mm, width_mm, thickness_mm: mm
    - force: N
    - displacement: mm
    Resulting stress is MPa because N/mm^2 = MPa.
    """

    span_mm: float
    width_mm: float
    thickness_mm: float


def flexural_curve_from_force_displacement(
    df: pd.DataFrame,
    force_col: str,
    displacement_col: str,
    geometry: ThreePointBendingGeometry,
) -> pd.DataFrame:
    force = pd.to_numeric(df[force_col], errors="coerce")
    displacement = pd.to_numeric(df[displacement_col], errors="coerce")
    span = geometry.span_mm
    width = geometry.width_mm
    thickness = geometry.thickness_mm

    stress = 3 * force * span / (2 * width * thickness**2)
    strain = 6 * displacement * thickness / span**2
    return pd.DataFrame(
        {
            "source_index": df.index,
            "flexural_strain": strain,
            "flexural_stress_mpa": stress,
            "force_n": force,
            "displacement_mm": displacement,
        }
    ).replace([np.inf, -np.inf], np.nan)


def flexural_properties(curve: pd.DataFrame, fit_min_fraction=0.10, fit_max_fraction=0.40) -> dict:
    valid = curve[["flexural_strain", "flexural_stress_mpa"]].dropna()
    if len(valid) < 3:
        raise ValueError("Se requieren al menos 3 puntos validos para analizar flexion.")

    max_index = valid["flexural_stress_mpa"].idxmax()
    max_stress = float(valid.loc[max_index, "flexural_stress_mpa"])
    fit_region = valid[
        valid["flexural_stress_mpa"].between(fit_min_fraction * max_stress, fit_max_fraction * max_stress)
    ]
    if len(fit_region) < 3:
        raise ValueError("La region elastica de flexion tiene menos de 3 puntos.")

    slope, intercept, r_value, _p_value, _std_err = stats.linregress(
        fit_region["flexural_strain"], fit_region["flexural_stress_mpa"]
    )
    return {
        "flexural_modulus_mpa": float(slope),
        "flexural_fit_intercept_mpa": float(intercept),
        "flexural_fit_r2": float(r_value**2),
        "max_flexural_stress_mpa": max_stress,
        "strain_at_max_flexural_stress": float(valid.loc[max_index, "flexural_strain"]),
        "energy_mpa": float(np.trapezoid(valid["flexural_stress_mpa"], valid["flexural_strain"])),
        "fit_start_index": int(fit_region.index.min()),
        "fit_end_index": int(fit_region.index.max()),
    }


def summarize_factorial_data(df: pd.DataFrame, value_col: str, factor_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(factor_cols)[value_col]
        .agg(mean="mean", std="std", n="count", median="median")
        .reset_index()
    )


def two_way_anova(df: pd.DataFrame, value_col: str, factor_a: str, factor_b: str) -> pd.DataFrame:
    model_data = df[[value_col, factor_a, factor_b]].dropna().copy()
    if model_data[factor_a].nunique() < 2 or model_data[factor_b].nunique() < 2:
        raise ValueError("ANOVA de dos vias requiere al menos dos niveles por factor.")

    if sm is not None and ols is not None:
        model = ols(f"Q('{value_col}') ~ C(Q('{factor_a}')) * C(Q('{factor_b}'))", data=model_data).fit()
        return sm.stats.anova_lm(model, typ=2)

    return two_way_anova_fallback(model_data, value_col, factor_a, factor_b)


def two_way_anova_fallback(df: pd.DataFrame, value_col: str, factor_a: str, factor_b: str) -> pd.DataFrame:
    y = df[value_col].to_numpy(dtype=float)
    full = _design_matrix(df, factor_a, factor_b)
    tests = {
        factor_a: _design_matrix(df, factor_a, factor_b, include_a=False),
        factor_b: _design_matrix(df, factor_a, factor_b, include_b=False),
        f"{factor_a}:{factor_b}": _design_matrix(df, factor_a, factor_b, include_interaction=False),
    }
    rows = []
    for effect, reduced in tests.items():
        ss, f_value, p_value, df_effect = _partial_f_test(y, full, reduced)
        rows.append({"sum_sq": ss, "df": df_effect, "F": f_value, "PR(>F)": p_value})
    rss, df_resid = _fit_rss(y, full)
    rows.append({"sum_sq": rss, "df": df_resid, "F": np.nan, "PR(>F)": np.nan})
    return pd.DataFrame(rows, index=[*tests.keys(), "Residual"])


def tukey_by_combined_group(df: pd.DataFrame, value_col: str, factor_cols: list[str]) -> pd.DataFrame:
    data = df[[value_col, *factor_cols]].dropna().copy()
    data["Group"] = data[factor_cols].astype(str).agg(" ".join, axis=1)
    labels = []
    groups = []
    for label, group in data.groupby("Group"):
        values = group[value_col].dropna().to_numpy()
        if len(values) >= 2:
            labels.append(label)
            groups.append(values)
    if len(groups) < 2:
        raise ValueError("Tukey requiere al menos dos grupos con dos o mas valores.")

    result = stats.tukey_hsd(*groups)
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            p_value = float(result.pvalue[i, j])
            rows.append(
                {
                    "group_a": labels[i],
                    "group_b": labels[j],
                    "p_value": p_value,
                    "significance": p_to_stars(p_value),
                }
            )
    return pd.DataFrame(rows)


def weibull_analysis(values) -> tuple[pd.DataFrame, dict]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 3:
        raise ValueError("Weibull requiere al menos 3 valores positivos.")

    values_sorted = np.sort(values)
    ranks = np.arange(1, len(values_sorted) + 1)
    probability_failure = (ranks - 0.5) / len(values_sorted)
    x = np.log(values_sorted)
    y = np.log(np.log(1 / (1 - probability_failure)))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    characteristic_strength = float(np.exp(-intercept / slope))
    table = pd.DataFrame(
        {
            "value": values_sorted,
            "rank": ranks,
            "probability_failure": probability_failure,
            "ln_value": x,
            "lnln": y,
        }
    )
    summary = {
        "weibull_modulus": float(slope),
        "characteristic_strength": characteristic_strength,
        "r2": float(r_value**2),
        "intercept": float(intercept),
        "p_value": float(p_value),
        "std_err": float(std_err),
    }
    return table, summary


def weibull_by_group(df: pd.DataFrame, value_col: str, group_col: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    summaries = []
    tables = {}
    for group, subset in df.groupby(group_col):
        table, summary = weibull_analysis(subset[value_col])
        summary["group"] = group
        summaries.append(summary)
        tables[str(group)] = table
    return pd.DataFrame(summaries), tables


def p_to_stars(p_value: float) -> str:
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def _design_matrix(df, factor_a, factor_b, include_a=True, include_b=True, include_interaction=True):
    columns = [np.ones(len(df))]
    a = pd.get_dummies(df[factor_a], prefix=factor_a, drop_first=True, dtype=float)
    b = pd.get_dummies(df[factor_b], prefix=factor_b, drop_first=True, dtype=float)
    if include_a:
        columns.extend(a[col].to_numpy() for col in a.columns)
    if include_b:
        columns.extend(b[col].to_numpy() for col in b.columns)
    if include_interaction:
        for a_col in a.columns:
            for b_col in b.columns:
                columns.append((a[a_col] * b[b_col]).to_numpy())
    return np.column_stack(columns)


def _fit_rss(y, x):
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ coefficients
    return float(np.sum(residuals**2)), len(y) - np.linalg.matrix_rank(x)


def _partial_f_test(y, full_x, reduced_x):
    full_rss, full_df = _fit_rss(y, full_x)
    reduced_rss, reduced_df = _fit_rss(y, reduced_x)
    df_effect = reduced_df - full_df
    if df_effect <= 0 or full_df <= 0:
        return np.nan, np.nan, np.nan, df_effect
    ss = reduced_rss - full_rss
    f_value = (ss / df_effect) / (full_rss / full_df)
    p_value = stats.f.sf(f_value, df_effect, full_df)
    return ss, float(f_value), float(p_value), df_effect

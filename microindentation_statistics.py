# -*- coding: utf-8 -*-
"""
Analisis estadistico y graficos para dureza y modulo elastico.

El script lee all_data.csv, extrae factores experimentales desde la columna
Folder, revisa supuestos basicos, ejecuta ANOVA de una via por carpeta y,
si statsmodels esta instalado, ANOVA factorial:

    variable ~ Factor_A + Factor_B + Factor_A:Factor_B
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
except ImportError:  # pragma: no cover - depende del entorno local.
    sm = None
    ols = None


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "all_data.csv"
OUTPUT_FILE = SCRIPT_DIR / "anova_hardness_eop.png"
SUMMARY_FILE = SCRIPT_DIR / "statistical_summary.csv"

CONDITION_COLUMN = "Folder"
FACTOR_A_COLUMN = "Factor_A"
FACTOR_B_COLUMN = "Factor_B"
CONDITION_ORDER = ["Wildtype_Z1", "Industrial_Z1", "Wildtype_Z2", "Industrial_Z2"]
CONDITION_LABELS = {
    "Wildtype_Z1": "Wildtype Z1",
    "Industrial_Z1": "Industrial Z1",
    "Wildtype_Z2": "Wildtype Z2",
    "Industrial_Z2": "Industrial Z2",
}
CONDITION_COLORS = {
    "Wildtype_Z1": "#646464",
    "Industrial_Z1": "#ffffff",
    "Wildtype_Z2": "#8f8f8f",
    "Industrial_Z2": "#ffffff",
}
VARIABLES = ["Hardness", "E_op"]
VARIABLE_LABELS = {
    "Hardness": "Hardness",
    "E_op": "Young's modulus",
}
VARIABLE_UNITS = {
    "Hardness": "Hardness, H (MPa)",
    "E_op": "Young's modulus, E (MPa)",
}


def load_data(data_file):
    if not data_file.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {data_file}")

    data = pd.read_csv(data_file)
    required_columns = [CONDITION_COLUMN, *VARIABLES]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Faltan columnas en {data_file.name}: {missing_columns}")

    for variable in VARIABLES:
        data[variable] = pd.to_numeric(data[variable], errors="coerce")

    data = data.dropna(subset=required_columns).copy()
    if data.empty:
        raise ValueError("No hay datos validos para realizar el analisis.")

    factors = data[CONDITION_COLUMN].apply(parse_folder_factors)
    data[FACTOR_A_COLUMN] = factors.apply(lambda item: item[0])
    data[FACTOR_B_COLUMN] = factors.apply(lambda item: item[1])

    return data


def parse_folder_factors(folder):
    folder = str(folder).replace("\\", "/")
    if "/" in folder:
        first, second = folder.split("/", 1)
        return first, second

    old_match = pd.Series([folder]).str.extract(r"^(Wildtype|Industrial)_(Z\d+)$", expand=True)
    if not old_match.isna().any(axis=None):
        return old_match.iloc[0, 0], old_match.iloc[0, 1]

    return folder, "all"


def available_conditions(data):
    available = list(data[CONDITION_COLUMN].unique())
    conditions = [condition for condition in CONDITION_ORDER if condition in available]
    conditions.extend(condition for condition in sorted(available) if condition not in conditions)
    return conditions


def values_by_condition(data, variable, conditions):
    return [
        data.loc[data[CONDITION_COLUMN] == condition, variable].dropna().to_numpy()
        for condition in conditions
    ]


def condition_label(condition):
    return CONDITION_LABELS.get(condition, str(condition).replace("_", " ").replace("/", " / "))


def format_p_value(p_value):
    if not np.isfinite(p_value):
        return "p = N/A"
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.4f}"


def p_value_to_stars(p_value):
    if not np.isfinite(p_value) or p_value >= 0.05:
        return "ns"
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def one_way_anova(data, variable, conditions):
    groups = values_by_condition(data, variable, conditions)
    valid_groups = [group for group in groups if len(group) >= 2]
    if len(valid_groups) < 2:
        return np.nan, np.nan
    return stats.f_oneway(*valid_groups)


def assumption_tests(data, variable, conditions):
    rows = []
    for condition, values in zip(conditions, values_by_condition(data, variable, conditions)):
        if len(values) >= 3:
            statistic, p_value = stats.shapiro(values)
            rows.append(
                {
                    "Variable": variable,
                    "Test": "Shapiro-Wilk",
                    "Group": condition,
                    "Statistic": statistic,
                    "p-value": p_value,
                }
            )

    valid_groups = [values for values in values_by_condition(data, variable, conditions) if len(values) >= 2]
    if len(valid_groups) >= 2:
        statistic, p_value = stats.levene(*valid_groups, center="median")
        rows.append(
            {
                "Variable": variable,
                "Test": "Levene median",
                "Group": "all conditions",
                "Statistic": statistic,
                "p-value": p_value,
            }
        )
    return rows


def tukey_pairs(data, variable, conditions, include_not_significant=False):
    groups = values_by_condition(data, variable, conditions)
    if len([group for group in groups if len(group) >= 2]) != len(groups):
        return []

    result = stats.tukey_hsd(*groups)
    pairs = []
    for first_index in range(len(groups)):
        for second_index in range(first_index + 1, len(groups)):
            p_value = float(result.pvalue[first_index, second_index])
            stars = p_value_to_stars(p_value)
            if include_not_significant or stars != "ns":
                label = f"{condition_label(conditions[first_index])} vs {condition_label(conditions[second_index])}"
                pairs.append((first_index + 1, second_index + 1, p_value, stars, label))
    return pairs


def factorial_anova(data, variable):
    if sm is None or ols is None:
        return factorial_anova_fallback(data, variable)

    model_data = data[[variable, FACTOR_A_COLUMN, FACTOR_B_COLUMN]].dropna().copy()
    if model_data[FACTOR_A_COLUMN].nunique() < 2 or model_data[FACTOR_B_COLUMN].nunique() < 2:
        return None

    model = ols(
        f"Q('{variable}') ~ C(Q('{FACTOR_A_COLUMN}')) * C(Q('{FACTOR_B_COLUMN}'))",
        data=model_data,
    ).fit()
    return sm.stats.anova_lm(model, typ=2)


def design_matrix(model_data, include_condition=True, include_zone=True, include_interaction=True):
    columns = [np.ones(len(model_data))]
    names = ["Intercept"]

    condition = pd.get_dummies(model_data[FACTOR_A_COLUMN], prefix=FACTOR_A_COLUMN, drop_first=True, dtype=float)
    zone = pd.get_dummies(model_data[FACTOR_B_COLUMN], prefix=FACTOR_B_COLUMN, drop_first=True, dtype=float)

    if include_condition:
        for name in condition.columns:
            columns.append(condition[name].to_numpy())
            names.append(name)

    if include_zone:
        for name in zone.columns:
            columns.append(zone[name].to_numpy())
            names.append(name)

    if include_interaction:
        for condition_name in condition.columns:
            for zone_name in zone.columns:
                columns.append((condition[condition_name] * zone[zone_name]).to_numpy())
                names.append(f"{condition_name}:{zone_name}")

    return np.column_stack(columns), names


def fit_ols_rss(y, x):
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ coefficients
    rank = np.linalg.matrix_rank(x)
    rss = float(np.sum(residuals**2))
    df_resid = len(y) - rank
    return rss, df_resid


def partial_f_test(y, full_x, reduced_x):
    full_rss, full_df_resid = fit_ols_rss(y, full_x)
    reduced_rss, reduced_df_resid = fit_ols_rss(y, reduced_x)
    df_effect = reduced_df_resid - full_df_resid
    if df_effect <= 0 or full_df_resid <= 0:
        return np.nan, np.nan, np.nan, df_effect
    effect_ss = reduced_rss - full_rss
    ms_effect = effect_ss / df_effect
    ms_error = full_rss / full_df_resid
    if ms_error <= 0:
        return effect_ss, np.nan, np.nan, df_effect
    f_value = ms_effect / ms_error
    p_value = stats.f.sf(f_value, df_effect, full_df_resid)
    return effect_ss, f_value, p_value, df_effect


def factorial_anova_fallback(data, variable):
    model_data = data[[variable, FACTOR_A_COLUMN, FACTOR_B_COLUMN]].dropna().copy()
    if model_data[FACTOR_A_COLUMN].nunique() < 2 or model_data[FACTOR_B_COLUMN].nunique() < 2:
        return None

    y = model_data[variable].to_numpy(dtype=float)
    full_x, _names = design_matrix(model_data)
    tests = {
        f"C({FACTOR_A_COLUMN})": design_matrix(model_data, include_condition=False)[0],
        f"C({FACTOR_B_COLUMN})": design_matrix(model_data, include_zone=False)[0],
        f"C({FACTOR_A_COLUMN}):C({FACTOR_B_COLUMN})": design_matrix(model_data, include_interaction=False)[0],
    }

    rows = []
    for effect, reduced_x in tests.items():
        effect_ss, f_value, p_value, df_effect = partial_f_test(y, full_x, reduced_x)
        rows.append(
            {
                "sum_sq": effect_ss,
                "df": df_effect,
                "F": f_value,
                "PR(>F)": p_value,
            }
        )
    full_rss, full_df_resid = fit_ols_rss(y, full_x)
    rows.append({"sum_sq": full_rss, "df": full_df_resid, "F": np.nan, "PR(>F)": np.nan})
    return pd.DataFrame(rows, index=[*tests.keys(), "Residual"])


def add_significance_brackets(ax, pairs):
    if not pairs:
        return

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    bracket_height = y_range * 0.02
    level_step = y_range * 0.08
    start_y = y_max + y_range * 0.03

    for level, (x1, x2, _p_value, stars, label) in enumerate(pairs):
        y = start_y + level * level_step
        ax.plot(
            [x1, x1, x2, x2],
            [y, y + bracket_height, y + bracket_height, y],
            color="black",
            linewidth=1.2,
            clip_on=False,
        )
        ax.text(
            (x1 + x2) / 2,
            y + bracket_height,
            f"{label}: {stars}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_ylim(y_min, start_y + len(pairs) * level_step + y_range * 0.05)


def plot_variable(ax, data, variable, conditions):
    values = values_by_condition(data, variable, conditions)
    labels = [condition_label(condition) for condition in conditions]

    ax.boxplot(
        values,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markersize": 5,
        },
        boxprops={"facecolor": "#ffffff", "edgecolor": "black"},
        medianprops={"color": "#c1121f", "linewidth": 2},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
    )
    for box, condition in zip(ax.patches, conditions):
        box.set_facecolor(CONDITION_COLORS.get(condition, "#ffffff"))
        box.set_edgecolor("black")

    rng = np.random.default_rng(7)
    for index, group in enumerate(values, start=1):
        jitter = rng.normal(0, 0.035, size=len(group))
        ax.scatter(
            np.full(len(group), index) + jitter,
            group,
            color="black",
            alpha=0.75,
            s=28,
            zorder=3,
        )

    f_value, p_value = one_way_anova(data, variable, conditions)
    subtitle = (
        f"One-way ANOVA: F = {f_value:.3f}, {format_p_value(p_value)}"
        if np.isfinite(f_value)
        else "ANOVA no disponible"
    )
    add_significance_brackets(ax, tukey_pairs(data, variable, conditions))

    ax.set_title(f"{VARIABLE_LABELS.get(variable, variable)}\n{subtitle}")
    ax.set_xlabel("Condition and zone")
    ax.set_ylabel(VARIABLE_UNITS.get(variable, variable))
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelrotation=20)


def print_and_collect_summary(data, conditions):
    summary_rows = []
    print("\nResumen por condicion")
    print("-" * 72)

    for variable in VARIABLES:
        summary = (
            data.groupby(CONDITION_COLUMN)[variable]
            .agg(["count", "mean", "std", "median"])
            .reindex(conditions)
        )
        f_value, p_value = one_way_anova(data, variable, conditions)
        print(f"\n{VARIABLE_LABELS.get(variable, variable)} ({variable})")
        print(summary)
        print(f"ANOVA una via: F = {f_value:.4f}, {format_p_value(p_value)}")

        for condition, row in summary.iterrows():
            summary_rows.append(
                {
                    "Variable": variable,
                    "Analysis": "descriptive",
                    "Group": condition,
                    "Statistic": "mean",
                    "Value": row["mean"],
                    "p-value": np.nan,
                }
            )

        summary_rows.append(
            {
                "Variable": variable,
                "Analysis": "one-way ANOVA",
                "Group": "all conditions",
                "Statistic": "F",
                "Value": f_value,
                "p-value": p_value,
            }
        )

        print("\nSupuestos:")
        for row in assumption_tests(data, variable, conditions):
            print(
                f"  {row['Test']} ({row['Group']}): "
                f"stat = {row['Statistic']:.4f}, {format_p_value(row['p-value'])}"
            )
            summary_rows.append(
                {
                    "Variable": variable,
                    "Analysis": row["Test"],
                    "Group": row["Group"],
                    "Statistic": "statistic",
                    "Value": row["Statistic"],
                    "p-value": row["p-value"],
                }
            )

        print("\nPost hoc Tukey HSD:")
        pairs = tukey_pairs(data, variable, conditions, include_not_significant=True)
        for _x1, _x2, p_pair, stars, label in pairs:
            print(f"  {label}: {format_p_value(p_pair)} ({stars})")
            summary_rows.append(
                {
                    "Variable": variable,
                    "Analysis": "Tukey HSD",
                    "Group": label,
                    "Statistic": "p-value",
                    "Value": np.nan,
                    "p-value": p_pair,
                }
            )

        anova_table = factorial_anova(data, variable)
        if anova_table is None:
            print("\nANOVA factorial: no disponible; instala statsmodels para este analisis.")
        else:
            print(f"\nANOVA factorial {FACTOR_A_COLUMN} * {FACTOR_B_COLUMN}:")
            print(anova_table)
            for effect, row in anova_table.iterrows():
                summary_rows.append(
                    {
                        "Variable": variable,
                        "Analysis": "factorial ANOVA",
                        "Group": effect,
                        "Statistic": "F",
                        "Value": row.get("F", np.nan),
                        "p-value": row.get("PR(>F)", np.nan),
                    }
                )

    return pd.DataFrame(summary_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Genera estadistica y graficos para Hardness y E_op."
    )
    parser.add_argument("--data-file", type=Path, default=DATA_FILE)
    parser.add_argument("--output-file", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--summary-file", type=Path, default=SUMMARY_FILE)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    data = load_data(args.data_file)
    conditions = available_conditions(data)
    if len(conditions) < 2:
        raise ValueError("Se requieren al menos dos condiciones para comparar.")

    summary = print_and_collect_summary(data, conditions)
    summary.to_csv(args.summary_file, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
    for ax, variable in zip(axes, VARIABLES):
        plot_variable(ax, data, variable, conditions)

    fig.suptitle("Mechanical comparison between experimental groups", fontsize=16, fontweight="bold")
    fig.supxlabel(
        "Points = individual replicates; black diamond = mean; red line = median. "
        "Brackets show Tukey HSD significant pairwise comparisons only.",
        fontsize=9,
    )
    fig.savefig(args.output_file, dpi=300)

    if args.show:
        plt.show()
    else:
        plt.close(fig)

    print(f"\nGrafico guardado en: {args.output_file}")
    print(f"Resumen estadistico guardado en: {args.summary_file}")


if __name__ == "__main__":
    main()

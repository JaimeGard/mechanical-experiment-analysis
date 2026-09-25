# -*- coding: utf-8 -*-
"""
ANOVA de una via para comparar Hardness y E_op entre condiciones.

El script lee all_data.csv, usa la columna "Folder" como condicion
y genera una figura con dos graficos: Hardness y E_op.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "all_data.csv"
OUTPUT_FILE = SCRIPT_DIR / "anova_hardness_eop.png"

CONDITION_COLUMN = "Folder"
CONDITION_ORDER = ["Wildtype_Z1", "Industrial_Z1", "Wildtype_Z2", "Industrial_Z2"]
CONDITION_LABELS = {
    "Wildtype_Z1": "Z1",
    "Industrial_Z1": "Z1",
    "Wildtype_Z2": "Z2",
    "Industrial_Z2": "Z2",
}
CONDITION_COLORS = {
    "Wildtype_Z1": "#646464",
    "Industrial_Z1": "#ffffff",
    "Wildtype_Z2": "#646464",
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


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"No se encontro el archivo: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)

    required_columns = [CONDITION_COLUMN, *VARIABLES]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Faltan columnas en all_data.csv: {missing_columns}")

    for variable in VARIABLES:
        data[variable] = pd.to_numeric(data[variable], errors="coerce")

    data = data.dropna(subset=required_columns)
    if data.empty:
        raise ValueError("No hay datos validos para realizar el ANOVA.")

    return data


def one_way_anova(data, variable, conditions):
    groups = [
        data.loc[data[CONDITION_COLUMN] == condition, variable].dropna().to_numpy()
        for condition in conditions
    ]

    valid_groups = [group for group in groups if len(group) >= 2]
    if len(valid_groups) < 2:
        return np.nan, np.nan

    f_value, p_value = stats.f_oneway(*valid_groups)
    return f_value, p_value


def values_for_group(data, variable, group_name):
    if group_name == "Z1":
        mask = data[CONDITION_COLUMN].isin(["Wildtype_Z1", "Industrial_Z1"])
    elif group_name == "Z2":
        mask = data[CONDITION_COLUMN].isin(["Wildtype_Z2", "Industrial_Z2"])
    else:
        mask = data[CONDITION_COLUMN] == group_name
    return data.loc[mask, variable].dropna().to_numpy()


def comparison_pairs(data, variable, conditions):
    condition_positions = {condition: index for index, condition in enumerate(conditions, start=1)}
    zone_positions = {
        "Z1": np.mean(
            [
                condition_positions[condition]
                for condition in ("Wildtype_Z1", "Industrial_Z1")
                if condition in condition_positions
            ]
        ),
        "Z2": np.mean(
            [
                condition_positions[condition]
                for condition in ("Wildtype_Z2", "Industrial_Z2")
                if condition in condition_positions
            ]
        ),
    }
    requested_comparisons = [
        ("Wildtype_Z1", "Industrial_Z1", "Z1"),
        ("Wildtype_Z2", "Industrial_Z2", "Z2"),
        ("Z1", "Z2", "Z1 vs Z2"),
    ]
    pairs = []

    for first_group, second_group, label in requested_comparisons:
        first_values = values_for_group(data, variable, first_group)
        second_values = values_for_group(data, variable, second_group)
        if len(first_values) < 2 or len(second_values) < 2:
            continue

        _f_value, p_value = stats.f_oneway(first_values, second_values)
        stars = p_value_to_stars(p_value) or "ns"
        x1 = zone_positions[first_group] if first_group in zone_positions else condition_positions.get(first_group)
        x2 = zone_positions[second_group] if second_group in zone_positions else condition_positions.get(second_group)
        if x1 is None or x2 is None:
            continue
        pairs.append((x1, x2, p_value, stars, label))

    return pairs


def format_p_value(p_value):
    if not np.isfinite(p_value):
        return "p = N/A"
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.4f}"


def p_value_to_stars(p_value):
    if not np.isfinite(p_value) or p_value >= 0.05:
        return ""
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def tukey_pairs(values, conditions, include_not_significant=False):
    valid_values = [group for group in values if len(group) >= 2]
    if len(valid_values) < 2 or len(valid_values) != len(values):
        return []

    result = stats.tukey_hsd(*values)
    pairs = []
    for first_index in range(len(values)):
        for second_index in range(first_index + 1, len(values)):
            p_value = result.pvalue[first_index, second_index]
            stars = p_value_to_stars(p_value) or "ns"
            if include_not_significant or stars != "ns":
                first_label = CONDITION_LABELS.get(conditions[first_index], conditions[first_index])
                second_label = CONDITION_LABELS.get(conditions[second_index], conditions[second_index])
                label = f"{first_label} vs {second_label}"
                pairs.append((first_index + 1, second_index + 1, p_value, stars, label))
    return pairs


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
            linewidth=1.4,
            clip_on=False,
        )
        ax.text(
            (x1 + x2) / 2,
            y + bracket_height,
            f"{label}: {stars}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(y_min, start_y + len(pairs) * level_step + y_range * 0.05)


def plot_variable(ax, data, variable, conditions):
    values = [
        data.loc[data[CONDITION_COLUMN] == condition, variable].dropna().to_numpy()
        for condition in conditions
    ]

    ax.boxplot(
        values,
        tick_labels=[CONDITION_LABELS.get(condition, condition) for condition in conditions],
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
        f"Global ANOVA: F = {f_value:.3f}, {format_p_value(p_value)}"
        if np.isfinite(f_value)
        else "ANOVA no disponible"
    )

    add_significance_brackets(ax, comparison_pairs(data, variable, conditions))

    ax.set_title(f"{VARIABLE_LABELS.get(variable, variable)}\n{subtitle}")
    ax.set_xlabel("Zone and condition")
    ax.set_ylabel(VARIABLE_UNITS.get(variable, VARIABLE_LABELS.get(variable, variable)))
    ax.grid(axis="y", alpha=0.25)


def print_summary(data, conditions):
    print("\nResumen por condicion")
    print("-" * 60)

    for variable in VARIABLES:
        summary = (
            data.groupby(CONDITION_COLUMN)[variable]
            .agg(["count", "mean", "std", "median"])
            .reindex(conditions)
        )
        f_value, p_value = one_way_anova(data, variable, conditions)
        values = [
            data.loc[data[CONDITION_COLUMN] == condition, variable].dropna().to_numpy()
            for condition in conditions
        ]
        print(f"\n{VARIABLE_LABELS.get(variable, variable)} ({variable})")
        print(summary)
        print(f"ANOVA: F = {f_value:.4f}, {format_p_value(p_value)}")
        pairs = comparison_pairs(data, variable, conditions)
        if pairs:
            print("Comparaciones entre condiciones:")
            for _x1, _x2, p_pair, stars, label in pairs:
                print(f"  {label}: {format_p_value(p_pair)} ({stars})")
        else:
            print("Comparaciones entre condiciones: no disponibles")


def main():
    parser = argparse.ArgumentParser(
        description="Genera graficos con ANOVA para Hardness y E_op."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Muestra la figura en pantalla ademas de guardarla.",
    )
    args = parser.parse_args()

    data = load_data()
    available_conditions = list(data[CONDITION_COLUMN].unique())
    conditions = [
        condition for condition in CONDITION_ORDER if condition in available_conditions
    ]
    conditions.extend(
        condition
        for condition in sorted(available_conditions)
        if condition not in conditions
    )

    if len(conditions) != len(CONDITION_ORDER):
        print(f"Advertencia: se encontraron {len(conditions)} condiciones: {conditions}")

    print_summary(data, conditions)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    for ax, variable in zip(axes, VARIABLES):
        plot_variable(ax, data, variable, conditions)

    fig.suptitle("Comparison between conditions and zones", fontsize=16, fontweight="bold")
    fig.supxlabel(
        "Puntos = replicas individuales; diamante negro = media; linea roja = mediana. "
        "Barras: Wildtype vs Industrial dentro de cada zona y comparacion general Z1 vs Z2.\n"
        "ns = p>=0.05; * = p<0.05; ** = p<0.01; *** = p<0.001; **** = p<0.0001.",
        fontsize=9,
    )
    fig.savefig(OUTPUT_FILE, dpi=300)
    if args.show:
        plt.show()
    else:
        plt.close(fig)

    print(f"\nGrafico guardado en: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

"""Console entry point for the modular analysis workflow."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mechanical_analysis.cleaning_proposals import apply_cleaning, detect_cleaning_proposals
from mechanical_analysis.column_detection import column_map, detect_columns, detect_experiment_type
from mechanical_analysis.export_tools import ensure_run_directory, export_dataframe, export_json
from mechanical_analysis.flexion import (
    ThreePointBendingGeometry,
    flexural_curve_from_force_displacement,
    flexural_properties,
    summarize_factorial_data,
    tukey_by_combined_group,
    two_way_anova,
    weibull_by_group,
)
from mechanical_analysis.indentation import fit_hertz, split_loading_unloading
from mechanical_analysis.plotting_tools import plot_curve
from mechanical_analysis.readers import read_file
from mechanical_analysis.stress_strain import (
    Geometry,
    fit_young_modulus,
    mechanical_properties,
    select_elastic_region_by_stress_fraction,
    stress_strain_from_columns,
)


def ask_float(prompt: str, default: float | None = None) -> float:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    if not value and default is not None:
        return default
    return float(value)


def ask_text(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or (default or "")


def main():
    file_path = Path(ask_text("Ruta del archivo a analizar"))
    tables = read_file(file_path)
    run_dir = ensure_run_directory("results", file_path.stem)

    all_properties = []
    audit_log = {"source_file": str(file_path), "tables": []}

    for table in tables:
        df = table.data.copy()
        matches = detect_columns(df)
        experiment = detect_experiment_type(
            [str(table.source_file), str(table.sheet_name or ""), str(table.metadata)],
            matches,
        )
        mapping = column_map(detect_columns(df, experiment["suggested"]))

        print(f"\nTabla: {table.sheet_name or table.source_file.name}")
        print(f"Experimento sugerido: {experiment['suggested']} ({experiment['confidence']:.0%})")
        print("Columnas detectadas:")
        for match in matches:
            print(f"  {match.original} -> {match.variable} ({match.unit}, confianza {match.confidence})")

        selected_experiment = ask_text("Confirmar/cambiar experimento", experiment["suggested"])
        mapping = column_map(detect_columns(df, selected_experiment))
        if selected_experiment == "microindentation":
            props = process_microindentation_table(df, mapping, table, run_dir)
            audit_log["tables"].append(props)
            continue
        if selected_experiment == "flexion":
            props = process_flexion_table(df, mapping, table, run_dir)
            audit_log["tables"].append(props)
            continue
        if selected_experiment not in {"tension", "compression"}:
            print(f"Experimento no soportado en este flujo: {selected_experiment}")
            continue

        geometry = None
        if not {"stress", "strain"} <= set(mapping):
            area = ask_float("Area transversal inicial A0 (mm^2)")
            length = ask_float("Longitud/altura inicial L0 (mm)")
            geometry = Geometry(area_mm2=area, initial_length_mm=length)

        stress_strain = stress_strain_from_columns(
            df,
            stress_col=mapping.get("stress"),
            strain_col=mapping.get("strain"),
            force_col=mapping.get("force"),
            displacement_col=mapping.get("displacement"),
            geometry=geometry,
        )

        proposals = detect_cleaning_proposals(stress_strain, "strain", "stress_mpa")
        print("\nPropuestas de limpieza:")
        accepted = set()
        for proposal in proposals:
            print(f"  {proposal.action}: {proposal.reason} ({len(proposal.rows)} filas)")
            answer = ask_text("Aplicar esta propuesta? s/n", "s" if proposal.default_apply else "n").lower()
            if answer.startswith("s"):
                accepted.add(proposal.action)

        processed = apply_cleaning(stress_strain, proposals, accepted)
        region = select_elastic_region_by_stress_fraction(processed)
        fit = fit_young_modulus(processed, region)
        props = mechanical_properties(processed, fit)
        props["source_table"] = table.sheet_name or table.source_file.name
        props["experiment"] = selected_experiment
        all_properties.append(props)

        safe_name = str(table.sheet_name or table.source_file.stem).replace(" ", "_")
        export_dataframe(processed, run_dir / "tables" / f"{safe_name}_processed.csv")
        plot_curve(
            processed,
            "strain",
            "stress_mpa",
            ask_text("Titulo del grafico", f"{safe_name} stress-strain"),
            run_dir / "figures" / f"{safe_name}_curve.png",
            fit_region=region,
        )
        audit_log["tables"].append(
            {
                "table": table.sheet_name or table.source_file.name,
                "experiment": selected_experiment,
                "column_mapping": mapping,
                "accepted_cleaning_actions": sorted(accepted),
                "proposals": [proposal.to_dict() for proposal in proposals],
                "properties": props,
            }
        )

    if all_properties:
        export_dataframe(pd.DataFrame(all_properties), run_dir / "tables" / "mechanical_properties.csv")
    export_json(audit_log, run_dir / "cleaning_log.json")
    print(f"\nAnalisis guardado en: {run_dir}")


def process_microindentation_table(df, mapping, table, run_dir):
    depth_col = mapping.get("depth") or mapping.get("displacement")
    force_col = mapping.get("force")
    if not depth_col or not force_col:
        raise ValueError("Microindentacion requiere columnas de profundidad/posicion y fuerza/carga.")

    work = df.copy()
    work["depth_mm"] = pd.to_numeric(work[depth_col], errors="coerce")
    work["force_n"] = pd.to_numeric(work[force_col], errors="coerce")
    proposals = detect_cleaning_proposals(work, "depth_mm", "force_n")

    print("\nPropuestas de limpieza para microindentacion:")
    accepted = set()
    for proposal in proposals:
        print(f"  {proposal.action}: {proposal.reason} ({len(proposal.rows)} filas)")
        answer = ask_text("Aplicar esta propuesta? s/n", "s" if proposal.default_apply else "n").lower()
        if answer.startswith("s"):
            accepted.add(proposal.action)

    processed = apply_cleaning(work, proposals, accepted)
    processed = split_loading_unloading(processed, "depth_mm", "force_n")
    safe_name = str(table.sheet_name or table.source_file.stem).replace(" ", "_")
    export_dataframe(processed, run_dir / "tables" / f"{safe_name}_indentation_processed.csv")
    plot_curve(
        processed.dropna(subset=["depth_mm", "force_n"]),
        "depth_mm",
        "force_n",
        ask_text("Titulo del grafico", f"{safe_name} load-depth"),
        run_dir / "figures" / f"{safe_name}_load_depth.png",
    )

    hertz_result = None
    answer = ask_text("Ajustar Hertz en region esferica? s/n", "n").lower()
    if answer.startswith("s"):
        radius = ask_float("Radio del indentador (mm)", 0.01184)
        max_depth = ask_float("Profundidad maxima region esferica (mm)", 0.025)
        hertz_result = fit_hertz(
            processed["depth_mm"].to_numpy(),
            processed["force_n"].to_numpy(),
            radius,
            max_depth_mm=max_depth,
        )

    return {
        "table": table.sheet_name or table.source_file.name,
        "experiment": "microindentation",
        "column_mapping": mapping,
        "accepted_cleaning_actions": sorted(accepted),
        "proposals": [proposal.to_dict() for proposal in proposals],
        "hertz_result": hertz_result,
    }


def process_flexion_table(df, mapping, table, run_dir):
    safe_name = str(table.sheet_name or table.source_file.stem).replace(" ", "_")
    force_col = mapping.get("force")
    displacement_col = mapping.get("displacement")

    if force_col and displacement_col:
        span = ask_float("Distancia entre apoyos/span (mm)")
        width = ask_float("Ancho de la muestra (mm)")
        thickness = ask_float("Espesor/alto de la muestra (mm)")
        geometry = ThreePointBendingGeometry(span, width, thickness)
        curve = flexural_curve_from_force_displacement(df, force_col, displacement_col, geometry)
        proposals = detect_cleaning_proposals(curve, "flexural_strain", "flexural_stress_mpa")
        accepted = ask_cleaning_actions(proposals)
        processed = apply_cleaning(curve, proposals, accepted)
        props = flexural_properties(processed)
        export_dataframe(processed, run_dir / "tables" / f"{safe_name}_flexion_processed.csv")
        plot_curve(
            processed.dropna(subset=["flexural_strain", "flexural_stress_mpa"]),
            "flexural_strain",
            "flexural_stress_mpa",
            ask_text("Titulo del grafico", f"{safe_name} flexion"),
            run_dir / "figures" / f"{safe_name}_flexion_curve.png",
        )
        return {
            "table": table.sheet_name or table.source_file.name,
            "experiment": "flexion",
            "mode": "force_displacement",
            "column_mapping": mapping,
            "accepted_cleaning_actions": sorted(accepted),
            "proposals": [proposal.to_dict() for proposal in proposals],
            "properties": props,
        }

    print("No se detectaron columnas fuerza/desplazamiento. Se usara analisis de valores resumidos.")
    value_col = ask_text("Columna numerica a analizar")
    factor_a = ask_text("Primer factor (ej. Tipo)")
    factor_b = ask_text("Segundo factor (ej. Orientacion)")
    group_col = ask_text("Columna de grupo para Weibull/Tukey [enter para combinar factores]", "")
    work = df[[value_col, factor_a, factor_b]].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[value_col, factor_a, factor_b])
    work["combined_group"] = work[[factor_a, factor_b]].astype(str).agg(" ".join, axis=1)
    group_col = group_col or "combined_group"

    summary = summarize_factorial_data(work, value_col, [factor_a, factor_b])
    anova = two_way_anova(work, value_col, factor_a, factor_b)
    tukey = tukey_by_combined_group(work, value_col, [factor_a, factor_b])
    export_dataframe(summary, run_dir / "tables" / f"{safe_name}_flexion_summary.csv")
    export_dataframe(anova.reset_index(names="effect"), run_dir / "tables" / f"{safe_name}_flexion_two_way_anova.csv")
    export_dataframe(tukey, run_dir / "tables" / f"{safe_name}_flexion_tukey.csv")

    weibull_result = None
    if ask_text("Realizar analisis Weibull? s/n", "n").lower().startswith("s"):
        weibull_summary, weibull_tables = weibull_by_group(work, value_col, group_col)
        export_dataframe(weibull_summary, run_dir / "tables" / f"{safe_name}_weibull_summary.csv")
        for group, table_df in weibull_tables.items():
            clean_group = str(group).replace(" ", "_").replace("/", "_")[:40]
            export_dataframe(table_df, run_dir / "tables" / f"{safe_name}_weibull_{clean_group}.csv")
        weibull_result = weibull_summary.to_dict(orient="records")

    return {
        "table": table.sheet_name or table.source_file.name,
        "experiment": "flexion",
        "mode": "summary_values",
        "value_col": value_col,
        "factor_a": factor_a,
        "factor_b": factor_b,
        "summary_rows": len(summary),
        "weibull_result": weibull_result,
    }


def ask_cleaning_actions(proposals):
    print("\nPropuestas de limpieza:")
    accepted = set()
    for proposal in proposals:
        print(f"  {proposal.action}: {proposal.reason} ({len(proposal.rows)} filas)")
        answer = ask_text("Aplicar esta propuesta? s/n", "s" if proposal.default_apply else "n").lower()
        if answer.startswith("s"):
            accepted.add(proposal.action)
    return accepted


if __name__ == "__main__":
    main()

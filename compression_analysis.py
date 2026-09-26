# -*- coding: utf-8 -*-
"""Procesamiento de ensayos de compresion stress-strain."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mechanical_analysis.readers import read_file


@dataclass
class CompressionParameters:
    diameter_mm: float = 10.0
    height_mm: float = 10.0
    min_stress_fraction: float = 0.10
    max_stress_fraction: float = 0.40
    elastic_region_method: str = "stress_fraction"
    manual_fit_start_strain: float = 0.0
    manual_fit_end_strain: float = 0.02
    sign_convention: str = "auto"
    subtract_initial_offset: bool = True
    remove_negative_after_sign: bool = True
    average_repeated_strain: bool = False
    remove_vertical_jumps: bool = True
    remove_initial_noise: bool = True
    vertical_jump_dstrain: float = 1e-5
    vertical_jump_dstress: float = 0.3
    initial_noise_fraction: float = 0.01

    @property
    def area_mm2(self) -> float:
        return float(np.pi * (self.diameter_mm / 2) ** 2)


def _step_report(
    step: str,
    criterion: str,
    before: int,
    data: pd.DataFrame,
    extra: dict | None = None,
) -> dict:
    row = {
        "Paso": step,
        "Criterio": criterion,
        "Puntos antes": before,
        "Puntos despues": len(data),
        "Puntos removidos": before - len(data),
        "Strain inicio": data["strain"].iloc[0] if not data.empty else np.nan,
        "Strain fin": data["strain"].iloc[-1] if not data.empty else np.nan,
        "Stress inicio": data["stress_mpa"].iloc[0] if not data.empty else np.nan,
        "Stress fin": data["stress_mpa"].iloc[-1] if not data.empty else np.nan,
        "Strain min": data["strain"].min() if not data.empty else np.nan,
        "Strain max": data["strain"].max() if not data.empty else np.nan,
        "Stress min": data["stress_mpa"].min() if not data.empty else np.nan,
        "Stress max": data["stress_mpa"].max() if not data.empty else np.nan,
    }
    if extra:
        row.update(extra)
    return row


def _unit_factor(column_name: str, kind: str) -> tuple[float, str]:
    name = column_name.lower().replace("µ", "u").replace("μ", "u")
    if kind == "force":
        if "gf" in name or "gram-force" in name:
            return 0.00980665, "gf a N"
        if "mn" in name and "mm" not in name:
            return 0.001, "mN a N"
        if "lb" in name:
            return 4.4482216153, "lb/lbf a N"
        return 1.0, "N"
    if kind == "length":
        if "um" in name or "micron" in name:
            return 0.001, "um a mm"
        if "(in" in name or " inch" in name or "in)" in name:
            return 25.4, "in a mm"
        return 1.0, "mm"
    if kind == "stress":
        if "gpa" in name:
            return 1000.0, "GPa a MPa"
        if "kpa" in name:
            return 0.001, "kPa a MPa"
        if "pa" in name and "mpa" not in name and "kpa" not in name and "gpa" not in name:
            return 1e-6, "Pa a MPa"
        return 1.0, "MPa"
    if kind == "strain":
        if "%" in name or "percent" in name:
            return 0.01, "% a mm/mm"
        return 1.0, "mm/mm"
    return 1.0, "sin conversion"


def _numeric_column(df: pd.DataFrame, column: str, kind: str) -> tuple[pd.Series, dict | None]:
    factor, description = _unit_factor(column, kind)
    values = pd.to_numeric(df[column], errors="coerce") * factor
    if factor == 1.0:
        return values, None
    return values, {
        "Conversion": description,
        "Columna": column,
        "Factor aplicado": factor,
    }


def _first_existing(columns, candidates: list[str]) -> str | None:
    column_map = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in column_map:
            return column_map[candidate.lower()]
    for column in columns:
        lower = column.lower()
        if any(candidate.lower() in lower for candidate in candidates):
            return column
    return None


def _extract_stress_strain(df: pd.DataFrame, params: CompressionParameters) -> tuple[pd.Series, pd.Series, str, list[dict]]:
    conversions = []
    stress_col = _first_existing(df.columns, ["Ch:Stress (MPa)", "stress"])
    strain_col = _first_existing(df.columns, ["Ch:Strain (mm/mm)", "strain"])
    if stress_col and strain_col:
        stress, stress_conversion = _numeric_column(df, stress_col, "stress")
        strain, strain_conversion = _numeric_column(df, strain_col, "strain")
        conversions.extend(item for item in [stress_conversion, strain_conversion] if item)
        return strain, stress, f"stress/strain instrumentales ({stress_col}, {strain_col})", conversions

    load_col = _first_existing(df.columns, ["Ch:Load (N)", "load", "force"])
    position_col = _first_existing(df.columns, ["Ch:Position (mm)", "position", "displacement", "extension"])
    if load_col and position_col:
        load, load_conversion = _numeric_column(df, load_col, "force")
        position, position_conversion = _numeric_column(df, position_col, "length")
        conversions.extend(item for item in [load_conversion, position_conversion] if item)
        stress = load / params.area_mm2
        strain = position / params.height_mm
        return strain, stress, f"calculado desde carga/posicion ({load_col}, {position_col})", conversions

    raise ValueError("faltan columnas stress/strain o load/position")


def _apply_sign_convention(data: pd.DataFrame, params: CompressionParameters) -> tuple[pd.DataFrame, str]:
    sign = params.sign_convention
    if sign == "auto":
        stress_median = data["stress_mpa"].dropna().median()
        strain_median = data["strain"].dropna().median()
        if stress_median < 0 and strain_median < 0:
            sign = "compression_negative"
        else:
            sign = "as_recorded"
    if sign == "compression_negative":
        data = data.copy()
        data["stress_mpa"] = -data["stress_mpa"]
        data["strain"] = -data["strain"]
        return data, "compresion negativa detectada/seleccionada: strain y stress multiplicados por -1"
    if sign == "force_negative":
        data = data.copy()
        data["stress_mpa"] = -data["stress_mpa"]
        return data, "fuerza/stress negativo: stress multiplicado por -1"
    if sign == "strain_negative":
        data = data.copy()
        data["strain"] = -data["strain"]
        return data, "deformacion negativa: strain multiplicado por -1"
    return data, "sin cambio de signo"


def extract_sample_info(file_path: Path, root_dir: Path, sheet_name: str | None = None) -> tuple[str, str, str]:
    try:
        folder = file_path.parent.relative_to(root_dir).as_posix()
    except ValueError:
        folder = file_path.parent.name
    if folder == ".":
        folder = "Raiz"

    name = file_path.stem if sheet_name is None else f"{file_path.stem} - {sheet_name}"
    rep_match = re.search(r"(\d+)$", file_path.stem)
    rep = rep_match.group(1) if rep_match else file_path.stem[-1]
    return folder, name, rep


def build_compression_curves(input_dir: Path, params: CompressionParameters) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.suffix.lower() in {".csv", ".xlsx", ".xls"} and "__pycache__" not in path.parts
    )
    if not files:
        raise FileNotFoundError("No se encontraron archivos CSV/XLSX/XLS para compresion.")

    curves = []
    raw_curves = []
    qc_rows = []
    cleaning_rows = []
    for file_path in files:
        try:
            tables = read_file(file_path)
        except Exception as error:  # noqa: BLE001
            qc_rows.append(
                {
                    "Folder": file_path.parent.name,
                    "Name file": file_path.stem,
                    "Status": "excluded",
                    "Reason": f"no se pudo leer: {error}",
                }
            )
            continue

        for table in tables:
            folder, name, rep = extract_sample_info(file_path, input_dir, table.sheet_name)
            try:
                curve, cleaning_report, raw_curve = inspect_compression_cleaning(table.data, params)
            except ValueError as error:
                qc_rows.append(
                    {
                        "Folder": folder,
                        "Name file": name,
                        "Status": "excluded",
                        "Reason": str(error),
                    }
                )
                continue

            curve.insert(0, "Folder", folder)
            curve.insert(1, "Name", name)
            curve.insert(2, "Rep", rep)
            curve.insert(3, "Source file", str(file_path.relative_to(input_dir)))
            curves.append(curve)
            raw_curve.insert(0, "Folder", folder)
            raw_curve.insert(1, "Name", name)
            raw_curve.insert(2, "Rep", rep)
            raw_curve.insert(3, "Source file", str(file_path.relative_to(input_dir)))
            raw_curves.append(raw_curve)
            for row in cleaning_report:
                cleaning_rows.append(
                    {
                        "Folder": folder,
                        "Name file": name,
                        "Rep": rep,
                        "Source file": str(file_path.relative_to(input_dir)),
                        **row,
                    }
                )
            qc_rows.append(
                {
                    "Folder": folder,
                    "Name file": name,
                    "Status": "included",
                    "Reason": "ok",
                }
            )

    if not curves:
        raise ValueError("No se pudo procesar ningun archivo de compresion valido.")
    return (
        pd.concat(curves, ignore_index=True),
        pd.DataFrame(qc_rows),
        pd.DataFrame(cleaning_rows),
        pd.concat(raw_curves, ignore_index=True),
    )


def clean_compression_table(df: pd.DataFrame, params: CompressionParameters) -> pd.DataFrame:
    cleaned, _report, _raw_curve = inspect_compression_cleaning(df, params)
    return cleaned


def inspect_compression_cleaning(df: pd.DataFrame, params: CompressionParameters) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    df = df.copy().dropna(axis=1, how="all")
    report = []

    strain, stress, source, conversions = _extract_stress_strain(df, params)

    data = pd.DataFrame({"raw_index": np.arange(len(strain)), "strain": strain, "stress_mpa": stress})
    raw_n = len(data)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    raw_curve = data.rename(columns={"strain": "raw_strain", "stress_mpa": "raw_stress_mpa"}).copy()
    report.append(_step_report("Lectura", source, raw_n, data))
    for conversion in conversions:
        report.append(_step_report("Conversion de unidades", conversion["Conversion"], len(data), data, conversion))
    if len(data) < 20:
        raise ValueError("menos de 20 puntos validos")

    before_sign = len(data)
    data, sign_note = _apply_sign_convention(data, params)
    report.append(_step_report("Convencion de signos", sign_note, before_sign, data))

    if params.subtract_initial_offset:
        before_offset = len(data)
        data = data.copy()
        data["strain"] = data["strain"] - data["strain"].iloc[0]
        data["stress_mpa"] = data["stress_mpa"] - data["stress_mpa"].iloc[0]
        report.append(_step_report("Offset inicial", "restar primer valor preservando orden de adquisicion", before_offset, data))
    else:
        report.append(_step_report("Offset inicial", "no aplicado", len(data), data))

    if params.remove_negative_after_sign:
        before_nonnegative = len(data)
        data = data[(data["strain"] >= 0) & (data["stress_mpa"] >= 0)].copy()
        report.append(_step_report("Negativos post-signo", "quitar strain/stress negativos despues de transformar signos", before_nonnegative, data))
    else:
        report.append(_step_report("Negativos post-signo", "no aplicado; valores negativos conservados", len(data), data))

    if len(data) < 20:
        raise ValueError("menos de 20 puntos despues de quitar offset/negativos")

    if params.average_repeated_strain:
        before_group = len(data)
        data = (
            data.groupby("strain", sort=False, as_index=False)
            .agg({"stress_mpa": "mean", "raw_index": "first"})
            .sort_values("raw_index")
            .reset_index(drop=True)
        )
        report.append(_step_report("Strain duplicado", "promediar puntos repetidos manteniendo orden por raw_index", before_group, data))
    else:
        duplicate_count = int(data["strain"].duplicated().sum())
        report.append(_step_report("Strain duplicado", f"no aplicado; {duplicate_count} puntos con strain repetido conservados", len(data), data))

    if params.remove_vertical_jumps:
        data["dstrain"] = data["strain"].diff()
        data["dstress"] = data["stress_mpa"].diff()
        vertical_jump = (
            (data["dstrain"].abs() < params.vertical_jump_dstrain)
            & (data["dstress"].abs() > params.vertical_jump_dstress)
        )
        before_jump = len(data)
        data = data.loc[~vertical_jump].copy()
        data = data.drop(columns=["dstrain", "dstress"]).reset_index(drop=True)
        report.append(_step_report("Saltos verticales", f"|dstrain| < {params.vertical_jump_dstrain:g} y |dstress| > {params.vertical_jump_dstress:g}", before_jump, data))
    else:
        report.append(_step_report("Saltos verticales", "no aplicado", len(data), data))

    if params.remove_initial_noise:
        stress_max = data["stress_mpa"].max()
        before_noise = len(data)
        if stress_max > 0:
            first_keep = data.index[data["stress_mpa"] >= params.initial_noise_fraction * stress_max]
            if len(first_keep):
                data = data.loc[first_keep[0]:].copy()
        report.append(_step_report("Ruido inicial", f"recortar antes del primer stress >= {params.initial_noise_fraction:.3f} * stress max", before_noise, data))
    else:
        report.append(_step_report("Ruido inicial", "no aplicado", len(data), data))

    if len(data) > 5:
        before_final_offset = len(data)
        if params.subtract_initial_offset:
            data["strain"] = data["strain"] - data["strain"].iloc[0]
            data["stress_mpa"] = data["stress_mpa"] - data["stress_mpa"].iloc[0]
            if params.remove_negative_after_sign:
                data = data[(data["strain"] >= 0) & (data["stress_mpa"] >= 0)].copy()
            report.append(_step_report("Reajuste final", "volver a iniciar curva limpia en cero preservando secuencia", before_final_offset, data))
        else:
            report.append(_step_report("Reajuste final", "no aplicado", before_final_offset, data))

    if len(data) < 10:
        raise ValueError("menos de 10 puntos despues de limpieza")
    cleaned = data.drop(columns=["raw_index"], errors="ignore").reset_index(drop=True)
    return cleaned, report, raw_curve.reset_index(drop=True)


def fit_compression_curve(curve: pd.DataFrame, params: CompressionParameters) -> tuple[dict, pd.DataFrame]:
    data = curve[["strain", "stress_mpa"]].dropna().copy()
    if len(data) < 10:
        raise ValueError("curva insuficiente")

    peak_index = int(data["stress_mpa"].idxmax())
    pre_peak = data.loc[:peak_index].copy()
    stress_max = float(pre_peak["stress_mpa"].max())
    if stress_max <= 0:
        raise ValueError("stress maximo no valido")

    fit_method = params.elastic_region_method
    if fit_method == "manual_strain":
        fit_region = pre_peak[
            pre_peak["strain"].between(
                params.manual_fit_start_strain,
                params.manual_fit_end_strain,
            )
        ].copy()
        fit_description = f"strain manual {params.manual_fit_start_strain:g} a {params.manual_fit_end_strain:g}"
    elif fit_method == "auto_linearity":
        fit_region = select_elastic_region_by_linearity(pre_peak)
        fit_description = "sugerencia automatica por linealidad"
    else:
        fit_region = pre_peak[
            pre_peak["stress_mpa"].between(
                params.min_stress_fraction * stress_max,
                params.max_stress_fraction * stress_max,
            )
        ].copy()
        fit_description = f"fraccion stress max {params.min_stress_fraction:g}-{params.max_stress_fraction:g}"
    if len(fit_region) < 5:
        raise ValueError("menos de 5 puntos en region lineal")

    slope, intercept, r_value, _p_value, _std_err = stats.linregress(
        fit_region["strain"], fit_region["stress_mpa"]
    )
    energy = float(np.trapezoid(data["stress_mpa"], data["strain"]))
    result = {
        "Young modulus (MPa)": float(slope),
        "Fit intercept (MPa)": float(intercept),
        "Fit R^2": float(r_value**2),
        "Max stress (MPa)": stress_max,
        "Strain at max stress": float(data.loc[peak_index, "strain"]),
        "Max strain": float(data["strain"].max()),
        "Energy (MPa)": energy,
        "Fit start strain": float(fit_region["strain"].min()),
        "Fit end strain": float(fit_region["strain"].max()),
        "Fit n points": int(len(fit_region)),
        "Fit method": fit_description,
    }
    return result, fit_region


def select_elastic_region_by_linearity(data: pd.DataFrame, min_points: int = 8) -> pd.DataFrame:
    valid = data[["strain", "stress_mpa"]].dropna().reset_index(drop=True)
    if len(valid) < min_points:
        raise ValueError("no hay suficientes puntos para sugerir region lineal")

    best = None
    max_window = min(len(valid), max(min_points, 60))
    for window in range(min_points, max_window + 1):
        for start in range(0, len(valid) - window + 1):
            region = valid.iloc[start : start + window]
            if region["strain"].nunique() < 3:
                continue
            slope, _intercept, r_value, _p_value, _std_err = stats.linregress(
                region["strain"], region["stress_mpa"]
            )
            if slope <= 0:
                continue
            score = (float(r_value**2), window, -start)
            if best is None or score > best[0]:
                best = (score, region.copy())
    if best is None:
        raise ValueError("no se encontro una region lineal valida")
    return best[1]


def process_compression_samples(curves: pd.DataFrame, params: CompressionParameters) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    qc_rows = []
    for (folder, name), group in curves.groupby(["Folder", "Name"], sort=True):
        try:
            result, _fit_region = fit_compression_curve(group, params)
        except ValueError as error:
            qc_rows.append(
                {
                    "Folder": folder,
                    "Name file": name,
                    "Status": "excluded",
                    "Reason": str(error),
                }
            )
            continue
        row = {
            "Folder": folder,
            "Name file": name,
            "Rep": group["Rep"].iloc[0],
            **result,
            "QC warnings": "",
        }
        rows.append(row)
        qc_rows.append(
            {
                "Folder": folder,
                "Name file": name,
                "Status": "included",
                "Reason": "ok",
            }
        )

    if not rows:
        raise ValueError("No se pudo ajustar ninguna curva de compresion.")
    return pd.DataFrame(rows), pd.DataFrame(qc_rows)

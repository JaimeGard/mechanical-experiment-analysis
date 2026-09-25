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
    vertical_jump_dstrain: float = 1e-5
    vertical_jump_dstress: float = 0.3
    initial_noise_fraction: float = 0.01

    @property
    def area_mm2(self) -> float:
        return float(np.pi * (self.diameter_mm / 2) ** 2)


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

    if "Ch:Stress (MPa)" in df.columns and "Ch:Strain (mm/mm)" in df.columns:
        stress = pd.to_numeric(df["Ch:Stress (MPa)"], errors="coerce")
        strain = pd.to_numeric(df["Ch:Strain (mm/mm)"], errors="coerce")
        source = "stress/strain instrumentales"
    elif "Ch:Load (N)" in df.columns and "Ch:Position (mm)" in df.columns:
        load = pd.to_numeric(df["Ch:Load (N)"], errors="coerce")
        position = pd.to_numeric(df["Ch:Position (mm)"], errors="coerce")
        stress = load / params.area_mm2
        strain = position / params.height_mm
        source = "calculado desde carga/posicion"
    else:
        raise ValueError("faltan columnas stress/strain o load/position")

    data = pd.DataFrame({"raw_index": np.arange(len(strain)), "strain": strain, "stress_mpa": stress})
    raw_n = len(data)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    raw_curve = data.rename(columns={"strain": "raw_strain", "stress_mpa": "raw_stress_mpa"}).copy()
    report.append(
        {
            "Paso": "Lectura",
            "Criterio": source,
            "Puntos antes": raw_n,
            "Puntos despues": len(data),
            "Puntos removidos": raw_n - len(data),
            "Strain inicio": data["strain"].min() if not data.empty else np.nan,
            "Strain fin": data["strain"].max() if not data.empty else np.nan,
            "Stress inicio": data["stress_mpa"].min() if not data.empty else np.nan,
            "Stress fin": data["stress_mpa"].max() if not data.empty else np.nan,
        }
    )
    if len(data) < 20:
        raise ValueError("menos de 20 puntos validos")

    data = data.sort_values("strain").reset_index(drop=True)
    data["strain"] = data["strain"] - data["strain"].iloc[0]
    data["stress_mpa"] = data["stress_mpa"] - data["stress_mpa"].iloc[0]
    before_nonnegative = len(data)
    data = data[(data["strain"] >= 0) & (data["stress_mpa"] >= 0)].copy()
    report.append(
        {
            "Paso": "Offset y negativos",
            "Criterio": "restar primer valor y quitar strain/stress negativos",
            "Puntos antes": before_nonnegative,
            "Puntos despues": len(data),
            "Puntos removidos": before_nonnegative - len(data),
            "Strain inicio": data["strain"].min() if not data.empty else np.nan,
            "Strain fin": data["strain"].max() if not data.empty else np.nan,
            "Stress inicio": data["stress_mpa"].min() if not data.empty else np.nan,
            "Stress fin": data["stress_mpa"].max() if not data.empty else np.nan,
        }
    )
    if len(data) < 20:
        raise ValueError("menos de 20 puntos despues de quitar offset/negativos")

    before_group = len(data)
    data = data.groupby("strain", as_index=False).agg({"stress_mpa": "mean", "raw_index": "first"})
    data = data.sort_values("strain").reset_index(drop=True)
    report.append(
        {
            "Paso": "Strain duplicado",
            "Criterio": "promediar puntos con el mismo strain",
            "Puntos antes": before_group,
            "Puntos despues": len(data),
            "Puntos removidos": before_group - len(data),
            "Strain inicio": data["strain"].min(),
            "Strain fin": data["strain"].max(),
            "Stress inicio": data["stress_mpa"].min(),
            "Stress fin": data["stress_mpa"].max(),
        }
    )

    data["dstrain"] = data["strain"].diff()
    data["dstress"] = data["stress_mpa"].diff()
    vertical_jump = (
        (data["dstrain"].abs() < params.vertical_jump_dstrain)
        & (data["dstress"].abs() > params.vertical_jump_dstress)
    )
    before_jump = len(data)
    data = data.loc[~vertical_jump].copy()
    data = data.drop(columns=["dstrain", "dstress"]).reset_index(drop=True)
    report.append(
        {
            "Paso": "Saltos verticales",
            "Criterio": f"|dstrain| < {params.vertical_jump_dstrain:g} y |dstress| > {params.vertical_jump_dstress:g}",
            "Puntos antes": before_jump,
            "Puntos despues": len(data),
            "Puntos removidos": before_jump - len(data),
            "Strain inicio": data["strain"].min(),
            "Strain fin": data["strain"].max(),
            "Stress inicio": data["stress_mpa"].min(),
            "Stress fin": data["stress_mpa"].max(),
        }
    )

    stress_max = data["stress_mpa"].max()
    before_noise = len(data)
    if stress_max > 0:
        data = data[data["stress_mpa"] >= params.initial_noise_fraction * stress_max].copy()
    report.append(
        {
            "Paso": "Ruido inicial",
            "Criterio": f"mantener stress >= {params.initial_noise_fraction:.3f} * stress max",
            "Puntos antes": before_noise,
            "Puntos despues": len(data),
            "Puntos removidos": before_noise - len(data),
            "Strain inicio": data["strain"].min() if not data.empty else np.nan,
            "Strain fin": data["strain"].max() if not data.empty else np.nan,
            "Stress inicio": data["stress_mpa"].min() if not data.empty else np.nan,
            "Stress fin": data["stress_mpa"].max() if not data.empty else np.nan,
        }
    )

    if len(data) > 5:
        before_final_offset = len(data)
        data["strain"] = data["strain"] - data["strain"].iloc[0]
        data["stress_mpa"] = data["stress_mpa"] - data["stress_mpa"].iloc[0]
        data = data[(data["strain"] >= 0) & (data["stress_mpa"] >= 0)].copy()
        report.append(
            {
                "Paso": "Reajuste final",
                "Criterio": "volver a iniciar curva limpia en cero",
                "Puntos antes": before_final_offset,
                "Puntos despues": len(data),
                "Puntos removidos": before_final_offset - len(data),
                "Strain inicio": data["strain"].min() if not data.empty else np.nan,
                "Strain fin": data["strain"].max() if not data.empty else np.nan,
                "Stress inicio": data["stress_mpa"].min() if not data.empty else np.nan,
                "Stress fin": data["stress_mpa"].max() if not data.empty else np.nan,
            }
        )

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

    fit_region = pre_peak[
        pre_peak["stress_mpa"].between(
            params.min_stress_fraction * stress_max,
            params.max_stress_fraction * stress_max,
        )
    ].copy()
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
    }
    return result, fit_region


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

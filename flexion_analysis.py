# -*- coding: utf-8 -*-
"""Procesamiento de ensayos de flexion a 3 puntos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from compression_analysis import (
    CompressionParameters,
    extract_sample_info,
    fit_compression_curve,
    inspect_compression_cleaning,
    process_compression_samples,
)
from mechanical_analysis.readers import read_file


@dataclass
class FlexionParameters(CompressionParameters):
    span_mm: float = 20.0
    width_mm: float = 5.0
    thickness_mm: float = 2.0

    @property
    def area_mm2(self) -> float:
        return 1.0


def build_flexion_curves(input_dir, params: FlexionParameters):
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.suffix.lower() in {".csv", ".xlsx", ".xls"} and "__pycache__" not in path.parts
    )
    if not files:
        raise FileNotFoundError("No se encontraron archivos CSV/XLSX/XLS para flexion.")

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
                prepared = patch_flexion_dataframe(table.data, params)
                curve, cleaning_report, raw_curve = inspect_compression_cleaning(prepared, params)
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
            qc_rows.append({"Folder": folder, "Name file": name, "Status": "included", "Reason": "ok"})

    if not curves:
        raise ValueError("No se pudo procesar ningun archivo de flexion valido.")
    return (
        pd.concat(curves, ignore_index=True),
        pd.DataFrame(qc_rows),
        pd.DataFrame(cleaning_rows),
        pd.concat(raw_curves, ignore_index=True),
    )


def process_flexion_samples(curves, params: FlexionParameters):
    results, qc = process_compression_samples(curves, params)
    rename = {
        "Young modulus (MPa)": "Flexural modulus (MPa)",
        "Max stress (MPa)": "Max flexural stress (MPa)",
        "Strain at max stress": "Strain at max flexural stress",
        "Energy (MPa)": "Flexural energy (MPa)",
    }
    return results.rename(columns=rename), qc


def flexion_from_load_position(load, displacement, params: FlexionParameters):
    stress = 3 * load * params.span_mm / (2 * params.width_mm * params.thickness_mm**2)
    strain = 6 * displacement * params.thickness_mm / params.span_mm**2
    return strain, stress


def patch_flexion_dataframe(df: pd.DataFrame, params: FlexionParameters) -> pd.DataFrame:
    df = df.copy()
    if "Ch:Load (N)" in df.columns and "Ch:Position (mm)" in df.columns:
        load = pd.to_numeric(df["Ch:Load (N)"], errors="coerce")
        displacement = pd.to_numeric(df["Ch:Position (mm)"], errors="coerce")
        strain, stress = flexion_from_load_position(load, displacement, params)
        df["Ch:Strain (mm/mm)"] = strain
        df["Ch:Stress (MPa)"] = stress
    return df

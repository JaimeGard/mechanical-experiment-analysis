"""Tension and compression stress-strain calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Geometry:
    area_mm2: float
    initial_length_mm: float


@dataclass
class ElasticFit:
    young_modulus_mpa: float
    intercept_mpa: float
    r2: float
    start_index: int
    end_index: int


def stress_strain_from_columns(
    df: pd.DataFrame,
    stress_col: str | None = None,
    strain_col: str | None = None,
    force_col: str | None = None,
    displacement_col: str | None = None,
    geometry: Geometry | None = None,
) -> pd.DataFrame:
    source_index = pd.Series(df.index, index=df.index, name="source_index")
    if stress_col and strain_col:
        result = pd.DataFrame(
            {
                "source_index": source_index,
                "strain": pd.to_numeric(df[strain_col], errors="coerce"),
                "stress_mpa": pd.to_numeric(df[stress_col], errors="coerce"),
            }
        )
    elif force_col and displacement_col and geometry:
        force = pd.to_numeric(df[force_col], errors="coerce")
        displacement = pd.to_numeric(df[displacement_col], errors="coerce")
        result = pd.DataFrame(
            {
                "source_index": source_index,
                "strain": displacement / geometry.initial_length_mm,
                "stress_mpa": force / geometry.area_mm2,
            }
        )
    else:
        raise ValueError("Se requiere stress/strain o force/displacement con geometria.")

    return result.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def select_elastic_region_by_stress_fraction(
    data: pd.DataFrame,
    min_fraction: float = 0.10,
    max_fraction: float = 0.40,
) -> pd.DataFrame:
    stress_max = data["stress_mpa"].max()
    valid = data[["strain", "stress_mpa"]].dropna()
    stress_max = valid["stress_mpa"].max()
    mask = valid["stress_mpa"].between(min_fraction * stress_max, max_fraction * stress_max)
    region = valid.loc[mask].copy()
    if len(region) < 3:
        raise ValueError("La region elastica seleccionada tiene menos de 3 puntos.")
    return region


def fit_young_modulus(data: pd.DataFrame, region: pd.DataFrame) -> ElasticFit:
    region = region[["strain", "stress_mpa"]].dropna()
    slope, intercept, r_value, _p_value, _std_err = stats.linregress(
        region["strain"], region["stress_mpa"]
    )
    return ElasticFit(
        young_modulus_mpa=slope,
        intercept_mpa=intercept,
        r2=r_value**2,
        start_index=int(region.index.min()),
        end_index=int(region.index.max()),
    )


def mechanical_properties(data: pd.DataFrame, elastic_fit: ElasticFit) -> dict:
    data = data[["strain", "stress_mpa"]].dropna()
    peak_index = int(data["stress_mpa"].idxmax())
    return {
        "young_modulus_mpa": elastic_fit.young_modulus_mpa,
        "young_fit_r2": elastic_fit.r2,
        "max_stress_mpa": float(data.loc[peak_index, "stress_mpa"]),
        "strain_at_max_stress": float(data.loc[peak_index, "strain"]),
        "max_recorded_strain": float(data["strain"].max()),
        "energy_mpa": float(np.trapezoid(data["stress_mpa"], data["strain"])),
        "elastic_fit_start_index": elastic_fit.start_index,
        "elastic_fit_end_index": elastic_fit.end_index,
    }

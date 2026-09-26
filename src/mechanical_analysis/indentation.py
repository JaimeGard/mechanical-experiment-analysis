"""Microindentation mechanical helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize


def sphere_contact_area(radius_mm: float, contact_depth_mm: float) -> float:
    return float(np.pi * (2 * radius_mm * contact_depth_mm - contact_depth_mm**2))


def sample_modulus_from_reduced(
    reduced_modulus_mpa: float,
    poisson_sample: float,
    poisson_indenter: float,
    modulus_indenter_mpa: float,
) -> float:
    indenter_term = (1 - poisson_indenter**2) / modulus_indenter_mpa
    denominator = (1 / reduced_modulus_mpa) - indenter_term
    if denominator <= 0:
        return float("nan")
    return float((1 - poisson_sample**2) / denominator)


def legacy_sample_modulus_from_reduced(reduced_modulus_mpa: float, poisson_sample: float) -> float:
    return float((1 - poisson_sample**2) * reduced_modulus_mpa)


def hertz_force(depth_mm, reduced_modulus_mpa, radius_mm):
    depth = np.maximum(np.asarray(depth_mm, dtype=float), 0)
    return (4 / 3) * reduced_modulus_mpa * np.sqrt(radius_mm) * np.power(depth, 1.5)


def fit_hertz(depth_mm, force_n, radius_mm, max_depth_mm=0.025) -> dict:
    depth = np.asarray(depth_mm, dtype=float)
    force = np.asarray(force_n, dtype=float)
    mask = (depth > 0) & (depth <= max_depth_mm) & (force > 0)
    if mask.sum() < 5:
        raise ValueError("No hay suficientes puntos para ajustar Hertz.")

    depth_fit = depth[mask]
    force_fit = force[mask]
    popt, _pcov = optimize.curve_fit(
        lambda h, er: hertz_force(h, er, radius_mm),
        depth_fit,
        force_fit,
        p0=[1000.0],
        bounds=([0], [np.inf]),
        maxfev=10000,
    )
    predicted = hertz_force(depth_fit, popt[0], radius_mm)
    r2 = _r_squared(force_fit, predicted)
    return {"reduced_modulus_mpa": float(popt[0]), "r2": r2, "n_points": int(mask.sum())}


def split_loading_unloading(df: pd.DataFrame, depth_col: str, force_col: str) -> pd.DataFrame:
    result = df.copy()
    force = pd.to_numeric(result[force_col], errors="coerce")
    max_index = int(force.idxmax())
    result["segment"] = "loading"
    result.loc[result.index > max_index, "segment"] = "unloading"
    return result


def _r_squared(observed, fitted):
    residuals = observed - fitted
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    if ss_tot <= 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)

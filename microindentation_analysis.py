# -*- coding: utf-8 -*-
"""
Procesamiento de curvas de microindentacion Mach-1.

El script lee archivos .txt, normaliza la posicion como profundidad relativa
en mm, calcula parametros mecanicos por curva de descarga y guarda tablas de
resultados reproducibles.

Unidades internas:
- profundidad: mm
- fuerza: N
- area: mm^2
- dureza y modulos: MPa, porque 1 N/mm^2 = 1 MPa
"""

import argparse
import re
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "data" / "raw" / "microindentation"
GF_TO_N = 0.00980665


@dataclass
class AnalysisParameters:
    poisson_sample: float
    radius_mm: float
    poisson_indenter: float
    modulus_indenter_mpa: float
    beta: float
    spherical_limit_mm: float
    smooth_window: int
    unload_fit_min_fraction: float
    r2_warning: float
    fixed_m: float | None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Procesa curvas Mach-1 de microindentacion."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--all-xy-output", type=Path, default=SCRIPT_DIR / "all_x_y.csv")
    parser.add_argument("--data-output", type=Path, default=SCRIPT_DIR / "all_data.csv")
    parser.add_argument("--qc-output", type=Path, default=SCRIPT_DIR / "processing_qc.csv")
    parser.add_argument("--poisson-sample", type=float, default=0.17)
    parser.add_argument("--radius-mm", type=float, default=0.01184)
    parser.add_argument("--poisson-indenter", type=float, default=0.07)
    parser.add_argument("--modulus-indenter-mpa", type=float, default=1_141_000.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--spherical-limit-mm", type=float, default=0.025)
    parser.add_argument("--smooth-window", type=int, default=20)
    parser.add_argument("--unload-fit-min-fraction", type=float, default=0.5)
    parser.add_argument("--r2-warning", type=float, default=0.98)
    parser.add_argument(
        "--fixed-m",
        type=float,
        default=None,
        help="Fija el exponente de Oliver-Pharr. Si se omite, m se ajusta.",
    )
    parser.add_argument("--show-curves", action="store_true")
    return parser.parse_args()


def extract_sample_info(file_path, root_dir):
    if file_path.parent == root_dir:
        folder = "Raiz"
    else:
        try:
            folder = file_path.parent.relative_to(root_dir).as_posix()
        except ValueError:
            folder = file_path.parent.name
    stem = file_path.stem
    name = stem

    for token in ("Descarga", "descarga", "Carga", "carga", "Unload", "unload", "Load", "load"):
        name = name.replace(token, "", 1)

    name = name.replace("+", "-").strip("-_ ")
    if not name:
        name = stem

    rep_match = re.search(r"(\d+)$", name)
    rep = rep_match.group(1) if rep_match else name[-1]
    return folder, name, rep


def test_name_from_amplitude(amplitude, file_path):
    if amplitude is not None:
        if amplitude < 0:
            return "Unload"
        if amplitude > 0:
            return "Load"

    lower_name = file_path.stem.lower()
    if "descarga" in lower_name or "unload" in lower_name:
        return "Unload"
    if "carga" in lower_name or "load" in lower_name:
        return "Load"
    return None


def parse_data_rows(rows):
    data = pd.read_csv(StringIO("\n".join(rows)), sep="\t", header=0, usecols=[0, 1, 2])
    data.columns = ["Time", "Position", "Force"]
    return data.apply(pd.to_numeric, errors="coerce").dropna()


def read_mach_sections(file_path):
    sections = []
    amplitude = None
    rows = []
    reading_data = False

    with file_path.open("r", encoding="utf-8", errors="ignore") as text_file:
        for raw_line in text_file:
            line = raw_line.rstrip("\n")

            if line.startswith("Amplitude, mm:"):
                try:
                    amplitude = float(line.split(":", 1)[1].strip())
                except ValueError:
                    amplitude = None
                continue

            if line.startswith("Time, s"):
                rows = [line]
                reading_data = True
                continue

            if reading_data and line.startswith("<END DATA>"):
                data = parse_data_rows(rows)
                if not data.empty:
                    sections.append((test_name_from_amplitude(amplitude, file_path), data))
                rows = []
                reading_data = False
                continue

            if reading_data:
                rows.append(line)

    if reading_data and rows:
        data = parse_data_rows(rows)
        if not data.empty:
            sections.append((test_name_from_amplitude(amplitude, file_path), data))

    return sections


def is_mach_file(file_path):
    try:
        with file_path.open("r", encoding="utf-8", errors="ignore") as text_file:
            head = "".join(text_file.readline() for _ in range(80)).lower()
    except OSError:
        return False
    return "<mach-1 file>" in head or ("amplitude, mm:" in head and "<data>" in head)


def normalize_depth(position, test_name):
    """Convierte posicion absoluta de la maquina en profundidad relativa positiva."""
    values = position.to_numpy(dtype=float)
    if len(values) == 0:
        return values

    if test_name == "Unload":
        depth = np.abs(values - values[-1])
    else:
        depth = np.abs(values - values[0])
    return depth


def smooth_force(force, window):
    if window <= 1 or len(force) < window:
        return force.copy()
    kernel = np.ones(window) / window
    return np.convolve(force, kernel, mode="same")


def trim_unload_position_hold(data, test_name, tolerance_fraction=0.01):
    if test_name != "Unload" or data.empty:
        return data

    positions = data["Position(mm)"].to_numpy()
    position_range = positions.max() - positions.min()
    if position_range <= 0:
        return data

    max_position = positions.max()
    tolerance = max(position_range * tolerance_fraction, 5e-5)
    hold_mask = positions >= max_position - tolerance

    start = 0
    end = len(data)
    while start < end and hold_mask[start]:
        start += 1
    while end > start and hold_mask[end - 1]:
        end -= 1
    return data.iloc[start:end].copy()


def select_active_unload(data):
    if data.empty:
        return data
    max_force_position = data["Force(N)"].idxmax()
    return data.loc[max_force_position:].copy()


def linear_func(x, slope, intercept):
    return slope * x + intercept


def op_power(depth, alpha, hf, m):
    base = np.maximum(depth - hf, 0)
    return alpha * np.power(base, m)


def r_squared(observed, fitted):
    residuals = observed - fitted
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    if ss_tot <= 0:
        return np.nan
    return 1 - ss_res / ss_tot


def contact_area_sphere(radius_mm, contact_depth_mm):
    return np.pi * (2 * radius_mm * contact_depth_mm - contact_depth_mm**2)


def sample_modulus_from_reduced(er_mpa, poisson_sample, poisson_indenter, modulus_indenter_mpa):
    indenter_term = (1 - poisson_indenter**2) / modulus_indenter_mpa
    denominator = (1 / er_mpa) - indenter_term
    if denominator <= 0:
        return np.nan
    return (1 - poisson_sample**2) / denominator


def legacy_sample_modulus_from_reduced(er_mpa, poisson_sample):
    return (1 - poisson_sample**2) * er_mpa


def fit_hertz_spherical(load_data, params):
    if load_data.empty:
        return np.nan, np.nan

    data = load_data[load_data["Position(mm)"] <= params.spherical_limit_mm].copy()
    data = data[(data["Position(mm)"] > 0) & (data["Force(N)"] > 0)]
    if len(data) < 5:
        return np.nan, np.nan

    h = data["Position(mm)"].to_numpy()
    force = data["Force(N)"].to_numpy()
    h32 = np.power(h, 1.5)
    slope = float(np.dot(h32, force) / np.dot(h32, h32))
    fitted = slope * h32
    er_mpa = slope * 3 / (4 * np.sqrt(params.radius_mm))
    return er_mpa, r_squared(force, fitted)


def fit_unload(data, params):
    data = select_active_unload(data)
    threshold = data["Force(N)"].max() * params.unload_fit_min_fraction
    fit_data = data[data["Force(N)"] >= threshold].copy()
    if len(fit_data) < 5:
        raise ValueError("menos de 5 puntos disponibles para ajustar la descarga")

    x = fit_data["Position(mm)"].to_numpy(dtype=float)
    y = fit_data["Force(N)"].to_numpy(dtype=float)

    linear_count = min(100, len(x))
    slope_fit, intercept_fit = optimize.curve_fit(
        linear_func, x[:linear_count], y[:linear_count], p0=[1, 0], maxfev=10000
    )[0]
    hf_linear = -intercept_fit / slope_fit

    lower_hf = min(float(np.min(x)) - 0.05, hf_linear - 0.05)
    upper_hf = float(np.max(x)) - 1e-9

    if params.fixed_m is None:
        p0 = [max(slope_fit, 1.0), min(hf_linear, upper_hf - 1e-6), 1.5]
        bounds = ([0, lower_hf, 1.0], [np.inf, upper_hf, 3.0])
        alpha, hf, m = optimize.curve_fit(
            op_power, x, y, p0=p0, bounds=bounds, maxfev=30000
        )[0]
    else:
        m = params.fixed_m
        p0 = [max(slope_fit, 1.0), min(hf_linear, upper_hf - 1e-6)]
        bounds = ([0, lower_hf], [np.inf, upper_hf])
        alpha, hf = optimize.curve_fit(
            lambda depth, a, h_f: op_power(depth, a, h_f, m),
            x,
            y,
            p0=p0,
            bounds=bounds,
            maxfev=30000,
        )[0]

    fitted = op_power(x, alpha, hf, m)
    stiffness = alpha * m * np.power(max(float(np.max(x)) - hf, 0), m - 1)
    return {
        "fit_data": fit_data,
        "slope_linear": slope_fit,
        "hf_linear": hf_linear,
        "alpha": alpha,
        "hf": hf,
        "m": m,
        "stiffness": stiffness,
        "r2": r_squared(y, fitted),
        "fitted": fitted,
    }


def build_all_xy(input_dir, params, show_curves=False):
    files = sorted(
        path
        for path in input_dir.rglob("*.txt")
        if "__pycache__" not in path.parts and is_mach_file(path)
    )
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos .txt en {input_dir}")

    frames = []
    for file_path in files:
        sections = read_mach_sections(file_path)
        if not sections:
            print(f"Advertencia: no se encontro tabla de datos en {file_path.name}.")
            continue

        folder, name, rep = extract_sample_info(file_path, input_dir)
        for test_name, raw_data in sections:
            data = raw_data.copy()
            if test_name is None:
                max_force_index = int(np.argmax(data["Force"].to_numpy()))
                test_values = np.array(
                    ["Load"] * (max_force_index + 1)
                    + ["Unload"] * (len(data) - max_force_index - 1)
                )
            else:
                test_values = np.array([test_name] * len(data))

            data["Position(mm)"] = normalize_depth(data["Position"], test_name)
            data["Force(N)"] = (data["Force"] - data["Force"].min()) * GF_TO_N
            data["Force(N)"] = smooth_force(data["Force(N)"].to_numpy(), params.smooth_window)
            data = data[data["Force(N)"] >= 0].copy()

            frames.append(
                pd.DataFrame(
                    {
                        "Folder": folder,
                        "Name": name,
                        "Rep": rep,
                        "Test": test_values[: len(data)],
                        "Position(mm)": data["Position(mm)"].to_numpy(),
                        "Force(N)": data["Force(N)"].to_numpy(),
                        "Source file": str(file_path.relative_to(input_dir)),
                    }
                )
            )

        if show_curves:
            for frame in frames[-len(sections):]:
                plt.plot(frame["Position(mm)"], frame["Force(N)"], label=frame["Test"].iloc[0])
            plt.title(f"{file_path.parent.name} - {file_path.name}")
            plt.xlabel("Depth (mm)")
            plt.ylabel("Force (N)")
            plt.xlim(0, None)
            plt.ylim(0, None)
            plt.legend()
            plt.show()

    if not frames:
        raise ValueError("No se pudo leer ningun archivo .txt valido.")
    return pd.concat(frames, ignore_index=True)


def process_samples(all_x_y, params, show_curves=False):
    rows = []
    qc_rows = []

    for (folder, name), group in all_x_y.groupby(["Folder", "Name"], sort=True):
        warnings = []
        unload_data = trim_unload_position_hold(group[group["Test"] == "Unload"].copy(), "Unload")
        load_data = group[group["Test"] == "Load"].copy()

        if unload_data.empty:
            qc_rows.append({"Folder": folder, "Name file": name, "Status": "excluded", "Reason": "sin descarga"})
            continue

        try:
            fit = fit_unload(unload_data, params)
        except (RuntimeError, ValueError, TypeError, FloatingPointError) as error:
            qc_rows.append(
                {"Folder": folder, "Name file": name, "Status": "excluded", "Reason": str(error)}
            )
            continue

        h_max = float(fit["fit_data"]["Position(mm)"].max())
        max_force = float(fit["fit_data"]["Force(N)"].max())
        stiffness = float(fit["stiffness"])
        if not np.isfinite(stiffness) or stiffness <= 0:
            qc_rows.append(
                {"Folder": folder, "Name file": name, "Status": "excluded", "Reason": "rigidez no valida"}
            )
            continue

        contact_depth = h_max - 0.75 * (max_force / stiffness)
        contact_area = contact_area_sphere(params.radius_mm, contact_depth)
        if not np.isfinite(contact_area) or contact_area <= 0:
            qc_rows.append(
                {"Folder": folder, "Name file": name, "Status": "excluded", "Reason": "area de contacto no valida"}
            )
            continue

        if h_max > params.spherical_limit_mm:
            warnings.append("h_max supera limite esferico")
        if contact_depth > params.spherical_limit_mm:
            warnings.append("h_c supera limite esferico")
        if fit["r2"] < params.r2_warning:
            warnings.append("R2 de descarga bajo")

        hardness = max_force / contact_area
        reduced_modulus = np.sqrt(np.pi / contact_area) * stiffness / (2 * params.beta)
        sample_modulus_legacy = legacy_sample_modulus_from_reduced(
            reduced_modulus,
            params.poisson_sample,
        )
        sample_modulus_corrected = sample_modulus_from_reduced(
            reduced_modulus,
            params.poisson_sample,
            params.poisson_indenter,
            params.modulus_indenter_mpa,
        )
        hertz_er, hertz_r2 = fit_hertz_spherical(load_data, params)
        hertz_sample_modulus = (
            sample_modulus_from_reduced(
                hertz_er,
                params.poisson_sample,
                params.poisson_indenter,
                params.modulus_indenter_mpa,
            )
            if np.isfinite(hertz_er)
            else np.nan
        )

        rows.append(
            {
                "Folder": folder,
                "Name file": name,
                "Rep": group["Rep"].iloc[0],
                "Stiffness by ecuation": stiffness,
                "Stiffness by slope": fit["slope_linear"],
                "hf_lin": fit["hf_linear"],
                "alpha": fit["alpha"],
                "hf": fit["hf"],
                "m": fit["m"],
                "R^2": fit["r2"],
                "h_max": h_max,
                "h_c": contact_depth,
                "Max force": max_force,
                "Contact area": contact_area,
                "Hardness": hardness,
                "Reduced modulus": reduced_modulus,
                "E_op": sample_modulus_legacy,
                "E_op_original": sample_modulus_legacy,
                "E_sample_corrected": sample_modulus_corrected,
                "Hertz reduced modulus": hertz_er,
                "Hertz E_sample": hertz_sample_modulus,
                "Hertz R^2": hertz_r2,
                "QC warnings": "; ".join(warnings),
            }
        )
        qc_rows.append(
            {
                "Folder": folder,
                "Name file": name,
                "Status": "included",
                "Reason": "; ".join(warnings) if warnings else "ok",
            }
        )

        if show_curves:
            plt.plot(group["Position(mm)"], group["Force(N)"], alpha=0.45, label="all")
            plt.plot(unload_data["Position(mm)"], unload_data["Force(N)"], label="unload")
            plt.plot(fit["fit_data"]["Position(mm)"], fit["fitted"], label="OP fit")
            plt.title(f"{folder} - {name} R2={fit['r2']:.4f}")
            plt.xlabel("Depth (mm)")
            plt.ylabel("Force (N)")
            plt.xlim(0, None)
            plt.ylim(0, None)
            plt.legend()
            plt.show()

    if not rows:
        raise ValueError("No se pudo procesar ningun ensayo con descarga valida.")
    return pd.DataFrame(rows), pd.DataFrame(qc_rows)


def process_samples_comparison(all_x_y, params):
    """Procesa la misma lectura con m fijo y con m ajustado para comparar resultados."""
    runs = [
        ("m fijo 2.5", replace(params, fixed_m=2.5)),
        ("m ajustado", replace(params, fixed_m=None)),
    ]
    data_frames = []
    qc_frames = []

    for mode, run_params in runs:
        try:
            data, qc = process_samples(all_x_y, run_params, show_curves=False)
        except ValueError:
            data = pd.DataFrame()
            qc = pd.DataFrame()
        if not data.empty:
            data.insert(0, "Fit mode", mode)
            data_frames.append(data)
        if not qc.empty:
            qc.insert(0, "Fit mode", mode)
            qc_frames.append(qc)

    if not data_frames:
        raise ValueError("No se pudo procesar ningun ensayo con los modos comparativos.")
    return pd.concat(data_frames, ignore_index=True), pd.concat(qc_frames, ignore_index=True)


def main():
    args = parse_args()
    params = AnalysisParameters(
        poisson_sample=args.poisson_sample,
        radius_mm=args.radius_mm,
        poisson_indenter=args.poisson_indenter,
        modulus_indenter_mpa=args.modulus_indenter_mpa,
        beta=args.beta,
        spherical_limit_mm=args.spherical_limit_mm,
        smooth_window=args.smooth_window,
        unload_fit_min_fraction=args.unload_fit_min_fraction,
        r2_warning=args.r2_warning,
        fixed_m=args.fixed_m,
    )

    all_x_y = build_all_xy(args.input_dir, params, show_curves=args.show_curves)
    all_x_y.to_csv(args.all_xy_output, index=False)

    all_data, qc_data = process_samples(all_x_y, params, show_curves=args.show_curves)
    all_data.to_csv(args.data_output, index=False)
    qc_data.to_csv(args.qc_output, index=False)

    print(f"Curvas procesadas guardadas en: {args.all_xy_output}")
    print(f"Resultados mecanicos guardados en: {args.data_output}")
    print(f"Control de calidad guardado en: {args.qc_output}")
    print("\nParametros usados:")
    for key, value in vars(params).items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Interfaz para analizar ensayos mecanicos."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tempfile
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

try:
    import yaml
except ModuleNotFoundError:
    yaml = None

from compression_analysis import (
    CompressionParameters,
    build_compression_curves,
    fit_compression_curve,
    process_compression_samples,
)
from tension_analysis import (
    TensionParameters,
    build_tension_curves,
    fit_tension_curve,
    process_tension_samples,
)
from flexion_analysis import (
    FlexionParameters,
    build_flexion_curves,
    process_flexion_samples,
)
from microindentation_analysis import (
    AnalysisParameters,
    build_all_xy,
    fit_unload,
    process_samples_comparison,
    trim_unload_position_hold,
)

CONFIG_PATH = Path("config") / "parameters.yaml"

st.set_page_config(page_title="Analisis mecanico", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stStatusWidget"] {
        visibility: hidden;
        height: 0;
        position: fixed;
    }

    .analysis-status {
        border-left: 4px solid #2563eb;
        background: #f8fafc;
        color: #0f172a;
        padding: 0.85rem 1rem;
        margin: 0.75rem 0 1rem 0;
        font-size: 0.95rem;
    }

    .analysis-status strong {
        display: block;
        font-size: 1rem;
        margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def analysis_status(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="analysis-status">
            <strong>{title}</strong>
            <span>{body}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_parameter_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        text = handle.read()
    if yaml is not None:
        return yaml.safe_load(text) or {}
    return parse_simple_yaml(text)


def parse_simple_yaml(text: str) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict | list]] = [(-1, root)]
    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if line.startswith("- "):
            value = _parse_config_value(line[2:])
            if isinstance(parent, list):
                parent.append(value)
            continue

        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()

        if raw_value == "":
            next_list = _next_config_line_is_list(lines, index, indent)
            child: dict | list = [] if next_list else {}
            if isinstance(parent, dict):
                parent[key] = child
            stack.append((indent, child))
        elif isinstance(parent, dict):
            parent[key] = _parse_config_value(raw_value)
    return root


def _next_config_line_is_list(lines: list[str], current_index: int, current_indent: int) -> bool:
    for next_line in lines[current_index + 1 :]:
        if not next_line.strip() or next_line.lstrip().startswith("#"):
            continue
        next_indent = len(next_line) - len(next_line.lstrip(" "))
        return next_indent > current_indent and next_line.strip().startswith("- ")
    return False


def _parse_config_value(value: str):
    value = value.strip().strip('"').strip("'")
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if any(marker in value.lower() for marker in [".", "e"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def default_params() -> AnalysisParameters:
    config = load_parameter_config()
    indentation = config.get("indentation", {})
    return AnalysisParameters(
        poisson_sample=indentation.get("poisson_sample", 0.17),
        radius_mm=indentation.get("radius_mm", 0.01184),
        poisson_indenter=indentation.get("poisson_indenter", 0.07),
        modulus_indenter_mpa=indentation.get("modulus_indenter_mpa", 1_141_000.0),
        beta=indentation.get("beta", 1.0),
        spherical_limit_mm=indentation.get("spherical_limit_mm", 0.025),
        smooth_window=indentation.get("smooth_window", 20),
        unload_fit_min_fraction=indentation.get("unload_fit_min_fraction", 0.5),
        r2_warning=indentation.get("r2_warning", 0.98),
        fixed_m=None,
    )


def default_compression_params() -> CompressionParameters:
    config = load_parameter_config()
    stress_strain = config.get("stress_strain", {})
    elastic = stress_strain.get("elastic_region", {})
    cleaning = config.get("cleaning", {})
    geometry = stress_strain.get("compression_geometry", {})
    return CompressionParameters(
        diameter_mm=geometry.get("diameter_mm", 10.0),
        height_mm=geometry.get("height_mm", 10.0),
        min_stress_fraction=elastic.get("min_fraction", 0.10),
        max_stress_fraction=elastic.get("max_fraction", 0.40),
        elastic_region_method=elastic.get("method", "stress_fraction"),
        manual_fit_start_strain=elastic.get("manual_start_strain", 0.0),
        manual_fit_end_strain=elastic.get("manual_end_strain", 0.02),
        sign_convention=stress_strain.get("compression_sign_convention", "auto"),
        subtract_initial_offset=cleaning.get("subtract_initial_offset", True),
        remove_negative_after_sign=cleaning.get("remove_negative_after_sign", True),
        average_repeated_strain=cleaning.get("average_repeated_strain", False),
        remove_vertical_jumps=cleaning.get("remove_vertical_jumps", True),
        remove_initial_noise=cleaning.get("remove_initial_noise", True),
        vertical_jump_dstrain=cleaning.get("vertical_jump_dx", 1e-5),
        vertical_jump_dstress=cleaning.get("vertical_jump_dy", 0.3),
        initial_noise_fraction=cleaning.get("initial_noise_fraction", 0.01),
    )


def default_tension_params() -> TensionParameters:
    base = default_compression_params()
    config = load_parameter_config()
    geometry = config.get("stress_strain", {}).get("tension_geometry", {})
    return TensionParameters(
        width_mm=geometry.get("width_mm", 10.0),
        thickness_mm=geometry.get("thickness_mm", 1.0),
        initial_length_mm=geometry.get("initial_length_mm", 10.0),
        min_stress_fraction=base.min_stress_fraction,
        max_stress_fraction=base.max_stress_fraction,
        elastic_region_method=base.elastic_region_method,
        manual_fit_start_strain=base.manual_fit_start_strain,
        manual_fit_end_strain=base.manual_fit_end_strain,
        sign_convention=config.get("stress_strain", {}).get("tension_sign_convention", "as_recorded"),
        subtract_initial_offset=base.subtract_initial_offset,
        remove_negative_after_sign=base.remove_negative_after_sign,
        average_repeated_strain=base.average_repeated_strain,
        remove_vertical_jumps=base.remove_vertical_jumps,
        remove_initial_noise=base.remove_initial_noise,
        vertical_jump_dstrain=base.vertical_jump_dstrain,
        vertical_jump_dstress=base.vertical_jump_dstress,
        initial_noise_fraction=base.initial_noise_fraction,
    )


TENSION_GEOMETRY_PRESETS = {
    "ASTM D638 Type I": {
        "width_mm": 13.0,
        "thickness_mm": 7.0,
        "initial_length_mm": 50.0,
        "description": "W = 13 mm, T <= 7 mm, G = 50 mm",
    },
    "ASTM D638 Type II": {
        "width_mm": 6.0,
        "thickness_mm": 7.0,
        "initial_length_mm": 50.0,
        "description": "W = 6 mm, T <= 7 mm, G = 50 mm",
    },
    "ASTM D638 Type III": {
        "width_mm": 19.0,
        "thickness_mm": 14.0,
        "initial_length_mm": 50.0,
        "description": "W = 19 mm, T = 7-14 mm, G = 50 mm",
    },
    "ASTM D638 Type IV": {
        "width_mm": 6.0,
        "thickness_mm": 4.0,
        "initial_length_mm": 25.0,
        "description": "W = 6 mm, T <= 4 mm, G = 25 mm",
    },
    "ASTM D638 Type V": {
        "width_mm": 3.18,
        "thickness_mm": 4.0,
        "initial_length_mm": 7.62,
        "description": "W = 3.18 mm, T <= 4 mm, G = 7.62 mm",
    },
}


def safe_extract_zip(uploaded, temp_dir: Path) -> None:
    with zipfile.ZipFile(uploaded) as archive:
        for member in archive.infolist():
            member_path = Path(member.filename.replace("\\", "/"))
            safe_parts = [
                part
                for part in member_path.parts
                if part not in ("", ".", "..") and not part.endswith(":")
            ]
            if not safe_parts or member.is_dir():
                continue
            target = temp_dir.joinpath(*safe_parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))


def uploaded_files_to_tempdir(uploaded_files) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="microindentation_"))
    for uploaded in uploaded_files:
        if Path(uploaded.name).suffix.lower() == ".zip":
            safe_extract_zip(uploaded, temp_dir)
            continue
        safe_parts = [
            part
            for part in Path(uploaded.name.replace("\\", "/")).parts
            if part not in ("", ".", "..")
        ]
        target = temp_dir.joinpath(*safe_parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(uploaded.getbuffer())
    return temp_dir


def uploaded_files_payload(uploaded_files) -> tuple[tuple[str, bytes], ...]:
    return tuple((uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files)


def payload_to_tempdir(payload: tuple[tuple[str, bytes], ...], prefix: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
    for name, content in payload:
        if Path(name).suffix.lower() == ".zip":
            with zipfile.ZipFile(BytesIO(content)) as archive:
                for member in archive.infolist():
                    member_path = Path(member.filename.replace("\\", "/"))
                    safe_parts = [
                        part
                        for part in member_path.parts
                        if part not in ("", ".", "..") and not part.endswith(":")
                    ]
                    if not safe_parts or member.is_dir():
                        continue
                    target = temp_dir.joinpath(*safe_parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
            continue
        safe_parts = [
            part
            for part in Path(name.replace("\\", "/")).parts
            if part not in ("", ".", "..")
        ]
        target = temp_dir.joinpath(*safe_parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return temp_dir


def compression_params_key(params: CompressionParameters) -> tuple:
    return (
        params.diameter_mm,
        params.height_mm,
        params.min_stress_fraction,
        params.max_stress_fraction,
        params.elastic_region_method,
        params.manual_fit_start_strain,
        params.manual_fit_end_strain,
        params.sign_convention,
        params.subtract_initial_offset,
        params.remove_negative_after_sign,
        params.average_repeated_strain,
        params.remove_vertical_jumps,
        params.remove_initial_noise,
        params.vertical_jump_dstrain,
        params.vertical_jump_dstress,
        params.initial_noise_fraction,
    )


def tension_params_key(params: TensionParameters) -> tuple:
    return (
        params.width_mm,
        params.thickness_mm,
        params.initial_length_mm,
        params.min_stress_fraction,
        params.max_stress_fraction,
        params.elastic_region_method,
        params.manual_fit_start_strain,
        params.manual_fit_end_strain,
        params.sign_convention,
        params.subtract_initial_offset,
        params.remove_negative_after_sign,
        params.average_repeated_strain,
        params.remove_vertical_jumps,
        params.remove_initial_noise,
        params.vertical_jump_dstrain,
        params.vertical_jump_dstress,
        params.initial_noise_fraction,
    )


def flexion_params_key(params: FlexionParameters) -> tuple:
    return (
        params.span_mm,
        params.width_mm,
        params.thickness_mm,
        params.min_stress_fraction,
        params.max_stress_fraction,
        params.elastic_region_method,
        params.manual_fit_start_strain,
        params.manual_fit_end_strain,
        params.sign_convention,
        params.subtract_initial_offset,
        params.remove_negative_after_sign,
        params.average_repeated_strain,
        params.remove_vertical_jumps,
        params.remove_initial_noise,
        params.vertical_jump_dstrain,
        params.vertical_jump_dstress,
        params.initial_noise_fraction,
    )


def microindentation_params_key(params: AnalysisParameters) -> tuple:
    return (
        params.poisson_sample,
        params.radius_mm,
        params.poisson_indenter,
        params.modulus_indenter_mpa,
        params.beta,
        params.spherical_limit_mm,
        params.smooth_window,
        params.unload_fit_min_fraction,
        params.r2_warning,
        params.fixed_m,
    )


@st.cache_data(show_spinner=False)
def process_compression_cached(payload: tuple[tuple[str, bytes], ...], params_key: tuple):
    params = CompressionParameters(
        diameter_mm=params_key[0],
        height_mm=params_key[1],
        min_stress_fraction=params_key[2],
        max_stress_fraction=params_key[3],
        elastic_region_method=params_key[4],
        manual_fit_start_strain=params_key[5],
        manual_fit_end_strain=params_key[6],
        sign_convention=params_key[7],
        subtract_initial_offset=params_key[8],
        remove_negative_after_sign=params_key[9],
        average_repeated_strain=params_key[10],
        remove_vertical_jumps=params_key[11],
        remove_initial_noise=params_key[12],
        vertical_jump_dstrain=params_key[13],
        vertical_jump_dstress=params_key[14],
        initial_noise_fraction=params_key[15],
    )
    temp_dir = payload_to_tempdir(payload, "compression_")
    output = build_compression_curves(temp_dir, params)
    if len(output) == 4:
        curves, read_qc, cleaning, raw_curves = output
    elif len(output) == 3:
        curves, read_qc, cleaning = output
        raw_curves = pd.DataFrame()
    else:
        curves, read_qc = output
        cleaning = pd.DataFrame()
        raw_curves = pd.DataFrame()
    results, fit_qc = process_compression_samples(curves, params)
    return curves, read_qc, cleaning, raw_curves, results, fit_qc


@st.cache_data(show_spinner=False)
def process_tension_cached(payload: tuple[tuple[str, bytes], ...], params_key: tuple):
    params = TensionParameters(
        width_mm=params_key[0],
        thickness_mm=params_key[1],
        initial_length_mm=params_key[2],
        min_stress_fraction=params_key[3],
        max_stress_fraction=params_key[4],
        elastic_region_method=params_key[5],
        manual_fit_start_strain=params_key[6],
        manual_fit_end_strain=params_key[7],
        sign_convention=params_key[8],
        subtract_initial_offset=params_key[9],
        remove_negative_after_sign=params_key[10],
        average_repeated_strain=params_key[11],
        remove_vertical_jumps=params_key[12],
        remove_initial_noise=params_key[13],
        vertical_jump_dstrain=params_key[14],
        vertical_jump_dstress=params_key[15],
        initial_noise_fraction=params_key[16],
    )
    temp_dir = payload_to_tempdir(payload, "tension_")
    curves, read_qc, cleaning, raw_curves = build_tension_curves(temp_dir, params)
    results, fit_qc = process_tension_samples(curves, params)
    return curves, read_qc, cleaning, raw_curves, results, fit_qc


@st.cache_data(show_spinner=False)
def process_flexion_cached(payload: tuple[tuple[str, bytes], ...], params_key: tuple):
    params = FlexionParameters(
        span_mm=params_key[0],
        width_mm=params_key[1],
        thickness_mm=params_key[2],
        min_stress_fraction=params_key[3],
        max_stress_fraction=params_key[4],
        elastic_region_method=params_key[5],
        manual_fit_start_strain=params_key[6],
        manual_fit_end_strain=params_key[7],
        sign_convention=params_key[8],
        subtract_initial_offset=params_key[9],
        remove_negative_after_sign=params_key[10],
        average_repeated_strain=params_key[11],
        remove_vertical_jumps=params_key[12],
        remove_initial_noise=params_key[13],
        vertical_jump_dstrain=params_key[14],
        vertical_jump_dstress=params_key[15],
        initial_noise_fraction=params_key[16],
    )
    temp_dir = payload_to_tempdir(payload, "flexion_")
    curves, read_qc, cleaning, raw_curves = build_flexion_curves(temp_dir, params)
    results, fit_qc = process_flexion_samples(curves, params)
    return curves, read_qc, cleaning, raw_curves, results, fit_qc


@st.cache_data(show_spinner=False)
def process_microindentation_cached(payload: tuple[tuple[str, bytes], ...], params_key: tuple):
    params = AnalysisParameters(
        poisson_sample=params_key[0],
        radius_mm=params_key[1],
        poisson_indenter=params_key[2],
        modulus_indenter_mpa=params_key[3],
        beta=params_key[4],
        spherical_limit_mm=params_key[5],
        smooth_window=params_key[6],
        unload_fit_min_fraction=params_key[7],
        r2_warning=params_key[8],
        fixed_m=params_key[9],
    )
    temp_dir = payload_to_tempdir(payload, "microindentation_")
    all_x_y = build_all_xy(temp_dir, params, show_curves=False)
    results, qc = process_samples_comparison(all_x_y, params)
    return all_x_y, results, qc


def dataframe_download(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8")


def figure_download(fig) -> bytes:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def zip_results(files: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    buffer.seek(0)
    return buffer.getvalue()


def build_sample_editor(all_x_y: pd.DataFrame) -> pd.DataFrame:
    samples = (
        all_x_y[["Folder", "Name", "Rep", "Source file"]]
        .drop_duplicates(["Folder", "Name"])
        .sort_values(["Folder", "Name"])
        .reset_index(drop=True)
    )
    samples["Condition"] = samples["Folder"].astype(str)
    samples["Include"] = True
    return samples


def apply_sample_edits(results: pd.DataFrame, sample_edits: pd.DataFrame) -> pd.DataFrame:
    merged = results.merge(
        sample_edits[["Folder", "Name", "Condition", "Include"]],
        left_on=["Folder", "Name file"],
        right_on=["Folder", "Name"],
        how="left",
    )
    merged["Condition"] = merged["Condition"].fillna(merged["Folder"])
    merged["Include"] = merged["Include"].fillna(True)
    return merged[merged["Include"]].drop(columns=["Name"], errors="ignore")


def fit_mode_difference_table(results: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "Hardness",
        "E_op_original",
        "E_sample_corrected",
        "m",
        "R^2",
        "h_c",
        "Contact area",
    ]
    available = [column for column in variables if column in results.columns]
    if not available:
        return pd.DataFrame()

    wide = results.pivot_table(
        index=["Condition", "Folder", "Name file", "Rep"],
        columns="Fit mode",
        values=available,
        aggfunc="first",
    )
    rows = []
    for variable in available:
        if (variable, "m fijo 2.5") not in wide.columns or (variable, "m ajustado") not in wide.columns:
            continue
        fixed = pd.to_numeric(wide[(variable, "m fijo 2.5")], errors="coerce")
        fitted = pd.to_numeric(wide[(variable, "m ajustado")], errors="coerce")
        diff = fitted - fixed
        percent = np.where(fixed.abs() > 0, diff / fixed * 100, np.nan)
        table = pd.DataFrame(
            {
                "Variable": variable,
                "Valor m fijo 2.5": fixed,
                "Valor m ajustado": fitted,
                "Diferencia": diff,
                "Diferencia %": percent,
            },
            index=wide.index,
        ).reset_index()
        rows.append(table)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def difference_summary(difference_table: pd.DataFrame) -> pd.DataFrame:
    if difference_table.empty:
        return difference_table
    return (
        difference_table.groupby("Variable")["Diferencia %"]
        .agg(
            n="count",
            media_pct="mean",
            mediana_pct="median",
            max_abs_pct=lambda values: values.abs().max(),
        )
        .reset_index()
        .sort_values("max_abs_pct", ascending=False)
    )


def p_to_stars(p_value: float) -> str:
    if not np.isfinite(p_value) or p_value >= 0.05:
        return "ns"
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def p_to_text(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "p = NA"
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.4f}"


def values_by_group(data: pd.DataFrame, variable: str, group_col: str, groups: list[str]) -> list[np.ndarray]:
    return [
        pd.to_numeric(data.loc[data[group_col] == group, variable], errors="coerce")
        .dropna()
        .to_numpy(dtype=float)
        for group in groups
    ]


def descriptive_stats(data: pd.DataFrame, variable: str, group_col: str, groups: list[str]) -> pd.DataFrame:
    rows = []
    for group, values in zip(groups, values_by_group(data, variable, group_col, groups)):
        rows.append(
            {
                "Analisis": "Descriptivo",
                "Variable": variable,
                "Grupo": group,
                "Comparacion": "",
                "n": len(values),
                "Media": np.nanmean(values) if len(values) else np.nan,
                "DE": np.nanstd(values, ddof=1) if len(values) > 1 else np.nan,
                "Mediana": np.nanmedian(values) if len(values) else np.nan,
                "Estadistico": np.nan,
                "p-value": np.nan,
                "Significancia": "",
            }
        )
    return pd.DataFrame(rows)


def anova_table(data: pd.DataFrame, variable: str, group_col: str, groups: list[str]) -> pd.DataFrame:
    valid_groups = [values for values in values_by_group(data, variable, group_col, groups) if len(values) >= 2]
    if len(valid_groups) < 2:
        return pd.DataFrame(
            [
                {
                    "Analisis": "ANOVA una via",
                    "Variable": variable,
                    "Grupo": group_col,
                    "Comparacion": "No hay suficientes grupos con n >= 2",
                    "n": sum(len(values) for values in valid_groups),
                    "Media": np.nan,
                    "DE": np.nan,
                    "Mediana": np.nan,
                    "Estadistico": np.nan,
                    "p-value": np.nan,
                    "Significancia": "",
                }
            ]
        )
    f_value, p_value = stats.f_oneway(*valid_groups)
    return pd.DataFrame(
        [
            {
                "Analisis": "ANOVA una via",
                "Variable": variable,
                "Grupo": group_col,
                "Comparacion": "todos los grupos seleccionados",
                "n": sum(len(values) for values in valid_groups),
                "Media": np.nan,
                "DE": np.nan,
                "Mediana": np.nan,
                "Estadistico": f_value,
                "p-value": p_value,
                "Significancia": p_to_stars(p_value),
            }
        ]
    )


def tukey_table(
    data: pd.DataFrame,
    variable: str,
    group_col: str,
    groups: list[str],
    reference_group: str | None,
) -> pd.DataFrame:
    values = values_by_group(data, variable, group_col, groups)
    valid_pairs = [(group, group_values) for group, group_values in zip(groups, values) if len(group_values) >= 2]
    if len(valid_pairs) < 2:
        return pd.DataFrame()

    valid_groups = [group for group, _group_values in valid_pairs]
    valid_values = [group_values for _group, group_values in valid_pairs]
    result = stats.tukey_hsd(*valid_values)

    rows = []
    for first_index in range(len(valid_groups)):
        for second_index in range(first_index + 1, len(valid_groups)):
            group_a = valid_groups[first_index]
            group_b = valid_groups[second_index]
            if reference_group and reference_group not in (group_a, group_b):
                continue
            p_value = float(result.pvalue[first_index, second_index])
            statistic = float(result.statistic[first_index, second_index])
            rows.append(
                {
                    "Analisis": "Tukey HSD",
                    "Variable": variable,
                    "Grupo": group_col,
                    "Comparacion": f"{group_a} vs {group_b}",
                    "n": len(valid_values[first_index]) + len(valid_values[second_index]),
                    "Media": np.nan,
                    "DE": np.nan,
                    "Mediana": np.nan,
                    "Estadistico": statistic,
                    "p-value": p_value,
                    "Significancia": p_to_stars(p_value),
                }
            )
    return pd.DataFrame(rows)


def assumption_table(data: pd.DataFrame, variable: str, group_col: str, groups: list[str]) -> tuple[pd.DataFrame, str]:
    values = values_by_group(data, variable, group_col, groups)
    valid_pairs = [(group, group_values) for group, group_values in zip(groups, values) if len(group_values) >= 2]
    rows = []
    normal_ok = True
    for group, group_values in valid_pairs:
        if len(group_values) >= 3 and len(np.unique(group_values)) > 1:
            statistic, p_value = stats.shapiro(group_values)
            normal_ok = normal_ok and p_value >= 0.05
        else:
            statistic, p_value = np.nan, np.nan
            normal_ok = False
        rows.append(
            {
                "Analisis": "Supuesto normalidad",
                "Variable": variable,
                "Grupo": group,
                "Comparacion": "Shapiro-Wilk",
                "n": len(group_values),
                "Media": np.nan,
                "DE": np.nan,
                "Mediana": np.nan,
                "Estadistico": statistic,
                "p-value": p_value,
                "Significancia": "ok" if np.isfinite(p_value) and p_value >= 0.05 else "revisar",
            }
        )

    variance_ok = False
    if len(valid_pairs) >= 2:
        valid_values = [group_values for _group, group_values in valid_pairs]
        if all(len(group_values) >= 2 for group_values in valid_values):
            statistic, p_value = stats.levene(*valid_values, center="median")
            variance_ok = p_value >= 0.05
            rows.append(
                {
                    "Analisis": "Supuesto varianzas",
                    "Variable": variable,
                    "Grupo": group_col,
                    "Comparacion": "Levene mediana",
                    "n": sum(len(group_values) for group_values in valid_values),
                    "Media": np.nan,
                    "DE": np.nan,
                    "Mediana": np.nan,
                    "Estadistico": statistic,
                    "p-value": p_value,
                    "Significancia": "ok" if variance_ok else "revisar",
                }
            )

    if normal_ok and variance_ok:
        route = "ANOVA + Tukey"
    elif normal_ok and not variance_ok:
        route = "Welch + t pareado Welch-Holm"
    else:
        route = "Kruskal-Wallis + Mann-Whitney-Holm"
    return pd.DataFrame(rows), route


def welch_table(data: pd.DataFrame, variable: str, group_col: str, groups: list[str], reference_group: str | None) -> pd.DataFrame:
    values = values_by_group(data, variable, group_col, groups)
    valid_pairs = [(group, group_values) for group, group_values in zip(groups, values) if len(group_values) >= 2]
    if len(valid_pairs) < 2:
        return pd.DataFrame()
    valid_groups = [group for group, _group_values in valid_pairs]
    valid_values = [group_values for _group, group_values in valid_pairs]
    rows = []
    for first_index in range(len(valid_groups)):
        for second_index in range(first_index + 1, len(valid_groups)):
            group_a = valid_groups[first_index]
            group_b = valid_groups[second_index]
            if reference_group and reference_group not in (group_a, group_b):
                continue
            statistic, p_value = stats.ttest_ind(valid_values[first_index], valid_values[second_index], equal_var=False)
            rows.append(
                {
                    "Analisis": "Welch pairwise",
                    "Variable": variable,
                    "Grupo": group_col,
                    "Comparacion": f"{group_a} vs {group_b}",
                    "n": len(valid_values[first_index]) + len(valid_values[second_index]),
                    "Media": np.nan,
                    "DE": np.nan,
                    "Mediana": np.nan,
                    "Estadistico": statistic,
                    "p-value": p_value,
                    "Significancia": p_to_stars(p_value),
                }
            )
    return pd.DataFrame(rows)


def kruskal_table(data: pd.DataFrame, variable: str, group_col: str, groups: list[str], reference_group: str | None) -> pd.DataFrame:
    values = values_by_group(data, variable, group_col, groups)
    valid_pairs = [(group, group_values) for group, group_values in zip(groups, values) if len(group_values) >= 2]
    if len(valid_pairs) < 2:
        return pd.DataFrame()
    valid_groups = [group for group, _group_values in valid_pairs]
    valid_values = [group_values for _group, group_values in valid_pairs]
    statistic, p_value = stats.kruskal(*valid_values)
    rows = [
        {
            "Analisis": "Kruskal-Wallis",
            "Variable": variable,
            "Grupo": group_col,
            "Comparacion": "todos los grupos seleccionados",
            "n": sum(len(group_values) for group_values in valid_values),
            "Media": np.nan,
            "DE": np.nan,
            "Mediana": np.nan,
            "Estadistico": statistic,
            "p-value": p_value,
            "Significancia": p_to_stars(p_value),
        }
    ]
    for first_index in range(len(valid_groups)):
        for second_index in range(first_index + 1, len(valid_groups)):
            group_a = valid_groups[first_index]
            group_b = valid_groups[second_index]
            if reference_group and reference_group not in (group_a, group_b):
                continue
            statistic, p_value = stats.mannwhitneyu(valid_values[first_index], valid_values[second_index], alternative="two-sided")
            rows.append(
                {
                    "Analisis": "Mann-Whitney pairwise",
                    "Variable": variable,
                    "Grupo": group_col,
                    "Comparacion": f"{group_a} vs {group_b}",
                    "n": len(valid_values[first_index]) + len(valid_values[second_index]),
                    "Media": np.nan,
                    "DE": np.nan,
                    "Mediana": np.nan,
                    "Estadistico": statistic,
                    "p-value": p_value,
                    "Significancia": p_to_stars(p_value),
                }
            )
    return pd.DataFrame(rows)


def statistical_report(
    data: pd.DataFrame,
    variable: str,
    group_col: str,
    groups: list[str],
    analysis_type: str,
    reference_group: str | None,
) -> pd.DataFrame:
    if variable not in data.columns or group_col not in data.columns:
        return pd.DataFrame()
    selected = data[data[group_col].isin(groups)].copy()
    selected[variable] = pd.to_numeric(selected[variable], errors="coerce")
    selected = selected.dropna(subset=[variable, group_col])
    if selected.empty:
        return pd.DataFrame()

    ordered_groups = [group for group in groups if group in set(selected[group_col])]
    tables = [descriptive_stats(selected, variable, group_col, ordered_groups)]

    if analysis_type == "Automatico por supuestos":
        assumptions, route = assumption_table(selected, variable, group_col, ordered_groups)
        tables.append(assumptions)
        tables.append(
            pd.DataFrame(
                [
                    {
                        "Analisis": "Ruta seleccionada",
                        "Variable": variable,
                        "Grupo": group_col,
                        "Comparacion": route,
                        "n": len(selected),
                        "Media": np.nan,
                        "DE": np.nan,
                        "Mediana": np.nan,
                        "Estadistico": np.nan,
                        "p-value": np.nan,
                        "Significancia": "",
                    }
                ]
            )
        )
        if route == "ANOVA + Tukey":
            tables.append(anova_table(selected, variable, group_col, ordered_groups))
            tables.append(tukey_table(selected, variable, group_col, ordered_groups, reference_group))
        elif route.startswith("Welch"):
            tables.append(welch_table(selected, variable, group_col, ordered_groups, reference_group))
        else:
            tables.append(kruskal_table(selected, variable, group_col, ordered_groups, reference_group))
    elif analysis_type in ("ANOVA una via", "ANOVA + Tukey"):
        tables.append(anova_table(selected, variable, group_col, ordered_groups))
    if analysis_type in ("Tukey HSD", "ANOVA + Tukey"):
        tables.append(tukey_table(selected, variable, group_col, ordered_groups, reference_group))

    return pd.concat([table for table in tables if not table.empty], ignore_index=True)


def tukey_significance_pairs(
    data: pd.DataFrame,
    variable: str,
    group_col: str,
    groups: list[str],
    reference_group: str | None,
    include_ns: bool = False,
) -> list[tuple[int, int, str, float]]:
    values = values_by_group(data, variable, group_col, groups)
    valid = [(group, group_values) for group, group_values in zip(groups, values) if len(group_values) >= 2]
    if len(valid) < 2:
        return []

    valid_groups = [group for group, _group_values in valid]
    valid_values = [group_values for _group, group_values in valid]
    result = stats.tukey_hsd(*valid_values)
    positions = {group: index + 1 for index, group in enumerate(groups)}

    pairs = []
    for first_index in range(len(valid_groups)):
        for second_index in range(first_index + 1, len(valid_groups)):
            group_a = valid_groups[first_index]
            group_b = valid_groups[second_index]
            if reference_group and reference_group not in (group_a, group_b):
                continue
            p_value = float(result.pvalue[first_index, second_index])
            stars = p_to_stars(p_value)
            if stars == "ns" and not include_ns:
                continue
            pairs.append((positions[group_a], positions[group_b], stars, p_value))
    return pairs


def add_significance_brackets(ax, pairs: list[tuple[int, int, str, float]]) -> None:
    if not pairs:
        return

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min if y_max > y_min else 1
    bracket_height = y_range * 0.025
    level_step = y_range * 0.09
    start_y = y_max + y_range * 0.04

    for level, (x1, x2, stars, _p_value) in enumerate(pairs):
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
            stars,
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylim(y_min, start_y + len(pairs) * level_step + y_range * 0.08)


def plot_results(
    data: pd.DataFrame,
    variable: str,
    group_col: str,
    graph_type: str,
    title: str,
    y_label: str,
    colors,
    significance_pairs: list[tuple[int, int, str, float]] | None = None,
):
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=130)
    groups = [group for group in data[group_col].dropna().unique()]
    values = [pd.to_numeric(data.loc[data[group_col] == group, variable], errors="coerce").dropna() for group in groups]
    palette = [colors.get(group, "#4c78a8") for group in groups]

    if graph_type == "Boxplot":
        box = ax.boxplot(values, tick_labels=groups, patch_artist=True, showmeans=True)
        for patch, color in zip(box["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        rng = np.random.default_rng(4)
        for index, group_values in enumerate(values, start=1):
            jitter = rng.normal(0, 0.035, len(group_values))
            ax.scatter(np.full(len(group_values), index) + jitter, group_values, color="black", s=22, alpha=0.7)
    elif graph_type == "Barras":
        means = [group_values.mean() for group_values in values]
        errors = [group_values.std(ddof=1) if len(group_values) > 1 else 0 for group_values in values]
        ax.bar(groups, means, yerr=errors, color=palette, edgecolor="black", capsize=4)
    else:
        summary = data.copy()
        summary[variable] = pd.to_numeric(summary[variable], errors="coerce")
        summary = summary.groupby(group_col, sort=False)[variable].mean().reindex(groups)
        ax.plot(groups, summary.to_numpy(), marker="o", linewidth=2.2, color="#1f2937")

    ax.set_title(title)
    ax.set_xlabel(group_col)
    ax.set_ylabel(y_label or variable)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=25)
    if graph_type in ("Boxplot", "Barras") and significance_pairs:
        add_significance_brackets(ax, significance_pairs)
    fig.tight_layout()
    return fig


def plot_load_unload_fit(all_x_y: pd.DataFrame, folder: str, name: str, params: AnalysisParameters, fit_mode: str):
    sample = all_x_y[(all_x_y["Folder"] == folder) & (all_x_y["Name"] == name)].copy()
    unload = trim_unload_position_hold(sample[sample["Test"] == "Unload"].copy(), "Unload")
    if unload.empty:
        raise ValueError("Esta muestra no tiene datos de descarga.")

    curve_params = replace(params, fixed_m=2.5 if fit_mode == "m fijo 2.5" else None)
    fit = fit_unload(unload, curve_params)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=130)
    load = sample[sample["Test"] == "Load"]
    if not load.empty:
        ax.plot(load["Position(mm)"], load["Force(N)"], color="#2563eb", alpha=0.75, label="Carga")
    ax.plot(unload["Position(mm)"], unload["Force(N)"], color="#111827", alpha=0.65, label="Descarga")
    ax.plot(fit["fit_data"]["Position(mm)"], fit["fitted"], color="#dc2626", linewidth=2.4, label="Ajuste descarga")

    x_line = fit["fit_data"]["Position(mm)"].to_numpy(dtype=float)
    slope_line = fit["slope_linear"] * x_line - fit["slope_linear"] * fit["hf_linear"]
    ax.plot(x_line, slope_line, color="#ef4444", linestyle="--", linewidth=2, label="Pendiente inicial")

    ax.set_title(f"{folder} - {name} | {fit_mode} | R2={fit['r2']:.4f}")
    ax.set_xlabel("Profundidad / posicion (mm)")
    ax.set_ylabel("Fuerza (N)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, fit


def plot_compression_fit(curves: pd.DataFrame, folder: str, name: str, params: CompressionParameters):
    sample = curves[(curves["Folder"] == folder) & (curves["Name"] == name)].copy()
    if sample.empty:
        raise ValueError("No se encontro la muestra seleccionada.")
    result, fit_region = fit_compression_curve(sample, params)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=130)
    ax.plot(sample["strain"], sample["stress_mpa"], color="#111827", linewidth=1.8, label="Datos")
    ax.scatter(fit_region["strain"], fit_region["stress_mpa"], color="#dc2626", s=18, label="Region ajuste")
    fit_x = fit_region["strain"].to_numpy(dtype=float)
    fit_y = result["Young modulus (MPa)"] * fit_x + result["Fit intercept (MPa)"]
    ax.plot(fit_x, fit_y, color="#dc2626", linestyle="--", linewidth=2.2, label="Ajuste lineal")
    ax.set_title(f"{folder} - {name} | R2={result['Fit R^2']:.4f}")
    ax.set_xlabel("Strain (mm/mm)")
    ax.set_ylabel("Stress (MPa)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, result


def plot_tension_fit(curves: pd.DataFrame, folder: str, name: str, params: TensionParameters):
    return plot_compression_fit(curves, folder, name, params)


st.title("Analisis de experimentos mecanicos")

assay_type = st.sidebar.selectbox("Tipo de ensayo", ["Microindentacion", "Compresion", "Tension", "Flexion 3 puntos"])

if assay_type in {"Compresion", "Tension", "Flexion 3 puntos"}:
    with st.sidebar:
        st.header(f"Parametros de {assay_type.lower()}")
        if assay_type == "Compresion":
            mechanical_params = default_compression_params()
            st.caption("Si el archivo ya trae Stress/Strain, la geometria queda como respaldo.")
            mechanical_params.diameter_mm = st.number_input(
                "Diametro cilindro (mm)",
                value=mechanical_params.diameter_mm,
                step=0.1,
                format="%.3f",
                help="Se usa solo si hay que calcular stress desde carga.",
            )
            mechanical_params.height_mm = st.number_input(
                "Altura inicial (mm)",
                value=mechanical_params.height_mm,
                step=0.1,
                format="%.3f",
                help="Se usa solo si hay que calcular strain desde posicion.",
            )
        elif assay_type == "Tension":
            mechanical_params = default_tension_params()
            st.caption("Usa dimensiones medidas de cada probeta. Los presets ASTM D638 son referencia, no validacion automatica.")
            geometry_choice = st.selectbox(
                "Referencia geometrica",
                ["Personalizada", *TENSION_GEOMETRY_PRESETS.keys()],
            )
            preset_confirmed = False
            if geometry_choice != "Personalizada":
                preset = TENSION_GEOMETRY_PRESETS[geometry_choice]
                st.info(f"Referencia {geometry_choice}: {preset['description']}. Edita abajo si tu probeta medida no coincide.")
                if st.button("Copiar referencia ASTM a dimensiones editables"):
                    st.session_state["tension_width_mm"] = preset["width_mm"]
                    st.session_state["tension_thickness_mm"] = preset["thickness_mm"]
                    st.session_state["tension_initial_length_mm"] = preset["initial_length_mm"]
                preset_confirmed = st.checkbox(
                    "Confirmo que estas dimensiones corresponden a mis probetas medidas",
                    value=False,
                    help="Sin esta confirmacion, si el archivo no trae stress/strain y hay que calcular desde carga/posicion, la app se detendra.",
                )
            with st.expander("Ver dimensiones ASTM D638"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Tipo": name.replace("ASTM D638 ", ""),
                                "Ancho W (mm)": values["width_mm"],
                                "Espesor T ref. (mm)": values["thickness_mm"],
                                "Longitud G (mm)": values["initial_length_mm"],
                                "Resumen": values["description"],
                            }
                            for name, values in TENSION_GEOMETRY_PRESETS.items()
                        ]
                    ),
                    width="stretch",
                )
            mechanical_params.width_mm = st.number_input(
                "Ancho muestra (mm)",
                value=st.session_state.get("tension_width_mm", mechanical_params.width_mm),
                step=0.1,
                format="%.3f",
                help="Se usa solo si hay que calcular stress desde carga.",
                key="tension_width_mm",
            )
            mechanical_params.thickness_mm = st.number_input(
                "Espesor muestra (mm)",
                value=st.session_state.get("tension_thickness_mm", mechanical_params.thickness_mm),
                step=0.1,
                format="%.3f",
                help="Se usa solo si hay que calcular stress desde carga.",
                key="tension_thickness_mm",
            )
            mechanical_params.initial_length_mm = st.number_input(
                "Longitud inicial (mm)",
                value=st.session_state.get("tension_initial_length_mm", mechanical_params.initial_length_mm),
                step=0.1,
                format="%.3f",
                help="Se usa solo si hay que calcular strain desde posicion.",
                key="tension_initial_length_mm",
            )
            if geometry_choice != "Personalizada" and not preset_confirmed:
                st.warning("La referencia ASTM no se usara automaticamente si falta stress/strain. Confirma o ingresa dimensiones medidas.")
                st.stop()
        else:
            mechanical_params = FlexionParameters()
            st.caption("Flexion a 3 puntos: stress = 3FL/(2bd^2), strain = 6Dd/L^2.")
            mechanical_params.span_mm = st.number_input(
                "Distancia entre apoyos L (mm)",
                value=mechanical_params.span_mm,
                step=0.5,
                format="%.3f",
            )
            mechanical_params.width_mm = st.number_input(
                "Ancho muestra b (mm)",
                value=mechanical_params.width_mm,
                step=0.1,
                format="%.3f",
            )
            mechanical_params.thickness_mm = st.number_input(
                "Espesor/alto muestra d (mm)",
                value=mechanical_params.thickness_mm,
                step=0.1,
                format="%.3f",
            )
        with st.expander("Parametros avanzados"):
            mechanical_params.sign_convention = st.selectbox(
                "Convencion de signos",
                ["auto", "as_recorded", "compression_negative", "force_negative", "strain_negative"],
                index=["auto", "as_recorded", "compression_negative", "force_negative", "strain_negative"].index(mechanical_params.sign_convention)
                if mechanical_params.sign_convention in ["auto", "as_recorded", "compression_negative", "force_negative", "strain_negative"]
                else 0,
                help="auto detecta compresion negativa cuando stress y strain vienen mayormente negativos.",
            )
            method_options = {
                "stress_fraction": "Rango por % de stress max",
                "auto_linearity": "Sugerir por linealidad",
                "manual_strain": "Manual por strain",
            }
            method_labels = list(method_options.values())
            current_method = method_options.get(mechanical_params.elastic_region_method, method_options["stress_fraction"])
            selected_method_label = st.selectbox(
                "Region para modulo de Young",
                method_labels,
                index=method_labels.index(current_method),
            )
            mechanical_params.elastic_region_method = next(
                key for key, value in method_options.items() if value == selected_method_label
            )
            mechanical_params.min_stress_fraction = st.slider(
                "Inicio ajuste (% stress max)",
                min_value=0.01,
                max_value=0.50,
                value=mechanical_params.min_stress_fraction,
                step=0.01,
            )
            mechanical_params.max_stress_fraction = st.slider(
                "Fin ajuste (% stress max)",
                min_value=0.05,
                max_value=0.80,
                value=mechanical_params.max_stress_fraction,
                step=0.01,
            )
            manual_col_a, manual_col_b = st.columns(2)
            with manual_col_a:
                mechanical_params.manual_fit_start_strain = st.number_input(
                    "Inicio manual strain",
                    value=mechanical_params.manual_fit_start_strain,
                    step=0.001,
                    format="%.5f",
                )
            with manual_col_b:
                mechanical_params.manual_fit_end_strain = st.number_input(
                    "Fin manual strain",
                    value=mechanical_params.manual_fit_end_strain,
                    step=0.001,
                    format="%.5f",
                )
            mechanical_params.subtract_initial_offset = st.checkbox("Restar offset inicial", value=mechanical_params.subtract_initial_offset)
            mechanical_params.remove_negative_after_sign = st.checkbox("Quitar negativos despues de aplicar signo", value=mechanical_params.remove_negative_after_sign)
            mechanical_params.average_repeated_strain = st.checkbox("Promediar strain repetido", value=mechanical_params.average_repeated_strain)
            mechanical_params.remove_vertical_jumps = st.checkbox("Quitar saltos verticales", value=mechanical_params.remove_vertical_jumps)
            mechanical_params.remove_initial_noise = st.checkbox("Recortar ruido inicial", value=mechanical_params.remove_initial_noise)
            mechanical_params.initial_noise_fraction = st.slider(
                "Ruido inicial a remover",
                min_value=0.0,
                max_value=0.05,
                value=mechanical_params.initial_noise_fraction,
                step=0.005,
            )

    assay_label = {
        "Compresion": "compresion",
        "Tension": "tension",
        "Flexion 3 puntos": "flexion_3_puntos",
    }[assay_type]
    st.subheader(assay_type)
    uploaded_files = st.file_uploader(
        "Sube archivos .csv/.xlsx o una carpeta comprimida .zip",
        type=["csv", "xlsx", "xls", "zip"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info(f"Sube archivos de {assay_label} o un .zip con tus carpetas de condiciones.")
        st.stop()

    try:
        status_slot = st.empty()
        with status_slot:
            analysis_status(
                f"Procesamiento de {assay_label}",
                "Lectura de archivos, limpieza de curvas stress-strain y calculo de propiedades mecanicas.",
            )
        if assay_type == "Compresion":
            curves, read_qc, cleaning_report, raw_curves, raw_results, fit_qc = process_compression_cached(
                uploaded_files_payload(uploaded_files),
                compression_params_key(mechanical_params),
            )
            primary_variables = ["Young modulus (MPa)", "Max stress (MPa)", "Energy (MPa)", "Fit R^2", "Strain at max stress"]
            curve_download_name = "compression_curve_fit.png"
            plot_download_name = "compression_plot.png"
            stats_download_name = "compression_statistical_analysis.csv"
            zip_download_name = "compression_outputs.zip"
            result_file_name = "compression_results.csv"
            curve_file_name = "compression_curves.csv"
            raw_curve_file_name = "compression_raw_curves.csv"
            qc_file_name = "compression_qc.csv"
            cleaning_file_name = "compression_cleaning_report.csv"
        elif assay_type == "Tension":
            curves, read_qc, cleaning_report, raw_curves, raw_results, fit_qc = process_tension_cached(
                uploaded_files_payload(uploaded_files),
                tension_params_key(mechanical_params),
            )
            primary_variables = ["Young modulus (MPa)", "Ultimate stress (MPa)", "Toughness (MPa)", "Fit R^2", "Strain at ultimate stress"]
            curve_download_name = "tension_curve_fit.png"
            plot_download_name = "tension_plot.png"
            stats_download_name = "tension_statistical_analysis.csv"
            zip_download_name = "tension_outputs.zip"
            result_file_name = "tension_results.csv"
            curve_file_name = "tension_curves.csv"
            raw_curve_file_name = "tension_raw_curves.csv"
            qc_file_name = "tension_qc.csv"
            cleaning_file_name = "tension_cleaning_report.csv"
        else:
            curves, read_qc, cleaning_report, raw_curves, raw_results, fit_qc = process_flexion_cached(
                uploaded_files_payload(uploaded_files),
                flexion_params_key(mechanical_params),
            )
            primary_variables = ["Flexural modulus (MPa)", "Max flexural stress (MPa)", "Flexural energy (MPa)", "Fit R^2", "Strain at max flexural stress"]
            curve_download_name = "flexion_3_point_curve_fit.png"
            plot_download_name = "flexion_3_point_plot.png"
            stats_download_name = "flexion_3_point_statistical_analysis.csv"
            zip_download_name = "flexion_3_point_outputs.zip"
            result_file_name = "flexion_3_point_results.csv"
            curve_file_name = "flexion_3_point_curves.csv"
            raw_curve_file_name = "flexion_3_point_raw_curves.csv"
            qc_file_name = "flexion_3_point_qc.csv"
            cleaning_file_name = "flexion_3_point_cleaning_report.csv"
        status_slot.empty()
    except Exception as error:  # noqa: BLE001
        st.error(f"No se pudo procesar {assay_label}: {error}")
        st.stop()

    tabs = st.tabs(["Datos", "Limpieza", "Revision", "Curvas", "Graficos", "Estadistica", "Descargas"])
    with tabs[0]:
        st.subheader("Datos cargados")
        st.write(f"Archivos subidos: {len(uploaded_files)}")
        st.dataframe(read_qc, width="stretch")

    with tabs[1]:
        st.subheader("Revision de limpieza")
        st.caption("Cada fila muestra un paso de limpieza aplicado a una muestra. Usa esta tabla para revisar cuantos puntos se eliminaron y en que rango quedo la curva.")
        if cleaning_report.empty:
            st.info("No se genero reporte detallado de limpieza para esta carga. Se muestran solo curvas procesadas y QC.")
        else:
            st.dataframe(cleaning_report, width="stretch")
            samples_for_cleaning = cleaning_report[["Folder", "Name file"]].drop_duplicates().sort_values(["Folder", "Name file"])
            cleaning_labels = [f"{row['Folder']} / {row['Name file']}" for _, row in samples_for_cleaning.iterrows()]
            if cleaning_labels:
                selected_cleaning = st.selectbox("Ver limpieza de una muestra", cleaning_labels)
                selected_cleaning_row = samples_for_cleaning.iloc[cleaning_labels.index(selected_cleaning)]
                st.dataframe(
                    cleaning_report[
                        (cleaning_report["Folder"] == selected_cleaning_row["Folder"])
                        & (cleaning_report["Name file"] == selected_cleaning_row["Name file"])
                    ],
                    width="stretch",
                )
                raw_sample = raw_curves[
                    (raw_curves["Folder"] == selected_cleaning_row["Folder"])
                    & (raw_curves["Name"] == selected_cleaning_row["Name file"])
                ].copy()
                clean_sample = curves[
                    (curves["Folder"] == selected_cleaning_row["Folder"])
                    & (curves["Name"] == selected_cleaning_row["Name file"])
                ].copy()
                st.markdown("**Datos crudos y curva limpia**")
                raw_col, clean_col = st.columns(2)
                with raw_col:
                    st.caption("Datos crudos estandarizados antes de limpieza")
                    st.dataframe(raw_sample.head(500), width="stretch")
                with clean_col:
                    st.caption("Datos conservados despues de limpieza")
                    st.dataframe(clean_sample.head(500), width="stretch")

    with tabs[2]:
        st.subheader("Revisar muestras y condiciones")
        sample_edits = st.data_editor(
            build_sample_editor(curves),
            width="stretch",
            num_rows="fixed",
            column_config={
                "Include": st.column_config.CheckboxColumn("Incluir"),
                "Condition": st.column_config.TextColumn("Condicion"),
            },
        )
        results = apply_sample_edits(raw_results, sample_edits)
        preferred_columns = [
            "Condition",
            "Folder",
            "Name file",
            "Rep",
            "Young modulus (MPa)",
            "Fit R^2",
            *primary_variables,
            "Max stress (MPa)",
            "Ultimate stress (MPa)",
            "Strain at max stress",
            "Strain at ultimate stress",
            "Max strain",
            "Energy (MPa)",
            "Toughness (MPa)",
            "Fit n points",
            "QC warnings",
        ]
        st.dataframe(results[[column for column in preferred_columns if column in results.columns]], width="stretch")

    results = apply_sample_edits(raw_results, sample_edits)
    numeric_columns = [
        column
        for column in results.columns
        if pd.to_numeric(results[column], errors="coerce").notna().any()
    ]
    default_colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]

    with tabs[3]:
        st.subheader("Curva stress-strain y ajuste")
        available_samples = results[["Folder", "Name file"]].drop_duplicates().sort_values(["Folder", "Name file"])
        sample_labels = [f"{row['Folder']} / {row['Name file']}" for _, row in available_samples.iterrows()]
        selected_sample_label = st.selectbox("Muestra", sample_labels)
        if selected_sample_label:
            selected_index = sample_labels.index(selected_sample_label)
            selected_row = available_samples.iloc[selected_index]
            try:
                curve_fig, _curve_fit = plot_compression_fit(
                    curves,
                    selected_row["Folder"],
                    selected_row["Name file"],
                    mechanical_params,
                )
                st.pyplot(curve_fig)
                st.download_button("Descargar curva PNG", figure_download(curve_fig), file_name=curve_download_name)
            except Exception as error:  # noqa: BLE001
                st.warning(f"No se pudo graficar esta curva: {error}")

    with tabs[4]:
        st.subheader("Graficos comparativos")
        left, right = st.columns([1, 1])
        with left:
            variable = st.selectbox(
                "Variable",
                [
                    column
                    for column in primary_variables
                    if column in numeric_columns
                ]
                or numeric_columns,
            )
            graph_type = st.selectbox("Tipo de grafico", ["Boxplot", "Barras", "Lineas"])
            group_col = st.selectbox("Agrupar por", ["Condition"])
        with right:
            available_groups = list(results[group_col].dropna().unique())
            selected_groups = st.multiselect("Condiciones a juntar/mostrar", available_groups, default=available_groups)
            title = st.text_input("Titulo", value=f"{variable} por {group_col}")
            y_label = st.text_input("Eje Y", value=variable)
            show_significance = st.checkbox("Mostrar asteriscos Tukey", value=True)
            include_ns_graph = False
            graph_reference_group = None
            if show_significance:
                graph_tukey_mode = st.radio("Significancia", ["Todas", "Contra una condicion"], horizontal=True)
                include_ns_graph = st.checkbox("Mostrar tambien ns", value=True)
                if graph_tukey_mode == "Contra una condicion" and selected_groups:
                    graph_reference_group = st.selectbox("Referencia del grafico", selected_groups)

        plot_data = results[results[group_col].isin(selected_groups)].copy()
        colors = {}
        color_cols = st.columns(max(1, min(4, len(selected_groups))))
        for index, group in enumerate(selected_groups):
            with color_cols[index % len(color_cols)]:
                colors[group] = st.color_picker(str(group), default_colors[index % len(default_colors)])

        if plot_data.empty:
            st.warning("No hay datos para graficar con esa seleccion.")
        else:
            significance_pairs = []
            if show_significance and graph_type != "Lineas":
                significance_pairs = tukey_significance_pairs(
                    plot_data, variable, group_col, selected_groups, graph_reference_group, include_ns=include_ns_graph
                )
            fig = plot_results(plot_data, variable, group_col, graph_type, title, y_label, colors, significance_pairs)
            st.pyplot(fig)
            st.download_button("Descargar grafico PNG", figure_download(fig), file_name=plot_download_name)

    with tabs[5]:
        st.subheader("Analisis estadistico")
        stats_left, stats_right = st.columns([1, 1])
        with stats_left:
            stats_variable = st.selectbox("Variable estadistica", numeric_columns, key=f"{assay_label}_stats_variable")
            stats_group_col = st.selectbox("Comparar por", ["Condition"], key=f"{assay_label}_stats_group")
            stats_analysis_type = st.selectbox(
                "Tipo de analisis",
                ["Automatico por supuestos", "ANOVA + Tukey", "ANOVA una via", "Tukey HSD"],
                key=f"{assay_label}_stats_type",
            )
        with stats_right:
            stats_available_groups = list(results[stats_group_col].dropna().unique())
            stats_groups = st.multiselect("Grupos incluidos", stats_available_groups, default=stats_available_groups, key=f"{assay_label}_stats_groups")
            tukey_mode = st.radio("Comparaciones Tukey", ["Todas", "Contra una condicion"], horizontal=True, key=f"{assay_label}_tukey_mode")
            reference_group = None
            if tukey_mode == "Contra una condicion" and stats_groups:
                reference_group = st.selectbox("Condicion de referencia", stats_groups, key=f"{assay_label}_reference")

        stats_results = statistical_report(results, stats_variable, stats_group_col, stats_groups, stats_analysis_type, reference_group)
        if stats_results.empty:
            st.info("No hay suficientes datos para generar el analisis estadistico seleccionado.")
        else:
            st.dataframe(stats_results, width="stretch")
            st.download_button("Descargar estadistica CSV", dataframe_download(stats_results), file_name=stats_download_name)
            st.markdown("**Grafico estadistico**")
            stats_plot_data = results[results[stats_group_col].isin(stats_groups)].copy()
            stats_plot_type = st.selectbox("Tipo de grafico estadistico", ["Boxplot", "Barras"], key=f"{assay_label}_stats_plot_type")
            stats_include_ns = st.checkbox("Mostrar ns en grafico estadistico", value=True, key=f"{assay_label}_stats_ns")
            stats_pairs = tukey_significance_pairs(stats_plot_data, stats_variable, stats_group_col, stats_groups, reference_group, include_ns=stats_include_ns)
            stats_colors = {group: default_colors[index % len(default_colors)] for index, group in enumerate(stats_groups)}
            stats_fig = plot_results(stats_plot_data, stats_variable, stats_group_col, stats_plot_type, f"{stats_variable} por {stats_group_col}", stats_variable, stats_colors, stats_pairs)
            st.pyplot(stats_fig)
            st.download_button("Descargar grafico estadistico PNG", figure_download(stats_fig), file_name=f"{assay_label}_statistical_plot.png")

    with tabs[6]:
        st.subheader("Descargas")
        qc_results = pd.concat([read_qc, fit_qc], ignore_index=True)
        downloads = {
            curve_file_name: dataframe_download(curves),
            raw_curve_file_name: dataframe_download(raw_curves),
            cleaning_file_name: dataframe_download(cleaning_report),
            result_file_name: dataframe_download(results),
            stats_download_name: dataframe_download(stats_results),
            qc_file_name: dataframe_download(qc_results),
        }
        st.download_button("Descargar resultados CSV", downloads[result_file_name], file_name=result_file_name)
        st.download_button("Descargar todo ZIP", zip_results(downloads), file_name=zip_download_name)
    st.stop()

st.title("Microindentacion")

with st.sidebar:
    st.header("Parametros")
    params = default_params()
    st.caption("Valores iniciales tomados del flujo antiguo y de diamante.")
    params.poisson_sample = st.number_input(
        "Poisson muestra",
        value=params.poisson_sample,
        step=0.01,
        format="%.4f",
        help="En el codigo antiguo se usaba 0.17 para resina. Cambialo solo si conoces el material.",
    )
    params.radius_mm = st.number_input(
        "Radio indentador (mm)",
        value=params.radius_mm,
        step=0.0001,
        format="%.5f",
        help="En el codigo antiguo aparecia Diamond = 0.01184 mm y Lab = 0.02346 mm.",
    )
    with st.expander("Parametros avanzados"):
        params.poisson_indenter = st.number_input(
            "Poisson indentador",
            value=params.poisson_indenter,
            step=0.01,
            format="%.4f",
            help="Para diamante suele usarse cerca de 0.07. Solo afecta el modulo corregido.",
        )
        params.modulus_indenter_mpa = st.number_input(
            "Modulo indentador (MPa)",
            value=params.modulus_indenter_mpa,
            step=1000.0,
            format="%.1f",
            help="Para diamante se usa aproximadamente 1,141,000 MPa. Solo afecta el modulo corregido.",
        )
        params.spherical_limit_mm = st.number_input(
            "Limite region esferica (mm)",
            value=params.spherical_limit_mm,
            step=0.001,
            format="%.4f",
            help="Profundidad maxima usada para el ajuste Hertz de la zona esferica. No cambia el calculo original de E_op.",
        )
        params.smooth_window = st.number_input(
            "Suavizado",
            min_value=1,
            value=params.smooth_window,
            step=1,
            help="Cantidad de puntos usada para suavizar la fuerza. El codigo antiguo usaba 20.",
        )
        params.unload_fit_min_fraction = st.slider(
            "Fraccion minima descarga",
            min_value=0.05,
            max_value=0.95,
            value=params.unload_fit_min_fraction,
            step=0.05,
            help="Parte alta de la descarga usada para ajustar. 0.5 significa usar puntos con fuerza >= 50% del maximo.",
        )

uploaded_files = st.file_uploader(
    "Sube archivos .txt o una carpeta comprimida .zip",
    type=["txt", "zip"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Sube archivos .txt o un .zip con tus carpetas de condiciones para comenzar.")
    st.stop()

try:
    status_slot = st.empty()
    with status_slot:
        analysis_status(
            "Procesamiento de microindentacion",
            "Lectura de curvas carga-descarga, ajuste mecanico y comparacion entre metodos.",
        )
    all_x_y, raw_results, qc_results = process_microindentation_cached(
        uploaded_files_payload(uploaded_files),
        microindentation_params_key(params),
    )
    status_slot.empty()
except Exception as error:  # noqa: BLE001
    st.error(f"No se pudo procesar la microindentacion: {error}")
    st.stop()

tabs = st.tabs(["Datos", "Limpieza", "Revision", "Curvas", "Graficos", "Estadistica", "Descargas"])
with tabs[0]:
    st.subheader("Datos cargados")
    st.write(f"Archivos subidos: {len(uploaded_files)}")
    st.dataframe(qc_results, width="stretch")

with tabs[1]:
    st.subheader("Revision de limpieza")
    st.caption("Resumen por muestra despues de lectura, normalizacion, suavizado y filtros automaticos. La limpieza interactiva punto por punto queda como siguiente mejora.")
    cleaning_overview = (
        all_x_y.groupby(["Folder", "Name", "Test"], dropna=False)
        .agg(
            puntos=("Force(N)", "size"),
            profundidad_min=("Position(mm)", "min"),
            profundidad_max=("Position(mm)", "max"),
            fuerza_max=("Force(N)", "max"),
        )
        .reset_index()
    )
    st.dataframe(cleaning_overview, width="stretch")
    st.dataframe(qc_results, width="stretch")

with tabs[2]:
    st.subheader("Revisar muestras y condiciones")
    sample_edits = st.data_editor(
        build_sample_editor(all_x_y),
        width="stretch",
        num_rows="fixed",
        column_config={
            "Include": st.column_config.CheckboxColumn("Incluir"),
            "Condition": st.column_config.TextColumn("Condicion"),
        },
    )
    results = apply_sample_edits(raw_results, sample_edits)
    results["Condition + fit"] = results["Condition"].astype(str) + " | " + results["Fit mode"].astype(str)
    preferred_columns = [
        "Fit mode",
        "Condition",
        "Folder",
        "Name file",
        "Rep",
        "Hardness",
        "E_op_original",
        "E_sample_corrected",
        "m",
        "R^2",
        "h_max",
        "h_c",
        "Contact area",
        "QC warnings",
    ]
    st.dataframe(results[[column for column in preferred_columns if column in results.columns]], width="stretch")
    st.subheader("Diferencia entre m fijo y m ajustado")
    difference_table = fit_mode_difference_table(results)
    summary_table = difference_summary(difference_table)
    if difference_table.empty:
        st.info("No hay pares suficientes para comparar m fijo 2.5 contra m ajustado.")
    else:
        st.caption("Diferencia % = (m ajustado - m fijo 2.5) / m fijo 2.5 * 100.")
        st.dataframe(summary_table, width="stretch")
        with st.expander("Ver diferencia muestra por muestra"):
            st.dataframe(difference_table, width="stretch")

results = apply_sample_edits(raw_results, sample_edits)
results["Condition + fit"] = results["Condition"].astype(str) + " | " + results["Fit mode"].astype(str)
difference_table = fit_mode_difference_table(results)
numeric_columns = [
    column
    for column in results.columns
    if pd.to_numeric(results[column], errors="coerce").notna().any()
]
default_colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]

with tabs[3]:
    st.subheader("Curva carga/descarga y pendiente")
    available_samples = results[["Folder", "Name file"]].drop_duplicates().sort_values(["Folder", "Name file"])
    sample_labels = [f"{row['Folder']} / {row['Name file']}" for _, row in available_samples.iterrows()]
    curve_left, curve_right = st.columns([1, 1])
    with curve_left:
        selected_sample_label = st.selectbox("Muestra", sample_labels)
        selected_fit_mode = st.selectbox("Modo de ajuste para visualizar", ["m fijo 2.5", "m ajustado"])
    with curve_right:
        st.caption("La linea roja continua es el ajuste de descarga. La roja punteada muestra la pendiente inicial usada como referencia.")
    if selected_sample_label:
        selected_index = sample_labels.index(selected_sample_label)
        selected_row = available_samples.iloc[selected_index]
        try:
            curve_fig, curve_fit = plot_load_unload_fit(all_x_y, selected_row["Folder"], selected_row["Name file"], params, selected_fit_mode)
            st.pyplot(curve_fig)
            st.download_button("Descargar curva PNG", figure_download(curve_fig), file_name="microindentation_curve_fit.png")
        except Exception as error:  # noqa: BLE001
            st.warning(f"No se pudo graficar esta curva: {error}")

with tabs[4]:
    st.subheader("Graficos comparativos")
    left, right = st.columns([1, 1])
    with left:
        variable = st.selectbox(
            "Variable",
            [column for column in ["Hardness", "E_op_original", "E_sample_corrected", "R^2", "h_c"] if column in numeric_columns] or numeric_columns,
        )
        graph_type = st.selectbox("Tipo de grafico", ["Boxplot", "Barras", "Lineas"])
        group_col = st.selectbox("Agrupar por", ["Condition", "Fit mode", "Condition + fit"])
    with right:
        available_groups = list(results[group_col].dropna().unique())
        selected_groups = st.multiselect("Condiciones a juntar/mostrar", available_groups, default=available_groups)
        title = st.text_input("Titulo", value=f"{variable} por {group_col}")
        y_label = st.text_input("Eje Y", value=variable)
        show_significance = st.checkbox("Mostrar asteriscos Tukey", value=True)
        include_ns_graph = False
        graph_reference_group = None
        if show_significance:
            graph_tukey_mode = st.radio("Significancia", ["Todas", "Contra una condicion"], horizontal=True)
            include_ns_graph = st.checkbox("Mostrar tambien ns", value=True)
            if graph_tukey_mode == "Contra una condicion" and selected_groups:
                graph_reference_group = st.selectbox("Referencia del grafico", selected_groups)
    plot_data = results[results[group_col].isin(selected_groups)].copy()
    colors = {}
    color_cols = st.columns(max(1, min(4, len(selected_groups))))
    for index, group in enumerate(selected_groups):
        with color_cols[index % len(color_cols)]:
            colors[group] = st.color_picker(str(group), default_colors[index % len(default_colors)])
    if plot_data.empty:
        st.warning("No hay datos para graficar con esa seleccion.")
    else:
        significance_pairs = []
        if show_significance and graph_type != "Lineas":
            significance_pairs = tukey_significance_pairs(plot_data, variable, group_col, selected_groups, graph_reference_group, include_ns=include_ns_graph)
        fig = plot_results(plot_data, variable, group_col, graph_type, title, y_label, colors, significance_pairs)
        st.pyplot(fig)
        st.download_button("Descargar grafico PNG", figure_download(fig), file_name="microindentation_plot.png")

with tabs[5]:
    st.subheader("Analisis estadistico")
    stats_left, stats_right = st.columns([1, 1])
    with stats_left:
        stats_variable = st.selectbox(
            "Variable estadistica",
            [column for column in ["Hardness", "E_op_original", "E_sample_corrected", "R^2", "h_c"] if column in numeric_columns] or numeric_columns,
        )
        stats_group_col = st.selectbox("Comparar por", ["Condition", "Fit mode", "Condition + fit"])
        stats_analysis_type = st.selectbox("Tipo de analisis", ["Automatico por supuestos", "ANOVA + Tukey", "ANOVA una via", "Tukey HSD"])
    with stats_right:
        stats_available_groups = list(results[stats_group_col].dropna().unique())
        stats_groups = st.multiselect("Grupos incluidos", stats_available_groups, default=stats_available_groups)
        tukey_mode = st.radio("Comparaciones Tukey", ["Todas", "Contra una condicion"], horizontal=True)
        reference_group = None
        if tukey_mode == "Contra una condicion" and stats_groups:
            reference_group = st.selectbox("Condicion de referencia", stats_groups)
    stats_results = statistical_report(results, stats_variable, stats_group_col, stats_groups, stats_analysis_type, reference_group)
    if stats_results.empty:
        st.info("No hay suficientes datos para generar el analisis estadistico seleccionado.")
    else:
        st.dataframe(stats_results, width="stretch")
        st.download_button("Descargar estadistica CSV", dataframe_download(stats_results), file_name="statistical_analysis.csv")
        st.markdown("**Grafico estadistico**")
        stats_plot_data = results[results[stats_group_col].isin(stats_groups)].copy()
        stats_plot_type = st.selectbox("Tipo de grafico estadistico", ["Boxplot", "Barras"], key="stats_plot_type")
        stats_plot_title = st.text_input("Titulo grafico estadistico", value=f"{stats_variable} por {stats_group_col}", key="stats_plot_title")
        stats_include_ns = st.checkbox("Mostrar ns en grafico estadistico", value=True)
        stats_pairs = tukey_significance_pairs(stats_plot_data, stats_variable, stats_group_col, stats_groups, reference_group, include_ns=stats_include_ns)
        stats_colors = {group: default_colors[index % len(default_colors)] for index, group in enumerate(stats_groups)}
        stats_fig = plot_results(stats_plot_data, stats_variable, stats_group_col, stats_plot_type, stats_plot_title, stats_variable, stats_colors, stats_pairs)
        st.pyplot(stats_fig)
        st.download_button("Descargar grafico estadistico PNG", figure_download(stats_fig), file_name="statistical_plot.png")

with tabs[6]:
    st.subheader("Descargas")
    downloads = {
        "all_x_y.csv": dataframe_download(all_x_y),
        "microindentation_results.csv": dataframe_download(results),
        "fit_mode_differences.csv": dataframe_download(difference_table),
        "statistical_analysis.csv": dataframe_download(stats_results),
        "processing_qc.csv": dataframe_download(qc_results),
    }
    st.download_button("Descargar resultados CSV", downloads["microindentation_results.csv"], file_name="microindentation_results.csv")
    st.download_button("Descargar todo ZIP", zip_results(downloads), file_name="microindentation_outputs.zip")

# -*- coding: utf-8 -*-
"""Procesamiento de ensayos de tension stress-strain."""

from __future__ import annotations

from dataclasses import dataclass

from compression_analysis import (
    CompressionParameters,
    build_compression_curves,
    clean_compression_table,
    extract_sample_info,
    fit_compression_curve,
    inspect_compression_cleaning,
    process_compression_samples,
)


@dataclass
class TensionParameters(CompressionParameters):
    width_mm: float = 10.0
    thickness_mm: float = 1.0
    initial_length_mm: float = 10.0

    @property
    def area_mm2(self) -> float:
        return float(self.width_mm * self.thickness_mm)

    @property
    def height_mm(self) -> float:
        return float(self.initial_length_mm)

    @height_mm.setter
    def height_mm(self, value: float) -> None:
        self.initial_length_mm = float(value)


def build_tension_curves(input_dir, params: TensionParameters):
    return build_compression_curves(input_dir, params)


def clean_tension_table(df, params: TensionParameters):
    return clean_compression_table(df, params)


def inspect_tension_cleaning(df, params: TensionParameters):
    return inspect_compression_cleaning(df, params)


def fit_tension_curve(curve, params: TensionParameters):
    return fit_compression_curve(curve, params)


def process_tension_samples(curves, params: TensionParameters):
    results, qc = process_compression_samples(curves, params)
    rename = {
        "Young modulus (MPa)": "Young modulus (MPa)",
        "Max stress (MPa)": "Ultimate stress (MPa)",
        "Strain at max stress": "Strain at ultimate stress",
        "Max strain": "Max strain",
        "Energy (MPa)": "Toughness (MPa)",
    }
    return results.rename(columns=rename), qc

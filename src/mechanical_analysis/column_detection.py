"""Column and experiment type detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


STANDARD_VARIABLES = {
    "time": ["time", "tiempo"],
    "force": ["force", "load", "carga", "fz", "ch:load"],
    "displacement": ["extension", "elongation", "displacement", "deformation", "deformacion", "position"],
    "stress": ["stress", "esfuerzo", "engineering stress", "ch:stress"],
    "strain": ["strain", "deformation", "deformacion", "engineering strain", "ch:strain"],
    "depth": ["indentation depth", "position z", "depth", "penetration", "position"],
}

UNIT_PATTERNS = {
    "mm/mm": r"(mm/mm|strain)",
    "mN": r"\bmN\b",
    "MPa": r"\bMPa\b",
    "GPa": r"\bGPa\b",
    "N": r"\bN\b",
    "mm": r"\bmm\b",
    "um": r"(um|µm)",
    "s": r"\bs\b",
}

EXPERIMENT_KEYWORDS = {
    "tension": ["tension", "tensile", "traction", "traccion", "dogbone", "elongation"],
    "compression": ["compression", "compressive", "compresion", "compress"],
    "microindentation": ["indentation", "microindentation", "indentacion", "indenter", "depth", "penetration"],
    "flexion": ["flexion", "bending", "bend", "flexural", "orientation", "orientacion", "span"],
}


@dataclass
class ColumnMatch:
    original: str
    variable: str
    unit: str | None
    confidence: float
    evidence: str


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\[\](),:_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def detect_unit(text: str) -> str | None:
    for unit, pattern in UNIT_PATTERNS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            return unit
    return None


def detect_columns(df: pd.DataFrame, experiment_type: str | None = None) -> list[ColumnMatch]:
    matches = []
    for column in df.columns:
        normalized = normalize_text(str(column))
        best_variable = None
        best_score = 0.0
        best_term = ""
        variables = variable_priority(experiment_type)
        for variable in variables:
            terms = STANDARD_VARIABLES[variable]
            for term in terms:
                term_norm = normalize_text(term)
                if term_norm in normalized:
                    score = len(term_norm) / max(len(normalized), 1)
                    score = min(0.95, 0.55 + score)
                    if score > best_score:
                        best_variable = variable
                        best_score = score
                        best_term = term
        if best_variable is not None:
            matches.append(
                ColumnMatch(
                    original=str(column),
                    variable=best_variable,
                    unit=detect_unit(str(column)),
                    confidence=round(best_score, 3),
                    evidence=f"matched term '{best_term}'",
                )
            )
    return matches


def variable_priority(experiment_type: str | None = None) -> list[str]:
    if experiment_type == "microindentation":
        return ["time", "force", "depth", "displacement", "stress", "strain"]
    return ["time", "force", "stress", "strain", "displacement", "depth"]


def column_map(matches: list[ColumnMatch]) -> dict[str, str]:
    ordered = sorted(matches, key=lambda item: item.confidence, reverse=True)
    result = {}
    for match in ordered:
        result.setdefault(match.variable, match.original)
    return result


def detect_experiment_type(text_parts: list[str], matches: list[ColumnMatch]) -> dict:
    text = normalize_text(" ".join(text_parts + [m.original for m in matches]))
    scores = {}
    evidence = {}
    for experiment, keywords in EXPERIMENT_KEYWORDS.items():
        found = [keyword for keyword in keywords if normalize_text(keyword) in text]
        scores[experiment] = len(found)
        evidence[experiment] = found

    variables = {match.variable for match in matches}
    if {"stress", "strain"} <= variables or {"force", "displacement"} <= variables:
        scores["tension"] += 1
        scores["compression"] += 1
    if {"force", "depth"} <= variables or {"force", "time"} <= variables:
        scores["microindentation"] += 1

    best = max(scores, key=scores.get)
    total = sum(scores.values()) or 1
    return {
        "suggested": best,
        "confidence": round(scores[best] / total, 3),
        "scores": scores,
        "evidence": evidence[best],
    }

"""Input readers for CSV, Excel and TXT mechanical data files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pandas as pd


@dataclass
class DataTable:
    """A normalized table plus source metadata."""

    source_file: Path
    sheet_name: str | None
    data: pd.DataFrame
    metadata: dict


def read_file(path: str | Path) -> list[DataTable]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        return read_excel(path)
    if suffix == ".csv":
        return [read_csv(path)]
    if suffix == ".txt":
        return read_txt(path)
    raise ValueError(f"Formato no soportado: {path.suffix}")


def read_excel(path: Path) -> list[DataTable]:
    sheets = pd.read_excel(path, sheet_name=None)
    return [
        DataTable(path, sheet_name, data, {"source_type": "excel"})
        for sheet_name, data in sheets.items()
    ]


def read_csv(path: Path) -> DataTable:
    delimiter, decimal = detect_csv_format(path)
    data = pd.read_csv(path, sep=delimiter, decimal=decimal)
    return DataTable(
        path,
        None,
        data,
        {"source_type": "csv", "delimiter": delimiter, "decimal": decimal},
    )


def detect_csv_format(path: Path) -> tuple[str, str]:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ";" if sample.count(";") > sample.count(",") else ","

    decimal = ","
    numeric_commas = sum(char.isdigit() for char in sample.replace(",", ""))
    if "." in sample and numeric_commas:
        decimal = "."
    return delimiter, decimal


def read_txt(path: Path) -> list[DataTable]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if is_mach_txt(lines):
        return read_mach_txt(path, lines)
    return [read_txt_table(path, lines)]


def is_mach_txt(lines: list[str]) -> bool:
    joined_head = "\n".join(lines[:30]).lower()
    return "<mach-1 file>" in joined_head or (
        "amplitude, mm:" in joined_head and any("<data>" in line.lower() for line in lines[:80])
    )


def read_mach_txt(path: Path, lines: list[str] | None = None) -> list[DataTable]:
    lines = lines if lines is not None else path.read_text(encoding="utf-8", errors="ignore").splitlines()
    tables = []
    metadata_lines = []
    rows = []
    reading_data = False
    amplitude = None
    section_index = 0

    for line in lines:
        if line.startswith("Amplitude, mm:"):
            try:
                amplitude = float(line.split(":", 1)[1].strip())
            except ValueError:
                amplitude = None

        if line.startswith("<DATA>"):
            reading_data = False
            rows = []
            continue

        if line.startswith("Time, s"):
            rows = [line]
            reading_data = True
            continue

        if reading_data and line.startswith("<END DATA>"):
            data = parse_mach_rows(rows)
            if not data.empty:
                test = mach_test_from_amplitude(amplitude)
                data["Test"] = test
                tables.append(
                    DataTable(
                        path,
                        f"section_{section_index}_{test or 'unknown'}",
                        data,
                        {
                            "source_type": "mach_txt",
                            "metadata_text": "\n".join(metadata_lines),
                            "amplitude_mm": amplitude,
                            "test": test,
                        },
                    )
                )
                section_index += 1
            rows = []
            reading_data = False
            continue

        if reading_data:
            rows.append(line)
        else:
            metadata_lines.append(line)

    if reading_data and rows:
        data = parse_mach_rows(rows)
        if not data.empty:
            test = mach_test_from_amplitude(amplitude)
            data["Test"] = test
            tables.append(
                DataTable(
                    path,
                    f"section_{section_index}_{test or 'unknown'}",
                    data,
                    {
                        "source_type": "mach_txt",
                        "metadata_text": "\n".join(metadata_lines),
                        "amplitude_mm": amplitude,
                        "test": test,
                    },
                )
            )

    if not tables:
        raise ValueError(f"No se encontraron secciones Mach-1 validas en {path}")
    return tables


def parse_mach_rows(rows: list[str]) -> pd.DataFrame:
    data = pd.read_csv(StringIO("\n".join(rows)), sep="\t", header=0, usecols=[0, 1, 2])
    data.columns = ["Time", "Position", "Force"]
    return data.apply(pd.to_numeric, errors="coerce")


def mach_test_from_amplitude(amplitude: float | None) -> str | None:
    if amplitude is None:
        return None
    if amplitude > 0:
        return "Load"
    if amplitude < 0:
        return "Unload"
    return None


def read_txt_table(path: Path, lines: list[str] | None = None) -> DataTable:
    lines = lines if lines is not None else path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_index = detect_numeric_table_header(lines)
    metadata_lines = lines[:header_index]
    table_lines = lines[header_index:]
    if not table_lines:
        raise ValueError(f"No se encontro tabla numerica en {path}")

    delimiter = "\t" if "\t" in table_lines[0] else None
    data = pd.read_csv(
        path,
        sep=delimiter or r"\s+",
        engine="python",
        skiprows=header_index,
    )
    return DataTable(
        path,
        None,
        data,
        {"source_type": "txt", "metadata_text": "\n".join(metadata_lines)},
    )


def detect_numeric_table_header(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        lower = line.lower()
        has_known_header = any(
            token in lower
            for token in ("time", "load", "force", "stress", "strain", "position", "depth")
        )
        has_separator = "\t" in line or "," in line or ";" in line or " " in line
        if has_known_header and has_separator:
            return index
    return 0

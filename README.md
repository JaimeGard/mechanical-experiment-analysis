# Mechanical Experiment Analysis

Modular Python toolkit for assisted analysis of mechanical experiments:
tension, compression, flexion and microindentation.

The project is organized so the scientific calculations live in reusable
modules. A future frontend, such as Streamlit, can call these same functions
without rewriting the analysis.

## Current goals

- Read CSV, XLS/XLSX and TXT files.
- Detect columns such as force, displacement, stress, strain, load, depth and time.
- Propose cleaning actions without silently deleting data.
- Calculate stress-strain properties for tension and compression.
- Calculate flexural stress-strain properties for three-point bending.
- Analyze flexion summary tables with two-way ANOVA, Tukey and Weibull.
- Provide microindentation helpers for Hertz fitting and load-depth segmentation.
- Run descriptive statistics, ANOVA + Tukey, and Welch + Holm workflows.
- Generate publication-ready figures.
- Export processed data and audit logs.

## Structure

```text
src/mechanical_analysis/
├── readers.py
├── column_detection.py
├── cleaning_proposals.py
├── stress_strain.py
├── indentation.py
├── statistics_tools.py
├── plotting_tools.py
├── export_tools.py
└── run_analysis.py
```

Microindentation-specific executable scripts are kept in the repository root:

- `microindentation_analysis.py`
- `microindentation_statistics.py`

Compatibility wrappers are also present for older commands:

- `Codigo.py`
- `anova_hardness_eop.py`

Historical backups are stored in `legacy/`.

Local raw microindentation data should be organized as:

```text
data/raw/microindentation/
├── pre_autoclave/
│   ├── Lisa/
│   ├── Topo1/
│   └── Topo2/
└── post_autoclave/
    ├── Lisa/
    ├── Topo1/
    └── Topo2/
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run the interactive console workflow

From the repository root:

```bash
set PYTHONPATH=src
python -m mechanical_analysis.run_analysis
```

## Run microindentation pipeline

```powershell
python .\microindentation_analysis.py --input-dir .\data\raw\microindentation
python .\microindentation_statistics.py
```

On PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m mechanical_analysis.run_analysis
```

## Run tests

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_*.py"
```

## Scientific notes

For tension and compression, the software uses stress-strain columns directly
when available. If the instrument provides force-displacement data, the user
must provide the initial area and initial length. These values are never
hardcoded.

For microindentation, Hertz fitting is restricted to the spherical region using
the configured maximum depth. Oliver-Pharr style calculations should be treated
as a separate strategy and must report fit quality and assumptions.

## Auditability

Cleaning is proposal-based. Detected issues such as NaN, negative values,
pre-load regions, duplicates or vertical jumps are listed before they are
applied. Accepted actions are exported to `cleaning_log.json`.

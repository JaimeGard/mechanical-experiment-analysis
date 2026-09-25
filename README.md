# Mechanical Experiment Analysis

<<<<<<< HEAD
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
=======
Scientific Python toolkit for assisted processing, cleaning, analysis, visualization, and reporting of mechanical experiments, with initial support planned for **tensile testing, compression testing, and microindentation**.

> **Project status:** under active development. The repository currently defines the intended scientific workflow and software scope. Analysis modules are being implemented and validated incrementally.

## Objective

Mechanical testing data often arrive in different formats, with different column names, units, metadata, and pre-processing requirements. This project aims to provide a reproducible workflow that helps the user interpret experimental files, identify relevant variables, review proposed cleaning operations, perform experiment-specific calculations, generate publication-ready figures, and export traceable results.

The software is intended to **assist the researcher rather than silently modify experimental data**. Original files remain unchanged, and any proposed exclusion or transformation should be visible and approved by the user before being applied.

## Planned workflow

```text
Experimental file
      │
      ▼
CSV / XLS / XLSX / TXT
      │
      ▼
Text, metadata and column inspection
      │
      ▼
Experiment-type suggestion
      │
      ├── Tensile
      ├── Compression
      └── Microindentation
      │
      ▼
Variable and unit mapping
      │
      ▼
Raw-data visualization
      │
      ▼
Cleaning proposals
      │
      ▼
User review
[Approve / Reject / Modify]
      │
      ▼
Processed dataset
      │
      ▼
Mechanical analysis
      │
      ▼
Quality control
      │
      ▼
Statistics + figures
      │
      ▼
CSV / Excel / PNG / PDF / SVG
```

## Core design principles

### Human-reviewed data cleaning

The software may detect potentially problematic regions or values, such as:

- missing or non-finite values;
- pre-contact or pre-load regions;
- repeated headers or duplicated values;
- unexpected negative values;
- abrupt jumps or discontinuities;
- incomplete curves;
- potentially noisy regions.

Detected points should **not be deleted automatically**. The user must be able to inspect the proposed selection in both a table and a plot, understand the criterion used, and then approve, reject, or modify the selection.

Every accepted action should be recorded in an audit log.

### Text-aware experiment detection

The program should inspect:

- file names;
- sheet names;
- headers;
- metadata;
- variable names;
- units;
- descriptive text.

Terms such as `stress`, `strain`, `load`, `force`, `position`, `depth`, `tension`, `compression`, and `indentation` can be used to suggest the experiment type and map columns to standardized internal variables.

Ambiguous detections must be presented to the user for confirmation rather than being accepted silently.

### Traceability

Raw experimental files are treated as read-only inputs. Processed data, analysis parameters, cleaning decisions, figures, and summary tables are written as new outputs.

A typical analysis output is expected to include:

```text
results/
└── experiment_run/
    ├── processed_data.csv
    ├── cleaning_log.json
    ├── analysis_parameters.json
    ├── mechanical_properties.csv
    ├── summary.xlsx
    └── figures/
        ├── raw_curve.png
        ├── cleaning_preview.png
        ├── processed_curve.png
        └── fit_region.png
```

## Supported experiment types

### Tensile testing

The tensile-analysis module is intended to work with either:

- stress and strain supplied directly by the testing machine; or
- force and displacement, together with the specimen's initial geometry.

When required, engineering stress and strain can be calculated as:

```text
stress = force / initial_cross_sectional_area
strain = displacement / initial_gauge_length
```

Planned outputs include Young's modulus, fit quality, maximum tensile stress, strain at maximum stress, maximum recorded strain, and energy-related quantities when scientifically appropriate.

### Compression testing

Compression analysis follows a separate workflow from tensile testing. The software should support stress/strain data supplied by the instrument or derive them from force, displacement, and specimen geometry.

Specimen dimensions must be provided or confirmed by the user and must not be hard-coded.

Planned outputs include compressive modulus, fit quality, maximum compressive stress, strain at maximum stress, stress at user-defined strain levels, and area under the stress-strain curve.

### Microindentation

Microindentation data are expected primarily as **TXT files** containing numerical data and potentially additional textual metadata.

The TXT reader should be able to inspect:

- encoding;
- delimiters;
- decimal format;
- metadata lines;
- table start;
- numerical columns;
- units.

Relevant variables may include load, penetration depth, displacement, and time.

The analysis workflow should distinguish contact, loading, maximum load/depth, and unloading before applying the selected mechanical model. Scientific parameters and assumptions must remain explicit and configurable.

## Elastic-region analysis

The region used to estimate Young's modulus should never be hidden from the user.

Planned selection methods include:

- manual region selection;
- strain interval;
- fraction of maximum stress;
- automatic linear-region suggestion.

The selected points, fitted line, modulus, and fit quality should be displayed together for review.

## Statistical analysis

The statistical layer is planned to remain independent from the mechanical-analysis modules.

Potential methods include:

- descriptive statistics;
- one-way ANOVA with Tukey HSD;
- Welch ANOVA;
- Welch pairwise comparisons with multiple-comparison correction.

The reference/control group must be selected explicitly rather than inferred from a hard-coded group name.

## Planned software architecture

```text
src/
└── mechanical_analysis/
    ├── io/
    │   ├── excel_reader.py
    │   ├── csv_reader.py
    │   └── txt_reader.py
    ├── detection/
    │   ├── experiment_detector.py
    │   ├── column_detector.py
    │   └── unit_detector.py
    ├── cleaning/
    │   ├── detector.py
    │   ├── proposals.py
    │   └── audit.py
    ├── experiments/
    │   ├── tension.py
    │   ├── compression.py
    │   └── microindentation.py
    ├── statistics.py
    ├── plotting.py
    ├── export.py
    ├── qc.py
    └── models.py

app/
└── streamlit_app.py

tests/
examples/
docs/
```

The scientific analysis logic should remain inside `src/`, independent from the user interface, so that calculations can be tested and reused programmatically.

## Quality control

The analysis should be able to report states such as:

- `PASS`
- `WARNING`
- `REVIEW`

Potential warnings include unknown units, ambiguous column mapping, insufficient data points, poor linear-fit quality, incomplete loading/unloading curves, or unexpected numerical behavior.

A warning should inform the user rather than silently force a correction.

## Data policy

Raw experimental datasets are not intended to be committed to the public repository unless they are synthetic, anonymized, or explicitly cleared for sharing.

Private experimental data, generated results, and large intermediate files should remain outside version control.

## Validation philosophy

Mechanical calculations will be added incrementally and should be checked against known analytical cases, previously validated experimental workflows, or synthetic datasets before being treated as stable.

No equation, threshold, or physical parameter should be modified merely to obtain a visually expected result. When a result is inconsistent, the software should report the discrepancy and preserve enough information for the user to investigate it.

## Author

**Jaime Gardilcic**  
Bioengineering · Computer Engineering · Scientific Computing · Experimental Data Analysis
>>>>>>> 83d1388f2f02c53597b34cb68bb42b1919b3fbe9

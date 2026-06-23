# Grand_IDC

Standalone GrandQC x NCI Imaging Data Commons pipeline for TCGA whole-slide QC.

This repository was split out from `IDC-Tutorials` to keep the capstone workflow separate from tutorial notebooks.

## Contents

- `modules/` - DICOM-to-TIFF utilities and GrandQC direct-DICOM QC runner.
- `scripts/run_cohort_qc.py` - scalable IDC cohort QC workflow.
- `app/qc_dashboard.py` - Streamlit artifact subsetting dashboard.
- `notebooks/idc_grandqc_demo.ipynb` - reproducible IDC + GrandQC demo notebook.
- `notebooks/idc_grandqc_demo_data/` - small saved demo outputs, masks, parquet files, and dashboard export.
- `notebooks/pathomics/` - validation reference masks and comparison outputs used by the demo.
- `grandqc/` - read-only GrandQC reference code and local checkpoint locations.
- `docs/cohort_qc.md` - cohort workflow documentation.

## Install

```powershell
python -m pip install -r requirements.txt
```

If Streamlit is not on PATH, launch it through Python:

```powershell
python -m streamlit run app/qc_dashboard.py
```

## Canonical Cohort Run

The committed cohort artifacts are generated with one documented command: three diagnostic hematoxylin slide series each from KIRC, LUAD, and PRAD.

```powershell
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force
```

The same command in a POSIX shell:

```bash
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force
```

Use `--diagnostic-only` to keep DX diagnostic slides and drop frozen-section TS/BS series. Omit it only when frozen-section slides are intentionally part of the cohort.

## Launch Dashboard

```powershell
python -m streamlit run app/qc_dashboard.py
```

The dashboard reads the saved cohort outputs from `notebooks/idc_grandqc_demo_data/cohort_run` by default. It resolves mask and tile paths relative to that cohort directory, so the repo can be cloned to a new location without editing path columns.

## Data And Checkpoints

Raw DICOM/TIFF slide inputs are intentionally not tracked. The pipeline downloads DICOM inputs temporarily when needed and deletes them by default after scoring. Saved QC outputs, masks, tile parquet files, and dashboard-ready summaries are tracked because they are small enough for GitHub.

GrandQC model checkpoints are not tracked because they are large and should come from the official GrandQC sources documented in the notebook/module preflight checks.

## Review Flags

`cohort_qc_summary.parquet` includes `qc_flag_review` and `qc_flag_reason`. A slide is flagged when any single artifact class exceeds the configured threshold, default `0.60`, or when total artifact burden exceeds `0.90`. Very high single-class burden, especially darkspot/foreign-object, should be visually confirmed in IDC SLIM because it may reflect a GrandQC model edge case rather than true slide quality.

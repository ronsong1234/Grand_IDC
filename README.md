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
python -m streamlit run app\qc_dashboard.py
```

## Run Cohort QC

Small smoke run:

```powershell
python scriptsun_cohort_qc.py `
  --collection tcga_brca tcga_prad tcga_luad `
  --require-hematoxylin `
  --max-slides 1 `
  --artifact-mpp 1.5 `
  --workers 1 `
  --out-dir notebooks\idc_grandqc_demo_data\cohort_run
```

Larger run:

```powershell
python scriptsun_cohort_qc.py `
  --collection tcga_brca tcga_prad tcga_luad `
  --require-hematoxylin `
  --max-slides 50 `
  --artifact-mpp 1.5 `
  --workers 1 `
  --out-dir notebooks\idc_grandqc_demo_data\cohort_run
```

## Launch Dashboard

```powershell
python -m streamlit run app\qc_dashboard.py
```

The dashboard reads the saved cohort outputs from `notebooks/idc_grandqc_demo_data/cohort_run` by default.

## Data And Checkpoints

Raw DICOM/TIFF slide inputs are intentionally not tracked. The pipeline downloads DICOM inputs temporarily when needed and deletes them by default after scoring. Saved QC outputs, masks, tile parquet files, and dashboard-ready summaries are tracked because they are small enough for GitHub.

GrandQC model checkpoints are not tracked because they are large and should come from the official GrandQC sources documented in the notebook/module preflight checks.

# GrandQC IDC Cohort QC

This workflow scales the validated GrandQC direct-DICOM path from the demo
notebook to an IDC slide cohort, then serves the resulting QC outputs in a local
dashboard.

## Validation Context

The canonical reader path is direct DICOM through the GrandQC-compatible DICOM
slide shim in `modules/grandqc_qc.py`. In prior validation in this repository,
that path reached mean Dice 0.999 against the Zenodo reference masks
(`10.5281/zenodo.14041578`). TIFF conversion is available only as a per-slide
fallback when DICOM reading fails, and fallback use is recorded in the summary.

## Run Cohort QC

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default capped cohort:

```bash
python scripts/run_cohort_qc.py \
  --collection tcga_brca tcga_prad tcga_luad \
  --require-hematoxylin --max-slides 50 \
  --artifact-mpp 1.5 --workers 1 \
  --out-dir notebooks/idc_grandqc_demo_data/cohort_run
```

On Windows PowerShell:

```powershell
python scripts/run_cohort_qc.py `
  --collection tcga_brca tcga_prad tcga_luad `
  --require-hematoxylin --max-slides 50 `
  --artifact-mpp 1.5 --workers 1 `
  --out-dir notebooks/idc_grandqc_demo_data/cohort_run
```

Resume or extend the same run by reusing the output directory. Existing slides
with both `mask_qc/<slide_id>_mask.png` and
`tiles/<slide_id>_tiles.parquet` are skipped unless `--force` is supplied.

Downloaded DICOM inputs are temporary by default. After each slide finishes,
the runner deletes that slide's downloaded DICOM series from `slides/`. Small
outputs such as masks, parquet summaries, figures, and reports remain local.
Use `--keep-slides` only if you explicitly want to retain the downloaded DICOM
or TIFF fallback inputs.

```bash
python scripts/run_cohort_qc.py \
  --collection tcga_brca tcga_prad tcga_luad \
  --require-hematoxylin --max-slides 50 \
  --artifact-mpp 1.5 --workers 1 \
  --out-dir notebooks/idc_grandqc_demo_data/cohort_run
```

Optional TIFF fallback:

```bash
python scripts/run_cohort_qc.py \
  --collection tcga_brca tcga_prad tcga_luad \
  --require-hematoxylin --max-slides 50 \
  --artifact-mpp 1.5 --workers 1 --tiff-fallback \
  --out-dir notebooks/idc_grandqc_demo_data/cohort_run
```

Keep `--workers 1` for GPU runs unless the GPU has enough memory for multiple
GrandQC model copies. Process workers are most useful for CPU execution.

## Output Files

| File | Purpose |
| --- | --- |
| `cohort_manifest.parquet` | Resolved IDC slide cohort with identifiers, metadata, and precomputed SLIM URLs. |
| `cohort_qc_summary.parquet` | One row per slide with GrandQC summary, IDC metadata, output paths, reader path, and runtime. |
| `cohort_qc_tiles.parquet` | Concatenated per-tile QC scores across the cohort. |
| `failures.parquet` | Per-slide exception records and tracebacks. Empty if no failures occurred. |
| `run_metadata.json` | IDC version, idc-index version, GrandQC weight records, command context, runtime, and counts. |
| `cohort_qc_report.md` | Short analysis report with links to generated figures. |
| `figures/*.png` | Histogram, collection boxplot, artifact prevalence, and usable-count figures. |
| `mask_qc/*.png` | GrandQC class masks for per-slide drill-down. |
| `tiles/*_tiles.parquet` | Per-slide tile outputs used for resumability and aggregation. |

## Inspect the Report

Open:

```text
notebooks/idc_grandqc_demo_data/cohort_run/cohort_qc_report.md
```

The report summarizes processed and failed slides, fallback counts, artifact
burden distributions, artifact class prevalence, usable counts, worst slides,
and a short correlation note.

## Launch the Dashboard

```bash
streamlit run app/qc_dashboard.py
```

The dashboard defaults to:

```text
notebooks/idc_grandqc_demo_data/cohort_run
```

To point it elsewhere, set `GRANDQC_COHORT_DIR` or edit the sidebar path after
launch:

```bash
GRANDQC_COHORT_DIR=/path/to/cohort_run streamlit run app/qc_dashboard.py
```

The dashboard runs offline from the precomputed parquet and PNG files. It does
not query IDC and does not run GrandQC.

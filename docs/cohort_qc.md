# GrandQC IDC Cohort QC

This workflow scales the validated GrandQC direct-DICOM path from the demo notebook to an IDC slide cohort, then serves the resulting QC outputs in a local dashboard.

## Validation Context

The canonical reader path is direct DICOM through the GrandQC-compatible DICOM slide shim in `modules/grandqc_qc.py`. In prior validation in this repository, that path reached mean Dice 0.999 against the Zenodo reference masks (`10.5281/zenodo.14041578`). TIFF conversion is available only as a per-slide fallback when DICOM reading fails, and fallback use is recorded in the summary.

## Canonical Committed Run

The committed cohort artifacts use this exact command: three diagnostic hematoxylin slide series each from KIRC, LUAD, and PRAD.

```bash
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force
```

PowerShell equivalent:

```powershell
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --require-hematoxylin --diagnostic-only --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --force
```

`--require-hematoxylin` filters on IDC `sm_index.staining_usingSubstance_CodeMeaning`. `--diagnostic-only` keeps only slide IDs containing `DX`, which drops frozen-section `TS` and `BS` series. The runner logs per-collection candidate counts before stain filtering, after stain filtering, after diagnostic filtering, and after the per-collection cap. Collections that contribute zero slides are recorded in `run_metadata.json` under `collections_with_no_slides`; no substitute collection is selected silently.

Downloaded DICOM inputs are temporary by default. After each slide finishes, the runner deletes that slide's downloaded DICOM series from `slides/`. Small outputs such as masks, parquet summaries, figures, and reports remain local. Use `--keep-slides` only if you explicitly want to retain downloaded DICOM or TIFF fallback inputs.

## Output Files

| File | Purpose |
| --- | --- |
| `cohort_manifest.parquet` | Resolved IDC slide cohort with identifiers, selection ranks, metadata, and precomputed SLIM URLs. |
| `cohort_qc_summary.parquet` | One row per slide with GrandQC summary, IDC metadata, repo-portable output paths, reader path, runtime, and manual-review flags. |
| `cohort_qc_tiles.parquet` | Concatenated per-tile QC scores across the cohort. |
| `failures.parquet` | Per-slide exception records and tracebacks. Empty if no failures occurred. |
| `run_metadata.json` | IDC version, idc-index version, filter state, selection counts, GrandQC weight records, command context, runtime, and consistency fields. |
| `cohort_qc_report.md` | Short analysis report with selection counts, review flags, and links to generated figures. |
| `figures/*.png` | Histogram, collection boxplot, artifact prevalence, and usable-count figures. |
| `mask_qc/*.png` | GrandQC class masks for per-slide drill-down. |
| `tiles/*_tiles.parquet` | Per-slide tile outputs used for resumability and aggregation. |

Persisted output paths such as `mask_path` and `tile_parquet_path` are relative to the cohort output directory using forward slashes, for example `mask_qc/<slide_id>_mask.png`. They should not contain local absolute paths.

## Manual Review Flags

`cohort_qc_summary.parquet` includes:

- `qc_flag_review`: `True` when a slide should be visually reviewed.
- `qc_flag_reason`: the threshold that was crossed.

The default rules flag a slide if any single artifact class fraction is above `--single-class-flag-threshold 0.60` or if total artifact burden is above `0.90`. Very high single-class burden, notably darkspot/foreign-object, may reflect a GrandQC model edge case rather than true slide quality and should be visually confirmed in SLIM.

## Launch the Dashboard

```bash
streamlit run app/qc_dashboard.py
```

The dashboard defaults to:

```text
notebooks/idc_grandqc_demo_data/cohort_run
```

To point it elsewhere, set `GRANDQC_COHORT_DIR` or edit the sidebar path after launch:

```bash
GRANDQC_COHORT_DIR=/path/to/cohort_run streamlit run app/qc_dashboard.py
```

The dashboard runs offline from the precomputed parquet and PNG files. It does not query IDC and does not run GrandQC.

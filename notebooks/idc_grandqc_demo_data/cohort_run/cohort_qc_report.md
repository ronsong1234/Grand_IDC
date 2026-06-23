# GrandQC IDC Cohort QC Report

## Validation Context

This cohort run uses the direct-DICOM GrandQC path. In prior validation in this repository, the direct-DICOM path reached mean Dice 0.999 against the Zenodo reference masks (DOI 10.5281/zenodo.14041578). TIFF fallback is recorded separately when used.

## Run Summary

- Collections: tcga_brca, tcga_prad, tcga_luad
- IDC data version: v24
- Slides in manifest: 3
- Slides summarized: 3
- Slides processed this invocation: 0
- Slides skipped from existing outputs: 3
- Failed slides: 0
- TIFF fallback slides: 0
- Artifact model MPP: 1.5
- Total runtime seconds: 5.993

## Partial Run Note

This is a deterministic partial cohort run because the per-collection cap is 1 rather than 50. Existing slide outputs are resumable; use the command below to extend the run:

```bash
python scripts/run_cohort_qc.py --collection tcga_brca tcga_prad tcga_luad --max-slides 50 --artifact-mpp 1.5 --workers 1 --out-dir notebooks\idc_grandqc_demo_data\cohort_run --require-hematoxylin
```

## Per-Collection Summary

| collection_id | n_slides | median_tissue_percentage | median_artifact_percentage | mean_artifact_percentage | n_usable |
| --- | --- | --- | --- | --- | --- |
| tcga_brca | 1 | 0.1894 | 0.0000 | 0.0000 | 1 |
| tcga_luad | 1 | 0.4486 | 0.9930 | 0.9930 | 0 |
| tcga_prad | 1 | 0.3449 | 0.2897 | 0.2897 | 0 |

## Dominant Artifact Classes

| artifact | mean_fraction_of_tissue |
| --- | --- |
| Darkspot/foreign | 0.3037 |
| Fold | 0.0936 |
| Edge/air bubble | 0.0253 |
| Out of focus | 0.0050 |
| Pen marking | 0.0000 |

## Top Worst Slides

| slide_id | collection_id | PatientID | artifact_percentage_of_tissue | tissue_percentage | usable | slim_url |
| --- | --- | --- | --- | --- | --- | --- |
| TCGA-05-4425-01Z-00-DX1 | tcga_luad | TCGA-05-4425 | 0.9930 | 0.4486 | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.279579197257318288778991191734443402557/series/1.3.6.1.4.1.5962.99.1.1064031772.132625037.1637446604316.2.0 |
| TCGA-CH-5794-01A-01-BS1 | tcga_prad | TCGA-CH-5794 | 0.2897 | 0.3449 | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.26722538680323900011852739017200218893/series/1.3.6.1.4.1.5962.99.1.2107846839.1747214737.1638490419383.2.0 |
| TCGA-A7-A26J-01B-02-BS2 | tcga_brca | TCGA-A7-A26J | 0.0000 | 0.1894 | True | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.313270449313106073714723178854675013710/series/1.3.6.1.4.1.5962.99.1.1247079754.248369703.1637629652298.2.0 |

## Correlation Note

Spearman artifact burden vs size_MB: -0.500.

## Figures

![artifact_histogram](figures/artifact_histogram.png)

![artifact_boxplot_by_collection](figures/artifact_boxplot_by_collection.png)

![artifact_prevalence](figures/artifact_prevalence.png)

![usable_by_collection](figures/usable_by_collection.png)

## Resume Command

```bash
python scripts/run_cohort_qc.py --collection tcga_brca tcga_prad tcga_luad --max-slides 1 --artifact-mpp 1.5 --workers 1 --out-dir notebooks\idc_grandqc_demo_data\cohort_run --require-hematoxylin
```

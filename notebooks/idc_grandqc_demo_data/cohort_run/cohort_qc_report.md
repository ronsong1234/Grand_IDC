# GrandQC IDC Cohort QC Report

## Validation Context

This cohort run uses the direct-DICOM GrandQC path. In prior validation in this repository, the direct-DICOM path reached mean Dice 0.999 against the Zenodo reference masks (DOI 10.5281/zenodo.14041578). TIFF fallback is recorded separately when used.

## Run Summary

- Requested collections: tcga_kirc, tcga_luad, tcga_prad
- Collections represented in summary: tcga_kirc, tcga_luad, tcga_prad
- Collections with no selected slides: none
- IDC data version: v24
- Slides in manifest: 9
- Slides summarized: 9
- Slides processed this invocation: 9
- Slides skipped from existing outputs: 0
- Failed slides: 0
- TIFF fallback slides: 0
- Hematoxylin filter active: True
- Diagnostic-only filter active: True
- Per-collection cap: 3
- Artifact model MPP: 1.5
- Manual-review flags: 3
- Total runtime seconds: 514.81

## Selection Counts

| collection_id | candidate_count | after_stain_filter_count | after_diagnostic_filter_count | selected_count |
| --- | --- | --- | --- | --- |
| tcga_kirc | 2173 | 2173 | 519 | 3 |
| tcga_luad | 1608 | 1608 | 541 | 3 |
| tcga_prad | 1172 | 1172 | 449 | 3 |

## Per-Collection Summary

| collection_id | n_slides | median_tissue_percentage | median_artifact_percentage | mean_artifact_percentage | n_usable | n_flagged |
| --- | --- | --- | --- | --- | --- | --- |
| tcga_kirc | 3 | 0.4444 | 0.0589 | 0.3153 | 2 | 1 |
| tcga_luad | 3 | 0.4486 | 0.9263 | 0.7110 | 0 | 2 |
| tcga_prad | 3 | 0.3097 | 0.0026 | 0.0080 | 3 | 0 |

## Dominant Artifact Classes

| artifact | mean_fraction_of_tissue |
| --- | --- |
| Darkspot/foreign | 0.2031 |
| Out of focus | 0.1105 |
| Edge/air bubble | 0.0265 |
| Fold | 0.0046 |
| Pen marking | 0.0002 |

## Slides Flagged For Manual Review

Very high single-class burden, notably darkspot/foreign-object, may reflect a model edge case rather than true slide quality and should be visually confirmed in the SLIM viewer.

| slide_id | collection_id | dominant_artifact_class | artifact_percentage_of_tissue | qc_flag_reason | slim_url |
| --- | --- | --- | --- | --- | --- |
| TCGA-B8-4143-01Z-00-DX1 | tcga_kirc | Out of focus (0.885) | 0.8849 | Out of focus fraction 0.885 > 0.60 | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.179480945830321694458820985259819066015/series/1.3.6.1.4.1.5962.99.1.1851669424.1605604044.1638234241968.2.0 |
| TCGA-05-4425-01Z-00-DX1 | tcga_luad | Darkspot/foreign (0.902) | 0.9930 | total artifact fraction 0.993 > 0.90; Darkspot/foreign fraction 0.902 > 0.60 | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.279579197257318288778991191734443402557/series/1.3.6.1.4.1.5962.99.1.1064031772.132625037.1637446604316.2.0 |
| TCGA-05-5429-01Z-00-DX1 | tcga_luad | Darkspot/foreign (0.874) | 0.9263 | total artifact fraction 0.926 > 0.90; Darkspot/foreign fraction 0.874 > 0.60 | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.103522050629681285487578235136061460553/series/1.3.6.1.4.1.5962.99.1.1051000742.1678965474.1637433573286.2.0 |

## Highest Artifact Burden Slides

| slide_id | collection_id | PatientID | artifact_percentage_of_tissue | tissue_percentage | usable | qc_flag_review | slim_url |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TCGA-05-4425-01Z-00-DX1 | tcga_luad | TCGA-05-4425 | 0.9930 | 0.4486 | False | True | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.279579197257318288778991191734443402557/series/1.3.6.1.4.1.5962.99.1.1064031772.132625037.1637446604316.2.0 |
| TCGA-05-5429-01Z-00-DX1 | tcga_luad | TCGA-05-5429 | 0.9263 | 0.4749 | False | True | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.103522050629681285487578235136061460553/series/1.3.6.1.4.1.5962.99.1.1051000742.1678965474.1637433573286.2.0 |
| TCGA-B8-4143-01Z-00-DX1 | tcga_kirc | TCGA-B8-4143 | 0.8849 | 0.7639 | False | True | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.179480945830321694458820985259819066015/series/1.3.6.1.4.1.5962.99.1.1851669424.1605604044.1638234241968.2.0 |
| TCGA-05-5715-01Z-00-DX1 | tcga_luad | TCGA-05-5715 | 0.2138 | 0.2750 | False | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.79534596147150060300980758655893773130/series/1.3.6.1.4.1.5962.99.1.1043788931.804112630.1637426361475.2.0 |
| TCGA-A3-3365-01Z-00-DX1 | tcga_kirc | TCGA-A3-3365 | 0.0589 | 0.4444 | True | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.165124576324729917495351402062217427671/series/1.3.6.1.4.1.5962.99.1.1826481338.1785764252.1638209053882.2.0 |
| TCGA-HC-8266-01Z-00-DX1 | tcga_prad | TCGA-HC-8266 | 0.0211 | 0.3097 | True | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.330889039761929890860113659637361984963/series/1.3.6.1.4.1.5962.99.1.2089563282.121252027.1638472135826.2.0 |
| TCGA-HC-7078-01Z-00-DX1 | tcga_prad | TCGA-HC-7078 | 0.0026 | 0.2161 | True | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.334960589638892321409982779093440465185/series/1.3.6.1.4.1.5962.99.1.2110774132.1542723744.1638493346676.2.0 |
| TCGA-A3-3385-01Z-00-DX1 | tcga_kirc | TCGA-A3-3385 | 0.0022 | 0.4078 | True | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.136041208857174869342867821367555555389/series/1.3.6.1.4.1.5962.99.1.1832980161.1104794191.1638215552705.2.0 |
| TCGA-HC-7080-01Z-00-DX1 | tcga_prad | TCGA-HC-7080 | 0.0005 | 0.4300 | True | False | https://viewer.imaging.datacommons.cancer.gov/slim/studies/2.25.172527682415708888720237191632420109122/series/1.3.6.1.4.1.5962.99.1.2085687033.1091904155.1638468259577.2.0 |

## Correlation Note

Spearman artifact burden vs size_MB: -0.400.

## Figures

![artifact_histogram](figures/artifact_histogram.png)

![artifact_boxplot_by_collection](figures/artifact_boxplot_by_collection.png)

![artifact_prevalence](figures/artifact_prevalence.png)

![usable_by_collection](figures/usable_by_collection.png)

## Reproduce This Run

```bash
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --require-hematoxylin --diagnostic-only --force
```

## Resume Command

```bash
python scripts/run_cohort_qc.py --collection tcga_kirc tcga_luad tcga_prad --max-slides 3 --artifact-mpp 1.5 --workers 1 --out-dir notebooks/idc_grandqc_demo_data/cohort_run --require-hematoxylin --diagnostic-only
```

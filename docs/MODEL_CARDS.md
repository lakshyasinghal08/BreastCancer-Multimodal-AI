# Unimodal Expert Model Cards

All seven standalone experts were trained independently using patient-disjoint Phase 2/3 splits (`seed = 42`, zero cross-modal fusion). Numbers below are strictly observed held-out test results from `outputs/phase4_experts/expert_comparison_table.csv` and `outputs/phase4_experts/export_verification_summary.json`.

| Modality | Architecture | Parameters | Weight Size (MB) | Best Epoch | Test Acc | Test ROC-AUC | Test PR-AUC | Test F1 | Test MCC | TorchScript Parity Max Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mammography` | `MammographyClassifier` | 153,362 | 0.585 | 4 / 10 | 0.5852 | 0.5700 | 0.5491 | 0.2000 | 0.1197 | `0.0` (verified) |
| `ultrasound` | `UltrasoundClassifier` | 153,362 | 0.585 | 7 / 13 | 0.7845 | 0.7689 | 0.5093 | 0.5283 | 0.4035 | `0.0` (verified) |
| `histopathology` | `HistopathologyClassifier` | 153,650 | 0.586 | 6 / 7 | 0.8070 | 0.8838 | 0.8799 | 0.8094 | 0.6142 | `0.0` (verified) |
| `mri` | `MRIClassifier` | 153,362 | 0.585 | 8 / 12 | 0.5556 | 0.4808 | 0.6436 | 0.6735 | -0.0213 | `0.0` (verified) |
| `clinical` | `ClinicalDiagnosticMLP` | 43,490 | 0.166 | 1 / 9 | 0.9412 | 0.9882 | 0.9872 | 0.9254 | 0.8794 | `0.0` (verified) |
| `ehr` | `EHRExpertMLP` | 63,618 | 0.243 | 1 / 9 | 0.7500 | 0.6125 | 0.2950 | 0.5000 | 0.3671 | `0.0` (verified) |
| `genomic` | `GenomicExpertNetwork` | 14,114,568 | 53.843 | 3 / 10 | 0.8636 | 1.0000 | 1.0000 | 0.9231 | 0.4629 | `0.0` (verified) |

## Cross-Validation Summary (5-Fold Patient-Disjoint CV)
| Modality | Folds | Accuracy (Mean +/- SD) | ROC-AUC (Mean +/- SD) | ROC-AUC 95% CI | F1 (Mean +/- SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clinical` | 5 | `0.9737 +/- 0.0186` | `0.9957 +/- 0.0065` | `[0.9900, 1.0000]` | `0.9650 +/- 0.0247` |
| `ehr` | 5 | `0.5765 +/- 0.0806` | `0.5510 +/- 0.0780` | `[0.4825, 0.6194]` | `0.3001 +/- 0.0901` |
| `genomic` | 5 | `0.9579 +/- 0.0566` | `1.0000 +/- 0.0000` | `[1.0000, 1.0000]` | `0.9762 +/- 0.0329` |

## Limitations & Export Environment Notes
- **ONNX Runtime Environment Block:** `torch.onnx.export` is blocked in the current base Python environment due to `protobuf` runtime/gencode mismatch (`runtime 5.29.6` vs `onnx gencode 6.31.1`) and missing `onnxruntime`; TorchScript exports (`model_torchscript.pt`) are fully verified across all 7 experts (`max_logit_abs_diff = 0.0`).
- **MRI Target Scope:** `TCGA-BRCA` MRI cohort contains 100% malignant primary breast tumors (`label=1` in diagnostic diagnosis), so MRI unimodal expert optimization uses clinical pathologic T-stage (`pathologic_t_ge_2`, T2+ vs T1).

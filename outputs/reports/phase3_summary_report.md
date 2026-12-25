# Phase 3 Unimodal Expert Training & Evaluation Summary

Seed: `42` | Checkpoints: `outputs/checkpoints/phase3/` *(historical `outputs/models/` preserved untouched)*

## 1. Expert Model Summary
| modality   | architecture   | input_spec   |   total_parameters |   weight_memory_mb |   train_samples |   val_samples |   test_samples |
|:-----------|:---------------|:-------------|-------------------:|-------------------:|----------------:|--------------:|---------------:|
| mri        | MRIClassifier  | [224, 224]   |             153362 |              0.585 |            1376 |           277 |            288 |

## 2. Held-Out Test Set Evaluation (Sample-Level & Patient-Aggregated)
| modality   |   best_epoch |   epochs_run |   train_loss |   val_loss |   val_roc_auc |   test_roc_auc |   test_pr_auc |   test_accuracy |   test_precision |   test_recall |   test_f1_score |   test_brier |   patient_roc_auc |   patient_accuracy |   misclassified |   fp |   fn |
|:-----------|-------------:|-------------:|-------------:|-----------:|--------------:|---------------:|--------------:|----------------:|-----------------:|--------------:|----------------:|-------------:|------------------:|-------------------:|----------------:|-----:|-----:|
| mri        |            8 |           12 |       0.3444 |     0.9786 |        0.5645 |         0.4808 |        0.6436 |          0.5556 |             0.66 |        0.6875 |          0.6735 |       0.3054 |            0.4306 |             0.6111 |             128 |   68 |   60 |

## 3. Verification Notes
- Every expert was trained independently via Phase 2 `create_modality_dataloader` (zero cross-modal fusion).
- `MRI` (`Vision_Genomic_Fusion`) was evaluated on real TCGA clinical tumor-size stage (`pathologic_t_ge_2`: T2+ vs T1, 0 missing across 122 TCGA patients) because all 122 TCGA patients are 100% malignant invasive carcinoma.
- `Histopathology` was filtered strictly to `dataset_name="Histopathology"` (Janowczyk IDC 50x50 binary benign/malignant patches) with deterministic 16 patches/patient/class balanced cap (`seed=42`).
- `Genomic` (`GSE45827`) excluded non-patient `cell_line` controls in binary tumor vs normal training (`test_samples=22`: 21 malignant vs 1 normal).
- Raw test prediction logits & probabilities were saved per modality in `outputs/phase3/<modality>/test_predictions.parquet` without post-hoc temperature scaling.

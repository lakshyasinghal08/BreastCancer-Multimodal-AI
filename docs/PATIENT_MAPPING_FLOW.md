# Universal Patient Identity Mapping & Pairing Flow

## 1. Namespace Normalization
To prevent false cross-cohort ID collisions (for example numeric ID `8913` shared across independent cohorts), patient identifiers are namespaced by origin:
- `CLIN_<id>`: Wisconsin Clinical FNA cohort (`Clinical/data.csv`)
- `CBIS_P_<id>`: CBIS-DDSM mammography patients
- `BUSI_<class>_<idx>`: BUSI ultrasound scans (`Dataset_BUSI_with_GT`)
- `HISTO_<dir>`: Histopathology IDC patch cohorts
- `GSE_<id>`: GSE45827 microarray genomic cohort
- `TCGA-XX-XXXX`: Authentic TCGA-BRCA identifiers spanning `Vision_Genomic_Fusion` (`MRI`, `SVS`, `RNA_CNV_ModelReady.csv`) and `EHR/BRCA.csv`

Exact-key and known-prefix resolution (`src/datasets/package.py`) replaces earlier unsafe substring matching (`patient_id in key`).

## 2. `UnifiedPatientRecord` & 7-Bit Availability Masks
Implemented in `src/data/patient_mapping.py` (`UnifiedPatientRecord`), every patient receives a canonical 7-bit availability mask indexed in `MODALITIES` order:
`("mammography", "ultrasound", "histopathology", "mri", "clinical", "ehr", "genomic")`.

## 3. Genuine Cross-Modality Pairing (`k = 1..7`)
Executed via `MultimodalPairingEngine` (`outputs/tables/multimodal_pairing_combinations.csv`):

| Modality Cardinality | Combination | 7-Bit Mask | Genuine Patients | Share (%) |
| :---: | :--- | :--- | :---: | :---: |
| `k = 1` | `ultrasound` | `[0 1 0 0 0 0 0]` | 780 | 28.90% |
| `k = 1` | `clinical` | `[0 0 0 0 1 0 0]` | 569 | 21.08% |
| `k = 1` | `mammography` | `[1 0 0 0 0 0 0]` | 561 | 20.79% |
| `k = 1` | `ehr` (non-VGF TCGA) | `[0 0 0 0 0 1 0]` | 287 | 10.63% |
| `k = 1` | `histopathology` (IDC) | `[0 0 1 0 0 0 0]` | 229 | 8.48% |
| `k = 1` | `genomic` (GSE45827) | `[0 0 0 0 0 0 1]` | 151 | 5.59% |
| `k = 2` | `mri+genomic` | `[0 0 0 1 0 0 1]` | 1 | 0.04% |
| `k = 3` | `histopathology+mri+genomic` | `[0 0 1 1 0 0 1]` | 74 | 2.74% |
| `k = 3` | `mri+ehr+genomic` | `[0 0 0 1 0 1 1]` | 6 | 0.22% |
| `k = 4` | `histopathology+mri+ehr+genomic` | `[0 0 1 1 0 1 1]` | 41 | 1.52% |
| `k = 5, 6, 7` | *None (no cross-cohort patient linkage)* | `none` | **0** | **0.00%** |

Incomplete single-modality patients are never discarded, and no synthetic patient linkage is fabricated.

# Technical Documentation

## 1. Pipeline Engineering Summary
- **Image Preprocessing (`src/preprocessing/image.py`):** Aspect-ratio-preserving letterboxing onto `224x224` target grids (`1` channel zero-one-centered `[-1, 1]` for mammography/ultrasound/MRI; `3` channels ImageNet-normalized for H&E histopathology; nearest-neighbor binary lesion mask for BUSI). Optional seeded horizontal flip + brightness/contrast jitter via `augment_image_tensor(..., augment=True)` restricted strictly to training splits.
- **Tabular & Genomic Encoding (`src/preprocessing/tabular.py`):** `TabularFeatureEncoder` fits median imputation, variance thresholding, missingness indicators, and z-score normalization statistics strictly on the training fold.

## 2. Measured Resource & Cache Performance (`outputs/phase3_data/performance_benchmark_report.json`)
Measured on Windows CPU (`12` logical cores, `7.65 GB` RAM) benchmarking `32` ultrasound scans (`batch_size=16`):
- **Raw Image Decode:** `0.3800 s` total (`189.98 ms/batch`, `84.22 samples/s`)
- **SHA-256 Verified Disk Cache Hit:** `0.0683 s` total (`34.15 ms/batch`, `468.58 samples/s`, **`5.56x` speedup**)
- **In-Memory LRU Hit:** `< 0.0001 s` total (`0.0167 ms/batch`)
- **Process Memory:** `725.29 MB` -> `744.84 MB` RSS (`+19.55 MB` delta across pipeline verification)
- **Checksum Telemetry:** `verify_checksum=True`, `checksum_failures=0`, `hit_rate=1.0`

## 3. Known Data Limitations
1. **No Patient Spanning All 7 Modalities:** Genuine cross-dataset linkage exists only within TCGA-BRCA (`Vision_Genomic_Fusion` + `EHR/BRCA.csv`), giving `k = 1..4` real combinations and `0` real patients for `k = 5, 6, 7`.
2. **TCGA Label Homogeneity in Cancer Subset:** All 122 TCGA-BRCA VGF patients have primary breast carcinoma diagnosis (`label=1`), whereas tumor stage (`T1` vs `T2/T3+`) and EHR survival (`Alive`/`Dead`) provide clinical sub-targets.

# Repository Folder Structure

```
BreastCancer-Multimodal-AI/
├── configs/                    # YAML runtime & data configuration (default.yaml, data.yaml)
├── datasets/                   # Immutable raw multi-cohort datasets (read-only)
├── docs/                       # Architecture, mapping, developer & data dictionary documentation
├── outputs/
│   ├── cache/                  # SHA-256 verified tensor disk cache (config-versioned)
│   ├── figures/
│   │   └── data_diagnostics/   # 300 DPI PNG/SVG/PDF dataset, pairing & cache diagnostic figures
│   ├── models/                 # Preserved historical artifacts (untouched by data phase)
│   ├── phase3_data/            # JSON audits (corrupted_images, preprocessing_stats, benchmark, validation)
│   ├── reports/                # Phase validation reports & integrity metadata
│   ├── splits/                 # Disjoint patient-level train/validation/test.parquet manifests
│   └── tables/                 # Enriched curated_master_manifest.parquet, patient mapping & k=1..7 tables
├── scripts/
│   ├── run_phase2_pipeline.py  # Initial raw audit & patient-level split reconstruction
│   ├── run_phase3_data_pipeline.py # Universal mapping, cache/IO profiling, stats & diagnostics
│   └── validate_repository.py  # Automated repository & leakage integrity check
├── src/
│   ├── __init__.py             # Env guards (MPMATH_NOGMPY, SYMPY_GROUND_TYPES, KMP_DUPLICATE_LIB_OK)
│   ├── data/                   # inventory.py, splits.py, cache.py, patient_mapping.py, tabular_repository.py
│   ├── datasets/               # package.py, patient_dataset.py, modality_loaders.py
│   ├── preprocessing/          # image.py, tabular.py
│   ├── utils/                  # config.py, export.py, logging.py, paths.py, reproducibility.py
│   └── visualization/          # data_diagnostics.py, plots.py
└── tests/                      # Automated unittest suite (including test_data_pipeline_complete.py)
```

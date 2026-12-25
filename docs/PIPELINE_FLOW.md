# End-to-End Data Pipeline Flow

```
raw datasets/ (immutable)
   │
   ▼
scripts/run_phase3_data_pipeline.py
   ├── 1. Image Magic Header & Zero-Byte Audit (_audit_corrupted_images)
   │      -> Flags 83 null TCGA-AO-A12F MRI JPEGs (+ CBIS truncated PNG excluded)
   ├── 2. Universal Patient Mapping (src/data/patient_mapping.py)
   │      -> Generates UnifiedPatientRecord (2,699 patients) + 7-bit masks + k=1..7 tables
   ├── 3. Enriched Manifest & Disjoint Splits (outputs/tables/, outputs/splits/)
   │      -> Updates curated_master_manifest.parquet & train/validation/test.parquet
   │      -> Asserts verify_zero_patient_leakage(train, validation, test) == PASS
   ├── 4. Zero-Leakage Preprocessing (src/preprocessing/)
   │      -> TabularFeatureEncoder fit ONLY on train split
   │      -> preprocess_modality_image with train-only augment_image_tensor option
   ├── 5. MultiTierCache (src/data/cache.py)
   │      -> In-memory OrderedDict LRU + SHA-256 verified disk .npy + config_version key scoping
   ├── 6. PyTorch DataLoaders (src/datasets/patient_dataset.py, modality_loaders.py)
   │      -> Supports deterministic worker_init_fn, DistributedSampler, WeightedRandomSampler,
   │         persistent_workers, prefetch_factor, and multimodal_collate_fn
   └── 7. Diagnostics, Benchmarking & Research Dashboard (src/visualization/data_diagnostics.py)
          -> Exports 300 DPI PNG/SVG/PDF charts + CPU/RAM/IO JSON telemetry
```

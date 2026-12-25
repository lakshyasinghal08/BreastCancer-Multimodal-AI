# Developer Documentation

## 1. Configuration Management
All dataset parameters, target dimensions, split ratios, cache capacities, and DataLoader defaults live in `configs/data.yaml` and `configs/default.yaml`. Load configuration programmatically via:

```python
from src.utils.config import load_config
cfg = load_config()
```

No hardcoded drive paths (`D:\`, `C:\`) exist in `src/` or `scripts/`; all paths resolve relative to `src.utils.paths.get_project_root()`.

## 2. Loading Unimodal vs. Multimodal DataLoaders
- **Unimodal (`create_modality_dataloader`):**
  ```python
  import pandas as pd
  from src.datasets.modality_loaders import create_modality_dataloader

  manifest = pd.read_parquet("outputs/tables/curated_master_manifest.parquet")
  valid = manifest[~manifest["is_corrupted"].astype(bool)]
  train_ds, train_loader, encoder = create_modality_dataloader(
      modality="ultrasound",
      manifest_df=valid,
      split="train",
      augment_train=True,
      balance_classes=True,
  )
  ```
- **Multimodal Mixed-Modality Batching (`MultimodalPatientDataset` + `create_dataloader`):**
  Uses `MultimodalTensorFactory` and `multimodal_collate_fn` returning padded modal tensors, `(B, 7)` float32 `modality_mask`, `targets`, and `patient_ids`.

## 3. Feature Cache Verification & Invalidation
`MultiTierCache` automatically prefixes disk keys with `compute_config_version(config["preprocessing"])` and stores `.sha256` verification sidecars beside every `.npy` cache tensor. Changing preprocessing parameters automatically invalidates stale entries, and corrupted `.npy` files fail checksum verification safely and recompute.

## 4. Running Automated Validation Tests
`pytest` is not installed in the base environment; run all tests with Python's built-in unittest runner:

```powershell
D:\Users\singh\anaconda3\python.exe -m unittest discover -s tests -v
D:\Users\singh\anaconda3\python.exe scripts\validate_repository.py
```

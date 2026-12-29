# Contributing to MammoSense

Thank you for contributing to **MammoSense** (*Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer Clinical Decision Support System*).

## 1. Research Integrity & Frozen Assets
To preserve full scientific reproducibility, **do not alter** verified research cohorts, locked splits, checkpoints, or evaluation CSVs in pull requests:
- `datasets/` (never commit raw clinical data)
- `outputs/splits/` & `outputs/final_experiments/`
- Model math / calibration / attention weights reported in `master_results_table.csv`

Contributions are welcome for backend/frontend engineering hardening, deployment adapters (PostgreSQL, Docker, cloud blueprints), automated tests, UI/UX accessibility, and documentation.

## 2. Local Setup
```bash
git clone https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI.git
cd BreastCancer-Multimodal-AI

pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r backend/requirements.txt
pip install --no-deps --no-build-isolation -e .

cd frontend && npm ci && cd ..
```

## 3. Coding & Repository Hygiene
- **Python 3.11+:** Keep type annotations, concise docstrings, and relative/centralized path resolution (`src.utils.paths.resolve_project_path`); never hardcode OS paths or add manual `sys.path` hacks.
- **TypeScript / React:** Ensure `tsc -b && vite build` succeeds cleanly with zero warnings or errors.
- **Never Commit:** `.env` files, JWT secrets, SQLite `.db` files, `__pycache__/`, `node_modules/`, `frontend/dist/`, `outputs/cache/` `.npy` tensors, raw datasets, or files > 25 MB.

## 4. Verification Before Opening a Pull Request
```bash
python -m unittest discover -s tests -v
python -m backend.live_server_smoke
python -m scripts.validate_repository
cd frontend && npm run build
```

## 5. Patient Privacy & Clinical Ethics
All contributors must maintain zero exposure of Protected Health Information (PHI). Never attach real patient images, DICOM headers, or identifiable clinical tables to issues or pull requests.

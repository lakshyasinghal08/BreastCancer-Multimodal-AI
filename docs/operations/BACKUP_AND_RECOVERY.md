# MammoSense Backup, Business Continuity & Disaster Recovery Architecture

## 1. Recovery Objectives
- **RPO (Recovery Point Objective):** `<= 24 hours` for persisted clinical workspace SQLite/PostgreSQL snapshots; `0` loss for version-pinned ML checkpoints (`Git` + object store).
- **RTO (Recovery Time Objective):** `< 15 minutes` via stateless container redeploy on Render + Vercel paired with restored database volume.

---

## 2. Database Backup Strategy

### Local / Render Persistent Disk SQLite (`WAL` Mode)
Do **not** copy `.db` files directly via `cp` while writes are active without checkpointing WAL logs. Use SQLite's online backup API:
```bash
python -c "
import sqlite3
src = sqlite3.connect('backend/data/mammosense.db')
dst = sqlite3.connect('backups/mammosense_$(date +%Y%m%d_%H%M%S).db')
src.backup(dst)
dst.close()
src.close()
"
```
Verify integrity immediately after backup:
```bash
python -c "import sqlite3; print(sqlite3.connect('backups/latest.db').execute('PRAGMA integrity_check;').fetchone())"
```

### Managed PostgreSQL Production (`MAMMOSENSE_DATABASE_URL`)
Enable automated daily snapshots in Render Managed PostgreSQL plus logical exports:
```bash
pg_dump "$MAMMOSENSE_DATABASE_URL" --format=custom --no-owner --file="mammosense_pg_$(date +%Y%m%d).dump"
```

---

## 3. Configuration & Secrets Backup
Preserve non-secret templates (`backend/.env.example`, `render.yaml`, `frontend/vercel.json`, `frontend/.env.production`) in Git.
Maintain encrypted offline copies (in vault / password manager — **never** in Git) of:
- `MAMMOSENSE_JWT_SECRET` (rotating revokes active JWT sessions cleanly)
- `MAMMOSENSE_DATABASE_URL`
- `MAMMOSENSE_CORS_ORIGINS`

---

## 4. Model Checkpoint & MLOps Integrity Verification
All active checkpoints under `outputs/final_experiments/` are cryptographically pinned via `GET /mlops/registry` SHA-256 checksums.
Before archiving or restoring checkpoint weights:
1. Archive `outputs/final_experiments/multimodal/`, `outputs/final_experiments/unimodal/`, and `backend/artifacts/`.
2. Compare live SHA-256 hashes returned by `/mlops/registry` against your release ledger.

---

## 5. Logs & Operational Report Export
- **On-Demand Admin Export:** Signed-in `admin` users can export `users`, `clinical_cases`, and `diagnostic_reports` summaries directly via `GET /admin/export` (`AdminDashboardPage` → **Export Statistics CSV**).
- **Audit Log Retention:** Structured request logs (`audit_logs`, `request_metrics`) persist inside the relational database alongside stdout JSON/structured streams ingested by Render Log Streams.

---

## 6. Restore & Disaster Recovery Runbook
1. Provision clean backend environment from `main` using [`render.yaml`](../../render.yaml) and frontend via [`vercel.json`](../../frontend/vercel.json).
2. Restore the latest verified SQLite snapshot to `MAMMOSENSE_DATABASE_URL` (or PostgreSQL `pg_restore`).
3. Confirm startup readiness (`GET /health` → `200`, `GET /ready` → `200`) and inspect `GET /mlops/registry` SHA-256 checksums.
4. Run `python -m backend.live_server_smoke` or verify `/demo/run/demo_early_cancer` against live traffic.

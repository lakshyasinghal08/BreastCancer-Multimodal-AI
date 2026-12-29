# MammoSense Database Deployment & Storage Guide

## 1. Current Database Architecture
MammoSense uses **SQLite** via Python's standard `sqlite3` adapter (`backend/app/database/connection.py` & `session.py`), enforcing:
- `PRAGMA foreign_keys = ON` for strict referential integrity across `users -> patients -> clinical_cases -> diagnostic_reports`.
- `PRAGMA journal_mode = WAL` for concurrent local reads alongside write transactions.
- Automatic schema bootstrap and additive column migrations (`_apply_column_migrations`) on startup without erasing existing rows.
- Strict empty-database startup with **zero fake seed users, patients, or clinical reports**.

---

## 2. Why Local SQLite Is Limited on Cloud Platforms (Render)
Deploying SQLite directly onto a standard container filesystem (such as Render Free Web Services) introduces three critical limitations:
1. **Ephemeral Container Disks:** Standard Render containers reset their local filesystem on every deploy, scale event, sleep/wake cycle, or instance restart. Any accounts, patients, cases, or diagnostic reports stored under `backend/data/mammosense.db` are permanently erased on redeploy unless mounted on a persistent volume.
2. **Single-Writer Concurrency Bottleneck:** SQLite locks the entire database file on write commits. Multi-worker Uvicorn/Gunicorn scaling (`--workers > 1`) or multi-instance horizontal autoscaling will trigger `database is locked` contention.
3. **No Managed Backups or Point-in-Time Recovery (PITR):** File-level SQLite lacks automated snapshots, replication, or encrypted network isolation.

---

## 3. Option 1: Temporary Demo Deployment (Render Persistent Disk)
For single-worker academic demos, mentor evaluations, or low-traffic portfolio showcases on **Render Starter+**:

1. **Attach a Render Persistent Disk** to the `mammosense-api` web service (already stubbed in `render.yaml`):
   - Mount path: `/var/data`
   - Size: `1 GB` (sufficient for thousands of de-identified clinical metadata rows; raw uploaded images are never saved to disk or DB).
2. **Set Environment Variable in Render:**
   ```bash
   MAMMOSENSE_DATABASE_URL=sqlite:////var/data/mammosense.db
   ```
   *(Note the four slashes `sqlite:////var/data/...` for an absolute Linux path. `backend/app/database/connection.py` parses this cleanly and automatically creates `/var/data` if permissions allow.)*
3. **Worker Constraint:** Keep Uvicorn running as a **single worker** (`uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`, without `--workers 2+`) when backed by SQLite.

*Note on Free Tier without Persistent Disk:* On Render's Free plan, `sqlite:///backend/data/mammosense.db` boots cleanly for live demonstrations and `demo_mode=true` presets, but persisted user accounts/reports reset whenever the free dyno sleeps or redeploys.

---

## 4. Option 2: Production Multi-Instance Migration Path (PostgreSQL)
For hospital pilots, multi-worker scaling, automated backups, and high-concurrency production workloads, migrate from `sqlite3` to managed **PostgreSQL** (Render PostgreSQL, AWS RDS, or Supabase Postgres):

### Migration Steps
1. **Provision PostgreSQL & Add Driver:**
   - Provision a managed PostgreSQL instance (`postgresql://user:password@host:5432/mammosense`).
   - Add `psycopg[binary]>=3.2.0` (or `SQLAlchemy>=2.0` + `psycopg[binary]`) to `backend/requirements.txt`.
2. **Update Database Adapter (`backend/app/database/`):**
   - `backend/app/database/connection.py` already rejects `postgresql://` / `postgres://` with an explicit safeguard rather than silently corrupting state.
   - Replace `?` sqlite3 placeholders with `%s` (or SQLAlchemy Core/ORM parameterized queries) inside `backend/app/database/models/entities.py`.
   - Normalize Render's legacy `postgres://` scheme prefix to `postgresql://` in `config.py` if needed.
   - Replace `sqlite3.Connection` context management in `session.py` with a pooled `psycopg_pool.ConnectionPool` or `sqlalchemy.create_engine(..., pool_pre_ping=True)`.
3. **Schema Compatibility (`SCHEMA_STATEMENTS`):**
   - All tables (`users`, `patients`, `clinical_cases`, `diagnostic_reports`, `revoked_tokens`) use standard ANSI SQL types (`TEXT`, `INTEGER`, `REAL`, `PRIMARY KEY`, `REFERENCES ... ON DELETE CASCADE`, `CHECK (...)`) that map 1-to-1 to PostgreSQL (`TEXT`, `INTEGER`, `DOUBLE PRECISION`, `TIMESTAMPTZ`).
4. **Zero-Data-Loss Migration Script (When Upgrading Live Data):**
   - Export existing SQLite rows (`users`, `patients`, `clinical_cases`, `diagnostic_reports`) in foreign-key dependency order (`users` -> `patients` -> `clinical_cases` -> `diagnostic_reports`) and bulk-insert inside a single PostgreSQL transaction, verifying exact row counts before flipping `MAMMOSENSE_DATABASE_URL`.

---

## 5. Automated Backup & Recovery Strategy
1. **SQLite Hot Backups (Render Persistent Disk / Local Server):**
   - Because WAL mode splits active transactions between `mammosense.db` and `mammosense.db-wal`, never copy raw files via plain `cp` while traffic is active. Use SQLite's online backup API (`sqlite3 /var/data/mammosense.db ".backup '/var/data/backups/mammosense-$(date +%F).db'"`) to take an atomic, lock-safe snapshot.
   - Ship encrypted snapshots off-host daily (e.g., S3/R2 bucket with SSE-KMS and 30-day retention).
2. **PostgreSQL Managed Backups (Clinical Production):**
   - Enable automated daily WAL archiving and Point-in-Time Recovery (PITR) on Render PostgreSQL / RDS with automated weekly restore verification drills.
3. **PHI Minimization by Design:**
   - MammoSense never persists uploaded raw medical images (`PNG`/`JPG`/`TIFF`/`DICOM`) or raw multi-gene CSV blobs on disk or in database rows — only inference metadata, de-identified case IDs, attention weights, and report summaries are stored.

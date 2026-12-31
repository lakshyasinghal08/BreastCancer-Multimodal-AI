"""Production cloud deployment readiness tests (Render backend + Vercel frontend)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from backend.app.api import deps as api_deps
from backend.app.core.config import get_settings
from backend.app.core.startup import run_startup_validation
from backend.app.database.session import reset_initialized_cache
from backend.app.main import create_app
from backend.app.services.inference_service import CDSSInferenceService
from backend.app.services.runtime_artifacts import load_cloud_preset, load_tabular_runtime_artifacts
from src.utils.paths import get_environment_mode, get_project_root, resolve_project_path


class TestCloudDeploymentReadiness(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)
        get_settings.cache_clear()
        reset_initialized_cache()

    def test_render_and_vercel_configs_valid(self) -> None:
        root = resolve_project_path(".")
        render_cfg = yaml.safe_load((root / "render.yaml").read_text(encoding="utf-8"))
        self.assertIn("services", render_cfg)
        svc = render_cfg["services"][0]
        self.assertEqual(svc["runtime"], "python")
        self.assertIn("uvicorn backend.app.main:app", svc["startCommand"])
        self.assertIn("$PORT", svc["startCommand"])
        self.assertEqual(svc["healthCheckPath"], "/health")

        vercel_cfg = json.loads((root / "frontend" / "vercel.json").read_text(encoding="utf-8"))
        self.assertEqual(vercel_cfg["framework"], "vite")
        self.assertEqual(vercel_cfg["outputDirectory"], "dist")
        self.assertEqual(vercel_cfg["rewrites"][0]["destination"], "/index.html")

        self.assertTrue((root / "docs" / "deployment" / "DATABASE_DEPLOYMENT.md").is_file())
        self.assertEqual((root / "runtime.txt").read_text(encoding="utf-8").strip(), "python-3.11.11")
        self.assertIn("--proxy-headers", (root / "Procfile").read_text(encoding="utf-8"))
        self.assertIn("--proxy-headers", svc["startCommand"])
        self.assertIn("-e .", svc["buildCommand"])
        self.assertTrue((root / "Dockerfile").is_file())
        self.assertTrue((root / ".dockerignore").is_file())
        prod_env = (root / "frontend" / ".env.production").read_text(encoding="utf-8")
        self.assertIn("VITE_API_BASE_URL=", prod_env)
        self.assertIn("VITE_API_URL=", prod_env)

    def test_zero_sys_path_hacks_and_gitignore_source_safety(self) -> None:
        root = get_project_root()
        for folder in ("backend", "scripts"):
            for py_file in (root / folder).rglob("*.py"):
                txt = py_file.read_text(encoding="utf-8")
                self.assertNotIn("sys.path.insert", txt, msg=f"Manual sys.path hack in {py_file}")
                self.assertNotIn("sys.path.append", txt, msg=f"Manual sys.path hack in {py_file}")

        # Ensure src/data/ and src/datasets/ are never ignored by .gitignore
        proc = subprocess.run(
            ["git", "check-ignore", "src/data/splits.py", "src/datasets/package.py", "frontend/.env.production"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0, msg=f"Critical files ignored: {proc.stdout}")

        # Verify get_project_root works identically even from external working directories
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                self.assertEqual(get_project_root(), root)
            finally:
                os.chdir(orig_cwd)

    def test_environment_mode_auto_detection(self) -> None:
        os.environ.pop("PYTEST_CURRENT_TEST", None)
        os.environ.pop("MAMMOSENSE_TESTING", None)
        os.environ["MAMMOSENSE_ENV"] = "production"
        os.environ["RENDER"] = "true"
        os.environ["RENDER_EXTERNAL_URL"] = "https://mammosense-api.onrender.com"
        get_settings.cache_clear()
        s_prod = get_settings()
        self.assertTrue(s_prod.is_production)
        self.assertEqual(s_prod.host, "0.0.0.0")
        self.assertIn("https://mammosense-api.onrender.com", s_prod.cors_origins)
        self.assertIsNotNone(s_prod.cors_origin_regex)

        os.environ["MAMMOSENSE_ENV"] = "development"
        os.environ.pop("RENDER", None)
        os.environ.pop("MAMMOSENSE_CORS_ORIGIN_REGEX", None)
        get_settings.cache_clear()
        s_dev = get_settings()
        self.assertEqual(get_environment_mode(), "development")
        self.assertFalse(s_dev.is_production)
        self.assertEqual(s_dev.host, "127.0.0.1")

    def test_dynamic_port_and_vercel_cors_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            os.environ["MAMMOSENSE_DATABASE_URL"] = f"sqlite:///{Path(td) / 'cors_test.db'}"
            os.environ.pop("MAMMOSENSE_PORT", None)
            os.environ["PORT"] = "10000"
            os.environ["MAMMOSENSE_CORS_ORIGINS"] = "https://mammosense.vercel.app,http://localhost:5173"
            os.environ["MAMMOSENSE_FRONTEND_URL"] = "https://mammosense-clinical.vercel.app/"
            os.environ["MAMMOSENSE_CORS_ORIGIN_REGEX"] = r"^https://mammosense-preview-.*\.vercel\.app$"
            os.environ["MAMMOSENSE_JWT_SECRET"] = "test-prod-secret-minimum-32-characters-long"
            get_settings.cache_clear()
            reset_initialized_cache()

            settings = get_settings()
            self.assertEqual(settings.port, 10000)
            self.assertFalse(settings.uses_default_jwt_secret)
            self.assertIn("https://mammosense.vercel.app", settings.cors_origins)
            self.assertIn("https://mammosense-clinical.vercel.app", settings.cors_origins)

            app_inst = create_app()
            with TestClient(app_inst) as client:
                for origin in (
                    "https://mammosense.vercel.app",
                    "https://mammosense-clinical.vercel.app",
                    "https://mammosense-preview-pr42.vercel.app",
                ):
                    pre = client.options(
                        "/predict",
                        headers={
                            "Origin": origin,
                            "Access-Control-Request-Method": "POST",
                            "Access-Control-Request-Headers": "Authorization,Content-Type,X-Request-ID",
                        },
                    )
                    self.assertEqual(pre.status_code, 200)
                    self.assertEqual(pre.headers.get("access-control-allow-origin"), origin)
                    self.assertEqual(pre.headers.get("access-control-allow-credentials"), "true")
                    self.assertIn("Authorization", pre.headers.get("access-control-allow-headers", ""))

                h = client.get("/health", headers={"Origin": "https://mammosense.vercel.app"})
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.headers.get("access-control-allow-origin"), "https://mammosense.vercel.app")
                self.assertIn("X-Request-ID", h.headers.get("access-control-expose-headers", ""))
                self.assertIn("Content-Disposition", h.headers.get("access-control-expose-headers", ""))

    def test_cloud_runtime_artifacts_match_local_datasets_and_boot_without_datasets(self) -> None:
        local_service = CDSSInferenceService()
        artifacts_dir = resolve_project_path("backend/artifacts")
        bundle = load_tabular_runtime_artifacts(artifacts_dir, local_service.device)

        self.assertEqual(bundle.clin_cols, local_service.clin_cols)
        self.assertEqual(bundle.ehr_cols, local_service.ehr_cols)
        self.assertEqual(bundle.rna_cols, local_service.rna_cols)

        # Verify exact transform equivalence (< 1e-6) against local dataset-fitted encoders
        p_clin = local_service.get_real_preset("screening_multimodal")
        df_c = pd.DataFrame([p_clin.clinical_data])
        np.testing.assert_allclose(
            bundle.clin_encoder.transform(df_c),
            local_service.clin_encoder.transform(df_c),
            atol=1e-6,
        )

        p_tcga = local_service.get_real_preset("tcga_complete")
        df_e = pd.DataFrame([p_tcga.ehr_data])
        np.testing.assert_allclose(
            bundle.ehr_tcga_encoder.transform(df_e),
            local_service.ehr_tcga_encoder.transform(df_e),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            bundle.ehr_brca_encoder.transform(df_e),
            local_service.ehr_brca_encoder.transform(df_e),
            atol=1e-6,
        )

        df_r = pd.DataFrame([p_tcga.rna_cnv_data])[local_service.rna_cols]
        np.testing.assert_allclose(
            bundle.rna_scaler.transform(df_r),
            local_service.rna_scaler.transform(df_r),
            atol=1e-6,
        )

        # Simulate Render container where datasets/ is absent on disk
        orig_resolve = resolve_project_path

        def _no_datasets_resolve(path, base_dir=None):
            resolved = orig_resolve(path, base_dir=base_dir)
            if str(path).replace("\\", "/").startswith("datasets/"):
                return resolved.parent / f"__cloud_absent__{resolved.name}"
            return resolved

        with mock.patch("backend.app.services.inference_service.resolve_project_path", side_effect=_no_datasets_resolve):
            cloud_service = CDSSInferenceService()
            self.assertFalse(cloud_service._datasets_available)
            cloud_preset = cloud_service.get_real_preset("tcga_missing")
            self.assertEqual(cloud_preset.preset_id, "tcga_missing")
            self.assertIsNotNone(load_cloud_preset(artifacts_dir, "tcga_complete"))

            import base64

            res = cloud_service.predict(
                image_bytes={
                    im.modality_key: (im.filename, base64.b64decode(im.base64_data))
                    for im in cloud_preset.images
                },
                tabular_texts={"rna_cnv": json.dumps(cloud_preset.rna_cnv_data)},
                task_type=cloud_preset.task_type,
            )
            self.assertEqual(res.availability_mask, [0, 0, 1, 0, 0, 0, 1])
            self.assertGreaterEqual(res.calibrated_probability, 0.0)
            self.assertLessEqual(res.calibrated_probability, 1.0)
            self.assertEqual(len(res.gradcam_overlays), 1)
            self.assertEqual(len(res.tabular_attributions), 1)

    def test_rate_limiting_hsts_and_gzip_headers(self) -> None:
        os.environ["MAMMOSENSE_ENV"] = "production"
        os.environ["MAMMOSENSE_JWT_SECRET"] = "test-prod-jwt-secret-key-at-least-32-chars"
        os.environ["MAMMOSENSE_RATE_LIMIT_PER_MIN"] = "2"
        get_settings.cache_clear()
        reset_initialized_cache()

        with tempfile.TemporaryDirectory() as td:
            os.environ["MAMMOSENSE_DATABASE_URL"] = f"sqlite:///{Path(td) / 'rate_test.db'}"
            get_settings.cache_clear()
            prod_app = create_app()
            with TestClient(prod_app) as client:
                r1 = client.get(
                    "/benchmarks",
                    headers={"X-Forwarded-Proto": "https", "Accept-Encoding": "gzip"},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertIn("max-age=31536000", r1.headers.get("strict-transport-security", ""))
                self.assertEqual(r1.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(r1.headers.get("x-frame-options"), "DENY")

                r2 = client.get("/system/status")
                self.assertEqual(r2.status_code, 200)

                # 3rd non-health request within 60s must trigger 429 RATE_LIMIT_EXCEEDED
                r3 = client.get("/models")
                self.assertEqual(r3.status_code, 429)
                self.assertEqual(r3.json()["error_code"], "RATE_LIMIT_EXCEEDED")

                # /, /health, and /ready remain exempt so platform probes are never throttled
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 200)

    def test_startup_validation_and_missing_checkpoint_resilience(self) -> None:
        diag = run_startup_validation()
        self.assertTrue(diag.ready, msg=f"Unexpected startup failure: {diag}")
        self.assertEqual(diag.missing_checkpoints, [])
        self.assertEqual(diag.missing_benchmarks, [])

        # Simulate missing checkpoints folder without crashing FastAPI server startup
        with tempfile.TemporaryDirectory() as td:
            os.environ["MAMMOSENSE_EXPERIMENTS_DIR"] = str(Path(td) / "missing_experiments")
            os.environ["MAMMOSENSE_DATABASE_URL"] = f"sqlite:///{Path(td) / 'degraded.db'}"
            get_settings.cache_clear()
            reset_initialized_cache()

            missing_diag = run_startup_validation()
            self.assertFalse(missing_diag.ready)
            self.assertGreater(len(missing_diag.missing_checkpoints), 0)

            prev_service = api_deps._service
            try:
                api_deps._service = CDSSInferenceService()
                self.assertFalse(api_deps._service.model_ready)
                degraded_app = create_app()
                with TestClient(degraded_app) as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json()["status"], "degraded")
                    self.assertEqual(h.json()["inference"], "unavailable")

                    rdy = client.get("/ready")
                    self.assertEqual(rdy.status_code, 503)
                    self.assertFalse(rdy.json()["ready"])
                    self.assertEqual(rdy.json()["status"], "not_ready")
                    self.assertEqual(rdy.json()["checks"]["inference_service"], "unavailable")

                    st = client.get("/system/status")
                    self.assertEqual(st.status_code, 200)
                    self.assertEqual(st.json()["inference_engine_status"], "unavailable")
                    self.assertEqual(st.json()["api_status"], "degraded")

                    bench = client.get("/benchmarks")
                    self.assertEqual(bench.status_code, 404)
                    self.assertEqual(bench.json()["error_code"], "BENCHMARK_CSV_MISSING")

                    pred = client.post(
                        "/predict",
                        data={"task_type": "diagnosis", "clinical_data": "{}"},
                    )
                    self.assertEqual(pred.status_code, 503)
                    self.assertEqual(pred.json()["error_code"], "MODEL_UNAVAILABLE")
            finally:
                api_deps._service = prev_service

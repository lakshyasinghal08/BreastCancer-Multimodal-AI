"""Live Uvicorn HTTP smoke test starting backend.app.main:app in the same process group."""

from __future__ import annotations

import base64
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


def _wait_ready(proc: subprocess.Popen, base: str) -> httpx.Client:
    client = httpx.Client(base_url=base, timeout=60.0, trust_env=False)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"Uvicorn exited early with code {proc.returncode}")
        try:
            r = client.get("/health")
            if r.status_code == 200:
                return client
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Uvicorn server failed to respond on /health within 60s.")


def main() -> int:
    # Check 1: Verify uvicorn works cleanly from INSIDE backend/ (uvicorn app.main:app)
    backend_dir = Path(__file__).resolve().parent
    proc_inner = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8020",
            "--log-level",
            "warning",
        ],
        cwd=str(backend_dir),
        env={**os.environ, "PYTHONPATH": str(backend_dir.parent)},
    )
    try:
        c_in = _wait_ready(proc_inner, "http://127.0.0.1:8020")
        assert c_in.get("/health").status_code == 200
        print("=== Check 1 PASS: uvicorn app.main:app inside backend/ ===")
        c_in.close()
    finally:
        proc_inner.terminate()
        try:
            proc_inner.wait(timeout=5)
        except Exception:
            proc_inner.kill()

    # Check 2: Verify uvicorn from project root (uvicorn backend.app.main:app)
    port = 8019
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "info",
        ],
        cwd=str(backend_dir.parent),
    )
    try:
        client = _wait_ready(proc, base)

        # 1. GET /health
        h = client.get("/health")
        assert h.status_code == 200, h.text
        print("=== GET /health ===")
        print(json.dumps(h.json(), indent=2))

        # 2. GET /models
        m = client.get("/models")
        assert m.status_code == 200, m.text
        print(f"=== GET /models === total_models={m.json()['total_models']}")

        # 3. GET /benchmarks
        b = client.get("/benchmarks")
        assert b.status_code == 200, b.text
        print("=== GET /benchmarks ===")
        print(json.dumps({k: len(v) for k, v in b.json().items()}, indent=2))

        # 4. POST /predict — Complete TCGA 4-modality sample
        p1 = client.get("/presets/tcga_complete").json()
        files_1 = [
            (
                f"{im['modality_key']}_file",
                (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"]),
            )
            for im in p1["images"]
        ]
        data_1 = {
            "task_type": p1["task_type"],
            "ehr_data": json.dumps(p1["ehr_data"]),
            "rna_cnv_data": json.dumps(p1["rna_cnv_data"]),
        }
        r1 = client.post("/predict", files=files_1, data=data_1)
        assert r1.status_code == 200, r1.text
        j1 = r1.json()
        for item in j1["modality_breakdown"]:
            if not item["present"]:
                assert item["attention_weight"] == 0.0
        print(
            "=== POST /predict (COMPLETE 4-MOD TCGA) ===",
            "mask=",
            j1["availability_mask"],
            "cal_prob=",
            j1["calibrated_probability"],
            "mc_std=",
            j1["mc_std"],
            "latency_ms=",
            j1["inference_latency_ms"],
        )

        # 5. POST /predict — Missing-modality sample (omits MRI & EHR -> 2 of 4 TCGA modalities omitted)
        p2 = client.get("/presets/tcga_missing").json()
        files_2 = [
            (
                f"{im['modality_key']}_file",
                (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"]),
            )
            for im in p2["images"]
        ]
        data_2 = {
            "task_type": p2["task_type"],
            "rna_cnv_data": json.dumps(p2["rna_cnv_data"]),
        }
        r2 = client.post("/predict", files=files_2, data=data_2)
        assert r2.status_code == 200, r2.text
        j2 = r2.json()
        for item in j2["modality_breakdown"]:
            if not item["present"]:
                assert item["attention_weight"] == 0.0, f"Non-zero missing weight: {item}"

        j2_display = copy.deepcopy(j2)
        for ov in j2_display["gradcam_overlays"]:
            for key in ("original_image_base64", "gradcam_overlay_base64", "gradcam_pp_overlay_base64"):
                b64 = ov[key]
                ov[key] = f"{b64[:48]}...<base64 png len={len(b64)}>"
        print("=== POST /predict (MISSING-MODALITY JSON RESPONSE) ===")
        print(json.dumps(j2_display, indent=2))
        client.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

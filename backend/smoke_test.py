"""Backend FastAPI TestClient & live verification helper."""

from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient

from backend.app.main import app


def main() -> int:
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200, r_h.text
        print("HEALTH:", json.dumps(r_h.json(), indent=2))

        r_m = client.get("/models")
        assert r_m.status_code == 200, r_m.text
        print("MODELS COUNT:", r_m.json()["total_models"])

        r_b = client.get("/benchmarks")
        assert r_b.status_code == 200, r_b.text
        print("BENCHMARKS KEYS & LENS:", {k: len(v) for k, v in r_b.json().items()})

        # 1. Complete TCGA 4-modality sample
        r_p1 = client.get("/presets/tcga_complete")
        assert r_p1.status_code == 200, r_p1.text
        p1 = r_p1.json()
        files_1 = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in p1["images"]
        }
        data_1 = {
            "task_type": p1["task_type"],
            "ehr_data": json.dumps(p1["ehr_data"]),
            "rna_cnv_data": json.dumps(p1["rna_cnv_data"]),
        }
        pred_1 = client.post("/predict", files=files_1, data=data_1)
        assert pred_1.status_code == 200, pred_1.text
        j1 = pred_1.json()
        for m in j1["modality_breakdown"]:
            if not m["present"]:
                assert m["attention_weight"] == 0.0
        print(
            "COMPLETE SAMPLE -> mask:",
            j1["availability_mask"],
            "weights:",
            [m["attention_weight"] for m in j1["modality_breakdown"]],
            "cal_prob:",
            j1["calibrated_probability"],
            "mc_std:",
            j1["mc_std"],
            "triage:",
            j1["triage_tier"],
        )

        # 2. Missing-modality TCGA sample (omits MRI & EHR)
        r_p2 = client.get("/presets/tcga_missing")
        assert r_p2.status_code == 200, r_p2.text
        p2 = r_p2.json()
        files_2 = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in p2["images"]
        }
        data_2 = {
            "task_type": p2["task_type"],
            "rna_cnv_data": json.dumps(p2["rna_cnv_data"]),
        }
        pred_2 = client.post("/predict", files=files_2, data=data_2)
        assert pred_2.status_code == 200, pred_2.text
        j2 = pred_2.json()
        for m in j2["modality_breakdown"]:
            if not m["present"]:
                assert m["attention_weight"] == 0.0
        print(
            "MISSING SAMPLE -> mask:",
            j2["availability_mask"],
            "weights:",
            [m["attention_weight"] for m in j2["modality_breakdown"]],
            "gradcam:",
            len(j2["gradcam_overlays"]),
            "shap:",
            len(j2["tabular_attributions"]),
        )

        # 3. Screening multimodal preset (Mammo + Ultrasound + WBCD Clinical)
        r_p3 = client.get("/presets/screening_multimodal")
        assert r_p3.status_code == 200, r_p3.text
        p3 = r_p3.json()
        files_3 = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in p3["images"]
        }
        data_3 = {
            "task_type": p3["task_type"],
            "clinical_data": json.dumps(p3["clinical_data"]),
        }
        pred_3 = client.post("/predict", files=files_3, data=data_3)
        assert pred_3.status_code == 200, pred_3.text
        j3 = pred_3.json()
        print(
            "SCREENING SAMPLE -> mask:",
            j3["availability_mask"],
            "weights:",
            [m["attention_weight"] for m in j3["modality_breakdown"]],
            "cal_prob:",
            j3["calibrated_probability"],
            "triage:",
            j3["triage_tier"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

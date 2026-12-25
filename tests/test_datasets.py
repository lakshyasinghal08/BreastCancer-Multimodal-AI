"""Tests for dataset loading, preprocessing, packaging, and collation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.tabular_repository import TabularAndGenomicRepository, TabularPipeline
from src.datasets.package import MODALITIES, MultimodalTensorFactory
from src.datasets.patient_dataset import MultimodalPatientDataset, multimodal_collate_fn
from src.preprocessing.image import preprocess_image_tensor


class TestDatasetPipeline(unittest.TestCase):
    """Verify image preprocessing, tabular pipelines, and patient collation."""

    def test_image_preprocessing_tensor_shape_and_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            Image.new("RGB", (64, 48), color=(120, 80, 40)).save(img_path)
            t1 = preprocess_image_tensor(img_path, target_size=(224, 224), channels=1)
            t3 = preprocess_image_tensor(img_path, target_size=(224, 224), channels=3, normalize_imagenet=True)
            self.assertEqual(tuple(t1.shape), (1, 224, 224))
            self.assertEqual(tuple(t3.shape), (3, 224, 224))

    def test_tabular_pipeline_fit_transform(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
        pipe = TabularPipeline("test").fit(df)
        out = pipe.transform(df)
        self.assertEqual(out.shape, (4, 2))
        self.assertFalse(np.isnan(out).any())

    def test_multimodal_tensor_factory_and_collate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "datasets" / "CBIS-DDSM" / "scan.png"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (64, 64), color=128).save(img_path)

            manifest = pd.DataFrame(
                [
                    {
                        "sample_id": "S1",
                        "patient_id": "P1",
                        "dataset_name": "CBIS-DDSM",
                        "detected_modality": "Mammography",
                        "file_path": "datasets/CBIS-DDSM/scan.png",
                        "label": 1,
                    }
                ]
            )
            repo = TabularAndGenomicRepository(base_dir=root)
            factory = MultimodalTensorFactory(manifest, repo, base_dir=root)
            ds = MultimodalPatientDataset(factory)
            self.assertEqual(len(ds), 1)
            batch = multimodal_collate_fn([ds[0]])
            self.assertEqual(set(batch["tensors"].keys()), set(MODALITIES))
            self.assertEqual(tuple(batch["modality_mask"].shape), (1, 7))
            self.assertEqual(float(batch["modality_mask"][0, 0].item()), 1.0)


if __name__ == "__main__":
    unittest.main()

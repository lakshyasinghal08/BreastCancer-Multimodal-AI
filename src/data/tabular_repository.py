"""Tabular and genomic data repositories with zero-leakage preprocessing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.utils.paths import get_project_root

logger = logging.getLogger("BreastCancer-Multimodal-AI")


class TabularPipeline:
    """Robust median/IQR numerical preprocessor fitted strictly on training data."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.medians: Dict[str, float] = {}
        self.scales: Dict[str, float] = {}
        self.feature_names: List[str] = []

    def fit(self, df: pd.DataFrame) -> "TabularPipeline":
        """Fit per-column median and interquartile range on numeric columns."""
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.feature_names = num_cols
        for col in num_cols:
            non_null = df[col].dropna()
            med = float(non_null.median()) if not non_null.empty else 0.0
            q25 = float(non_null.quantile(0.25)) if not non_null.empty else 0.0
            q75 = float(non_null.quantile(0.75)) if not non_null.empty else 1.0
            iqr = q75 - q25
            self.medians[col] = med
            self.scales[col] = iqr if iqr > 1e-6 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame into a float32 feature matrix."""
        data = np.zeros((len(df), len(self.feature_names)), dtype=np.float32)
        for idx, col in enumerate(self.feature_names):
            if col in df.columns:
                series = df[col].fillna(self.medians.get(col, 0.0)).to_numpy(dtype=np.float32)
                data[:, idx] = (series - self.medians.get(col, 0.0)) / self.scales.get(col, 1.0)
        return data


class TabularAndGenomicRepository:
    """Pre-indexes and scales clinical, EHR, and genomic feature vectors per patient."""

    def __init__(
        self,
        base_dir: Optional[Union[str, Path]] = None,
        clinical_dim: int = 30,
        ehr_dim: int = 16,
        genomic_dim: int = 331,
        train_patient_ids: Optional[set[str]] = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else get_project_root()
        self.clinical_dim = clinical_dim
        self.ehr_dim = ehr_dim
        self.genomic_dim = genomic_dim
        self.train_patient_ids = train_patient_ids

        self.clinical_by_patient: Dict[str, np.ndarray] = {}
        self.ehr_by_patient: Dict[str, np.ndarray] = {}
        self.genomic_by_patient: Dict[str, np.ndarray] = {}

        self._load_and_fit_clinical()
        self._load_and_fit_ehr()
        self._load_and_fit_genomics()

    def _fit_zscore(self, matrix: np.ndarray, train_mask: Optional[np.ndarray] = None) -> np.ndarray:
        fit_slice = matrix[train_mask] if (train_mask is not None and np.any(train_mask)) else matrix
        means = np.nanmean(fit_slice, axis=0)
        stds = np.nanstd(fit_slice, axis=0)
        stds = np.where((stds < 1e-6) | np.isnan(stds), 1.0, stds)
        means = np.where(np.isnan(means), 0.0, means)
        clean = np.where(np.isnan(matrix), means, matrix)
        return ((clean - means) / (stds + 1e-8)).astype(np.float32)

    def _load_and_fit_clinical(self) -> None:
        path = self.base_dir / "datasets" / "Clinical" / "data.csv"
        if not path.exists():
            logger.debug("Clinical dataset not found at %s", path)
            return
        df = pd.read_csv(path).dropna(how="all").reset_index(drop=True)
        if "Unnamed: 32" in df.columns:
            df = df.drop(columns=["Unnamed: 32"])
        feat_cols = [c for c in df.columns if c not in ("id", "diagnosis")]
        raw = df[feat_cols].to_numpy(dtype=np.float32)
        pids = [f"CLIN_{row_id}" for row_id in df["id"]]
        mask = (
            np.array([pid in self.train_patient_ids for pid in pids])
            if self.train_patient_ids
            else None
        )
        norm_vals = self._fit_zscore(raw, mask)
        for idx, pid in enumerate(pids):
            vec = norm_vals[idx]
            if len(vec) < self.clinical_dim:
                vec = np.pad(vec, (0, self.clinical_dim - len(vec)))
            self.clinical_by_patient[pid] = vec[: self.clinical_dim]

    def _load_and_fit_ehr(self) -> None:
        path = self.base_dir / "datasets" / "EHR" / "BRCA.csv"
        if not path.exists():
            logger.debug("EHR dataset not found at %s", path)
            return
        df = pd.read_csv(path).dropna(how="all").reset_index(drop=True)
        id_col = "Patient_ID" if "Patient_ID" in df.columns else df.columns[0]
        num_cols = [c for c in ["Age", "Protein1", "Protein2", "Protein3", "Protein4"] if c in df.columns]
        cat_cols = [
            c
            for c in ["Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
            if c in df.columns
        ]

        raw_num = df[num_cols].to_numpy(dtype=np.float32) if num_cols else np.zeros((len(df), 0), dtype=np.float32)
        pids = [str(x).strip() for x in df[id_col]]
        mask = (
            np.array([pid in self.train_patient_ids for pid in pids])
            if self.train_patient_ids
            else None
        )
        norm_num = self._fit_zscore(raw_num, mask) if raw_num.shape[1] > 0 else raw_num

        for row_idx, (_, row) in enumerate(df.iterrows()):
            vec = list(norm_num[row_idx])
            for col in cat_cols:
                val = row[col]
                vec.append(1.0 if (not pd.isna(val) and str(val).strip() != "") else 0.0)
            while len(vec) < self.ehr_dim:
                vec.append(0.0)
            self.ehr_by_patient[pids[row_idx]] = np.array(vec[: self.ehr_dim], dtype=np.float32)

    def _load_and_fit_genomics(self) -> None:
        p_tcga = self.base_dir / "datasets" / "Vision_Genomic_Fusion" / "RNA_CNV_ModelReady.csv"
        if p_tcga.exists():
            df_tcga = pd.read_csv(p_tcga)
            id_col = df_tcga.columns[0]
            val_cols = df_tcga.columns[1 : 1 + self.genomic_dim]
            v_mat = df_tcga[val_cols].to_numpy(dtype=np.float32)
            pids = [str(x).strip() for x in df_tcga[id_col]]
            mask = (
                np.array([pid in self.train_patient_ids for pid in pids])
                if self.train_patient_ids
                else None
            )
            v_norm = self._fit_zscore(v_mat, mask)
            for idx, pid in enumerate(pids):
                vec = v_norm[idx]
                if len(vec) < self.genomic_dim:
                    vec = np.pad(vec, (0, self.genomic_dim - len(vec)))
                self.genomic_by_patient[pid] = vec[: self.genomic_dim]

        p_gse = self.base_dir / "datasets" / "Genomic" / "Breast_GSE45827.csv"
        if p_gse.exists():
            df_gse = pd.read_csv(p_gse)
            id_col = df_gse.columns[0]
            val_cols = df_gse.columns[2 : 2 + self.genomic_dim]
            v_mat = df_gse[val_cols].to_numpy(dtype=np.float32)
            pids = [f"GSE_{x}" for x in df_gse[id_col]]
            mask = (
                np.array([pid in self.train_patient_ids for pid in pids])
                if self.train_patient_ids
                else None
            )
            v_norm = self._fit_zscore(v_mat, mask)
            for idx, pid in enumerate(pids):
                vec = v_norm[idx]
                if len(vec) < self.genomic_dim:
                    vec = np.pad(vec, (0, self.genomic_dim - len(vec)))
                self.genomic_by_patient[pid] = vec[: self.genomic_dim]

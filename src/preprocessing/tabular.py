"""Tabular and genomic dataset preprocessing with zero-leakage statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.utils.exceptions import DatasetError


def load_clinical_wbcd_dataframe(csv_path: Union[str, Path]) -> Tuple[pd.DataFrame, List[str]]:
    """Load and clean the Wisconsin Breast Cancer Diagnostic FNA CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetError(f"Clinical CSV not found: {path}")
    df = pd.read_csv(path)
    if "Unnamed: 32" in df.columns:
        df = df.drop(columns=["Unnamed: 32"])
    feature_cols = [c for c in df.columns if c not in ("id", "diagnosis")]
    return df, feature_cols


def load_ehr_brca_dataframe(
    csv_path: Union[str, Path],
    drop_missing_targets: bool = True,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load and sanitize the BRCA clinical/EHR dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetError(f"EHR CSV not found: {path}")
    df = pd.read_csv(path)
    if deduplicate:
        df = df.drop_duplicates().reset_index(drop=True)
    if drop_missing_targets and "Patient_Status" in df.columns:
        df = df.dropna(subset=["Patient_Status"]).reset_index(drop=True)
    return df


def compute_train_zscore_stats(
    X_train: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute feature-wise mean and standard deviation exclusively from training data."""
    mu = np.nanmean(X_train, axis=0)
    sigma = np.nanstd(X_train, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sigma = np.where((sigma < eps) | np.isnan(sigma), 1.0, sigma)
    return mu.astype(np.float32), sigma.astype(np.float32)


def apply_zscore_stats(
    X: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply pre-computed z-score normalization statistics to a feature matrix."""
    filled = np.where(np.isnan(X), mu, X)
    return ((filled - mu) / (sigma + eps)).astype(np.float32)


def load_genomic_gse45827(
    csv_path: Union[str, Path],
    split_indices: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, Any]:
    """Load Breast_GSE45827 microarray expression profiles."""
    path = Path(csv_path)
    if not path.exists():
        raise DatasetError(f"Genomic CSV not found: {path}")
    df = pd.read_csv(path)
    feature_cols = list(df.columns[2:])
    features = df.iloc[:, 2:].to_numpy(dtype=np.float32)
    sample_ids = df["samples"].astype(int).tolist()
    labels = df["type"].astype(str).tolist()
    out: Dict[str, Any] = {
        "sample_ids": sample_ids,
        "feature_cols": feature_cols,
        "features": features,
        "labels": labels,
    }
    if split_indices is not None:
        out["split_indices"] = split_indices
    return out


class TabularFeatureEncoder:
    """Fit-on-train-only tabular encoder handling numeric imputation, categoricals, and scaling."""

    def __init__(
        self,
        name: str,
        numeric_cols: List[str],
        categorical_cols: Optional[List[str]] = None,
        add_missing_indicators: bool = False,
        apply_log2p1: bool = False,
        variance_threshold: float = 0.0,
    ) -> None:
        self.name = name
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols or [])
        self.add_missing_indicators = add_missing_indicators
        self.apply_log2p1 = apply_log2p1
        self.variance_threshold = float(variance_threshold)

        self.kept_numeric_cols: List[str] = []
        self.medians: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.cat_vocab: Dict[str, List[str]] = {}
        self.output_feature_names: List[str] = []
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "TabularFeatureEncoder":
        """Learn imputation medians, z-score statistics, and categorical vocabularies from train_df only."""
        num_present = [c for c in self.numeric_cols if c in train_df.columns]
        if num_present:
            raw_num = train_df[num_present].to_numpy(dtype=np.float32)
            if self.apply_log2p1:
                raw_num = np.log2(1.0 + np.clip(raw_num, a_min=0.0, a_max=None))
            col_vars = np.nanvar(raw_num, axis=0)
            keep_idx = [
                i for i, v in enumerate(col_vars)
                if not np.isnan(v) and float(v) >= self.variance_threshold
            ]
            if not keep_idx:
                keep_idx = list(range(len(num_present)))
            self.kept_numeric_cols = [num_present[i] for i in keep_idx]
            kept_mat = raw_num[:, keep_idx]
            med = np.nanmedian(kept_mat, axis=0)
            med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
            imputed = np.where(np.isnan(kept_mat), med, kept_mat)
            mu, sigma = compute_train_zscore_stats(imputed)
            self.medians = med
            self.means = mu
            self.stds = sigma
        else:
            self.kept_numeric_cols = []
            self.medians = np.zeros(0, dtype=np.float32)
            self.means = np.zeros(0, dtype=np.float32)
            self.stds = np.ones(0, dtype=np.float32)

        self.cat_vocab = {}
        for col in self.categorical_cols:
            if col not in train_df.columns:
                continue
            vals = sorted(
                {
                    str(v).strip()
                    for v in train_df[col].dropna().tolist()
                    if str(v).strip() != ""
                }
            )
            self.cat_vocab[col] = vals + ["__MISSING__"]

        names: List[str] = list(self.kept_numeric_cols)
        if self.add_missing_indicators:
            names.extend(f"{c}__isna" for c in self.kept_numeric_cols)
        for col, vocab in self.cat_vocab.items():
            names.extend(f"{col}__{tok}" for tok in vocab)
        self.output_feature_names = names
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into a scaled float32 matrix using fitted training parameters."""
        if not self._fitted or self.medians is None or self.means is None or self.stds is None:
            raise DatasetError(f"TabularFeatureEncoder({self.name!r}) must be fit() before transform().")

        blocks: List[np.ndarray] = []
        n = len(df)
        if self.kept_numeric_cols:
            if set(self.kept_numeric_cols).issubset(df.columns) and all(
                np.issubdtype(dt, np.number) for dt in df[self.kept_numeric_cols].dtypes
            ):
                raw_num = df[self.kept_numeric_cols].to_numpy(dtype=np.float32)
            else:
                raw_num = np.full((n, len(self.kept_numeric_cols)), np.nan, dtype=np.float32)
                for j, col in enumerate(self.kept_numeric_cols):
                    if col in df.columns:
                        raw_num[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            missing_ind = np.isnan(raw_num).astype(np.float32)
            if self.apply_log2p1:
                raw_num = np.log2(1.0 + np.clip(raw_num, a_min=0.0, a_max=None))
            imputed = np.where(np.isnan(raw_num), self.medians, raw_num)
            scaled = apply_zscore_stats(imputed, self.means, self.stds)
            blocks.append(scaled)
            if self.add_missing_indicators:
                blocks.append(missing_ind)

        for col, vocab in self.cat_vocab.items():
            mat = np.zeros((n, len(vocab)), dtype=np.float32)
            tok_to_idx = {tok: i for i, tok in enumerate(vocab)}
            miss_idx = tok_to_idx["__MISSING__"]
            if col in df.columns:
                series_vals = df[col].tolist()
                for row_i, val in enumerate(series_vals):
                    key = "__MISSING__" if pd.isna(val) or str(val).strip() == "" else str(val).strip()
                    mat[row_i, tok_to_idx.get(key, miss_idx)] = 1.0
            else:
                mat[:, miss_idx] = 1.0
            blocks.append(mat)

        if not blocks:
            return np.zeros((n, 0), dtype=np.float32)
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Serialize non-patient preprocessing schema & fitted summary statistics."""
        return {
            "encoder_name": self.name,
            "numeric_feature_count": len(self.kept_numeric_cols),
            "categorical_feature_columns": list(self.cat_vocab.keys()),
            "categorical_vocab_sizes": {k: len(v) for k, v in self.cat_vocab.items()},
            "output_dim": len(self.output_feature_names),
            "add_missing_indicators": self.add_missing_indicators,
            "apply_log2p1": self.apply_log2p1,
            "variance_threshold": self.variance_threshold,
        }

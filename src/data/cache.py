"""Thread-safe multi-tier caching (in-memory LRU + SHA-256 verified disk cache)."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from src.utils.paths import ensure_dir, resolve_project_path


def compute_config_version(config: Optional[Dict[str, Any]]) -> str:
    """Compute a deterministic 12-char hash representing preprocessing/cache configuration."""
    if not config:
        return "v1"
    serialized = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]


class MultiTierCache:
    """Two-level cache pairing an in-memory OrderedDict LRU with checksummed .npy disk storage."""

    def __init__(
        self,
        memory_capacity: int = 256,
        disk_dir: Union[str, Path] = "outputs/cache/tensors",
        config_version: str = "v1",
        verify_checksum: bool = True,
    ) -> None:
        self.memory_capacity = max(1, int(memory_capacity))
        self.disk_dir = ensure_dir(resolve_project_path(disk_dir))
        self.config_version = str(config_version or "v1")
        self.verify_checksum = bool(verify_checksum)
        self.mem_cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.disk_hits = 0
        self.misses = 0
        self.checksum_failures = 0
        self.invalidations = 0

    def _scoped_key(self, key: str) -> str:
        """Scope every cache key by config_version so config changes auto-invalidate stale files."""
        return f"{self.config_version}::{key}"

    @staticmethod
    def _hash_key(key: str) -> str:
        """Compute deterministic SHA-256 hex digest for a cache key."""
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        """Compute SHA-256 hex digest of a cached disk file."""
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _disk_paths(self, key: str) -> tuple[Path, Path]:
        digest = self._hash_key(self._scoped_key(key))
        return self.disk_dir / f"{digest}.npy", self.disk_dir / f"{digest}.sha256"

    def get(self, key: str) -> Optional[Any]:
        """Fetch an item from memory or checksum-verified disk cache, returning None on miss."""
        scoped = self._scoped_key(key)
        with self._lock:
            if scoped in self.mem_cache:
                self.mem_cache.move_to_end(scoped)
                self.hits += 1
                return self.mem_cache[scoped]

        disk_path, sig_path = self._disk_paths(key)
        if disk_path.exists():
            try:
                if self.verify_checksum and sig_path.exists():
                    expected = sig_path.read_text(encoding="utf-8").strip()
                    actual = self._file_sha256(disk_path)
                    if expected != actual:
                        with self._lock:
                            self.checksum_failures += 1
                            self.misses += 1
                        disk_path.unlink(missing_ok=True)
                        sig_path.unlink(missing_ok=True)
                        return None
                value = np.load(disk_path, allow_pickle=False)
                self.put_memory(key, value)
                with self._lock:
                    self.disk_hits += 1
                return value
            except Exception:
                with self._lock:
                    self.checksum_failures += 1

        with self._lock:
            self.misses += 1
        return None

    def put_memory(self, key: str, value: Any) -> None:
        """Insert or promote a key-value pair in the memory LRU cache."""
        scoped = self._scoped_key(key)
        with self._lock:
            if scoped in self.mem_cache:
                self.mem_cache.move_to_end(scoped)
                self.mem_cache[scoped] = value
                return
            if len(self.mem_cache) >= self.memory_capacity:
                self.mem_cache.popitem(last=False)
            self.mem_cache[scoped] = value

    def put_disk(self, key: str, value: np.ndarray) -> None:
        """Persist a NumPy array and its SHA-256 verification sidecar to disk."""
        disk_path, sig_path = self._disk_paths(key)
        np.save(disk_path, np.asarray(value))
        sig_path.write_text(self._file_sha256(disk_path), encoding="utf-8")

    def invalidate(self, key: str) -> bool:
        """Remove a specific key from memory and disk cache; returns True if anything existed."""
        removed = False
        scoped = self._scoped_key(key)
        with self._lock:
            if scoped in self.mem_cache:
                del self.mem_cache[scoped]
                removed = True
            disk_path, sig_path = self._disk_paths(key)
            for p in (disk_path, sig_path):
                if p.exists():
                    p.unlink()
                    removed = True
            if removed:
                self.invalidations += 1
        return removed

    def set_config_version(self, new_version: str) -> None:
        """Update config_version, logically invalidating stale memory and disk entries."""
        new_ver = str(new_version or "v1")
        with self._lock:
            if new_ver != self.config_version:
                self.config_version = new_ver
                self.mem_cache.clear()
                self.invalidations += 1

    def stats(self) -> Dict[str, Any]:
        """Return cache telemetry counters including checksum errors and hit rates."""
        with self._lock:
            total = self.hits + self.disk_hits + self.misses
            hit_rate = float((self.hits + self.disk_hits) / total) if total > 0 else 0.0
            return {
                "config_version": self.config_version,
                "verify_checksum": self.verify_checksum,
                "memory_items": len(self.mem_cache),
                "memory_capacity": self.memory_capacity,
                "memory_hits": self.hits,
                "disk_hits": self.disk_hits,
                "misses": self.misses,
                "checksum_failures": self.checksum_failures,
                "invalidations": self.invalidations,
                "hit_rate": round(hit_rate, 6),
            }

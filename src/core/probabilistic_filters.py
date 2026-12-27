"""Compact Probabilistic Filter Gatekeepers (Cuckoo, Bloom, Rotating Bloom).

Zero-dependency, deterministic Blake2s-backed membership filters sized for
constrained edge budgets (16 GB DDR4 / 4 GB GTX 1050 Ti VRAM).

Architectural Placement Boundary:
- **CuckooFilter** (O(1) lookup, O(1) insert, O(1) delete):
  Use for bounded/mutable working sets where keys are evicted or invalidated:
  - ``DyadFossilizer._fossil_memory_cache`` front-door negative-lookup gate
  - ``PurgatoryBufferMap`` / ``MultiMineMemory`` active-region tracking
  - ``PeerPQCRegistry`` / session quarantine revocation sets
  - Cold-tier LTO tape-batch manifests (avoiding unnecessary sequential seeks)
- **BloomFilter / RotatingBloomFilter** (append-only / monotonic, zero delete stalls):
  Use for permanent scars and bounded-memory stream deduplication:
  - Permanent ``DAQUFOperator`` scars / ``FeatureScarLCFTCell`` records
  - ``BonfireNomadicRing`` seen-packet deduplication
  - ``/ingest`` URL/digest deduplication

HARD BOUNDARY:
  NEVER replace ``repunit_crt_sparse_probe`` or ``GyroidicAdmissibilityFilter``
  with a probabilistic filter. Those modules enforce exact algebraic and
  topological invariants, not approximate set membership.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple


def _blake2s_pair(key: bytes, salt: bytes = b"gyroid_pf") -> Tuple[int, int]:
    """Return two deterministic 64-bit unsigned integers derived from Blake2s."""
    digest = hashlib.blake2s(key, digest_size=16, person=salt).digest()
    h1 = int.from_bytes(digest[:8], "little", signed=False)
    h2 = int.from_bytes(digest[8:], "little", signed=False)
    return h1, h2


def _normalize_key(key: object) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, bytearray):
        return bytes(key)
    if isinstance(key, str):
        return key.encode("utf-8")
    return repr(key).encode("utf-8")


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class CuckooFilter:
    """Bounded-memory Cuckoo filter supporting O(1) lookup, insert, and delete.

    Uses partial-key cuckoo hashing with deterministic Blake2s fingerprints
    (8-bit or 16-bit) and power-of-two bucket indexing.
    """

    def __init__(
        self,
        capacity: int = 4096,
        bucket_size: int = 4,
        fingerprint_bits: int = 16,
        max_kicks: int = 500,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if bucket_size <= 0:
            raise ValueError("bucket_size must be positive")
        if fingerprint_bits not in (8, 16):
            raise ValueError("fingerprint_bits must be 8 or 16")
        if max_kicks <= 0:
            raise ValueError("max_kicks must be positive")

        self.bucket_size = bucket_size
        self.fingerprint_bits = fingerprint_bits
        self.fingerprint_mask = (1 << fingerprint_bits) - 1
        self.max_kicks = max_kicks

        # Allocate power-of-two buckets targeting <= ~85% nominal load.
        min_buckets = max(2, math.ceil(capacity / (bucket_size * 0.85)))
        self.num_buckets = _next_power_of_two(min_buckets)
        self._bucket_mask = self.num_buckets - 1
        # Slot value 0 is reserved for empty; valid fingerprints are in [1, mask].
        self._buckets: List[List[int]] = [[] for _ in range(self.num_buckets)]
        self._count = 0
        self._eviction_failures = 0

    def _index_and_fp(self, key: object) -> Tuple[int, int]:
        h1, h2 = _blake2s_pair(_normalize_key(key), salt=b"gyr_ck")
        fp = (h2 & self.fingerprint_mask) or 1
        i1 = h1 & self._bucket_mask
        return i1, fp

    def _alt_index(self, index: int, fp: int) -> int:
        # Hash the fingerprint deterministically so alt(alt(i, fp), fp) == i.
        fp_bytes = fp.to_bytes(2, "little", signed=False)
        h_fp, _ = _blake2s_pair(fp_bytes, salt=b"gyr_fp")
        return (index ^ h_fp) & self._bucket_mask

    def insert(self, key: object) -> bool:
        """Insert key; return False if table is saturated after max_kicks."""
        i1, fp = self._index_and_fp(key)
        i2 = self._alt_index(i1, fp)

        b1 = self._buckets[i1]
        if len(b1) < self.bucket_size:
            b1.append(fp)
            self._count += 1
            return True

        b2 = self._buckets[i2]
        if len(b2) < self.bucket_size:
            b2.append(fp)
            self._count += 1
            return True

        # Deterministic kick-out walk.
        idx = i1 if (fp & 1) == 0 else i2
        cur_fp = fp
        for kick in range(self.max_kicks):
            bucket = self._buckets[idx]
            slot = (cur_fp + kick) % len(bucket)
            bucket[slot], cur_fp = cur_fp, bucket[slot]
            idx = self._alt_index(idx, cur_fp)
            target = self._buckets[idx]
            if len(target) < self.bucket_size:
                target.append(cur_fp)
                self._count += 1
                return True

        self._eviction_failures += 1
        return False

    def contains(self, key: object) -> bool:
        """Return True if key may be present (no false negatives)."""
        i1, fp = self._index_and_fp(key)
        if fp in self._buckets[i1]:
            return True
        i2 = self._alt_index(i1, fp)
        return fp in self._buckets[i2]

    def __contains__(self, key: object) -> bool:
        return self.contains(key)

    def delete(self, key: object) -> bool:
        """Remove one matching fingerprint instance; return True if deleted."""
        i1, fp = self._index_and_fp(key)
        b1 = self._buckets[i1]
        if fp in b1:
            b1.remove(fp)
            self._count -= 1
            return True
        i2 = self._alt_index(i1, fp)
        b2 = self._buckets[i2]
        if fp in b2:
            b2.remove(fp)
            self._count -= 1
            return True
        return False

    def __len__(self) -> int:
        return self._count

    @property
    def slot_capacity(self) -> int:
        return self.num_buckets * self.bucket_size

    @property
    def load_factor(self) -> float:
        return self._count / float(self.slot_capacity)

    @property
    def memory_bytes(self) -> int:
        """Theoretical packed fingerprint table size in bytes."""
        return (self.slot_capacity * self.fingerprint_bits) // 8

    def stats(self) -> Dict[str, float]:
        return {
            "count": float(self._count),
            "num_buckets": float(self.num_buckets),
            "bucket_size": float(self.bucket_size),
            "fingerprint_bits": float(self.fingerprint_bits),
            "slot_capacity": float(self.slot_capacity),
            "load_factor": self.load_factor,
            "packed_bytes": float(self.memory_bytes),
            "eviction_failures": float(self._eviction_failures),
        }


class BloomFilter:
    """Append-only Bloom filter using Kirsch-Mitzenmacher double hashing."""

    def __init__(
        self,
        expected_items: int = 10000,
        false_positive_rate: float = 0.01,
    ) -> None:
        if expected_items <= 0:
            raise ValueError("expected_items must be positive")
        if not (0.0 < false_positive_rate < 1.0):
            raise ValueError("false_positive_rate must be in (0, 1)")

        ln2 = math.log(2.0)
        num_bits = max(64, math.ceil(-expected_items * math.log(false_positive_rate) / (ln2 * ln2)))
        num_hashes = max(1, round((num_bits / expected_items) * ln2))

        self.expected_items = expected_items
        self.target_fpr = false_positive_rate
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self._bits = bytearray((num_bits + 7) // 8)
        self._count = 0

    def _positions(self, key: object) -> List[int]:
        h1, h2 = _blake2s_pair(_normalize_key(key), salt=b"gyr_bl")
        step = h2 or 0x9E3779B97F4A7C15
        m = self.num_bits
        return [(h1 + i * step) % m for i in range(self.num_hashes)]

    def add(self, key: object) -> None:
        """Insert key into the monotonic bit array."""
        for pos in self._positions(key):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._count += 1

    def contains(self, key: object) -> bool:
        """Return True if key may be present (no false negatives)."""
        bits = self._bits
        for pos in self._positions(key):
            if not (bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def __contains__(self, key: object) -> bool:
        return self.contains(key)

    def clear(self) -> None:
        self._bits[:] = b"\x00" * len(self._bits)
        self._count = 0

    def __len__(self) -> int:
        return self._count

    @property
    def memory_bytes(self) -> int:
        return len(self._bits)

    @property
    def estimated_fill_ratio(self) -> float:
        set_bits = sum(bin(b).count("1") for b in self._bits)
        return set_bits / float(self.num_bits)

    def stats(self) -> Dict[str, float]:
        return {
            "count": float(self._count),
            "num_bits": float(self.num_bits),
            "num_hashes": float(self.num_hashes),
            "memory_bytes": float(self.memory_bytes),
            "target_fpr": self.target_fpr,
            "fill_ratio": self.estimated_fill_ratio,
        }


class RotatingBloomFilter:
    """Fixed-memory sliding-window Bloom filter for streaming deduplication.

    Maintains ``num_slices`` Bloom filters in a ring. When the active slice
    reaches ``slice_capacity`` inserts, the oldest slice is cleared and becomes
    the new active slice—eliminating unbounded saturation and deletion stalls.
    """

    def __init__(
        self,
        slice_capacity: int = 5000,
        false_positive_rate: float = 0.01,
        num_slices: int = 2,
    ) -> None:
        if slice_capacity <= 0:
            raise ValueError("slice_capacity must be positive")
        if num_slices < 2:
            raise ValueError("num_slices must be >= 2")

        self.slice_capacity = slice_capacity
        self.num_slices = num_slices
        self._slices: List[BloomFilter] = [
            BloomFilter(expected_items=slice_capacity, false_positive_rate=false_positive_rate)
            for _ in range(num_slices)
        ]
        self._active = 0
        self._rotations = 0
        self._total_adds = 0

    def rotate(self) -> None:
        """Advance to the next slice and clear its previous contents."""
        self._active = (self._active + 1) % self.num_slices
        self._slices[self._active].clear()
        self._rotations += 1

    def add(self, key: object) -> bool:
        """Insert key and return True if it rotated slices during this call."""
        rotated = False
        if len(self._slices[self._active]) >= self.slice_capacity:
            self.rotate()
            rotated = True
        self._slices[self._active].add(key)
        self._total_adds += 1
        return rotated

    def contains(self, key: object) -> bool:
        return any(key in s for s in self._slices)

    def __contains__(self, key: object) -> bool:
        return self.contains(key)

    def check_and_add(self, key: object) -> bool:
        """Return True if key was already seen; otherwise add it and return False."""
        if self.contains(key):
            return True
        self.add(key)
        return False

    @property
    def memory_bytes(self) -> int:
        return sum(s.memory_bytes for s in self._slices)

    def stats(self) -> Dict[str, float]:
        return {
            "total_adds": float(self._total_adds),
            "rotations": float(self._rotations),
            "num_slices": float(self.num_slices),
            "slice_capacity": float(self.slice_capacity),
            "active_slice_count": float(len(self._slices[self._active])),
            "memory_bytes": float(self.memory_bytes),
        }


__all__ = [
    "CuckooFilter",
    "BloomFilter",
    "RotatingBloomFilter",
]

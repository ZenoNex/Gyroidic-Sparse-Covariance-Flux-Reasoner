"""Unit tests for compact probabilistic filter gatekeepers (Cuckoo, Bloom, Rotating Bloom)."""

from src.core.probabilistic_filters import (
    BloomFilter,
    CuckooFilter,
    RotatingBloomFilter,
)


def test_cuckoo_filter_insert_lookup_delete():
    cf = CuckooFilter(capacity=1024, bucket_size=4, fingerprint_bits=16)
    keys = [f"fossil_{i}" for i in range(600)]
    for k in keys:
        assert cf.insert(k) is True

    # Zero false negatives on inserted items.
    for k in keys:
        assert k in cf

    assert len(cf) == len(keys)
    assert 0.0 < cf.load_factor < 1.0
    assert cf.memory_bytes > 0

    # Delete half and verify remaining stay intact.
    for k in keys[:300]:
        assert cf.delete(k) is True
    assert len(cf) == 300
    for k in keys[300:]:
        assert k in cf

    # False positive rate check on unseen keys (16-bit fp => ~< 1%).
    fps = sum(1 for i in range(500) if f"unseen_probe_{i}" in cf)
    assert fps < 15


def test_bloom_filter_monotonic_and_fpr():
    bf = BloomFilter(expected_items=1000, false_positive_rate=0.02)
    keys = [f"scar_{i}" for i in range(800)]
    for k in keys:
        bf.add(k)

    # Zero false negatives.
    for k in keys:
        assert k in bf

    fps = sum(1 for i in range(1000) if f"absent_scar_{i}" in bf)
    # Expected ~20; allow generous statistical margin.
    assert fps < 60
    assert bf.memory_bytes < 4096


def test_rotating_bloom_filter_bounded_memory_and_dedup():
    rbf = RotatingBloomFilter(slice_capacity=100, false_positive_rate=0.01, num_slices=2)
    mem_before = rbf.memory_bytes

    assert rbf.check_and_add("pkt_alpha") is False
    assert rbf.check_and_add("pkt_alpha") is True

    # Trigger multiple rotations without growing memory.
    for i in range(350):
        rbf.add(f"pkt_{i}")

    assert rbf.memory_bytes == mem_before
    stats = rbf.stats()
    assert stats["rotations"] >= 3.0
    # Most recent packet must still be present.
    assert "pkt_349" in rbf

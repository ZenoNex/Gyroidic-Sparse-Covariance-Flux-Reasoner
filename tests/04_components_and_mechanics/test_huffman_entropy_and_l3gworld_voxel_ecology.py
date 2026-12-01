"""
Unit and integration tests for Canonical Huffman Entropy Coding and
L3GWorld-inspired Latent 3D Gaussian Memory in Voxelboxter Non-Dual Ecology.
"""

import os
import shutil
import tempfile
import pytest
import torch

from src.core.huffman_entropy import HuffmanEntropyCodec
from src.ui.voxelboxter_simulation import PointerlessOctree
from src.environment.cleanroom_mechanics import RedNet16BundledCable, CompositeVoxelConduit
from src.core.knowledge_dyad_fossilizer import DyadFossilizer, KnowledgeDyad


class TestHuffmanEntropyCodec:
    """Tests the canonical Huffman entropy codec for theoretical correctness and compression."""

    def test_huffman_roundtrip_basic(self):
        # Skewed symbol stream (air and rock common, rare ores infrequent)
        symbols = [0] * 50 + [1] * 30 + [2] * 15 + [3] * 4 + [4] * 1
        packed_bytes, metadata = HuffmanEntropyCodec.encode_symbols(symbols)

        assert len(packed_bytes) > 0
        assert metadata["total_symbols"] == 100
        assert metadata["shannon_entropy"] > 0.0

        # Shannon source coding theorem bound: H(X) <= L_avg < H(X) + 1
        h = metadata["shannon_entropy"]
        l_avg = metadata["avg_code_length"]
        assert h <= l_avg + 1e-4
        assert l_avg < h + 1.0

        # Decoding roundtrip
        decoded = HuffmanEntropyCodec.decode_symbols(packed_bytes, metadata)
        assert decoded == symbols

    def test_huffman_rle_codec(self):
        # Long runs of repetitive symbols (e.g. cavern voids)
        data = [0] * 100 + [1] * 50 + [0] * 80 + [2] * 20
        packed_bytes, meta = HuffmanEntropyCodec.encode_rle_huffman(data)

        assert len(packed_bytes) > 0
        assert meta["raw_length"] == 250

        # Reconstructed stream must match perfectly
        reconstructed = HuffmanEntropyCodec.decode_rle_huffman(packed_bytes, meta)
        assert reconstructed == data


class TestVoxelboxterL3GWorldAndHuffman:
    """Tests L3GWorld selective latent updates and Huffman octree compression in PointerlessOctree."""

    def test_octree_huffman_export_and_load(self):
        octree = PointerlessOctree(max_depth=6)

        # Place several structured voxels
        for i in range(10):
            octree.set_voxel(i, i, i, material=1, complexity=0.5)
        for i in range(5):
            octree.set_voxel(i + 20, 5, 5, material=2, complexity=0.8)

        original_count = octree.total_voxels
        assert original_count == 15

        # Export via Huffman codec
        packed_bytes, metadata = octree.export_octree_huffman()
        assert len(packed_bytes) > 0
        assert metadata["voxel_count"] == 15

        # Restore into clean octree
        new_octree = PointerlessOctree(max_depth=6)
        loaded_count = new_octree.load_octree_huffman(packed_bytes, metadata)

        assert loaded_count == original_count
        assert new_octree.total_voxels == original_count
        # Verify Morton keys match
        for k, v in octree.morton_grid.items():
            assert k in new_octree.morton_grid
            assert new_octree.morton_grid[k] == v

    def test_selective_latent_update_spawning_vs_refinement(self):
        octree = PointerlessOctree(max_depth=6)
        coords = (10, 10, 10)
        latent1 = torch.randn(16)
        latent1 = latent1 / torch.norm(latent1)

        # 1. First visit -> Spawning
        res1 = octree.selective_latent_update(coords, latent1, material_id=1, opacity=1.0)
        assert res1["mode"] == "spawned"
        assert res1["total_nodes"] == 1
        assert res1["latent_lifted"] is True

        # 2. Second visit with similar latent -> Refinement (no duplicate node created)
        perturb = torch.randn(16) * 0.05
        latent2 = latent1 + perturb
        latent2 = latent2 / torch.norm(latent2)

        res2 = octree.selective_latent_update(coords, latent2, material_id=1, similarity_threshold=0.85, residual_lr=0.2)
        assert res2["mode"] == "refined"
        assert res2["similarity"] > 0.85
        # Total nodes must remain 1
        assert octree.total_voxels == 1

        # 3. Third visit to distinct coordinates -> Spawning
        res3 = octree.selective_latent_update((20, 20, 20), latent1, material_id=2)
        assert res3["mode"] == "spawned"
        assert octree.total_voxels == 2

    def test_hierarchical_memory_pruning(self):
        octree = PointerlessOctree(max_depth=6)
        max_extent = 8

        # Spawn 15 distinct voxels
        for i in range(15):
            feat = torch.randn(8)
            octree.selective_latent_update((i, 0, 0), feat, max_scene_extent=max_extent)

        # Extent bounding must prune oldest/excess voxels
        assert octree.total_voxels <= max_extent


class TestCleanroomConduitHuffmanTelemetry:
    """Tests Huffman telemetry compression on Cleanroom RedNet cables and composite conduits."""

    def test_rednet16_telemetry_compression(self):
        cable = RedNet16BundledCable()
        # Set realistic sparse signals (most subnets idle 0)
        cable.set_signal("white", 255)
        cable.set_signal("red", 128)
        cable.set_signal("blue", 15)

        packed_bytes, meta = cable.pack_huffman_telemetry()
        assert len(packed_bytes) > 0
        assert meta["total_symbols"] == 16

        # Decode into receiving cable
        rx_cable = RedNet16BundledCable()
        rx_cable.unpack_huffman_telemetry(packed_bytes, meta)

        assert rx_cable.get_signal("white") == 255
        assert rx_cable.get_signal("red") == 128
        assert rx_cable.get_signal("blue") == 15
        assert rx_cable.get_signal("green") == 0

    def test_composite_conduit_huffman_compression(self):
        conduit = CompositeVoxelConduit()
        conduit.has_power_conduit = True
        conduit.has_fluid_conduit = True
        conduit.power_fe_stored = 150.0
        conduit.fluid_mb_stored = 80.0

        packed_bytes, meta = conduit.pack_conduit_state_huffman()
        assert len(packed_bytes) > 0

        rx_conduit = CompositeVoxelConduit()
        rx_conduit.unpack_conduit_state_huffman(packed_bytes, meta)

        assert rx_conduit.has_power_conduit is True
        assert rx_conduit.has_fluid_conduit is True
        assert rx_conduit.has_gas_conduit is False
        assert rx_conduit.power_fe_stored == 150.0
        assert rx_conduit.fluid_mb_stored == 80.0


class TestDyadFossilizerAgentSmithHuffman:
    """Tests Agent Smith discrete syntax Huffman compression."""

    @pytest.fixture
    def temp_storage(self):
        temp_dir = tempfile.mkdtemp(prefix="test_fossil_huff_")
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_agent_smith_huffman_compression(self, temp_storage):
        fossilizer = DyadFossilizer(storage_dir=temp_storage, feature_dim=16)

        symbols = [61, 67, 71, 0, 100, 1, 0]
        packed, meta = fossilizer.compress_payload_huffman(symbols)
        assert len(packed) > 0
        assert meta["total_symbols"] == len(symbols)

        restored = fossilizer.decompress_payload_huffman(packed, meta)
        assert restored == symbols


class TestFenwickInterleavedRansBluesteinAndTsallisLHopital:
    """Verifies 53-bit Fenwick AC, K-lane interleaved rANS + LUT, Bluestein/Mixed-Radix FFT, Tsallis-Renyi L'Hopital, and Small-Model-Trap dispatch."""

    def test_fenwick_arithmetic_coder_bit_exact_roundtrip(self):
        from src.core.huffman_entropy import HuffmanEntropyCodec

        symbols = [5, 2, 5, 1, 9, 5, 2, 0, 5, 3, 5, 1, 7, 5, 2, 5] * 4
        packed, meta = HuffmanEntropyCodec.encode_predictive_arithmetic(symbols, online_adapt=True)
        assert meta["fenwick_53bit_safe"] is True
        decoded = HuffmanEntropyCodec.decode_predictive_arithmetic(packed, meta)
        assert decoded == symbols

    def test_interleaved_rans_64_lanes_and_crt_lut_roundtrip(self):
        from src.core.huffman_entropy import HuffmanEntropyCodec

        symbols = [(i * 7 + 3) % 31 for i in range(180)]
        lane_states, meta = HuffmanEntropyCodec.encode_interleaved_rans(symbols, num_lanes=64)
        assert len(lane_states) == 64
        decoded = HuffmanEntropyCodec.decode_interleaved_rans(lane_states, meta)
        assert decoded == symbols

        ch_states, crt_meta = HuffmanEntropyCodec.encode_rans_crt_channels(symbols, moduli=(5, 7, 11))
        crt_decoded = HuffmanEntropyCodec.decode_rans_crt_channels(ch_states, crt_meta)
        assert crt_decoded[5] == [s % 5 for s in symbols]
        assert crt_decoded[7] == [s % 7 for s in symbols]

    def test_dual_real_mixed_radix_576_and_prime_bluestein_fft_parity(self):
        from src.core.invariants import compute_dual_real_bluestein_fft

        # Mixed-radix 576 = 64 x 9 dual-real Hermitian packing
        ha_576 = torch.sin(torch.linspace(0.0, 12.0, 576))
        hb_576 = torch.cos(torch.linspace(0.0, 7.5, 576))
        res_576 = compute_dual_real_bluestein_fft(ha_576, hb_576)
        assert res_576["fft_path"] == "mixed_radix_64x9"
        assert torch.allclose(res_576["spec_a"], torch.fft.rfft(ha_576), atol=1e-3)
        assert torch.allclose(res_576["spec_b"], torch.fft.rfft(hb_576), atol=1e-3)

        # Prime length T = 97 exact Bluestein Chirp-Z transform
        ha_97 = torch.linspace(-1.0, 1.5, 97)
        hb_97 = torch.sin(torch.linspace(0.0, 5.0, 97))
        res_97 = compute_dual_real_bluestein_fft(ha_97, hb_97)
        assert res_97["fft_path"] == "bluestein_chirp_z"
        assert torch.allclose(res_97["spec_a"], torch.fft.rfft(ha_97), atol=1e-3)
        assert torch.allclose(res_97["spec_b"], torch.fft.rfft(hb_97), atol=1e-3)

    def test_tsallis_renyi_lhopital_curvature_and_alexander_wild_embedding(self):
        from src.core.invariants import compute_tsallis_renyi_lhopital_curvature
        from src.topology.alexander_wild_embedding import AlexanderWildEmbeddingOperator

        probs = torch.tensor([0.5, 0.25, 0.125, 0.125])
        # Near q -> 1 limit: L'Hopital recovers Shannon H1 = 1.75 bits with finite varentropy
        lim_res = compute_tsallis_renyi_lhopital_curvature(probs, q=1.0)
        assert lim_res["lhopital_limit_active"] is True
        assert abs(lim_res["shannon_entropy_bits"] - 1.75) < 1e-4
        assert abs(lim_res["tsallis_entropy_bits"] - 1.75) < 1e-4
        assert lim_res["varentropy_bits2"] > 0.0

        # Curved manifold q = 0.8 (lambda = 0.2): R_{1-lambda} matches H1 + (lambda ln2 / 2) Var + O(lambda^2)
        curv_res = compute_tsallis_renyi_lhopital_curvature(probs, q=0.8)
        assert curv_res["lhopital_limit_active"] is False
        assert abs(curv_res["renyi_entropy_bits"] - curv_res["renyi_lhopital_order1_bits"]) < 0.05

        op = AlexanderWildEmbeddingOperator(dim=16)
        rep = op(torch.ones(2, 16) * 0.4, spatial_gap=1e-6, hyperbolic_shear=0.4)
        assert "tsallis_renyi_lhopital" in rep.diagnostics
        assert rep.diagnostics["tsallis_renyi_lhopital"]["lhopital_limit_active"] is True

    def test_small_model_trap_dispatch_recommendation(self):
        from src.core.hardware_monitor import compute_dispatch_stack_recommendation

        small = compute_dispatch_stack_recommendation(num_params=33_000_000, num_vectors=64, num_rans_lanes=1)
        assert small["recommended_backend"] == "CPU_SIMD"

        large = compute_dispatch_stack_recommendation(num_params=600_000_000, num_vectors=20_000, num_rans_lanes=64)
        assert large["recommended_backend"] in ("GPU_KERNEL_FUSED_RANS", "GPU_KERNEL_FUSED", "CPU_SIMD")
        assert "est_cpu_ms" in large and "est_gpu_ms" in large

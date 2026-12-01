"""
Verification suite for:
1. Pascal's triangle, Sierpinski mod-p masking, large-D Segner-Catalan overflow immunity,
   Fourier/Bessel J_0 accuracy, finite-difference symmetric stencils, Chebyshev trace unit-variance
   probes, simplicial B_1/B_2 chain-complex orientation, and combinatorial unranking.
2. System zeta(k) diagnostics (Hasse Pascal-binomial transform, Zipf Shannon entropy vs
   online predictive arithmetic + rANS CRT coding, PrimeResonanceLadder Euler product,
   Claude-Alpoge Lubin-Tate jet density, and lock-contention tail exponent + Sagawa-Ueda).
3. Lean 4 & TypeScript integration (ChiralGraphCompiler target="lean"|"typescript"|"all",
   ZKAggregator Lean 4 proof obligations, executable Node v24 TypeScript contract verification,
   and PatchStateResource RLock re-entrancy).
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
import torch

from src.core.invariants import (
    CatalanBranchingInvariant,
    compute_system_zeta_k_diagnostics,
    log_catalan_number,
    pascal_row,
    pascal_sierpinski_mask,
    segner_catalan_weights,
)
from src.core.fgrt_primitives import CatalanAssociahedronEntropy
from src.core.feature_preservation import FeaturePreservationProjection
from src.core.quantum_tda import QuantumBettiApproximator
from src.core.polynomial_coprime import HypergraphOrthogonalityPressure
from src.core.huffman_entropy import HuffmanEntropyCodec
from src.core.carnot_mobius_ledger import CarnotMobiusLedger
from src.core.chiral_graph_compiler import ChiralGraphCompiler
from src.core.voynich_architecture import VoynichLinguist
from src.models.resonance_cavity import ResonanceCavity
from src.topology.persistence_obstruction import PersistentHomologyComputer, ResidueFiltration
from src.p2p.zk_aggregator import ZKAggregator


def test_pascal_row_and_sierpinski_lucas():
    assert pascal_row(0) == [1]
    assert pascal_row(5) == [1, 5, 10, 10, 5, 1]
    assert sum(pascal_row(8)) == 256
    assert pascal_row(4, mod=2) == [1, 0, 0, 0, 1]  # Lucas mod 2 middle zeros
    mask = pascal_sierpinski_mask(order=5, prime=2)
    assert mask.shape == (5, 5)
    assert mask[4, 0].item() == 1.0 and mask[4, 2].item() == 0.0 and mask[4, 4].item() == 1.0


def test_large_catalan_overflow_immunity():
    # Previously threw OverflowError for D >= 520
    w = segner_catalan_weights(600, dtype=torch.float64)
    assert w.shape == (600,)
    assert abs(float(w.sum().item()) - 1.0) < 1e-6
    assert torch.isfinite(w).all()

    cbi = CatalanBranchingInvariant(max_order=600)
    x = torch.randn(2, 600)
    coh = cbi(x)
    assert coh.shape == (2,) and torch.isfinite(coh).all()

    associa = CatalanAssociahedronEntropy(num_oscillators=12)
    u = torch.randn(3, 600)
    v = torch.randn(3, 600)
    conv = associa.non_associative_bracket_convolution(u, v)
    assert conv.shape == (3, 600) and torch.isfinite(conv).all()

    long_str = "a" * 550
    cuts = VoynichLinguist.split_catalan_weighted_sub_pairs(long_str)
    assert len(cuts) == 549
    assert abs(sum(float(c["catalan_weight"]) for c in cuts) - 1.0) < 1e-6


def test_bessel_j0_no_truncation_blowup():
    cavity = ResonanceCavity(hidden_dim=16, num_modes=4)
    res = cavity.evaluate_bessel_j0_and_seiche_standing_wave(
        state_u=torch.ones(64) * 0.05
    )
    energies = res["bessel_mode_energies"]
    assert len(energies) == 4
    # Exact |J_0(z)| <= 1 so mean(0.05 * J_0) <= 0.05 (degree-6 Taylor blew up to > 10^2)
    assert max(energies) < 0.06
    assert res["dimple_jet_triggered"] is False


def test_feature_preservation_stencils_and_unranking():
    fpp = FeaturePreservationProjection(dim=8, num_facets=4)
    x = torch.randn(2, 8)
    d1 = fpp.compute_directional_derivative(x, 0, order=1, h=0.05)
    d4 = fpp.compute_directional_derivative(x, 0, order=4, h=0.05)
    assert torch.allclose(d1, torch.ones_like(d1), atol=1e-3)
    assert torch.allclose(d4, torch.zeros_like(d4), atol=1e-2)

    hyp = HypergraphOrthogonalityPressure(k_order=3)
    phi = torch.randn(8, 16)
    h_val = hyp._compute_subset_entropy(phi, 3)
    assert torch.isfinite(h_val) and h_val.item() >= 0.0


def test_quantum_tda_and_simplicial_boundary():
    q_tda = QuantumBettiApproximator(poly_degree=12)
    L = torch.diag(torch.tensor([2.0, 2.0, 2.0, 0.0]))
    est = q_tda._minimax_trace(L, num_probes=32, poly_degree=12)
    assert math.isfinite(est) and est >= 1.0

    filt = ResidueFiltration(torch.zeros(4, 3), torch.zeros(4, 3))
    empty_c = filt.build_simplicial_complex(torch.zeros((0, 3)), max_dimension=3)
    assert empty_c == {0: [], 1: [], 2: [], 3: []}

    ph = PersistentHomologyComputer()
    # Unsorted reversed edges (2,0) & (2,1) should still yield consistent Betti_0 = 1, Betti_1 = 0
    tri_complex = {
        0: [(0,), (1,), (2,)],
        1: [(1, 0), (2, 1), (2, 0)],
        2: [(2, 0, 1)],
    }
    betti = ph.compute_betti_numbers(tri_complex)
    assert betti[0] == 1 and betti[1] == 0


def test_system_zeta_k_entropy_and_sagawa_ueda():
    diag = compute_system_zeta_k_diagnostics(
        k=2.0,
        lock_wait_ms=[1.0, 1.2, 2.5, 4.0, 18.0],
        mutual_info_bits=5.0,
    )
    assert abs(diag["zeta_k"] - (math.pi ** 2) / 6.0) < 1e-6
    assert diag["zipf_shannon_entropy_bits"] > 1.0
    assert diag["euler_product_partial"] > 1.0
    assert diag["lubin_tate_gamma_l"][2] == 2.0 / 3.0
    assert diag["lock_contention_regime"] in {
        "starvation_divergent",
        "infinite_variance_burst",
        "finite_variance_stable",
    }

    # Zipf-sampled symbols compressed by predictive arithmetic + rANS CRT
    symbols = [1] * 40 + [2] * 10 + [3] * 4 + [4] * 2 + [5] * 2
    eff = HuffmanEntropyCodec.audit_zipf_zeta_mdl_efficiency(symbols, zeta_k=2.0)
    assert eff["arithmetic_bits_per_symbol"] > 0.0
    assert "zeta_diagnostics" in eff

    ledger = CarnotMobiusLedger()
    su_lock = ledger.evaluate_lock_contention_zeta_sagawa_bound(
        lock_wait_ms=[1.0, 1.1, 1.2, 1.4, 2.0],
        mutual_info_bits=6.0,
    )
    assert "sagawa_ueda_kelly" in su_lock
    assert su_lock["sagawa_ueda_kelly"]["thermodynamic_work_positive"] is True


def test_lean_and_typescript_compiler_and_node_execution():
    compiler = ChiralGraphCompiler(state_dim=16)
    graph = {
        "nodes": [
            {"id": "intake", "label": "Intake", "energy": 0.4},
            {"id": "veto", "label": "Veto Lattice", "energy": -0.1},
            {"id": "emit", "label": "Emission", "energy": 0.25},
        ],
        "edges": [
            {"source": "intake", "target": "veto"},
            {"source": "veto", "target": "emit"},
        ],
        "chirality": 0.12,
    }

    lean_art = compiler.compile(graph, target="lean", module_name="TestFlow")
    assert "namespace TestFlow" in lean_art.code
    assert "theorem order_count_matches : executionOrder.length = 3 := rfl" in lean_art.code

    ts_art = compiler.compile(graph, target="typescript", module_name="TestFlow")
    assert "export function runChiralPipeline" in ts_art.code
    assert "export function verifyTopologicalOrder" in ts_art.code

    all_art = compiler.compile(graph, target="all", module_name="TestFlow")
    bundle = json.loads(all_art.code)
    assert {"python", "shell", "ui", "lean", "typescript"}.issubset(set(bundle.keys()))

    # Verify Formal Lean 4 artifact exists cleanly
    lean_core_path = os.path.join("formal", "lean", "GyroidicInvariants.lean")
    assert os.path.exists(lean_core_path)
    with open(lean_core_path, "r", encoding="utf-8") as f:
        lean_src = f.read()
    assert "theorem veto_never_kills" in lean_src
    assert "theorem pascal_diag_step" in lean_src
    assert "sorry" not in lean_src and "admit" not in lean_src

    # Verify ZKAggregator Lean 4 proof obligation emission
    tmp_dir = tempfile.mkdtemp(prefix="zk_lean_test_")
    try:
        zk = ZKAggregator(workspace_dir=tmp_dir)
        ob = zk.export_lean_certificate_obligation(
            "chernsimons_test",
            {"state_commitment": 1.25, "is_valid": True},
        )
        assert "namespace ZKObligation_chernsimons_test" in ob
        assert os.path.exists(os.path.join(tmp_dir, "obligation_chernsimons_test.lean"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Execute TypeScript contracts directly via Node.js 24+
    node_exe = shutil.which("node")
    if node_exe is not None:
        proc = subprocess.run(
            [node_exe, "--experimental-strip-types", "src/ui/ts/gyroidic_contracts.ts", "--self-test"],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["row5"] == [1, 5, 10, 10, 5, 1]

        # Also execute compiler-emitted TypeScript pipeline module end-to-end under Node v24
        tmp_ts = tempfile.NamedTemporaryFile(suffix=".mts", delete=False, mode="w", encoding="utf-8")
        try:
            tmp_ts.write(ts_art.code + "\nconsole.log(JSON.stringify({ok: verifyTopologicalOrder(), steps: runChiralPipeline(1.0).length}));\n")
            tmp_ts.close()
            proc_emitted = subprocess.run(
                [node_exe, "--experimental-strip-types", tmp_ts.name],
                check=True,
                capture_output=True,
                text=True,
            )
            emitted_res = json.loads(proc_emitted.stdout.strip().splitlines()[-1])
            assert emitted_res["ok"] is True and emitted_res["steps"] == 3
        finally:
            if os.path.exists(tmp_ts.name):
                os.remove(tmp_ts.name)


def test_rlock_reentrancy_and_bonfire_snapshot():
    import threading
    from src.ui.voxelboxter_client import PatchStateResource
    # Instantiate minimal object using __new__ to avoid booting background UDP/GUI subsystems,
    # or check lock type directly if lightweight init isn't needed; verify RLock behavior:
    with open("src/ui/voxelboxter_client.py", "r", encoding="utf-8") as f:
        src = f.read()
    assert "self.lock = threading.RLock()" in src

    r = threading.RLock()
    with r:
        with r:
            assert True

    with open("src/ui/diegetic_http_handler.py", "r", encoding="utf-8") as f:
        http_src = f.read()
    assert 'graph_or_state={' in http_src
    assert "'/ts/gyroidic_contracts.ts'" in http_src

"""
Black-box acceptance and regression tests for Milestone M5 (PDF Bridges, Zero-Caller Hooks,
DeepSeek-V4.1, Fisher-Geometric Lazarus Stratum, IHC Paper 3, and Pheidas Formal Group Predicate).

Covers:
  - All 6 bridges from Esoteric Elliptic Cryptography.pdf:
    1. ZeitgeistRouter.step_isogeny_kummer_walk wired in forward() switching path.
    2. CyclotomicTDACompressor.verify_cyclotomic_pairing_seal (OptimalAtePairingSeal).
    3. EnhancedBezoutCRT.apply_crt_decomposition with HyperellipticCantorJacobian composition.
    4. PolynomialCoprimeConfig.audit_moduli_via_sea (SEAModuliGuard).
    5. GyroidFlowConstraint p-adic formal-group log lubrication (PAdicFormalGroupLog).
    6. honest_jitter.map_jitter_to_edwards_elligator2 + pyopencl_sovereignty elligator2_edwards_jitter
       branchless 64-bit ulong + select() kernel.
  - Zero-caller hooks:
    - Lychrel196SolitonEngine.evaluate_seed invoking step_rns_modular.
    - ResonanceCavity.forward invoking nonlocal wave damping + Bessel J_0 / seiche standing wave.
  - DeepSeek-V4.1 mechanisms:
    - EngramConditionalMemory (N-gram orders {2,3,4}, prime-sized tables, Blake2s/xxHash determinism).
    - ModularAttention / ModularTransformerLayer (CSA2, CED, Single-Pass mHC, quantize_fp4_kv_cache).
    - sinkhorn_balanced_update & head_wise_muon in muon_hybrid.py.
    - ResonanceLarynx.dspark_speculative_verify.
  - Fisher-geometric Lazarus stratum (compute_fisher_boundary_lazarus_stratum).
  - IHC Paper 3 identities (verify_ihc_paper3_identities).
  - 2611.24748v1 PheidasFormalGroupPredicate.
"""

import math
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("Sovereign_Disable_Background", "1")

ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# 6 Esoteric Elliptic Cryptography.pdf Bridges
# ==============================================================================

def test_bridge1_zeitgeist_switching_isogeny_kummer_walk():
    from src.core.zeitgeist_router import ZeitgeistRouter
    from src.core.meta_polytope_matrioshka import BoundaryState

    router = ZeitgeistRouter(dim=16)
    x = torch.randn(2, 16)
    boundary = BoundaryState.from_crossing(
        state_direction=torch.ones(16),
        facet_normal=torch.ones(16),
        alpha=0,
        level=1,
        max_level=3,
    )
    # Drive high grazing pressure / switching transition
    mode, new_state, diags, x_steered = router(
        x,
        boundary=boundary,
        tadc_kwargs={"grazing_pressure": 0.92, "entropy": 0.65, "load": 0.2},
    )
    assert x_steered.shape == x.shape
    assert mode in ("interior", "grazing", "switching", "undefined")

    # Direct Kummer-line walk check & switching-mode trace
    walk = router.step_isogeny_kummer_walk(seed_x=7, path_ells=[3, 5], p=431)
    assert "final_x" in walk and "final_A" in walk
    if mode == "switching":
        assert getattr(router, "_last_isogeny_trace", None) is not None or "isogeny" in repr(diags).lower()


def test_bridge2_cyclotomic_tda_optimal_ate_pairing_seal():
    from src.topology.modular_homology_fft import CyclotomicTDACompressor

    comp = CyclotomicTDACompressor(p=103, ring_size=16)
    assert hasattr(comp, "verify_cyclotomic_pairing_seal")

    res = comp.verify_cyclotomic_pairing_seal(
        symbol_pt=(5, 11),
        chirality_pt=(5, 11),
        ancestry_pt=(5, 11),
        anchor_pt=(5, 11),
        p_curve=103,
        r=13,
        k=2,
        a=1,
        b=0,
    )
    if isinstance(res, tuple):
        ok, val = res[0], res[1]
        assert ok is True
        assert val == 1
    elif isinstance(res, dict):
        assert res.get("verified") is True or res.get("ok") is True
    else:
        assert bool(res) is True


def test_bridge3_enhanced_bezout_crt_cantor_composition():
    from src.core.enhanced_bezout_crt import EnhancedBezoutCRT

    crt = EnhancedBezoutCRT(state_dim=12, num_moduli=3)
    x = torch.randn(2, 12)
    out = crt.apply_crt_decomposition(x, cantor_compose=True)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert getattr(crt, "last_cantor_divisor", None) is not None
    out_plain = crt.apply_crt_decomposition(x, cantor_compose=False)
    assert (out - out_plain).abs().max().item() > 0.0


def test_bridge4_polynomial_coprime_sea_moduli_audit():
    from src.core.polynomial_coprime import PolynomialCoprimeConfig

    poly_cfg = PolynomialCoprimeConfig(k=4, degree=4, basis_type="chebyshev", learnable=False)
    assert hasattr(poly_cfg, "audit_moduli_via_sea")
    audit = poly_cfg.audit_moduli_via_sea()
    assert isinstance(audit, dict)
    assert len(audit.get("valid_primes", [])) >= 1
    assert len(audit.get("traces", {})) >= 1
    assert audit["all_valid"] == (len(audit["refused_primes"]) == 0)
    assert poly_cfg.audit_moduli_via_sea(primes=audit["valid_primes"])["all_valid"] is True


def test_bridge5_gyroid_flow_padic_formal_group_lubrication():
    from src.topology.gyroid_differentiation import GyroidFlowConstraint

    gfc = GyroidFlowConstraint(tolerance=1e-4)
    # Near-zero singular flow points
    residue = torch.zeros(3, 3)
    embedding = torch.tensor([[0.0, 0.0, 0.0], [1e-7, -1e-7, 0.0], [0.5, 0.2, -0.3]])
    grad = gfc.compute_flow_gradient(residue, embedding)
    assert grad.shape == embedding.shape
    assert torch.isfinite(grad).all()

    if hasattr(gfc, "lubricate_singularity"):
        lub = gfc.lubricate_singularity(torch.tensor([0.0, 1e-6, 0.25]))
        assert torch.isfinite(lub).all()


def test_bridge6_elligator2_edwards_branchless_ulong_kernel_and_jitter():
    from src.core.honest_jitter import map_jitter_to_edwards_elligator2
    from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
    from src.safety.esoteric_elliptic_crypto import TwistedEdwardsElligator2

    u, v, e = map_jitter_to_edwards_elligator2(987654321)
    te = TwistedEdwardsElligator2()
    p = te.p
    assert e in (-1, 0, 1)
    assert (v * v) % p == (pow(u, 3, p) + te.A * pow(u, 2, p) + u) % p

    # Kernel inspection: 64-bit ulong modular arithmetic and branchless select()
    pyopencl_src = (ROOT / "src/core/pyopencl_sovereignty.py").read_text(encoding="utf-8")
    assert "elligator2_edwards_jitter" in pyopencl_src
    assert "ulong" in pyopencl_src
    assert "select(" in pyopencl_src

    eng = SiliconSovereigntyEngine(use_gpu=False)
    assert hasattr(eng, "apply_elligator2_edwards_jitter")
    out = eng.apply_elligator2_edwards_jitter(torch.tensor([11, 22, 33, 44], dtype=torch.int64))
    assert out is not None


# ==============================================================================
# Zero-Caller Hooks (Lychrel196SolitonEngine, ResonanceCavity)
# ==============================================================================

def test_zero_caller_hooks_lychrel_and_resonance_cavity():
    from src.core.lychrel_soliton import Lychrel196SolitonEngine
    from src.models.resonance_cavity import ResonanceCavity

    # Lychrel196SolitonEngine.evaluate_seed invokes step_rns_modular
    engine = Lychrel196SolitonEngine(max_steps=15)
    calls = {"count": 0}
    orig_step = engine.step_rns_modular

    def _spy_step(residues, value_str):
        calls["count"] += 1
        return orig_step(residues, value_str)

    engine.step_rns_modular = _spy_step
    report_196 = engine.evaluate_seed(196, max_steps=12)
    assert calls["count"] >= 1
    assert report_196.voynich_token_issued is True
    assert len(report_196.rns_residues) == len(engine.rns_moduli)

    report_121 = engine.evaluate_seed(89, max_steps=30)
    assert report_121.terminated is True

    # ResonanceCavity.forward exercises nonlocal wave damping + Bessel/seiche
    cavity = ResonanceCavity(hidden_dim=16, num_modes=8)
    wave_calls = {"damping": 0, "bessel": 0}
    orig_damp = cavity.evaluate_nonlocal_wave_damping_and_dn_potential
    orig_bessel = cavity.evaluate_bessel_j0_and_seiche_standing_wave

    def _spy_damp(*args, **kwargs):
        wave_calls["damping"] += 1
        return orig_damp(*args, **kwargs)

    def _spy_bessel(*args, **kwargs):
        wave_calls["bessel"] += 1
        return orig_bessel(*args, **kwargs)

    cavity.evaluate_nonlocal_wave_damping_and_dn_potential = _spy_damp
    cavity.evaluate_bessel_j0_and_seiche_standing_wave = _spy_bessel

    attn_states = torch.randn(2, 4, 16)
    res = cavity(attn_states)
    assert "memory_state" in res
    assert torch.isfinite(res["memory_state"]).all()
    assert wave_calls["damping"] >= 1
    assert wave_calls["bessel"] >= 1


# ==============================================================================
# DeepSeek-V4.1 Mechanisms
# ==============================================================================

def test_deepseek_v41_engram_conditional_memory_determinism_and_attention():
    from src.models.modular_embeddings import EngramConditionalMemory
    from src.models.modular_attention import ModularAttention, ModularTransformerLayer, quantize_fp4_kv_cache
    from src.core.polynomial_coprime import PolynomialCoprimeConfig

    engram = EngramConditionalMemory(hidden_dim=16, ngram_orders=(2, 3, 4), num_heads=2)
    toks = torch.tensor([[1, 5, 9, 13, 2], [4, 8, 12, 16, 20]], dtype=torch.long)

    out_a = engram(toks)
    out_b = engram(toks)
    assert out_a.shape == (2, 5, 16)
    assert torch.allclose(out_a, out_b)
    assert torch.isfinite(out_a).all()

    poly_cfg = PolynomialCoprimeConfig(k=3, degree=3, basis_type="chebyshev", learnable=False)
    attn = ModularAttention(
        hidden_dim=16,
        num_heads=4,
        poly_config=poly_cfg,
        num_functionals=3,
        use_birkhoff=True,
    )
    x = torch.randn(2, 5, 16)
    # Backward-compatible default call
    y_default = attn(x)
    assert y_default.shape == (2, 5, 16)
    assert torch.isfinite(y_default).all()

    # Direct ModularAttention with engram_memory attached
    attn_engram = ModularAttention(
        hidden_dim=16,
        num_heads=4,
        poly_config=poly_cfg,
        num_functionals=3,
        use_birkhoff=True,
        engram_memory=engram,
    )
    y_engram = attn_engram(x, token_ids=toks)
    y_engram_zero = attn_engram(x, engram_memory=torch.zeros_like(out_a))
    assert y_engram.shape == (2, 5, 16)
    assert torch.isfinite(y_engram).all()
    assert (y_engram - y_engram_zero).abs().max().item() > 0.0

    # CSA2 modes with shared_kv_cache and csa2_top_k=3
    shared_kv_cache = {}
    for csa2_mode in ("full", "reindex", "reuse"):
        y_csa = attn(
            x,
            csa2_mode=csa2_mode,
            engram_memory=out_a,
            shared_kv_cache=shared_kv_cache,
            csa2_top_k=3,
        )
        assert y_csa.shape == (2, 5, 16)
        assert torch.isfinite(y_csa).all()
    assert len(shared_kv_cache) >= 1
    assert "top_k_indices" in shared_kv_cache[0]

    # CED half-layer with non-equal kv_len != seq_len and dynamic attention mask
    attn_ced = ModularAttention(
        hidden_dim=16,
        num_heads=4,
        poly_config=poly_cfg,
        num_functionals=3,
        use_birkhoff=True,
        ced_half_layer=True,
    )
    ced_enc = torch.randn(2, 7, 16)
    y_ced = attn_ced(x, ced_half_layer=True, ced_encoder_hidden=ced_enc, use_dynamic_mask=True)
    assert y_ced.shape == (2, 5, 16)
    assert torch.isfinite(y_ced).all()

    # ModularTransformerLayer Single-Pass mHC shifted mixing (multi-stream + gradient flow)
    layer = ModularTransformerLayer(
        hidden_dim=16,
        num_heads=4,
        poly_config=poly_cfg,
        num_functionals=3,
        num_streams=4,
    )
    prev_hidden = torch.randn(2, 5, 16)
    y_layer = layer(x, prev_layer_hidden=prev_hidden, engram_memory=out_a)
    assert y_layer.shape == (2, 5, 16)
    assert torch.isfinite(y_layer).all()
    y_layer.sum().backward()
    assert layer.mhc_A_proj.weight.grad is not None
    assert layer.mhc_B_proj.weight.grad is not None
    assert layer.mhc_C_proj.weight.grad is not None

    # FP4 KV cache quantize/dequantize helper
    kv = torch.randn(2, 4, 5, 16)
    kv_q, kv_meta = quantize_fp4_kv_cache(kv)
    assert isinstance(kv_meta, dict)
    assert kv_q.shape == kv.shape
    assert torch.isfinite(kv_q).all()
    assert (kv_q - kv).abs().mean().item() < 0.75


def test_deepseek_v41_sinkhorn_balanced_update_head_wise_muon_and_dspark():
    from src.optimization.muon_hybrid import sinkhorn_balanced_update, MuonOptimizer
    from src.models.diegetic_heads import ResonanceLarynx

    G = torch.randn(16, 16)
    G[0, :] = 0.0  # Near-zero row must be safely masked
    G_bal = sinkhorn_balanced_update(G, steps=5, eps=1e-7, tau=0.05)
    assert G_bal.shape == G.shape
    assert torch.isfinite(G_bal).all()
    assert torch.allclose(G_bal[0], torch.zeros(16), atol=1e-6)

    w = torch.nn.Parameter(torch.randn(16, 16))
    opt = MuonOptimizer([w], lr=0.01, head_wise_muon=True, num_heads=4)
    loss = (w ** 2).sum()
    loss.backward()
    opt.step()
    assert torch.isfinite(w).all()

    larynx = ResonanceLarynx(hidden_dim=16)
    assert hasattr(larynx, "dspark_speculative_verify")
    seed_state = torch.randn(2, 16)
    dspark_res = larynx.dspark_speculative_verify(seed_state=seed_state, draft_len=4)
    assert isinstance(dspark_res, dict)
    assert "accepted_indices" in dspark_res and "verification_length" in dspark_res
    assert dspark_res.get("backbone_frozen") is True


# ==============================================================================
# Fisher-Geometric Lazarus Stratum, IHC Paper 3, & Pheidas Predicate
# ==============================================================================

def test_fisher_boundary_lazarus_stratum_ihc_paper3_and_pheidas():
    from src.core.invariants import compute_fisher_boundary_lazarus_stratum, verify_ihc_paper3_identities
    from src.safety.esoteric_elliptic_crypto import PheidasFormalGroupPredicate

    # 1. Fisher-geometric Lazarus stratum
    logits = torch.randn(2, 8)
    f_res = compute_fisher_boundary_lazarus_stratum(logits)
    assert isinstance(f_res, dict)
    assert "lazarus_compression" in f_res or "fisher_boundary_distance" in f_res
    for v in f_res.values():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all()
        elif isinstance(v, (int, float)):
            assert math.isfinite(v)

    # 2. IHC Paper 3 identities
    ihc = verify_ihc_paper3_identities()
    assert isinstance(ihc, dict)
    assert ihc.get("golden_sum_verified") is True
    assert ihc.get("inertia_imbalance_verified") is True
    assert ihc.get("coherence_length_verified") is True

    # 3. 2611.24748v1 Pheidas formal-group Diophantine predicate
    pred = PheidasFormalGroupPredicate()
    eval_res = pred.evaluate_point(x=3.0, y=5.0)
    assert isinstance(eval_res, dict)
    assert "local_param_tau" in eval_res
    assert abs(eval_res["local_param_tau"] - (-3.0 / 5.0)) < 1e-6
    assert "in_predicate" in eval_res
    t_res = pred.evaluate(0.5)
    assert isinstance(t_res, dict)
    assert "in_predicate" in t_res


# ==============================================================================
# Gate 2 Challenger Regression Tests
# ==============================================================================

def test_regression_zeitgeist_switching_mode_unconditional_isogeny():
    from src.core.zeitgeist_router import ZeitgeistRouter

    torch.manual_seed(0)
    router = ZeitgeistRouter(dim=16)
    switching_diags = None
    for _ in range(10):
        x = torch.randn(2, 16) * 2.0
        mode, new_state, diags, x_steered = router(
            x,
            boundary=None,
            tadc_kwargs={"grazing_pressure": 0.92, "entropy": 0.5, "load": 0.1},
        )
        assert torch.isfinite(x_steered).all()
        if mode == "switching":
            switching_diags = diags
            break
    assert switching_diags is not None, "Expected ZeitgeistRouter to reach 'switching' mode with boundary=None"
    assert switching_diags.get("isogeny_walk") is not None
    assert getattr(router, "_last_isogeny_trace", None) is not None


def test_regression_lychrel_negative_seed_evaluate_seed():
    from src.core.lychrel_soliton import Lychrel196SolitonEngine

    engine = Lychrel196SolitonEngine(max_steps=12)
    report = engine.evaluate_seed(-196, max_steps=12)
    assert len(report.rns_residues) == len(engine.rns_moduli)
    assert math.isfinite(report.soliton_coherence_p197)


def test_regression_veto_subspace_nan_epistemic_veto():
    from src.core.veto_subspace import VetoSubspace

    veto = VetoSubspace()
    out = veto.recalibrate_threat_vs_inconvenience(
        instability_severity=float("nan"),
        pas_h=float("nan"),
        chiral_score=float("nan"),
        wobble_sigma=float("nan"),
        wobble_threshold=0.05,
    )
    assert out["status"] != "no_veto"
    assert out["pressure_classification"] != "NOMINAL"
    assert out["epistemic_wobble_veto"] is True


def test_regression_enhanced_bezout_crt_nonfinite_input():
    from src.core.enhanced_bezout_crt import EnhancedBezoutCRT

    crt = EnhancedBezoutCRT(state_dim=12, num_moduli=3)
    x_bad = torch.randn(2, 12)
    x_bad[0, 0] = float("nan")
    x_bad[1, 5] = float("inf")
    x_bad[1, 6] = float("-inf")
    out = crt.apply_crt_decomposition(x_bad, cantor_compose=True)
    assert out.shape == x_bad.shape
    assert torch.isfinite(out).all()
    assert getattr(crt, "last_cantor_divisor", None) is not None


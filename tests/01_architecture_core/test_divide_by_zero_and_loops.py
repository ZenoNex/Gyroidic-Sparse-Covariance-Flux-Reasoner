"""
Tests for unified Wheel Algebra divide-by-zero handling, L'Hopital regularization,
guarded boundary denominators, and reconnected non-teleological loops:
- TwoCopsSchedule prime cadence without high-prime starvation
- UniversalOrchestrator VetoSubspace signal check, dilated dt sync, and ADMR/LeyLine Wheel audit
- DiegeticPhysicsEngine current_hunger asymmetry hold and Ouroboros shadow loop metadata
"""

import os
os.environ["Sovereign_Disable_Background"] = "1"

import inspect
import math
import torch

from src.core.invariants import (
    lhopital_log_ratio,
    compute_wheel_algebra_division,
    compute_system_zeta_k_diagnostics,
)
from src.core.pressure_typing import StructuralPressure
from src.core.global_pas_api import GlobalPASAPI
from src.core.speculative_coprime_gate import SpeculativeCoprimeGate
from src.tda.chebyshev_filtration import MinimaxPolynomialApproximation
from src.core.polynomial_coprime import PolynomialBasis, PolynomialCoprimeConfig
from src.core.polynomial_crt import PolynomialCRT
from src.codec.conformal_log_polar import ConformalLogPolarProjector
from src.codec.image_extension import ConjugateColorTransport
from src.core.number_theoretic_stabilizer import NumberTheoreticStabilizer
from src.core.veto_subspace import VetoSubspace, VetoSignal, VetoLevel, VetoResult, RecoveryStatus
from src.core.structural_monitors import AntiScalingMonitor
from src.core.cayley_cubic_probe import CayleyCubicProbe
from src.core.manifold_time import TwoCopsSchedule
from src.core.orchestrator import UniversalOrchestrator


def test_lhopital_log_ratio_and_wheel_algebra_unification():
    assert abs(lhopital_log_ratio(0.0) - 1.0) < 1e-6
    assert abs(lhopital_log_ratio(1e-9) - 1.0) < 1e-6
    t = torch.tensor([0.0, 1.0, 1e-9])
    res_t = lhopital_log_ratio(t)
    assert torch.isfinite(res_t).all()
    assert abs(float(res_t[0].item()) - 1.0) < 1e-5
    assert abs(float(res_t[1].item()) - math.log(2.0)) < 1e-5

    # Wheel Algebra: 0/0 = bot -> 1.0, inf/inf = bot -> 1.0, NaN -> bot, c/0 -> inf, x/inf -> 0.0
    num = torch.tensor([0.0, float("inf"), float("nan"), 3.0, 5.0, 6.0])
    den = torch.tensor([0.0, float("inf"), 1.0, 0.0, float("inf"), 2.0])
    wheel = compute_wheel_algebra_division(num, den)
    q = wheel["regularized_quotient"]
    assert torch.isfinite(q).all()
    assert wheel["hub_bot_count"] == 3
    assert wheel["projective_infinity_count"] == 1
    assert abs(float(q[0].item()) - 1.0) < 1e-6
    assert abs(float(q[1].item()) - 1.0) < 1e-6
    assert abs(float(q[2].item()) - 1.0) < 1e-6
    assert abs(float(q[4].item()) - 0.0) < 1e-6
    assert abs(float(q[5].item()) - 3.0) < 1e-6
    assert wheel["wheel_identity_x_minus_x_eq_0x2"] is True
    assert wheel["wheel_identity_x_div_x_eq_1_plus_0xx"] is True

    zeta = compute_system_zeta_k_diagnostics(k=2.0)
    assert math.isfinite(zeta["zeta_k"]) and math.isfinite(zeta["euler_product_partial"])
    assert "lubin_tate_gamma_l" in zeta and "lock_contention_regime" in zeta


def test_structural_pressure_truediv_uses_wheel_and_preserves_nonzero_grad():
    p_zero = StructuralPressure(torch.tensor([0.0, 4.0]), "pressure_test")
    res_scalar_zero = p_zero / 0.0
    assert torch.isfinite(res_scalar_zero.value).all()
    assert abs(float(res_scalar_zero.value[0].item()) - 1.0) < 1e-6

    x = torch.tensor([0.0, 4.0], requires_grad=True)
    p_grad = StructuralPressure(x, "pressure_test")
    res_mixed = p_grad / torch.tensor([0.0, 2.0])
    assert torch.isfinite(res_mixed.value).all()
    assert abs(float(res_mixed.value[0].item()) - 1.0) < 1e-6
    assert abs(float(res_mixed.value[1].item()) - 2.0) < 1e-6
    res_mixed.value[1].backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert abs(float(x.grad[1].item()) - 0.5) < 1e-6


def test_guarded_divide_by_zero_sites():
    # 1. SpeculativeCoprimeGate batch=1 recovery & chiral covariance
    gate = SpeculativeCoprimeGate(dim=16, num_heads=4)
    rec, _metrics = gate.speculative_recovery(torch.zeros(1, 16), mode="PLAY")
    assert rec.shape == (1, 16) and torch.isfinite(rec).all()
    for _ in range(5):
        chiral = gate.chiral_estimator.compute_chiral_score(torch.randn(1, 16))
        assert torch.isfinite(chiral).all()

    # 2. MinimaxPolynomialApproximation degenerate domain span
    approx = MinimaxPolynomialApproximation(degree=3, domain_range=(2.0, 2.0))
    mapped = approx._to_chebyshev_domain(torch.tensor([2.0, 3.0]))
    assert torch.allclose(mapped, torch.zeros(2))

    # 3. PolynomialBasis degenerate domain & B-spline repeated knot 0/0=0
    basis = PolynomialBasis(degree=3, basis_type="bspline", domain=(1.0, 1.0))
    b_out = basis.evaluate(torch.tensor([1.0, 1.0]))
    assert torch.isfinite(b_out).all()

    # 4. PolynomialCRT all-vetoed channels fallback through Wheel Hub (both float & bool masks)
    cfg = PolynomialCoprimeConfig(k=4, degree=2, basis_type="chebyshev", learnable=False)
    crt = PolynomialCRT(cfg)
    residues = torch.ones(2, 4, 3)
    recon_float = crt(residues, veto_mask=torch.ones(2, 4))
    recon_bool = crt(residues, veto_mask=torch.ones(2, 4, dtype=torch.bool))
    assert torch.isfinite(recon_float).all() and torch.isfinite(recon_bool).all()

    # 5. ConformalLogPolarProjector 1x1 input tensor
    proj = ConformalLogPolarProjector(resolution_r=8, resolution_theta=8)
    lp = proj(torch.ones(1, 1, 1))
    assert torch.isfinite(lp).all()

    # 6. NumberTheoreticStabilizer field_size=1 guard
    nts = NumberTheoreticStabilizer(state_dim=8, prime_base_size=4)
    gf_out = nts.apply_galois_field_operations(torch.tensor([0.5, -0.5]), field_size=1)
    assert torch.isfinite(gf_out).all()

    # 7. VetoSubspace external_depth_d=0.0
    vs = VetoSubspace()
    vres = vs.evaluate(pas_h=0.85, external_depth_d=0.0)
    assert vres.status in tuple(RecoveryStatus)

    # 8. AntiScalingMonitor window_size=1
    asm = AntiScalingMonitor(window_size=1)
    asm.update(1.0, 0.5)
    paradox = asm.check_paradox()
    assert all(math.isfinite(float(v)) for v in paradox.values() if isinstance(v, (int, float)))

    # 9. CayleyCubicProbe implicit derivative at (0, 0) self-intersection
    probe = CayleyCubicProbe()
    deriv = probe.compute_implicit_derivative(torch.tensor([[0.0, 0.0]]))
    assert torch.isfinite(deriv).all()
    assert getattr(probe, "_last_wheel_hub_bot_count", 0) >= 1

    # 10. ConjugateColorTransport zero valley_scales guard
    cct = ConjugateColorTransport()
    cct.valley_scales.zero_()
    w_pot, grad_w = cct.compute_convex_potential(torch.tensor([[0.5, 0.0, 0.0]]))
    assert torch.isfinite(w_pot).all() and torch.isfinite(grad_w).all()

    # 11. GlobalPASAPI zero _last_state denominator Wheel fallback
    gpa = GlobalPASAPI()
    _ = gpa.track_coherence("node_0", torch.zeros(8))
    res_pas = gpa.track_coherence("node_0", torch.ones(8))
    assert math.isfinite(float(res_pas["pas_zeta"]))


def test_two_cops_schedule_and_orchestrator_wiring():
    # TwoCopsSchedule: verify high prime > macro_steps does not starve permanently
    sched = TwoCopsSchedule(macro_steps=10)
    sched.active_prime = 97
    syncs = 0
    for _ in range(1, 200):
        dt, synced = sched.step(torch.tensor(0.25), curvature=0.0)
        assert dt > 0.0
        if synced:
            syncs += 1
    assert syncs >= 1
    assert sched.steps_since_sync < max(sched.macro_steps, 48)

    # Orchestrator: verify check_veto inspects VetoResult.signals properly (no AttributeError)
    orch = UniversalOrchestrator(dim=16)
    triggered_res = VetoResult(
        status=RecoveryStatus.ESCALATED,
        signals=[VetoSignal(level=VetoLevel.TOPOLOGY, source="scccg", severity=0.9, triggered=True)],
        active_vetoes=1,
        final_severity=0.9,
    )
    orch._last_veto_result = triggered_res
    assert orch.check_veto(VetoLevel.TOPOLOGY) is True
    assert orch.check_veto(VetoLevel.TRAJECTORY) is False

    # Step until a macro sync occurs to confirm telemetry + dt update + ADMR/LeyLine Wheel audit
    for _ in range(max(orch.schedule.macro_steps * 2, 24)):
        out_state, _status, _diag, _extra = orch(
            torch.ones(2, 16) * 0.25,
            torch.ones(2, 16) * 0.05,
            0.85,
            torch.tensor([0.85, 0.85]),
        )
        assert torch.isfinite(out_state).all()
        if "wheel_admr_audit" in orch.telemetry_state or "wheel_secant_shear" in orch.telemetry_state:
            break
    assert float(orch.dt.item()) > 0.0
    assert "wheel_admr_audit" in orch.telemetry_state or "wheel_secant_shear" in orch.telemetry_state


def test_asymmetry_hold_and_ouroboros_wiring():
    from src.core.narrative_collapse import LinguisticEntropyMonitor
    from src.ui.diegetic_backend import DiegeticPhysicsEngine

    # Confirm diegetic_backend reads current_hunger first and marks ouroboros_shadow_loop
    src_gen = inspect.getsource(DiegeticPhysicsEngine._generate_converged_response)
    src_proc = inspect.getsource(DiegeticPhysicsEngine._process_input_internal)
    assert "getattr(self, 'current_hunger'" in src_gen
    assert "ouroboros_shadow_loop" in src_proc

    # Verify LinguisticEntropyMonitor premature closure detection
    mon = LinguisticEntropyMonitor(num_pressure_domains=2)
    closure = mon.detect_premature_closure_on_asymmetry(
        current_state=torch.ones(1, 16),
        recent_states=torch.ones(4, 16),
        active_deprivation_asymmetry=0.9,
        seam_tension=0.8,
    )
    assert isinstance(closure, dict)
    assert len(closure) > 0


def test_ifs_unblending_and_section48_51_reconnections():
    from src.governance.bio_archetypal_governor import BioArchetypalGovernor
    from src.governance.fast.ragatha_bonding import RagathaBonding
    from src.governance.slow.kinger_consolidation import KingerConsolidation
    from src.core.archetype_engines import SovereignRefusalOperator
    from src.core.valence_drive import ValenceFunctional
    from src.core.meta_polytope_matrioshka import BoundaryState
    from src.core.zeitgeist_router import ZeitgeistRouter
    from src.core.neuromodulatory_bus import NeuromodulatoryBus
    from src.optimization.local_qp_operator import LocalActuationQPOperator
    from src.core.quantum_inspired_reasoning import QuantumInspiredReasoningState

    # 1. BioArchetypalGovernor Cerumen Pot Unblending + live parasitic_drag + Caine gain + Tathata witness
    gov = BioArchetypalGovernor(state_dim=16)
    s = torch.ones(2, 16) * 0.5
    gov_out = gov(s, gyroid_entropy=0.8)
    assert "cerumen_part_deltas" in gov_out
    assert set(gov_out["cerumen_part_deltas"].keys()) == {"pomni", "zooble", "jax", "ragatha", "gangle", "kinger"}
    assert "caine_precision_gain" in gov_out and gov_out["caine_precision_gain"] > 0.0
    assert "parasitic_drag" in gov_out

    # 2. RagathaBonding dampens fawning blend under high boundary_friction
    bus = NeuromodulatoryBus()
    bus.broadcast("noradrenaline", 0.8)
    bus.broadcast("serotonin", 0.2)
    rag = RagathaBonding(state_dim=16)
    out_low = rag(s, bus=bus, boundary_friction=0.0, valence_hunger=0.7)
    rag.grief_counter = 0.0
    out_high = rag(s, bus=bus, boundary_friction=3.0, valence_hunger=0.7)
    assert (out_high - s).norm() <= (out_low - s).norm() + 1e-4

    # 3. KingerConsolidation scar-preserving attention replay
    kinger = KingerConsolidation(state_dim=16)
    _, _ = kinger(torch.ones(1, 16), bus=bus, environmental_rendering_pressure=0.05)
    out_k, lucid = kinger(torch.ones(1, 16) * 0.5, bus=bus, environmental_rendering_pressure=0.05)
    assert lucid is True and torch.isfinite(out_k).all()

    # 4. Mandy recognizes callable ValenceFunctional cleanly without AttributeError
    mandy = SovereignRefusalOperator(training_mode=True)
    vf = ValenceFunctional(state_dim=16) if "state_dim" in inspect.signature(ValenceFunctional).parameters else ValenceFunctional()
    m_out = mandy(s, phase_alignment=0.9, mischief_harmonics=0.8, valence_functional=vf)
    assert torch.isfinite(m_out).all()

    # 5. Orchestrator shares bio_governor with archetype_governor (no split-brain instance)
    orch = UniversalOrchestrator(dim=16)
    assert orch.bio_governor is orch.archetype_governor.bio_governor

    # 6. Section 48 Hyperspherical Inversion in ZeitgeistRouter on critical BoundaryState
    zr = ZeitgeistRouter(dim=16)
    b_crit = BoundaryState.from_crossing(torch.ones(16), torch.ones(16), alpha=0, level=5, max_level=5)
    b_crit.crossing_energy = 10.0
    mode, _st, diag, out_x = zr(torch.ones(1, 16) * 4.0, boundary=b_crit)
    assert mode == "undefined"
    assert diag.get("hyperspherical_inversion_applied") is True
    assert out_x.norm() < torch.ones(1, 16).mul(4.0).norm()

    # 7. BoundaryState.to_dict large dim skips O(D^3) SVD cleanly
    b_big = BoundaryState.from_crossing(torch.ones(96), torch.ones(96), alpha=0, level=1, max_level=5)
    b_dict = b_big.to_dict()
    assert b_dict["stress_rank"] == 1

    # 8. LocalActuationQPOperator & QuantumInspiredReasoningState affordance-safe paths
    qp = LocalActuationQPOperator(actuation_dim=16)
    qp.evolve_parameters_ricci_flow(torch.tensor(0.05))
    assert torch.isfinite(qp.Q).all()
    qir = QuantumInspiredReasoningState(dim=32)
    flow = qir.compute_spectral_flow(num_steps=3)
    assert len(flow) == 3
    ep = qir.detect_exceptional_points()
    assert len(ep) == 3

    # 9. DiegeticPhysicsEngine.narrative_collapse & _generate_converged_response attribute consistency
    from src.ui.diegetic_backend import DiegeticPhysicsEngine
    src_gen = inspect.getsource(DiegeticPhysicsEngine._generate_converged_response)
    assert "narrative_collapse" in src_gen
    assert "bus.read('noradrenaline')" in src_gen
    assert "context_text=text_input" in src_gen


def test_orchestrator_leftovers_and_honest_multinomial_decoding():
    import inspect
    from src.ui.diegetic_backend import DiegeticPhysicsEngine
    from src.ui.voxelboxter_simulation import VoxelboxterEngine

    # 1. Init ordering & shared component bindings in UniversalOrchestrator
    orch = UniversalOrchestrator(dim=16)
    assert hasattr(orch, "poly_config")
    assert getattr(orch, "poly_degree", 0) > 0
    if getattr(orch, "commutator_oracle", None) is not None:
        assert getattr(orch.commutator_oracle, "transfer_map", None) is orch.dyadic_transfer
    if getattr(orch, "investor_ingestor", None) is not None and getattr(orch, "autoeclectic_head", None) is not None:
        assert orch.investor_ingestor.larynx is orch.autoeclectic_head
        assert orch.investor_ingestor.maml_adapter is orch.calm
    assert hasattr(orch, "current_state")
    assert hasattr(orch, "working_state")

    # 2. forward() populates telemetry & runs five_gate_pipeline without dict->float TypeError
    s = torch.ones(2, 16) * 0.25
    pg = torch.ones(2, 16) * 0.05
    out_state, status_str, _diag_str, _aux = orch.forward(
        s, pg, pas_h=0.5, coherence=torch.tensor(0.8)
    )
    assert torch.isfinite(out_state).all()
    assert isinstance(status_str, str)
    assert isinstance(orch.current_regime, str)
    assert orch.current_state is not None and torch.isfinite(orch.current_state).all()
    assert orch.working_state is not None and torch.isfinite(orch.working_state).all()
    if getattr(orch, "five_gate_pipeline", None) is not None:
        fg = orch.telemetry_state.get("five_gate_pipeline", {})
        assert isinstance(fg, dict) and "error" not in fg
    assert "audience_ui_norm" in orch.telemetry_state
    assert "safety_monitors" in orch.telemetry_state

    # 3. audit_bft_and_non_dual_economy invokes CarnotMobiusLedger with depth_N
    eco = orch.audit_bft_and_non_dual_economy(torch.ones(1, 16) * 0.3)
    assert eco.get("carnot_mobius_active") is True
    assert "carnot_waste_heat" in eco

    # 4. Decoding loops delegate to ResonanceLarynx.decode_sequence (backed by honest_multinomial)
    from src.models.diegetic_heads import ResonanceLarynx
    vb_src = inspect.getsource(VoxelboxterEngine.vocalize_psychotopological_substrate)
    assert "decode_sequence" in vb_src
    assert "+ step_i * 3" not in vb_src
    dream_src = inspect.getsource(DiegeticPhysicsEngine._generate_confabulated_dream)
    conv_src = inspect.getsource(DiegeticPhysicsEngine._generate_converged_response)
    assert "decode_sequence" in dream_src
    assert "decode_sequence" in conv_src
    assert "honest_multinomial" in inspect.getsource(ResonanceLarynx.decode_step)


def test_rehybridized_larynx_top_p_beam_codes_birkhoff_and_ingestors():
    import inspect
    from src.models.diegetic_heads import ResonanceLarynx
    from src.core.gluing_operator import LazarusSoftmax
    from src.core.birkhoff_projection import ObscuredBirkhoffManifold
    from src.models.modular_attention import ModularAttention
    from src.core.polynomial_coprime import PolynomialCoprimeConfig
    from src.ui.diegetic_backend import DiegeticPhysicsEngine
    from src.ui.voxelboxter_simulation import VoxelboxterEngine

    # 1. Genuine cumulative top_p nucleus filtering (not fixed top_k = 8)
    logits = torch.tensor([[-10.0, 5.0, 1.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0]])
    filtered = ResonanceLarynx.filter_logits_top_k_top_p(logits, top_k=0, top_p=0.5)
    # Token 1 (logit=5.0) already exceeds 0.5 probability mass -> only token 1 remains unmasked
    assert int((filtered[0] > -1e8).sum().item()) == 1
    assert filtered[0, 1].item() == 5.0

    # 2. Beam search decoding in ResonanceLarynx.decode_sequence & generate_response
    larynx = ResonanceLarynx(hidden_dim=32)
    seed = torch.ones(1, 32) * 0.25
    beam_res = larynx.decode_sequence(
        seed_state=seed,
        max_steps=8,
        decoding_mode="beam",
        num_beams=3,
        top_p=0.92,
        alphanumeric_only=True,
    )
    assert beam_res["decoding_mode"] == "beam"
    assert len(beam_res["chars"]) > 0
    assert torch.isfinite(beam_res["final_state"]).all()

    traj, gen_metrics = larynx.generate_response(
        "test", [seed.squeeze(0)], {}, decoding_mode="beam", num_beams=2, top_p=0.9, emit_text=True
    )
    assert traj.shape[0] == 60
    assert gen_metrics["decoding_mode"] == "beam"
    assert gen_metrics["top_p"] == 0.9

    # 3. PAS_h / PAS_zeta / kappa arbitration & CODES v40 deterministic Lawful Emission vs exploratory mode
    low_kappa_reg = LazarusSoftmax.resolve_emission_regime(0.92, 0.91, pas_zeta=0.01, kappa_curv=0.10, glyphlock=True)
    assert low_kappa_reg["codes_v40_lawful"] is True
    assert low_kappa_reg["recommended_mode"] == "codes_v40"

    high_kappa_reg = LazarusSoftmax.resolve_emission_regime(0.92, 0.91, pas_zeta=0.01, kappa_curv=0.80, glyphlock=True)
    assert high_kappa_reg["codes_v40_lawful"] is False
    assert high_kappa_reg["recommended_mode"] == "nucleus"

    codes_res = larynx.decode_sequence(
        seed_state=seed,
        max_steps=6,
        decoding_mode="auto",
        pas_h=0.92,
        pas_zeta=0.01,
        kappa_curv=0.10,
        glyphlock=True,
        top_p=0.92,
        alphanumeric_only=True,
    )
    assert codes_res["codes_v40_lawful"] is True
    assert codes_res["decoding_mode"] == "codes_v40"

    # 4. Bimodal Birkhoff projection (soft doubly-stochastic vs. hard argmax(M) switch)
    manifold = ObscuredBirkhoffManifold(n=4)
    mat = torch.randn(2, 4, 4, requires_grad=True)
    soft_p, used_soft = manifold.project_bimodal(mat, hard_mode=False, kappa_curv=0.8)
    assert used_soft is False
    assert manifold.validate_stochasticity(soft_p).all()

    hard_p, used_hard = manifold.project_bimodal(mat, hard_mode=True, pas_h=0.92, pas_zeta=0.01, kappa_curv=0.1)
    assert used_hard is True
    assert torch.allclose(hard_p.sum(dim=-1), torch.ones(2, 4), atol=1e-4)
    # Straight-through estimator preserves gradients back to mat
    hard_p.sum().backward()
    assert mat.grad is not None and torch.isfinite(mat.grad).all()

    poly_cfg = PolynomialCoprimeConfig(k=4, degree=3, basis_type="chebyshev")
    attn = ModularAttention(hidden_dim=16, num_heads=2, poly_config=poly_cfg, num_functionals=4, use_birkhoff=True)
    assert hasattr(attn, "bimodal_genome")
    attn_out = attn(torch.randn(1, 3, 16), pas_h=0.92, pas_zeta=0.01, kappa_curv=0.1, bimodal_hard=True)
    assert torch.isfinite(attn_out).all()
    assert attn.last_bimodal_hard_count >= 1
    assert attn.validate_structural_integrity().all()

    # 5. Callers route through ResonanceLarynx.decode_sequence cleanly
    dream_src = inspect.getsource(DiegeticPhysicsEngine._generate_confabulated_dream)
    conv_src = inspect.getsource(DiegeticPhysicsEngine._generate_converged_response)
    vb_src = inspect.getsource(VoxelboxterEngine.vocalize_psychotopological_substrate)
    assert "decode_sequence" in dream_src
    assert "decode_sequence" in conv_src
    assert "decode_sequence" in vb_src

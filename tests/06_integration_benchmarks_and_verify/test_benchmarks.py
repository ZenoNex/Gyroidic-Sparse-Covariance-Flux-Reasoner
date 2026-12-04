import pytest
import asyncio
from src.benchmarks.topobench_evaluator import TopoBenchEvaluator
from src.benchmarks.reactbench_evaluator import ReactBenchEvaluator
from src.benchmarks.narrative_yield_evaluator import NarrativeYieldEvaluator
from src.benchmarks.ai_reasoner_evaluator import AIReasonerEvaluator
from src.benchmarks.chordlock_evaluator import ChordlockEvaluator
from src.benchmarks.memory_palace_evaluator import MemoryPalaceEvaluator
from src.benchmarks.topological_singularity_evaluator import TopologicalSingularityEvaluator
from src.benchmarks.ihc_and_compute_affordance_evaluator import IHCAndComputeAffordanceEvaluator
from src.benchmarks.run_all_benchmarks import BenchmarkSuiteRunner, run_all_benchmarks, run_all_benchmarks_async

def test_topobench_evaluator():
    evaluator = TopoBenchEvaluator(manifold_dim=3, level_k=1, device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 13
    assert results["total_count"] == 13
    assert results["tests"]["loop_closure"]["pass"] is True
    assert results["tests"]["manifold_contiguity"]["pass"] is True
    assert results["tests"]["geometric_shield"]["pass"] is True
    assert results["tests"]["betti_stability"]["pass"] is True
    assert results["tests"]["gyroid_flow"]["pass"] is True
    assert results["tests"]["folium_transversality"]["pass"] is True
    assert results["tests"]["birkhoff_polytope_integrity"]["pass"] is True
    assert results["tests"]["hyper_ring_closure"]["pass"] is True
    assert results["tests"]["structural_irreducibility"]["pass"] is True
    assert results["tests"]["meta_invariant_expansion"]["pass"] is True
    assert results["tests"]["quasicrystal_e8_h4_and_14mode_bridge"]["pass"] is True
    assert results["tests"]["dual_lineage_bouligand_unification"]["pass"] is True
    assert results["tests"]["alexander_rp4_and_coxeter_337_isolation"]["pass"] is True

    # Async activation verification
    async_res = asyncio.run(evaluator.async_run_suite())
    assert async_res["success"] is True
    assert async_res["passed_count"] == 13

def test_reactbench_evaluator():
    evaluator = ReactBenchEvaluator(k=4, degree=2, device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 12
    assert results["total_count"] == 12
    assert results["tests"]["branch_convergence"]["pass"] is True
    assert results["tests"]["cyclic_catalysis"]["pass"] is True
    assert results["tests"]["tristate_gate"]["pass"] is True
    assert results["tests"]["continuous_coprimality"]["pass"] is True
    assert results["tests"]["bezout_refresh"]["pass"] is True
    assert results["tests"]["muon_polar_decomposition"]["pass"] is True
    assert results["tests"]["carnot_mobius_backpressure"]["pass"] is True
    assert results["tests"]["decoupled_polynomial_crt"]["pass"] is True
    assert results["tests"]["persistence_obstruction_graph"]["pass"] is True
    assert results["tests"]["su2_non_abelian_gauge_optics_and_dfm"]["pass"] is True
    assert results["tests"]["rans_bb_ans_crt_and_sagawa_ueda_kelly"]["pass"] is True
    assert results["tests"]["wheel_algebra_hub_and_collatz_diophantine"]["pass"] is True

    # Async activation verification
    async_res = asyncio.run(evaluator.async_run_suite())
    assert async_res["success"] is True
    assert async_res["passed_count"] == 12

def test_narrative_yield_evaluator():
    evaluator = NarrativeYieldEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 7
    assert results["total_count"] == 7
    assert results["tests"]["narrative_collapse"]["pass"] is True
    assert results["tests"]["legibility_audit"]["pass"] is True
    assert results["tests"]["daqf_amortization"]["pass"] is True
    assert results["tests"]["relational_friction"]["pass"] is True
    assert results["tests"]["homological_collapse_alarm"]["pass"] is True
    assert results["tests"]["voynich_2cycle_seam_and_shadow_exemption"]["pass"] is True
    assert results["tests"]["systemic_deprivation_and_unresolved_asymmetry"]["pass"] is True

def test_ai_reasoner_evaluator():
    evaluator = AIReasonerEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 7
    assert results["total_count"] == 7
    assert results["tests"]["reasoner_forward_coherence"]["pass"] is True
    assert results["tests"]["hessian_8x8_ledger"]["pass"] is True
    assert results["tests"]["bouligand_kinks"]["pass"] is True
    assert results["tests"]["cyclotomic_harmonics"]["pass"] is True
    assert results["tests"]["trajectory_decombining"]["pass"] is True
    assert results["tests"]["unified_ebm_learning_stack"]["pass"] is True
    assert results["tests"]["veto_subspace_and_bio_archetypal_governance"]["pass"] is True

def test_chordlock_evaluator():
    evaluator = ChordlockEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 5
    assert results["total_count"] == 5
    assert results["tests"]["chordlock_identity"]["pass"] is True
    assert results["tests"]["coherent_prime_resonance"]["pass"] is True
    assert results["tests"]["multi_prime_lattice"]["pass"] is True
    assert results["tests"]["hardware_hedged_read"]["pass"] is True
    assert results["tests"]["chiral_unfolding"]["pass"] is True

def test_memory_palace_evaluator():
    evaluator = MemoryPalaceEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 7
    assert results["total_count"] == 7
    assert results["tests"]["spatial_isolation"]["pass"] is True
    assert results["tests"]["slerp_breeding"]["pass"] is True
    assert results["tests"]["outlier_resilience"]["pass"] is True
    assert results["tests"]["selective_puncture"]["pass"] is True
    assert results["tests"]["necrotic_well_crt"]["pass"] is True
    assert results["tests"]["meliponini_packing_percolation_decoupling"]["pass"] is True
    assert results["tests"]["bonfire_shamir_f_m521_and_selective_puncture"]["pass"] is True

def test_topological_singularity_evaluator():
    evaluator = TopologicalSingularityEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 6
    assert results["total_count"] == 6
    assert results["tests"]["layer1_octree_multiplexing"]["pass"] is True
    assert results["tests"]["layer2_void_friction_bypass"]["pass"] is True
    assert results["tests"]["layer3_mechanical_shear"]["pass"] is True
    assert results["tests"]["layer4_necrotic_stagnation"]["pass"] is True
    assert results["tests"]["layer5_pushforward_luminance"]["pass"] is True
    assert results["tests"]["layer6_conjugate_color_refusal_and_anti_scalarization"]["pass"] is True

def test_ihc_and_compute_affordance_evaluator():
    evaluator = IHCAndComputeAffordanceEvaluator(device="cpu")
    results = evaluator.run_suite()
    assert results["success"] is True
    assert results["passed_count"] == 8
    assert results["total_count"] == 8
    assert results["tests"]["ihc_33_shell_ladder"]["pass"] is True
    assert results["tests"]["ihc_bao_cosmology"]["pass"] is True
    assert results["tests"]["ihc_rp4_projective_attention"]["pass"] is True
    assert results["tests"]["typed_compute_affordances"]["pass"] is True
    assert results["tests"]["calm_thermal_governance"]["pass"] is True
    assert results["tests"]["folium_transversal_smooch"]["pass"] is True
    assert results["tests"]["unified_ebm_affordance_landscape"]["pass"] is True
    assert results["tests"]["restless_thermal_guard_and_tri_accelerator_limit"]["pass"] is True

    # Async activation verification
    async_res = asyncio.run(evaluator.async_run_suite())
    assert async_res["success"] is True
    assert async_res["passed_count"] == 8

def test_unified_benchmark_runner():
    report = run_all_benchmarks(device="cpu")
    assert report["success"] is True
    assert report["total_passed"] == report["total_tests"]
    assert report["total_passed"] == 65
    assert report["total_tests"] == 65
    assert len(report["suites"]) == 8

    # Async unified benchmark runner verification
    async_report = asyncio.run(run_all_benchmarks_async(device="cpu"))
    assert async_report["success"] is True
    assert async_report["total_passed"] == 65


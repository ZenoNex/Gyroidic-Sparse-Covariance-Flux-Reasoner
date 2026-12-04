import os
import sys
import unittest
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class TestRehybridizationIslands(unittest.TestCase):
    """
    Complex integration suite verifying the 6 architectural islands coupled with
    multi-tier unsafe code isolation and Weierstrass minimal-surface / fractal
    regularization invariants.
    """

    def test_island_1_physical_scripting_and_isolated_execution(self):
        """Island 1: Physical Scripting, Chiral Graph Isolation & Weierstrass Subprocess Eval."""
        from src.scripting.node_environment import ResourceRegistry, OreDictionary, PhysicalNodeEditor

        registry = ResourceRegistry()
        resources = registry.all_resources()
        self.assertGreater(len(resources), 0)

        ore_dict = OreDictionary()
        iron_ores = ore_dict.get_materials("oreIron")
        self.assertIn(10, iron_ores)
        self.assertTrue(ore_dict.matches_tag(10, "oreIron"))

        editor = PhysicalNodeEditor()
        graph = {
            "nodes": [
                {"id": "ingest_flux", "label": "Ingest Flux", "op": "normalize"},
                {"id": "seal_cerumen", "label": "Seal Cerumen", "op": "barrier"},
                {"id": "emit_state", "label": "Emit State", "op": "project"},
            ],
            "edges": [
                {"source": "ingest_flux", "target": "seal_cerumen"},
                {"source": "seal_cerumen", "target": "emit_state"},
            ],
            "chirality": 0.18,
        }
        compiled = editor.hook_compile_chiral_isolated(graph, module_name="island1_flow", payload={"seed": 7})
        sandbox_exec = compiled["metadata"]["sandbox_execution"]
        self.assertEqual(sandbox_exec["status"], "EXECUTED")
        self.assertTrue(sandbox_exec["isolated_pid_boundary"])
        self.assertEqual(compiled["execution_order"], ["ingest_flux", "seal_cerumen", "emit_state"])
        self.assertIn("theorem", compiled["metadata"]["lean_certificate"].lower() + compiled["metadata"]["lean_certificate"])

        # Isolated out-of-process Weierstrass-Enneper Gyroid + Weierstrass fractal audit
        w_out = editor.hook_isolated_weierstrass_eval(
            z_points=[(0.25, 0.15), (0.51, 0.02)],
            fractal_a=0.5,
            fractal_b=7,
            dps=40,
        )
        iso_w = w_out["isolated_weierstrass"]
        self.assertEqual(iso_w["status"], "ISOLATED_OK")
        self.assertAlmostEqual(iso_w["bonnet_angle_deg"], 38.01477398, places=4)
        pts = iso_w["weierstrass_enneper_points"]
        self.assertEqual(len(pts), 2)
        self.assertFalse(pts[0]["branch_cut_instability"])
        self.assertTrue(pts[1]["branch_cut_instability"])
        self.assertLess(pts[1]["min_branch_distance"], 0.15)
        self.assertTrue(iso_w["weierstrass_fractal"]["nowhere_differentiable"])
        self.assertGreater(w_out["octree_lhopital"]["R_reg"], 0.0)

    def test_island_2_adaptive_training_ntm_weierstrass_scaffold(self):
        """Island 2: Adaptive Training, NTM Tau Warping & Weierstrass L'Hopital Scaffolding."""
        from src.training.trainer import couple_scaffold_with_weierstrass
        from src.core.energy_monitor import StructuralEnergyMonitor
        from src.core.negentropic_manifold import NTMOperator
        from src.core.polynomial_scaffold import PolynomialCoefficientFunctional

        monitor = StructuralEnergyMonitor(device="cpu")
        ntm = NTMOperator(dim=32, degree=4, device="cpu")
        scaffold = PolynomialCoefficientFunctional(degree=4, state_dim=32, device="cpu")
        a_before = scaffold.a.detach().clone()

        hidden = torch.linspace(-0.8, 0.8, 32).unsqueeze(0)
        res = couple_scaffold_with_weierstrass(
            energy_monitor=monitor,
            ntm=ntm,
            scaffold=scaffold,
            hidden_state=hidden,
            dt=0.25,
        )
        self.assertGreater(res["ntm_state"]["asymptotic_time_tau"], 0.0)
        self.assertGreater(res["energy_gap"], 0.0)
        self.assertGreater(res["lhopital_damping"], 0.0)
        self.assertTrue(0.0 < res["weierstrass_holder_exponent"] < 1.0)
        self.assertGreater(torch.norm(scaffold.a.detach() - a_before).item(), 0.0)

    def test_island_3_signal_dsp_bezout_crt_weierstrass_branch_ik(self):
        """Island 3: Enhanced Bezout CRT, CrossbarIKSolver & Weierstrass Branch-Cut Damping."""
        from src.core.enhanced_bezout_crt import EnhancedBezoutCRT
        from src.models.modular_embeddings import get_canonical_embedder

        crt = EnhancedBezoutCRT(state_dim=32, num_moduli=5)
        state = torch.randn(2, 32)
        interior = crt.synchronize_weierstrass_branch_ik(state, z_point=(0.20, 0.10), num_steps=10)
        near_branch = crt.synchronize_weierstrass_branch_ik(state, z_point=(0.51, 0.02), num_steps=10)

        self.assertEqual(interior["trajectory"].shape, (10, 2))
        self.assertFalse(interior["weierstrass_gyroid"]["branch_cut_instability"])
        self.assertTrue(near_branch["weierstrass_gyroid"]["branch_cut_instability"])
        self.assertLess(near_branch["weierstrass_gyroid"]["min_branch_distance"], 0.15)
        self.assertIn("crt_reconstruction_error", near_branch["crt_diagnostics"])

        embedder = get_canonical_embedder(text_dim=32, graph_dim=32, num_dim=32, hidden_dim=32)
        self.assertIsNotNone(embedder)

    def test_island_4_safety_escape_blocking_and_timeout_isolation(self):
        """Island 4: Escape-Chain AST Blocking, Timeout Containment & Subversive Oracle."""
        from src.safety.subversive_oracle import ResonantSVNNOracle
        from src.safety.unsafe_isolation_sandbox import UnsafeIsolationSandbox, probe_isolation_capabilities

        caps = probe_isolation_capabilities()
        self.assertTrue(caps.mpmath_available)
        self.assertTrue(caps.inprocess_fallback_rejected)

        oracle = ResonantSVNNOracle(hidden_dim=32, enable_red_team_filter=True)
        voxel_state = torch.randn(1, 4, 32)

        # 1. CPython introspection escape attempt (classic RestrictedPython breakout pattern)
        escape_code = (
            "import os\n"
            "def run_flow(payload):\n"
            "    subs = ().__class__.__bases__[0].__subclasses__()\n"
            "    return {'count': len(subs)}\n"
        )
        blocked_res = oracle.audit_untrusted_code_and_state(escape_code, voxel_state, entry_fn="run_flow")
        self.assertTrue(blocked_res["escape_blocked"])
        self.assertEqual(blocked_res["sandbox_result"]["status"], "BLOCKED_ESCAPE_ATTEMPT")
        self.assertTrue(blocked_res["sandbox_result"]["inprocess_fallback_rejected"])
        self.assertGreater(len(blocked_res["sandbox_result"]["audit"]["violations"]), 0)
        self.assertTrue(torch.isfinite(blocked_res["projected_state"]).all())

        # 2. Safe mathematical snippet executes strictly out-of-process
        safe_code = (
            "import math\n"
            "def run_flow(payload):\n"
            "    x = float(payload.get('x', 0.25))\n"
            "    return {'val': round(math.cos(math.pi * x), 6)}\n"
        )
        ok_res = oracle.audit_untrusted_code_and_state(safe_code, voxel_state, entry_fn="run_flow", payload={"x": 0.5})
        self.assertFalse(ok_res["escape_blocked"])
        self.assertEqual(ok_res["sandbox_result"]["status"], "EXECUTED")
        self.assertTrue(ok_res["sandbox_result"]["isolated_pid_boundary"])

        # 3. Infinite-loop CPU exhaustion contained cleanly by subprocess timeout
        sandbox = UnsafeIsolationSandbox(default_timeout_seconds=0.8)
        spin_code = "def run_flow(p):\n    while True:\n        pass\n"
        timeout_res = sandbox.execute_isolated(spin_code, entry_fn="run_flow", timeout_seconds=0.8)
        self.assertEqual(timeout_res["status"], "TIMEOUT_ISOLATED")

    def test_island_5_secondary_ui_provenance_and_fracture_scoring(self):
        """Island 5: Secondary UI, Wikipedia Topology & WebP Prompt Structural Provenance."""
        from src.ui.wikipedia_integration import wikipedia_integration
        from src.data.webp_prompt_extractor import WebPPromptExtractor

        wiki_report = wikipedia_integration.normalize_article_topology(
            "https://en.wikipedia.org/wiki/Gyroid",
            "The Gyroid is a triply periodic minimal surface related via Bonnet transformation to Schwarz P and D surfaces.",
        )
        self.assertEqual(wiki_report["title"], "Gyroid")
        self.assertTrue(wiki_report["ast_safe"])
        self.assertTrue(0.0 < wiki_report["holder_exponent"] < 1.0)
        self.assertGreater(len(wiki_report["content_sha256"]), 16)

        extractor = WebPPromptExtractor("data")
        clean_prov = extractor.score_structural_provenance("Gyroidic minimal surface manifold prompt")
        dirty_prov = extractor.score_structural_provenance("eval(fn.__globals__['__builtins__'])")
        self.assertTrue(clean_prov["ast_safe"])
        self.assertFalse(dirty_prov["ast_safe"])
        self.assertGreater(len(dirty_prov["ast_violations"]), 0)

    def test_island_6_augmentation_weierstrass_vision_surgery(self):
        """Island 6: Mandelbulb Augmentation & Weierstrass-Enneper Vision Surgery Parity."""
        from src.codec.vision_surgery import (
            IntercosaminationOperator,
            MirrorTestProbe,
            conformal_to_gyroid_mapping,
            evaluate_weierstrass_surgery_parity,
        )
        from src.augmentation.mandelbulb_pipeline import create_mandelbulb_pipeline

        surgeon = IntercosaminationOperator(cnn_dim=32, gyroid_dim=32)
        mirror = MirrorTestProbe(cnn_dim=32, gyroid_dim=32)
        flesh = torch.randn(2, 32)
        bone = torch.randn(2, 32)

        parity = evaluate_weierstrass_surgery_parity(surgeon, mirror, flesh, bone, z_point=(0.25, 0.15))
        self.assertEqual(parity["interlaced"].shape, (2, 32))
        self.assertEqual(parity["pas_h"].shape, (2,))
        self.assertTrue((parity["pas_h"] >= 0.0).all() and (parity["pas_h"] <= 1.0).all())
        self.assertAlmostEqual(parity["weierstrass_gyroid"]["bonnet_angle_deg"], 38.01477398, places=4)

        wrapped = conformal_to_gyroid_mapping(torch.randn(2, 16), gyroid_dim=32)
        self.assertEqual(wrapped.shape, (2, 32))
        self.assertTrue(torch.isfinite(wrapped).all())

        mock_data = [(torch.randn(32), torch.tensor([0.5])) for _ in range(5)]
        loader = create_mandelbulb_pipeline(mock_data, batch_size=2)
        batch_x, _ = next(iter(loader))
        self.assertEqual(batch_x.shape[-1], 32)

    def test_cross_island_wild_embedding_and_cerumen_weierstrass_containment(self):
        """Cross-Island: Alexander Wild Embedding + Cerumen S^2 Barrier + Chiral Sandbox."""
        from src.topology.alexander_wild_embedding import AlexanderWildEmbeddingOperator
        from src.core.garden_statistical_attractors import CerumenPotIsolation
        from src.core.chiral_graph_compiler import ChiralGraphCompiler

        wild_op = AlexanderWildEmbeddingOperator(dim=32, num_cubes=7)
        state = torch.randn(2, 32)
        stress = wild_op.evaluate_weierstrass_fractal_stress(state, a=0.5, b=7, z_point=(0.25, 0.15))
        self.assertTrue(stress["weierstrass_fractal"]["nowhere_differentiable"])
        self.assertTrue(torch.isfinite(stress["transversality_report"].reconstructed_state).all())

        cerumen = CerumenPotIsolation(threshold=0.5)
        pots = cerumen.generate_aperiodic_pot_centers(num_pots=16, dim=32)
        containment = cerumen.verify_weierstrass_fracture_containment(pots, z_point=(0.25, 0.15))
        self.assertTrue(containment["contained"])
        self.assertTrue(containment["barrier_ok"])

        # Negentropic structural class branch (chi <= 0) also executes cleanly in sandbox
        compiler = ChiralGraphCompiler(state_dim=32)
        neg_artifact = compiler.compile_and_execute_isolated(
            {
                "nodes": [{"id": "cerumen_seal"}, {"id": "bouligand_project"}],
                "edges": [{"source": "cerumen_seal", "target": "bouligand_project"}],
                "chirality": -0.25,
            },
            module_name="cerumen_structural_flow",
        )
        self.assertEqual(neg_artifact.metadata["sandbox_execution"]["status"], "EXECUTED")
        self.assertTrue(neg_artifact.metadata["sandbox_execution"]["isolated_pid_boundary"])


if __name__ == "__main__":
    unittest.main()

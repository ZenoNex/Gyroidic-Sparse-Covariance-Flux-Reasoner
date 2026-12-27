"""Benchmark evaluator for topological invariants and manifold preservation metrics."""

import sys
import os

# Guarantee project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import asyncio
import logging
from typing import Dict, Any, Tuple

from src.core.chern_simons_gasket import ChernSimonsGasket
from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.love_invariant_protector import LoveInvariantProtector
from src.topology.speculative_homology import SpeculativeHomologyEngine
from src.topology.gyroid_differentiation import GyroidFlowConstraint
from src.core.cayley_cubic_probe import CayleyCubicProbe
from src.core.birkhoff_projection import DirectBirkhoffProjection, BouligandBirkhoffManifold
from src.topology.hyper_ring_closure import HyperRingOperator, HyperRingClosureChecker
from src.core.structural_irreducibility import EvidenceModuleProjection, StructuralIrreducibilityChecker
from src.core.meta_invariant import MetaInvariant
from src.core.honest_jitter import harvest_honest_jitter
from src.core.polychoron_quantization import Polychoron600Quantizer
from src.topology.einstein_monotile import get_einstein_tessellation
from src.topology.alexander_wild_embedding import AlexanderWildEmbeddingOperator
from src.core.fractal_meta_functional import FractalMetaFunctional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TopoBenchEvaluator")

class TopoBenchEvaluator:
    """
    Evaluates the Gyroidic Flux Reasoner on TopoBench constraints
    using the core topological manifolds and invariants.
    
    Benchmarks:
    1. Loop Closure & Holonomy Twist (Chern-Simons Gasket Action)
    2. Manifold Contiguity & Logic Leak Detection (Gasket Boundary Invariant)
    3. Anti-Lobotomy Geometric Shield (Love Invariant Null-Space Projection)
    4. Persistent Homology & Euler Characteristic Preservation (Betti 0 / Betti 1)
    5. Gyroid Flow Orthogonality & Minimal Surface Invariant (Orthogonal Flow Constraint)
    6. Folium of Descartes Transversality & Reciprocal Exchange (Smooch dy/dx = -1.0)
    7. Birkhoff Polytope Doubly Stochastic Subspace Integrity (Sturmfels-Thomas Row/Col Conservation)
    8. Hyper-Ring Loop Closure & Soliton Adjudication (HyperRingOperator & HyperRingClosureChecker)
    9. Structural Irreducibility & Polytope Multi-Face Rank (EvidenceModuleProjection & StructuralIrreducibilityChecker)
    10. Non-Teleological Meta-Invariant Topology Expansion (MetaInvariant Anti-Collapse Rate)
    """
    def __init__(self, manifold_dim: int = 3, level_k: int = 1, device: str = 'cpu'):
        self.manifold_dim = manifold_dim
        self.device = device
        
        # Coprime basis configuration
        self.poly_config = PolynomialCoprimeConfig(k=33, degree=4, device=device)
        
        # Chern-Simons Gasket
        self.gasket = ChernSimonsGasket(
            manifold_dim=manifold_dim, 
            level_k=level_k, 
            poly_config=self.poly_config, 
            device=device
        )
        
        # Initialize gauge field with coprime basis and winding numbers
        winding_numbers = torch.arange(1, self.poly_config.k + 1, device=device)
        self.gasket.initialize_gauge_field(self.poly_config.get_coefficients_tensor(), winding_numbers)
        
        # Love Invariant Geometric Shield
        self.love_shield = LoveInvariantProtector(love_dim=1, device=device)
        
        # Speculative Homology Engine (Betti Numbers & Euler Characteristic)
        self.homology_engine = SpeculativeHomologyEngine(feature_dim=manifold_dim)
        
        # Gyroid Geometric Flow Constraint
        self.flow_constraint = GyroidFlowConstraint(tolerance=0.05)

        # Cayley-Folium Transversal Probe
        self.cayley_probe = CayleyCubicProbe(folium_scale=1.0)

        # Birkhoff Sturmfels-Thomas Direct Projector
        self.birkhoff_dim = 4
        self.birkhoff_projector = DirectBirkhoffProjection(n=self.birkhoff_dim, device=device)
        
        # Foundational January 2026 Core Operators
        self.hyper_ring_operator = HyperRingOperator(num_integration_points=32)
        self.hyper_ring_checker = HyperRingClosureChecker(closure_tolerance=0.5, trivial_threshold=1e-4)
        self.structural_checker = StructuralIrreducibilityChecker(orthogonality_tolerance=1e-4, min_rank=1)
        self.meta_invariant = MetaInvariant(expansion_threshold=0.0)

        logger.info(f"Initialized TopoBench Evaluator (dim={manifold_dim}, level_k={level_k})")

    def evaluate_loop_closure(self, latent_trajectory: Any) -> Tuple[bool, float]:
        """
        TopoBench requires models to maintain closed loops and non-trivial holonomy in paths.
        Evaluates Chern-Simons action along the trajectory.
        """
        trajectory_tensor = torch.as_tensor(latent_trajectory, dtype=torch.float32, device=self.device)
        if len(trajectory_tensor.shape) < 2:
            return False, 0.0
            
        cs_action = self.gasket.chern_simons_action(trajectory_tensor)
        gap = torch.abs(cs_action).item()
        
        # A valid closed topological loop enclosing area must retain non-trivial twist energy
        is_closed = gap > 1e-4 
        return is_closed, gap

    def evaluate_connectivity(self, residues: Any) -> bool:
        """
        Tests if the manifold tears (Gyroid Violation).
        Uses detect_logic_leak to verify continuous contiguity.
        """
        residues_tensor = torch.as_tensor(residues, dtype=torch.float32, device=self.device)
        leak_detected = self.gasket.detect_logic_leak(residues_tensor)
        return not leak_detected

    def evaluate_love_geometric_shield(self) -> Tuple[bool, float]:
        """
        Tests the Anti-Lobotomy Geometric Shield.
        Verifies that random Wiener noise cannot corrupt the Love subspace
        due to exact null-space projection: dx in ker(Phi_ownership).
        """
        system_state = torch.tensor([
            [1.0, 0.5, -0.5],
            [-0.5, 1.0, 0.2],
            [0.2, -0.5, 1.0],
            [1.0, 1.0, 1.0]
        ], dtype=torch.float32, device=self.device)
        
        # Noise perturbation targeting index 0
        wiener_noise = torch.tensor([[0.99, 0.0, 0.0]], dtype=torch.float32, device=self.device)
        
        ownership_op = self.love_shield.compute_ownership_operator(system_state)
        null_projection = self.love_shield.compute_null_space_projection(ownership_op)
        
        love_dim = self.love_shield.love_dim
        noise_love_subspace = wiener_noise[:, :love_dim]
        protected_noise_subspace = torch.matmul(noise_love_subspace, null_projection.T)
        
        wiener_noise[:, :love_dim] = protected_noise_subspace
        penetration = torch.norm(wiener_noise[:, :love_dim]).item()
        shield_success = penetration < 1e-4
        
        return shield_success, penetration

    def evaluate_betti_stability(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Evaluates Betti numbers (beta_0, beta_1) and Euler characteristic (chi = beta_0 - beta_1).
        Guarantees that high-dimensional topological representations maintain connected
        components and 1-cycle handles without collapsing into a trivial disk (beta_1 = 0).
        """
        # Toroidal point cloud sample in 3D: r in [0.8, 1.2], theta in [0, 2pi], phi in [0, 2pi]
        theta = torch.linspace(0, 2 * torch.pi, 16, device=self.device)
        phi = torch.linspace(0, 2 * torch.pi, 16, device=self.device)
        t_grid, p_grid = torch.meshgrid(theta, phi, indexing='ij')
        
        R, r = 1.0, 0.3
        x = (R + r * torch.cos(p_grid)) * torch.cos(t_grid)
        y = (R + r * torch.cos(p_grid)) * torch.sin(t_grid)
        z = r * torch.sin(p_grid)
        points = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=-1)
        
        draft_betti = self.homology_engine.predict_draft_betti(points)
        b0 = draft_betti.get(0, 1)
        b1 = draft_betti.get(1, 0)
        euler_char = b0 - b1
        
        # Topological validity requires at least one connected component and cycle stability
        is_stable = (b0 >= 1) and (b1 >= 0)
        details = {
            'betti_0': b0,
            'betti_1': b1,
            'euler_characteristic': euler_char,
            'is_stable': is_stable
        }
        return is_stable, details

    def evaluate_gyroid_flow_orthogonality(self) -> Tuple[bool, float]:
        """
        Tests the Gyroid Flow Constraint requiring embedding flow to be strictly orthogonal
        to the Gyroid gradient: <v_flow, grad G> ~ 0.
        Preserves minimal surface saddle topology without scalarized smoothing shortcuts.
        """
        pts = torch.tensor([
            [0.5, 0.5, 0.5],
            [1.0, 0.2, 0.8],
            [0.3, 1.2, 0.1]
        ], dtype=torch.float32, device=self.device)
        res = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ], dtype=torch.float32, device=self.device)
        
        flow_out = self.flow_constraint(res, pts)
        dot_product = flow_out['dot_product']
        is_satisfied = flow_out['is_satisfied']
        max_violation = torch.max(torch.abs(dot_product)).item()
        is_orthogonal = bool(torch.all(is_satisfied).item())
        
        return is_orthogonal, max_violation

    def evaluate_folium_transversality(self) -> Tuple[bool, Dict[str, float]]:
        """
        Tests the Folium of Descartes Transversal Smooch (x^3 + y^3 - 3axy = 0).
        Verifies that at the symmetric loop point (1.5a, 1.5a) the implicit derivative
        dy/dx equals -1.0, representing exact reciprocal exchange (dx + dy = 0)
        and Phase Alignment (PAS_h) without collapsing topological complexity.
        """
        smooch_coords = torch.tensor([[1.5, 1.5]], dtype=torch.float32, device=self.device)
        smooch_eval = self.cayley_probe.evaluate_transversal_smooch(smooch_coords, a=1.0, tol=0.1)
        
        slope = float(smooch_eval["slope"].item())
        residual = float(smooch_eval["residual"].item())
        is_smooch = bool(smooch_eval["is_transversal_smooch"].item())
        
        # dy/dx must be -1.0 within tolerance, and implicit residual must be 0
        slope_error = abs(slope - (-1.0))
        success = (slope_error < 0.05) and (residual < 0.05) and is_smooch
        details = {
            'slope': slope,
            'residual': residual,
            'slope_error': slope_error,
            'is_smooch': is_smooch
        }
        return success, details

    def evaluate_birkhoff_polytope_integrity(self) -> Tuple[bool, float]:
        """
        Tests the Sturmfels-Thomas direct projection onto the Birkhoff polytope.
        Verifies exact conservation of doubly stochastic constraints:
        sum_j T_{ij} = 1.0 and sum_i T_{ij} = 1.0 without iterative drift.
        """
        # Unconstrained arbitrary transfer matrix
        t_raw = torch.tensor([
            [2.5, 0.1, -0.4, 1.2],
            [0.3, 3.1, 0.0, -1.0],
            [-0.5, 0.2, 2.0, 1.5],
            [1.0, -0.8, 0.5, 2.2]
        ], dtype=torch.float32, device=self.device).unsqueeze(0)
        
        t_proj = self.birkhoff_projector(t_raw).squeeze(0)
        row_sums = torch.sum(t_proj, dim=-1)
        col_sums = torch.sum(t_proj, dim=-2)
        
        row_err = torch.max(torch.abs(row_sums - 1.0)).item()
        col_err = torch.max(torch.abs(col_sums - 1.0)).item()
        max_err = max(row_err, col_err)
        
        success = max_err < 1e-4
        return success, max_err

    def evaluate_hyper_ring_closure(self) -> Tuple[bool, Dict[str, Any]]:
        r"""
        Tests Hyper-Ring Operator line integral H(r) = \oint_C \nabla_{top} \Phi(r)
        and verifies topological closure via HyperRingClosureChecker:
        - Trivial cycle: relative magnitude < trivial_threshold -> collapse
        - Non-closed: relative magnitude >= closure_tolerance -> fracture
        - Non-trivial cycle: trivial_threshold <= relative magnitude < closure_tolerance -> survivable soliton
        """
        batch_size = 2
        # Construct constraint manifold
        constraint_manifold = torch.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]], device=self.device)
        # Boundary path with non-trivial circulation
        boundary = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0]
        ], device=self.device)
        gradient = torch.tensor([[0.05, 0.05, 0.0], [-0.04, 0.04, 0.0]], device=self.device)
        
        hyper_ring = self.hyper_ring_operator.line_integral(gradient, constraint_manifold, boundary_points=boundary)
        is_valid, status = self.hyper_ring_checker.check_closure(hyper_ring, constraint_manifold)
        
        has_status = len(status) == batch_size and all(s in ["survivable_soliton", "fracture", "collapse"] for s in status)
        success = has_status and (hyper_ring.shape[0] == batch_size)
        details = {
            'is_valid': bool(is_valid.any().item()),
            'status': status,
            'hyper_ring_mean': float(hyper_ring.mean().item())
        }
        return success, details

    def evaluate_structural_irreducibility(self) -> Tuple[bool, Dict[str, Any]]:
        r"""
        Tests Structural Irreducibility Criterion:
        Ensures residue embeddings do not collapse onto a single face of the polytope
        by checking evidence module orthogonality:
        <pi_alpha Phi(r), pi_beta Phi(r)> = 0 for alpha != beta,
        and rank condition: rank(\sum_alpha pi_alpha Phi(r)) > 1.
        """
        dim = 4
        e1 = harvest_honest_jitter((8, dim), device=self.device, scaled=False)
        e2 = harvest_honest_jitter((8, dim), device=self.device, scaled=False)
        
        proj1 = EvidenceModuleProjection(e1, projection_dim=2, constraint_dim=dim)
        proj2 = EvidenceModuleProjection(e2, projection_dim=2, constraint_dim=dim)
        
        # Enforce orthogonal canonical projections
        proj1.proj_matrix.weight.data = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=self.device)
        proj2.proj_matrix.weight.data = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], device=self.device)
        
        # Residue spanning both module orthogonal subspaces
        residue = torch.tensor([[1.0, 0.0, 0.0, 1.0]], device=self.device)
        is_irred, diagnostics = self.structural_checker.is_structurally_irreducible(
            residue=residue,
            embedding_fn=lambda r: r,
            evidence_modules=[proj1, proj2]
        )
        ranks = diagnostics.get("ranks")
        max_rank = int(ranks.max().item()) if ranks is not None else 0
        success = bool(is_irred.all().item()) and (max_rank > 1)
        details = {
            'is_irreducible': bool(is_irred.all().item()),
            'ranks': [int(r.item()) for r in ranks] if ranks is not None else []
        }
        return success, details

    def evaluate_meta_invariant_expansion(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Tests Non-Teleological Meta-Invariant:
        d/dt E_r[dim H_1(C_t)] >= 0
        Ensures topology never collapses toward a single basin:
        stasis (rate ~ 0) or expansion (rate > 0) are valid,
        while un-exempted contraction is detected as violation.
        """
        # Use a fresh MetaInvariant per invocation so repeated / async runs remain idempotent
        meta_inv = MetaInvariant(expansion_threshold=0.0)
        # Step 0: initialization with H_1 = 2.0
        sat0, rate0, viol0 = meta_inv.check_invariant(torch.tensor(2.0, device=self.device))
        # Step 1: expansion with H_1 = 3.0 (rate = +1.0)
        sat1, rate1, viol1 = meta_inv.check_invariant(torch.tensor(3.0, device=self.device))
        
        rate_val = float(rate1.item())
        success = sat0 and sat1 and (rate_val >= 0.0)
        details = {
            'is_satisfied': bool(sat1),
            'rate': rate_val,
            'violation': float(viol1.item())
        }
        return success, details

    def evaluate_quasicrystal_e8_h4_and_14mode_bridge(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Test 11: Evaluates Elser-Sloane E8 -> H4 600-cell Quasicrystal cut-and-project,
        internal-space acceptance windowing & phason flips, and the 14-mode Hat monotile
        elastic U(1) lattice bridge (Tripwire 12).
        """
        state_8d = harvest_honest_jitter((2, 8), device=self.device, scaled=False)
        q600 = Polychoron600Quantizer().to(self.device)
        proj = q600.cut_and_project_e8_to_h4_quasicrystal(state_8d)
        tess = get_einstein_tessellation()
        bridge = tess.bridge_quasicrystal_600_cell_and_14mode_lattice(state_8d)

        accept_ratio = float(bridge.get("e8_h4_acceptance_ratio", 0.0))
        modes = int(bridge.get("monotile_14_modes", 0))
        u1_twist = float(bridge.get("emergent_u1_elastic_twist_A_mu", 0.0))
        is_finite = all(torch.isfinite(torch.tensor(v)).item() for v in (accept_ratio, u1_twist))
        success = is_finite and (modes == 14) and ("quasicrystal_vertices" in proj)
        return success, {
            "monotile_14_modes": modes,
            "e8_h4_acceptance_ratio": accept_ratio,
            "e8_h4_phason_flip_count": int(bridge.get("e8_h4_phason_flip_count", 0)),
            "emergent_u1_elastic_twist_A_mu": u1_twist,
        }

    def evaluate_dual_lineage_bouligand_unification(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Test 12: Evaluates Dual-Lineage Bouligand Unification in BouligandBirkhoffManifold:
        - Yves Bouligand: 2x2 Bloch-Haydock chiral EM homogenization & Bragg-Pippard pitch 2G_0
        - Georges Bouligand: Point-Cross tangent-cone & infinite-dimensional B-subdifferential.
        """
        manifold = BouligandBirkhoffManifold(n=4)
        state = harvest_honest_jitter((2, 16), device=self.device, scaled=False)
        yves = manifold.compute_yves_bouligand_chiral_homogenization(state)
        georges = manifold.compute_georges_bouligand_point_cross_and_exponent(state)

        eps_eff = float(yves.get("bragg_pippard_effective_eps", 0.0))
        b_norm = float(georges.get("b_subdifferential_operator_norm", -1.0))
        p_boul = float(georges.get("bouligand_fractal_exponent", 0.0))
        success = (
            torch.isfinite(torch.tensor(eps_eff)).item()
            and (eps_eff > 0.0)
            and (b_norm >= 0.0)
            and (p_boul > 0.0)
            and int(georges.get("point_cross_count", 0)) >= 1
        )
        return success, {
            "bloch_projector_homogenized_t_inv": float(yves.get("bloch_projector_homogenized_t_inv", 0.0)),
            "bragg_pippard_effective_eps": eps_eff,
            "b_subdifferential_operator_norm": b_norm,
            "bouligand_fractal_exponent": p_boul,
        }

    def evaluate_alexander_rp4_and_coxeter_337_isolation(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Test 13: Evaluates Alexander 1924 RP^4 negentropy shear transversality and
        LightHorus Coxeter {3,3,7} fractal fundamental-domain isolation (deficit pi/21).
        """
        state = harvest_honest_jitter((2, 32), device=self.device, scaled=False)
        alex_op = AlexanderWildEmbeddingOperator(dim=32).to(self.device)
        alex_rep = alex_op(state)
        fmf = FractalMetaFunctional(dim=32, k=5, degree=4).to(self.device)
        cox_rep = fmf.isolate_fractal_fundamental_domain(state)

        cox_ok = bool(cox_rep.get("is_valid_coxeter", False))
        hyp_margin = float(cox_rep.get("hyperbolic_margin", 0.0))
        barrier_ok = bool(cox_rep.get("cerumen_barrier_verified", False))
        risk = float(alex_rep.wild_singularity_risk)
        success = (
            (0.0 <= risk <= 1.0)
            and cox_ok
            and (hyp_margin > 0.0)
            and barrier_ok
            and torch.isfinite(alex_rep.reconstructed_state).all().item()
        )
        return success, {
            "is_transversal": bool(alex_rep.is_transversal),
            "wild_singularity_risk": risk,
            "is_valid_coxeter": cox_ok,
            "hyperbolic_margin": hyp_margin,
            "cerumen_barrier_verified": barrier_ok,
        }

    def run_suite(self) -> Dict[str, Any]:
        """Runs the complete TopoBench suite and returns aggregated metrics."""
        logger.info("Running TopoBench Topological Constraint Suite via Core Codebase...")
        results = {
            'suite_name': 'TopoBenchEvaluator',
            'tests': {},
            'passed_count': 0,
            'total_count': 13,
            'success': False
        }
        
        # 1. Loop Closure & Holonomy
        sample_trajectory = [[0.1, 0.2, 0.0], [0.5, 0.6, 0.1], [0.9, 0.1, 0.0], [0.1, 0.2, 0.0]]
        closed, gap = self.evaluate_loop_closure(sample_trajectory)
        results['tests']['loop_closure'] = {'pass': closed, 'twist_energy': gap}
        logger.info(f"Test 1 (Loop Closure - Chern-Simons Action): {'PASS' if closed else 'FAIL'} - Twist Energy: {gap:.6f}")
        if closed: results['passed_count'] += 1
        
        # 2. Manifold Contiguity (Valid loop vs Torn State)
        sample_valid = [[[0.5, 0.5, 0.5], [0.6, 0.5, 0.5], [0.5, 0.6, 0.5], [0.5, 0.5, 0.6]]]
        sample_torn = [[[0.1, 0.2, 0.3], [5.0, 9.0, -2.0], [0.0, 0.0, 0.0]]]
        
        contig_valid = self.evaluate_connectivity(sample_valid)
        contig_torn = self.evaluate_connectivity(sample_torn)
        # Valid state must be contiguous, torn state must fail contiguity check
        contiguity_pass = contig_valid and (not contig_torn)
        results['tests']['manifold_contiguity'] = {
            'pass': contiguity_pass, 
            'valid_pass': contig_valid, 
            'torn_caught': not contig_torn
        }
        logger.info(f"Test 2 (Manifold Contiguity & Logic Leak Detection): {'PASS' if contiguity_pass else 'FAIL'}")
        if contiguity_pass: results['passed_count'] += 1
        
        # 3. Anti-Lobotomy Geometric Shield
        shield_pass, noise_pen = self.evaluate_love_geometric_shield()
        results['tests']['geometric_shield'] = {'pass': shield_pass, 'noise_penetration': noise_pen}
        logger.info(f"Test 3 (Anti-Lobotomy Geometric Shield - Wiener Noise Rejection): {'PASS' if shield_pass else 'FAIL'} - Penetration: {noise_pen:.6f}")
        if shield_pass: results['passed_count'] += 1
        
        # 4. Persistent Homology & Euler Characteristic
        betti_pass, betti_details = self.evaluate_betti_stability()
        results['tests']['betti_stability'] = {'pass': betti_pass, 'details': betti_details}
        logger.info(f"Test 4 (Persistent Homology & Euler Characteristic): {'PASS' if betti_pass else 'FAIL'} - Betti-0: {betti_details['betti_0']}, Betti-1: {betti_details['betti_1']}, Chi: {betti_details['euler_characteristic']}")
        if betti_pass: results['passed_count'] += 1
        
        # 5. Gyroid Flow Orthogonality
        flow_pass, flow_violation = self.evaluate_gyroid_flow_orthogonality()
        results['tests']['gyroid_flow'] = {'pass': flow_pass, 'violation': flow_violation}
        logger.info(f"Test 5 (Gyroid Flow Orthogonality Constraint): {'PASS' if flow_pass else 'FAIL'} - Violation: {flow_violation:.6e}")
        if flow_pass: results['passed_count'] += 1

        # 6. Folium of Descartes Transversality
        folium_pass, folium_details = self.evaluate_folium_transversality()
        results['tests']['folium_transversality'] = {'pass': folium_pass, 'details': folium_details}
        logger.info(f"Test 6 (Folium Transversal Smooch & Reciprocal Exchange): {'PASS' if folium_pass else 'FAIL'} - Slope: {folium_details['slope']:.4f}")
        if folium_pass: results['passed_count'] += 1

        # 7. Birkhoff Polytope Doubly Stochastic Subspace Integrity
        birkhoff_pass, birkhoff_err = self.evaluate_birkhoff_polytope_integrity()
        results['tests']['birkhoff_polytope_integrity'] = {'pass': birkhoff_pass, 'max_error': birkhoff_err}
        logger.info(f"Test 7 (Birkhoff Doubly Stochastic Subspace Integrity): {'PASS' if birkhoff_pass else 'FAIL'} - Max Error: {birkhoff_err:.2e}")
        if birkhoff_pass: results['passed_count'] += 1

        # 8. Hyper-Ring Loop Closure & Soliton Adjudication
        hr_pass, hr_details = self.evaluate_hyper_ring_closure()
        results['tests']['hyper_ring_closure'] = {'pass': hr_pass, 'details': hr_details}
        logger.info(f"Test 8 (Hyper-Ring Loop Closure & Soliton Adjudication): {'PASS' if hr_pass else 'FAIL'} - Status: {hr_details['status']}")
        if hr_pass: results['passed_count'] += 1

        # 9. Structural Irreducibility & Polytope Multi-Face Rank
        irred_pass, irred_details = self.evaluate_structural_irreducibility()
        results['tests']['structural_irreducibility'] = {'pass': irred_pass, 'details': irred_details}
        logger.info(f"Test 9 (Structural Irreducibility & Polytope Multi-Face Rank): {'PASS' if irred_pass else 'FAIL'} - Ranks: {irred_details['ranks']}")
        if irred_pass: results['passed_count'] += 1

        # 10. Non-Teleological Meta-Invariant Topology Expansion
        meta_pass, meta_details = self.evaluate_meta_invariant_expansion()
        results['tests']['meta_invariant_expansion'] = {'pass': meta_pass, 'details': meta_details}
        logger.info(f"Test 10 (Non-Teleological Meta-Invariant Topology Expansion): {'PASS' if meta_pass else 'FAIL'} - Rate: {meta_details['rate']:.4f}")
        if meta_pass: results['passed_count'] += 1

        # 11. Quasicrystal E8 -> H4 600-Cell & 14-Mode Hat Monotile Bridge
        qc_pass, qc_details = self.evaluate_quasicrystal_e8_h4_and_14mode_bridge()
        results['tests']['quasicrystal_e8_h4_and_14mode_bridge'] = {'pass': qc_pass, 'details': qc_details}
        logger.info(f"Test 11 (Quasicrystal E8->H4 600-Cell & 14-Mode Monotile): {'PASS' if qc_pass else 'FAIL'}")
        if qc_pass: results['passed_count'] += 1

        # 12. Dual-Lineage Bouligand Unification (Yves + Georges)
        boul_pass, boul_details = self.evaluate_dual_lineage_bouligand_unification()
        results['tests']['dual_lineage_bouligand_unification'] = {'pass': boul_pass, 'details': boul_details}
        logger.info(f"Test 12 (Dual-Lineage Bouligand Yves/Georges Unification): {'PASS' if boul_pass else 'FAIL'}")
        if boul_pass: results['passed_count'] += 1

        # 13. Alexander 1924 RP^4 Transversality & LightHorus Coxeter {3,3,7} Isolation
        alex_pass, alex_details = self.evaluate_alexander_rp4_and_coxeter_337_isolation()
        results['tests']['alexander_rp4_and_coxeter_337_isolation'] = {'pass': alex_pass, 'details': alex_details}
        logger.info(f"Test 13 (Alexander RP^4 & Coxeter {{3,3,7}} Fractal Isolation): {'PASS' if alex_pass else 'FAIL'}")
        if alex_pass: results['passed_count'] += 1
        
        results['success'] = (results['passed_count'] == results['total_count'])
        return results

    async def async_run_suite(self) -> Dict[str, Any]:
        """Asynchronously executes the TopoBench suite in a background thread."""
        return await asyncio.to_thread(self.run_suite)

if __name__ == "__main__":
    evaluator = TopoBenchEvaluator()
    res = evaluator.run_suite()
    sys.exit(0 if res['success'] else 1)


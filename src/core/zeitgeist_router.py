"""
ZeitgeistRouter: CRT Polytope Switching for Multi-Zeitgeist Reasoning.

Implements Phase 18 of the Gyroidic Sparse Covariance Flux Reasoner roadmap.

Formal basis:
    The true system state is the stratified quadruple:
        S_t = (x_t, alpha_t, l_t, u_t)

    where alpha_t  Z = _{i=1}^m Z_{p_i} is the CRT index (Zeitgeist):
    which meaning system / polytope the state currently inhabits.

    The Chinese Remainder Theorem guarantees that any configuration of
    m independent modular residues (r_1, ..., r_m) maps bijectively to a
    unique alpha in Z / MZ, where M =  p_i.  This means multiple
    culturally non-commensurable meaning systems can coexist without
    forced scalar reconciliation.

Three modes of learning movement (from ai project report_2-2-2026.txt II-VI):
    1. interior    intra-polytope traversal          (scalar metrics allowed)
    2. grazing     n_i, x  c_i facet tension     (no scalar, pure pressure)
    3. switching   P_  P_ non-commutative switch  (order of application matters)

The exterior case (x_t  P) emits an 'undefined' state  not a numeric error
but a topological impossibility (NaN as correct refusal to emit).

Design decisions:
    - Facet normals and thresholds are learnable (the system can discover its
      own cultural boundaries rather than having them hardcoded).
    - Switch deltas are soft (sigmoid-gated) to allow gradient flow.
    - NonCommutativityCurvature is used to verify property 3 holds at runtime.
    - GluingOperator integration: on mode 'switching', the orientation is
      reversed through the Klein-bottle gluing axis (non-commutative structure).
    - ManifoldClock integration: dt is passed to the zeitgeist diagnostics so
      the caller can modulate time-step based on the current mode.
    - BoundaryState (from MetaPolytopeMatrioshka) feeds directly into the
      exterior NaN guard.

References:
    - ai project report_2-2-2026.txt III-VI
    - BIOMIMETIC_SYNTHESIS_REPORT.md 4.4
    - SYSTEM_ARCHITECTURE.md 9.4-9.5
    - src/core/meta_polytope_matrioshka.py (BoundaryState)
    - src/core/noncommutativity_curvature.py (NonCommutativityCurvature)
    - src/core/manifold_time.py (ManifoldClock  breathing time modulation)

Author: Phase 18 implementation 2026-02-22
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.core.honest_jitter import harvest_honest_jitter, fractal_pad
from src.core.primitive_ops import stochastic_round
from src.topology.betti_router import BettiRouter


# ---------------------------------------------------------------------------
# ZeitgeistState   Persistent CRT index for the running session
# ---------------------------------------------------------------------------

@dataclass
class ZeitgeistState:
    """
    Persistent CRT Zeitgeist index for the DiegeticPhysicsEngine.

    Represents _t  Z = _{i=1}^m Z_{p_i}.

    Fields:
        alpha   : Tuple of residues (r_1, ..., r_m) where r_i  {0, ..., p_i-1}.
                  Together they identify the active meaning polytope P_ uniquely.
        level   : Matrioshka shell depth _t (which nested shell is active).
        moduli  : The coprime primes (p_1, ..., p_m)  invariant across the session.
        boundary: Last BoundaryState from the Matrioshka loop, if any.
        mode    : Current classification: 'interior', 'grazing', 'switching', 'undefined'.
        step    : Monotonic counter  how many times the state has been updated.
        braid_word : List of generators [sigma_1, ..., sigma_n] in the group B_n.
        cs_phase: Accumulated Chern-Simons phase (topological shift).
    """
    alpha_tensor : torch.Tensor  # Symmetric Tensor [M, M] representing the Hybrid CRT index
    level   : int
    moduli  : Tuple[int, ...]
    boundary: Optional[object] = None          # BoundaryState; type-erased to avoid circular import
    mode    : str = 'interior'
    step    : int = 0
    braid_word: List[int] = field(default_factory=list)
    cs_phase: float = 0.0

    def __post_init__(self):
        """Handle backwards compatibility and tensor initialization."""
        # Check if we were loaded from a legacy state that had 'alpha' as a list/tuple
        # but is missing 'alpha_tensor'.
        if not hasattr(self, 'alpha_tensor') or self.alpha_tensor is None:
            # Look for legacy 'alpha' in __dict__ to avoid property conflict
            legacy_alpha = self.__dict__.get('alpha')
            if legacy_alpha is not None:
                M = len(self.moduli)
                residues = torch.tensor(legacy_alpha, dtype=torch.float32)
                r_col = residues.unsqueeze(1)
                r_row = residues.unsqueeze(0)
                self.alpha_tensor = 0.5 * (r_col + r_row)
                self.alpha_tensor.view(-1)[::M + 1] = residues
            else:
                # Default to zero residues if nothing found
                M = len(self.moduli)
                self.alpha_tensor = torch.zeros((M, M))
        
        # Ensure alpha_tensor is a tensor (in case it was passed as a list to the constructor)
        if isinstance(self.alpha_tensor, (list, tuple)):
            residues = torch.tensor(self.alpha_tensor, dtype=torch.float32)
            M = len(self.moduli)
            r_col = residues.unsqueeze(1)
            r_row = residues.unsqueeze(0)
            self.alpha_tensor = 0.5 * (r_col + r_row)
            self.alpha_tensor.view(-1)[::M + 1] = residues

    @property
    def alpha(self) -> List[int]:
        """
        Return the diagonal residues (r_1, ..., r_m) from the Symmetric Tensor.
        This provides backward compatibility for legacy diagnostics.
        """
        return torch.diagonal(self.alpha_tensor).long().tolist()

    # ------------------------------------------------------------------ #
    # CRT integer representation of the current alpha                     #
    # ------------------------------------------------------------------ #
    @property
    def crt_index(self) -> int:
        """
        Reconstruct the unique integer index   [0, M) from the diagonal of the 
        Symmetric Tensor alpha_tensor via CRT.
        """
        moduli = self.moduli
        # Diagonal contains the residues r_i
        residues = torch.diagonal(self.alpha_tensor).long().tolist()
        
        M_total = 1
        for p in moduli:
            M_total *= p

        result = 0
        for r_i, p_i in zip(residues, moduli):
            M_i = M_total // p_i
            y_i = pow(int(M_i), int(p_i) - 2, int(p_i))
            result += int(r_i) * int(M_i) * y_i
        return result % M_total

    @property
    def is_undefined(self) -> bool:
        """True when the state has been driven outside all known polytopes."""
        return self.mode == 'undefined'

    # ------------------------------------------------------------------ #
    # Factories                                                            #
    # ------------------------------------------------------------------ #
    @classmethod
    def initial(cls, moduli: Tuple[int, ...]) -> 'ZeitgeistState':
        """
        Create a zero-residue initial state with a zero symmetric tensor.
        """
        M = len(moduli)
        return cls(
            alpha_tensor=torch.zeros((M, M), dtype=torch.float32),
            level=0,
            moduli=moduli,
            boundary=None,
            mode='interior',
            step=0,
            braid_word=[],
            cs_phase=0.0
        )

    def switched(
        self,
        new_alpha_tensor: torch.Tensor,
        new_level: int,
        mode: str,
        boundary: Optional[object] = None,
        new_braid_word: Optional[List[int]] = None,
        new_cs_phase: Optional[float] = None,
    ) -> 'ZeitgeistState':
        """Return a new ZeitgeistState with updated alpha_tensor, preserving moduli."""
        return ZeitgeistState(
            alpha_tensor=new_alpha_tensor,
            level=new_level,
            moduli=self.moduli,
            boundary=boundary,
            mode=mode,
            step=self.step + 1,
            braid_word=new_braid_word if new_braid_word is not None else self.braid_word,
            cs_phase=new_cs_phase if new_cs_phase is not None else self.cs_phase,
        )

    def to_dict(self) -> Dict:
        """Serialise for embedding into the process_input metrics payload."""
        d = {
            'alpha_tensor_sum': float(self.alpha_tensor.sum().item()),
            'crt_index': self.crt_index,
            'level': self.level,
            'mode': self.mode,
            'step': self.step,
            'is_undefined': self.is_undefined,
            'braid_word': self.braid_word,
            'cs_phase': self.cs_phase,
            'word_length': len(self.braid_word)
        }
        if self.boundary is not None and hasattr(self.boundary, 'to_dict'):
            d['boundary'] = self.boundary.to_dict()
        return d


# ---------------------------------------------------------------------------
# ZeitgeistRouter   The CRT switching engine
# ---------------------------------------------------------------------------

class BraidGroupMatrices(nn.Module):
    """
    Representation of the Braid Group B_n via Burkov expansion.
    Generates non-Abelian matrices for each sigma_i generator.
    """
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        # Burkov expansion parameter q (t in some literature)
        # We use a stable unit value for deterministic reasoning
        self.q = 1.0 

    def get_generator_matrix(self, i: int, sign: int = 1) -> torch.Tensor:
        """
        Returns the (n x n) matrix for generator sigma_i (1 <= i < n).
        """
        mat = torch.eye(self.n)
        if not (1 <= i < self.n):
            return mat
            
        idx = i - 1
        if sign > 0:
            # Burkov generator sigma_i
            mat[idx, idx] = 1 - self.q
            mat[idx, idx+1] = self.q
            mat[idx+1, idx] = 1
            mat[idx+1, idx+1] = 0
        else:
            # Inverse generator sigma_i^-1
            mat[idx, idx] = 0
            mat[idx, idx+1] = 1
            mat[idx+1, idx] = 1/self.q
            mat[idx+1, idx+1] = 1 - 1/self.q
            
        return mat

    def compute_word_matrix(self, word: List[int]) -> torch.Tensor:
        """
        Compute the final non-Abelian matrix for a braid word.
        """
        res = torch.eye(self.n)
        for gen in word:
            sign = 1 if gen > 0 else -1
            res = torch.matmul(res, self.get_generator_matrix(abs(gen), sign))
        return res

class ZeitgeistRouter(nn.Module):
    """
    CRT Polytope Switching Engine for multi-zeitgeist reasoning.

    Implements the three-mode dispatch from ai project report II:

        if x_t  int(P^()):
            mode = 'interior'          # Stay  scalar metrics OK
        elif x_t  P^():
            mode = 'grazing'           # Tension  no scalar
            P_  P_  (non-commutative switch if pressure is high)
        elif x_t  P:
            mode = 'undefined'         # Topological refusal  NaN guard

    The key invariant enforced by this module:
        route(x, route(y, s0))  route(y, route(x, s0))  for distinct x, y
    i.e. polytope switching is NON-COMMUTATIVE  the order of meaning-system
    traversal changes where you end up.

    Parameters:
        dim    : State embedding dimension.
        moduli : Coprime primes (p_1, ..., p_m)  same as MetaPolytopeMatrioshka.
        grazing_eps : Half-bandwidth of the facet grazing zone.
        critical_boundary_threshold : BoundaryState.is_critical() threshold.
        use_noncommutativity_check  : If True, track curvature for diagnostics.

    Learned parameters:
        facet_normals      : [M, dim]   one outward normal per modulus
        facet_thresholds   : [M]        one scalar threshold c_i per modulus
        switch_gate        : Linear(dim  M)  switching pressure network
    """

    def __init__(
        self,
        dim: int,
        moduli: Optional[Tuple[int, ...]] = None,
        grazing_eps: float = 0.05,
        critical_boundary_threshold: float = 0.5,
        use_noncommutativity_check: bool = True,
    ):
        super().__init__()

        if moduli is None:
            try:
                from src.core.invariants import get_prime_ladder
                moduli = tuple(int(p.item()) for p in get_prime_ladder(8))
            except Exception:
                moduli = (2, 3, 5, 7, 11, 13, 17, 19)

        self.dim = dim
        self.moduli = tuple(int(p) for p in moduli)
        self.M = len(self.moduli)
        self.grazing_eps = grazing_eps
        self.critical_boundary_threshold = critical_boundary_threshold
        self.use_noncommutativity_check = use_noncommutativity_check

        #  Learnable facet geometry  #
        # One normal per modulus.  Initialise close to orthonormal basis
        # to ensure initial diversity of meaning-system directions.
        self.facet_normals = nn.Parameter(self._init_normals(self.M, dim))

        # One threshold per modulus.  Initialise near zero so the grazing
        # zone initially covers a small hypersphere shell.
        self.facet_thresholds = nn.Parameter(torch.zeros(self.M))
        try:
            from src.topology.einstein_monotile import get_einstein_tessellation
            self.einstein_tessellation = get_einstein_tessellation()
        except ImportError:
            self.einstein_tessellation = None
        self.iteration_count = 0

        #  Switching pressure gate  #
        # Projects state  per-modulus switching pressure  (0,1).
        # The gate output _i is used to compute _i.
        self.switch_gate = nn.Linear(dim, self.M, bias=True)

        # Initialise gate weights small  zero initial switching pressure.
        nn.init.xavier_uniform_(self.switch_gate.weight, gain=0.1)
        nn.init.zeros_(self.switch_gate.bias)

        #  NonCommutativity Curvature (optional diagnostics)  #
        if use_noncommutativity_check:
            try:
                from src.core.noncommutativity_curvature import NonCommutativityCurvature
                self._nc_curvature = NonCommutativityCurvature(dim=dim)
            except Exception:
                self._nc_curvature = None
        else:
            self._nc_curvature = None

        #  ManifoldClock (breathing time  orphaned module wiring)  #
        try:
            from src.core.manifold_time import ManifoldClock
            self._clock = ManifoldClock(dt_base=1.0)
        except Exception:
            self._clock = None

        #  ValenceFunctional (orphaned module wiring)  #
        try:
            from src.core.valence_drive import ValenceFunctional
            self._valence = ValenceFunctional()
        except Exception:
            self._valence = None

        #  Archetypal Synthesis Engine (Phase 2 & TADC Lore)  #
        try:
            from src.core.archetype_engines import ArchetypalSynthesisEngine
            self._archetype = ArchetypalSynthesisEngine(state_dim=dim)
        except Exception:
            self._archetype = None

        #  Nostalgic Leak Buffer (Mathematical Digimon)  #
        # Persistent buffer tracking historical non-commutative illusions
        self.register_buffer('digimon_buffer', torch.zeros(self.M, self.M))

        #  Unicorn Synthesis Upgrade: Exact Algebraic Geometry  #
        from .numerical_d_module import NumericalDModuleManager, RationalSnappingLayer
        self.d_module_manager = NumericalDModuleManager(state_dim=self.M, num_functionals=self.M)
        self.snapper = RationalSnappingLayer()
        self.braid_matrices = BraidGroupMatrices(n=self.M)

        self.register_buffer('gravity_well_bias', torch.zeros(self.M))

        #  Betti-Aware Routing  #
        self.betti_router = BettiRouter(feature_dim=dim, num_sectors=self.M)
        
        #  Gyroid Covariance Estimator for Curvature Tracking  #
        from src.topology.gyroid_covariance import GyroidCovarianceEstimator
        self.gyroid_cov = GyroidCovarianceEstimator(dim=dim, sample_size=16)
        
        self.fossil_landmarks = {}
        self._last_diag = {}

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle shape mismatches for Zeitgeist buffers via fractal alignment."""
        for name in ['facet_normals', 'facet_thresholds', 'digimon_buffer', 'gravity_well_bias']:
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                target_param = getattr(self, name, None)
                if target_param is not None and val.shape != target_param.shape:
                    print(f" [ADAPTIVE] Aligning {name}: {val.shape} -> {target_param.shape}")
                    new_val = val
                    for i in range(len(target_param.shape)):
                        if i < len(new_val.shape) and new_val.shape[i] != target_param.shape[i]:
                            # Transpose dimension to last, pad, transpose back
                            if i != len(target_param.shape) - 1:
                                dims = list(range(len(target_param.shape)))
                                dims[i], dims[-1] = dims[-1], dims[i]
                                new_val = new_val.permute(*dims)
                                new_val = fractal_pad(new_val, target_param.shape[i])
                                new_val = new_val.permute(*dims)
                            else:
                                new_val = fractal_pad(new_val, target_param.shape[i])
                    state_dict[key] = new_val
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    # ------------------------------------------------------------------ #
    # Initialization helpers                                               #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _init_normals(M: int, dim: int) -> torch.Tensor:
        """
        Initialise facet normals close to a random semi-orthogonal frame.
        Uses Gram-Schmidt to ensure initial co-primality / transversality.
        """
        if M >= dim:
            # More moduli than dimensions: random unit vectors
            # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
            raw = harvest_honest_jitter((M, dim), scaled=True)
            norms = raw.norm(dim=1, keepdim=True).clamp(min=1e-8)
            return raw / norms
        # Gram-Schmidt on M random vectors in R^dim
        vecs = []
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        raw = harvest_honest_jitter((M, dim), scaled=True)
        for i in range(M):
            v = raw[i]
            for u in vecs:
                v = v - (v @ u) * u
            nv = v.norm().clamp(min=1e-8)
            vecs.append(v / nv)
        return torch.stack(vecs)

    # ------------------------------------------------------------------ #
    # Facet geometry utilities                                             #
    # ------------------------------------------------------------------ #
    def _apply_log_polar_projection(self, x: torch.Tensor) -> torch.Tensor:
        """
        Phase 6 Hybrid 4D Space Carving:
        Transforms multiplicative zooming (Matrioshka depth scaling) into 
        additive shifting via log-spherical projection.
        x_lp = (x / ||x||) * log(||x|| + 1.0)
        """
        r = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        theta = x / r
        # Logarithmic radial compression protects the switch_gate from singularities
        return theta * torch.log(r + 1.0)

    def _facet_projections(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Compute n_i, x for i = 1..M.

        Args:
            x_norm: [batch, dim] L2-normalised state.
        Returns:
            g: [batch, M]
        """
        n_norm = F.normalize(self.facet_normals, dim=-1)   # [M, dim]
        return x_norm @ n_norm.T                            # [batch, M]

    def _grazing_mask(self, g: torch.Tensor, iteration: Optional[int] = None) -> torch.Tensor:
        """
        Return boolean mask [batch, M] where dimension i is in the grazing zone.

        Grazing zone:  |n_i, x - c_i| < grazing_eps
        Modulated by the Einstein Monotile aperiodic phase sequence to guarantee
        that facet grazing transitions never fall into repeating 2-cycle or limit-cycle deadlocks.
        """
        iter_val = iteration if iteration is not None else getattr(self, 'iteration_count', 0)
        if hasattr(self, 'einstein_tessellation') and self.einstein_tessellation is not None:
            modulated_c = self.einstein_tessellation.modulate_grazing_thresholds(
                self.facet_thresholds,
                iteration=iter_val,
                eps=self.grazing_eps * 0.25
            )
            return (g - modulated_c).abs() < self.grazing_eps
        return (g - self.facet_thresholds).abs() < self.grazing_eps

    # ------------------------------------------------------------------ #
    # Braid Automaton Functions (Group B_n)                              #
    # ------------------------------------------------------------------ #
    def apply_generator(self, word: List[int], i: int, sign: int = 1) -> List[int]:
        """
        Append generator sigma_i (sign=1) or its inverse (sign=-1) and reduce.
        i is 1-indexed generator index in {1, ..., M-1}.
        """
        # Ensure i is within B_M bounds
        if not (1 <= i < self.M):
            return word
            
        new_word = word + [sign * i]
        return self.braid_reduce(new_word)

    def braid_reduce(self, word: List[int]) -> List[int]:
        """
        Perform greedy reduction of a braid word using B_n relations.
        1. Inverse Law: sigma_i * sigma_i^-1 = e
        2. Far Commutativity: sigma_i * sigma_j = sigma_j * sigma_i if |i-j| > 1
        3. Braid Relation: sigma_i * sigma_{i+1} * sigma_i = sigma_{i+1} * sigma_i * sigma_{i+1}
        """
        reduced = True
        current = list(word)
        
        # Limit iterations to prevent infinite loops in non-terminating word games
        for _ in range(100):
            reduced = True
            i = 0
            while i < len(current):
                # 1. Inverse Law
                if i < len(current) - 1 and current[i] == -current[i+1]:
                    current.pop(i)
                    current.pop(i)
                    reduced = False
                    continue
                
                # 2. Far Commutativity (reordering for canonical form)
                if i < len(current) - 1:
                    a, b = abs(current[i]), abs(current[i+1])
                    if abs(a - b) > 1 and a > b:
                        current[i], current[i+1] = current[i+1], current[i]
                        reduced = False
                
                # 3. Braid Relation (B3-like triple swap)
                if i < len(current) - 2:
                    a_br, b_br, c_br = current[i], current[i+1], current[i+2]
                    # Check for sigma_i * sigma_{i+1} * sigma_i
                    if a_br == c_br and abs(a_br - b_br) == 1 and a_br != 0:
                        # To avoid infinite oscillation, we only swap in one direction (canonical ordering)
                        if abs(a_br) > abs(b_br):
                             print(f" [BRAID] [SUTURE] Braid Relation Detected: sigma{a_br}sigma{b_br}sigma{a_br} -> sigma{b_br}sigma{a_br}sigma{b_br} (Type-II Reidemeister Trace)")
                             current[i], current[i+1], current[i+2] = b_br, a_br, b_br
                             reduced = False
                i += 1
            
            if reduced:
                break
                
        return current

    def temporal_inverse_kinematics(
        self,
        state: ZeitgeistState,
        x: torch.Tensor,
        spatial_metric: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Modulates state steering based on non-Abelian Braid word and Chern-Simons phase.
        Enforces path-dependent geometry on the manifold transition.
        """
        # Calculate steering force from Braid Word length
        word_pressure = len(state.braid_word) / (self.M * 2.0 + 1e-8)
        
        f_void = getattr(self, '_current_f_void', 0.0)
        if spatial_metric is not None and isinstance(spatial_metric, torch.Tensor):
            g_diag = torch.diagonal(spatial_metric) if spatial_metric.dim() >= 2 else spatial_metric
            rent_curvature = (torch.norm(g_diag) - 2.0).clamp(min=0.0)
            f_void = max(f_void, float(torch.tanh(rent_curvature * 0.5).item()))
        
        # Chern-Simons Phase rotation + geodesic deflection when approaching high-rent boundary
        phase = state.cs_phase + f_void * (math.pi * 0.5)
        rotation = torch.tensor([
            [math.cos(phase), -math.sin(phase)],
            [math.sin(phase), math.cos(phase)]
        ], device=x.device)
        
        # Apply non-Abelian IK steering
        # We only apply rotation to the first two dimensions as a 'compass' signal
        if x.shape[-1] >= 2:
            x_steer = x.clone()
            x_steer[..., :2] = torch.matmul(x[..., :2], rotation)
            
            # Apply word pressure and void friction as damping factor
            damping = 1.0 - 0.2 * torch.tanh(torch.tensor(word_pressure + f_void))
            return x_steer * damping
            
        return x

    def chern_simons_increment(self, generator: int) -> float:
        """Calculate Chern-Simons phase shift based on the generator index."""
        # Anchored to the Prime Resonance Ladder: phase depends on generator 'energy'
        return (abs(generator) * math.pi) / self.M

    def compute_affordance_dwell_gibbs_routing(
        self,
        g: torch.Tensor,
        grazing_pressure: float,
        pas_h: float = 0.5,
        temperature: float = 1.0,
        beta_reward: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Affordance-Reset Dwell-Time Gibbs Routing (Takahashi & El Hady, docs/2611.02220v1.pdf):
        Computes length-biased dwell-time Gibbs occupation probabilities
            p_beta(a) = [m(a) * lambda(a) * exp(beta * Psi(a))] / Z_beta,  m(a) = tau_0 * exp(-E(a)/T)
        and the exact first-order coexistence phase transition threshold
            beta^* = [ln(m_1 / m_2) + ln(lambda_1 / lambda_2)] / (Psi_2 - Psi_1)
        both across the 3 polytope modes ('interior', 'grazing', 'switching') and across
        the M CRT facets (providing non-terminating trust_scalars for ModularAttention).
        """
        from src.core.invariants import compute_affordance_reset_gibbs_occupation

        gp = float(max(0.0, min(2.0, grazing_pressure)))
        pas_clamped = float(max(0.05, min(1.0, pas_h)))
        f_void = float(getattr(self, '_current_f_void', 0.0))

        # 1. Mode-level Affordance-Reset Gibbs distribution: [interior, grazing, switching]
        # Deeper attractor well -> lower exit barrier E(a) = -J_bar^a -> longer dwell time m(a)
        mode_exit_barriers = [
            -pas_clamped * (1.0 - 0.5 * gp),              # interior SLERP well
            -(1.0 - abs(gp - 0.35)),                      # grazing LERP well
            -(gp + 0.5 * f_void),                         # switching braid well
        ]
        mode_proposals = [
            max(0.05, 1.0 - gp),
            max(0.05, 0.5 + 0.5 * (1.0 - abs(gp - 0.4))),
            max(0.05, gp),
        ]
        mode_rewards = [
            pas_clamped,
            0.5 * pas_clamped + 0.5 * gp,
            gp * (1.0 + 0.5 * (1.0 - pas_clamped)),
        ]
        mode_gibbs = compute_affordance_reset_gibbs_occupation(
            exit_barriers=mode_exit_barriers,
            proposal_weights=mode_proposals,
            reward_potentials=mode_rewards,
            temperature=max(0.1, float(temperature)),
            beta_reward=float(beta_reward),
        )

        # 2. Facet-level Affordance-Reset Gibbs distribution across M CRT channels
        g_mean = g.detach().float().abs().mean(dim=0).flatten() if g.dim() >= 2 else g.detach().float().abs().flatten()
        if g_mean.numel() < self.M:
            g_pad = torch.ones(self.M, dtype=torch.float32, device=g_mean.device) * 0.5
            g_pad[:g_mean.numel()] = g_mean
            g_mean = g_pad
        else:
            g_mean = g_mean[:self.M]

        thresh = self.facet_thresholds.detach().float().to(g_mean.device)[:self.M]
        facet_barriers = -(thresh - (g_mean - thresh).abs())
        facet_proposals = torch.clamp(g_mean + 0.1, min=1e-4)
        facet_rewards = torch.clamp(1.0 - (g_mean - thresh).abs(), min=0.05)

        facet_gibbs = compute_affordance_reset_gibbs_occupation(
            exit_barriers=facet_barriers,
            proposal_weights=facet_proposals,
            reward_potentials=facet_rewards,
            temperature=max(0.1, float(temperature)),
            beta_reward=float(beta_reward),
        )

        mode_names = ['interior', 'grazing', 'switching']
        dom_idx = int(mode_gibbs.get("dominant_index", 0))
        dominant_mode = mode_names[min(max(dom_idx, 0), 2)]

        return {
            "dominant_gibbs_mode": dominant_mode,
            "mode_occupation_probs": mode_gibbs["occupation_probs"],
            "mode_dwell_times": mode_gibbs["dwell_times"],
            "coexistence_beta_star": float(mode_gibbs["coexistence_beta_star"]),
            "partition_clock_z0": float(mode_gibbs["partition_clock_z0"]),
            "helmholtz_free_energy": float(mode_gibbs["helmholtz_free_energy"]),
            "facet_dwell_occupation_probs": facet_gibbs["occupation_probs"],
            "facet_dwell_times": facet_gibbs["dwell_times"],
            "facet_coexistence_beta_star": float(facet_gibbs["coexistence_beta_star"]),
        }

    # ------------------------------------------------------------------ #
    # Core CRT switch computation                                          #
    # ------------------------------------------------------------------ #
    def _compute_switch(
        self,
        x: torch.Tensor,
        state: ZeitgeistState,
        boundary=None,
        gibbs_routing: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, int, List[int], float]:
        """
        Compute new Symmetric Tensor CRT index M_ij.
        """
        x_mapped = self._apply_log_polar_projection(x)
        
        gate_out = torch.sigmoid(self.switch_gate(x_mapped))   # [batch, M]
        delta_soft = gate_out.mean(dim=0)                # [M]
        
        # Apply Betti-Aware Bias
        betti_bias = self.betti_router(x).mean(dim=0)  # [M]
        delta_soft = delta_soft + 0.4 * betti_bias

        # Apply length-biased facet dwell-time Gibbs occupation modulation (docs/2611.02220v1.pdf)
        switch_threshold = 0.5
        if gibbs_routing is not None:
            facet_probs = gibbs_routing.get("facet_dwell_occupation_probs", [])
            if len(facet_probs) == self.M:
                fp_tensor = torch.tensor(facet_probs, dtype=delta_soft.dtype, device=delta_soft.device)
                delta_soft = delta_soft * (0.7 + 0.3 * fp_tensor * float(self.M))
            beta_star = float(gibbs_routing.get("coexistence_beta_star", 0.0))
            # Modulate coexistence transition barrier around 0.5 using tanh(beta^*)
            switch_threshold = float(max(0.25, min(0.75, 0.5 + 0.15 * math.tanh(beta_star))))
        
        if boundary is not None and hasattr(boundary, 'stress_tensor') and boundary.stress_tensor is not None:
            stress_flat = boundary.stress_tensor.flatten()
            if stress_flat.size(0) >= self.M:
                stress_bias = torch.abs(stress_flat[:self.M])
            else:
                stress_bias = torch.zeros(self.M, device=delta_soft.device)
                stress_bias[:stress_flat.size(0)] = torch.abs(stress_flat)
            delta_soft = delta_soft + 0.5 * stress_bias / (torch.max(stress_bias) + 1e-8)

        new_word = list(state.braid_word)
        new_cs_phase = state.cs_phase
        
        for i in range(1, self.M):
            pressure = delta_soft[i-1]
            if pressure > switch_threshold:
                sign = 1 if i % 2 == 0 else -1
                new_word = self.apply_generator(new_word, i, sign=sign)
                new_cs_phase += self.chern_simons_increment(i * sign)

        if len(new_word) > self.M * 2:
            print(f" [ROUTER] [REFUSAL] Topological Refusal: Braid word length {len(new_word)} exceeds rank {self.M}.")
            new_word = [] 

        braid_mat = self.braid_matrices.compute_word_matrix(new_word).to(delta_soft.device)
        delta_braided = torch.matmul(braid_mat, delta_soft)
                
        current_residues = torch.diagonal(state.alpha_tensor)
        delta_final = torch.nan_to_num(delta_braided + 0.3 * self.gravity_well_bias, nan=0.0, posinf=1.0, neginf=-1.0)
        
        new_residues = []
        for i in range(self.M):
            scaled_val = delta_final[i].detach().clone() * self.moduli[i]
            delta_int = stochastic_round(scaled_val)
            delta_int_val = int(torch.nan_to_num(delta_int, nan=0.0, posinf=0.0, neginf=0.0).item())
            r_new = (int(current_residues[i].item()) + delta_int_val) % self.moduli[i]
            new_residues.append(float(r_new))
            
        new_diag = torch.tensor(new_residues, device=x.device)
        r_col = new_diag.unsqueeze(1)
        r_row = new_diag.unsqueeze(0)
        new_alpha_tensor = 0.5 * (r_col + r_row)
        
        mischief = 0.1
        psi_l = self.digimon_buffer * mischief
        new_alpha_tensor = new_alpha_tensor + psi_l
        
        self.digimon_buffer = 0.95 * self.digimon_buffer + 0.05 * new_alpha_tensor.detach()
        new_alpha_tensor.view(-1)[::self.M + 1] = new_diag

        new_level = state.level
        if boundary is not None and hasattr(boundary, 'level') and boundary.level >= 0:
            new_level = boundary.level
            
        return new_alpha_tensor, new_level, new_word, new_cs_phase

    def register_fossil_landmark(self, blake2s_id: str, intensity: float = 1.0):
        """
        Bridge 4: Maps a Fossil ID to a Poincar Gravity Well.
        """
        try:
            hash_bytes = bytes.fromhex(blake2s_id[:16]) if len(blake2s_id) >= 16 else b'\x00'*8
        except ValueError:
            import hashlib
            digest = hashlib.blake2s(blake2s_id.encode('utf-8')).hexdigest()
            hash_bytes = bytes.fromhex(digest[:16])
        bias_list = []
        for i in range(self.M):
            val = (hash_bytes[i % len(hash_bytes)] / 255.0) - 0.5
            bias_list.append(val * intensity)
        
        bias_tensor = torch.tensor(bias_list, device=self.gravity_well_bias.device)
        self.fossil_landmarks[blake2s_id] = bias_tensor
        self.gravity_well_bias.data = 0.9 * self.gravity_well_bias.data + 0.1 * bias_tensor

    # ------------------------------------------------------------------ #
    # Forward                                                              #
    # ------------------------------------------------------------------ #
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[ZeitgeistState] = None,
        boundary=None,                 # Optional[BoundaryState]
        tadc_kwargs: Optional[Dict] = None  # Optional dict of TADC context values
    ) -> Tuple[str, ZeitgeistState, Dict, torch.Tensor]:
        """
        Route state x through the three-mode dispatch.

        Args:
            x       : [batch, dim] or [dim] state tensor.
            state   : Current ZeitgeistState (persistent across calls).
            boundary: Optional BoundaryState from the Matrioshka loop.
            tadc_kwargs: Psychological TADC args mapping (env_luminosity, volitional_scalar, etc)

        Returns:
            mode        : 'interior' | 'grazing' | 'switching' | 'undefined'
            new_state   : Updated ZeitgeistState (immutable  new object).
            diagnostics : Dict of scalar metrics for the metrics payload.
            x_steered   : The steered state tensor.
        """
        import time
        self._route_start_ns = time.perf_counter_ns()
        self.iteration_count += 1
        if state is None:
            if not hasattr(self, '_current_state') or self._current_state is None:
                self._current_state = ZeitgeistState.initial(self.moduli)
            state = self._current_state

        is_1d = (x.dim() == 1)

        #  0. Archetypal Synthesis Engine (Data Transformation)  #
        # Read spatial metric tensor g_mu_nu to compute land-rent curvature and scale up F_void
        f_void_val = 0.0
        spatial_metric = tadc_kwargs.get('spatial_metric', None) if tadc_kwargs else None
        if spatial_metric is None and boundary is not None:
            spatial_metric = getattr(boundary, 'spatial_metric', None)
        if spatial_metric is not None and isinstance(spatial_metric, torch.Tensor):
            g_diag = torch.diagonal(spatial_metric) if spatial_metric.dim() >= 2 else spatial_metric
            rent_curvature = (torch.norm(g_diag) - 2.0).clamp(min=0.0)
            f_void_val = float(torch.tanh(rent_curvature * 0.5).item())
        self._current_f_void = f_void_val

        if self._archetype is not None and tadc_kwargs is not None:
             base_friction = tadc_kwargs.get('friction', torch.tensor([0.0], device=x.device))
             void_frictions_scaled = base_friction * (1.0 + f_void_val * 2.0) + f_void_val
             # Route through the Grand Governor
             arch_results = self._archetype.run_archetypes(
                 current_state=x,
                 stranded_states=torch.empty((0, x.shape[-1]), device=x.device),
                 current_mischief=tadc_kwargs.get('mischief', 0.5),
                 phase_alignment=tadc_kwargs.get('pas_h', 0.5),
                 love_strengths=tadc_kwargs.get('love', torch.tensor([1.0], device=x.device)),
                 void_frictions=void_frictions_scaled,
                 global_dt=1.0,
                 env_luminosity=tadc_kwargs.get('luminosity', 1.0),
                 volitional_scalar=tadc_kwargs.get('volition', 0.0),
                 system_entropy=tadc_kwargs.get('entropy', 0.1),
                 memory_trauma=tadc_kwargs.get('trauma', 0.1),
                 dissonance=tadc_kwargs.get('dissonance', 0.1),
                 lucidity_idx=tadc_kwargs.get('lucidity', 1.0),
                 raw_unquantized_state=x
             )
             
             x = arch_results["active_state"]
             if arch_results["system_collapsed"]:
                 # Direct fast-track to void
                 mode = 'undefined'
                 new_state = state.switched(state.alpha_tensor, state.level, mode, boundary)
                 self._current_state = new_state
                 diag = self._build_diagnostics(
                    torch.zeros((1, self.M), device=x.device),
                    torch.zeros((1, self.M), dtype=torch.bool, device=x.device),
                    mode, state, new_state,
                 )
                 diag["abstraction_event"] = True
                 out_x = x.squeeze(0) if is_1d and x.dim() == 2 and x.shape[0] == 1 else x
                 return mode, new_state, diag, out_x

        #  Batch normalise & Fractal (Reflective) Padding  #
        if x.dim() == 1:
            x = x.unsqueeze(0)          # [1, dim]
        if x.shape[-1] != self.dim:
            x = fractal_pad(x, self.dim)
        x_norm = F.normalize(x, dim=-1) # [batch, dim]

        #  1. Facet grazing check  #
        #  1. Algebraic State Classification (Unicorn Synthesis)  #
        # Snap and compute rank
        x_snapped = self.snapper(x_norm)
        # Use entropy from tadc_kwargs if available, else 0.5 default
        entropy = tadc_kwargs.get('entropy', 0.5) if tadc_kwargs else 0.5
        
        # Approximate D-module facet bundle [batch, M, M] so SVD rank reflects active CRT facets (1..M)
        # rather than a rank-1 [batch, 1, M] row vector that always forces cohom_dim >= M - 1.
        g = self._facet_projections(x_snapped) # [batch, M]
        d_module_results = self.d_module_manager(torch.diag_embed(g), entropy)
        
        cohom_dim = d_module_results["cohomological_dimension"]
        is_lazarus_void = d_module_results["is_lazarus_void"]
        
        # Facet grazing mask for fallback/legacy logic
        grazing_mask = self._grazing_mask(g)
        any_grazing = grazing_mask.any().item()
        grazing_pressure = (g - self.facet_thresholds).abs().mean().item()

        #  2. BoundaryState critical check (exterior / NaN guard)  #
        is_critical = False
        if boundary is not None and hasattr(boundary, 'is_critical'):
            is_critical = boundary.is_critical(self.critical_boundary_threshold)

        # Exterior case: D-module rank indicates rupture or boundary is critical
        # Apply Section 48 Hyperspherical Inversion x -> x / (||x||^2 + eps) via Wheel fallback
        # Lazaraus Void (cohom_dim > dim/2) signifies entry into undefined territory
        if is_critical or is_lazarus_void:
            new_state = state.switched(
                new_alpha_tensor=state.alpha_tensor,
                new_level=state.level,
                mode='undefined',
                boundary=boundary,
            )
            self._current_state = new_state
            mode = 'undefined'
            diag = self._build_diagnostics(g, grazing_mask, mode, state, new_state)
            diag["cohomological_dimension"] = cohom_dim
            x_clean = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            sq_n = torch.sum(x_clean * x_clean, dim=-1, keepdim=True) + 1e-6
            x_inverted = x_clean / sq_n
            diag["hyperspherical_inversion_applied"] = True
            out_x = x_inverted.squeeze(0) if is_1d and x_inverted.dim() == 2 and x_inverted.shape[0] == 1 else x_inverted
            return mode, new_state, diag, out_x

        #  3. Mode dispatch (Affordance-Reset Dwell-Time Gibbs Routing, docs/2611.02220v1.pdf)  #
        pas_h_est = float(tadc_kwargs.get('pas_h', max(0.1, 1.0 - grazing_pressure))) if tadc_kwargs else max(0.1, 1.0 - grazing_pressure)
        gibbs_routing = self.compute_affordance_dwell_gibbs_routing(
            g=g,
            grazing_pressure=grazing_pressure,
            pas_h=pas_h_est,
            temperature=max(0.15, float(entropy) if isinstance(entropy, (int, float)) else 0.5),
            beta_reward=1.0 + grazing_pressure,
        )
        self._last_gibbs_routing = gibbs_routing

        # Coexistence phase transition check: if grazing_pressure is absent AND dominant Gibbs mode is interior
        if not any_grazing and gibbs_routing.get("dominant_gibbs_mode", "interior") == "interior":
            # Interior: x is safely inside P_alpha -> SLERP geodesic dwell
            mode = 'interior'
            new_state = state.switched(
                new_alpha_tensor=state.alpha_tensor,
                new_level=state.level,
                mode=mode,
                boundary=boundary,
            )
        else:
            # Grazing or crossing -> execute non-commutative CRT switch with dwell-time Gibbs threshold beta^*
            new_alpha_tensor, new_level, new_word, new_cs_phase = self._compute_switch(
                x, state, boundary=boundary, gibbs_routing=gibbs_routing
            )
            # If the alpha residues (diagonal) actually changed, this is a full switch
            if not torch.equal(new_alpha_tensor, state.alpha_tensor):
                mode = 'switching'
            elif any_grazing or gibbs_routing.get("dominant_gibbs_mode") in ("grazing", "switching"):
                mode = 'grazing'
            else:
                mode = 'interior'
            new_state = state.switched(
                new_alpha_tensor=new_alpha_tensor,
                new_level=new_level,
                mode=mode,
                boundary=boundary,
                new_braid_word=new_word,
                new_cs_phase=new_cs_phase,
            )

        #  3b. Supersingular Isogeny Kummer Walk on 'switching' transitions (Bridge 1)  #
        isogeny_trace: Optional[Dict[str, object]] = None
        if mode == 'switching':
            try:
                odd_primes = [int(m) for m in self.moduli if int(m) >= 3]
                if not odd_primes:
                    from src.core.invariants import get_prime_ladder
                    odd_primes = [int(p.item()) for p in get_prime_ladder(6) if int(p.item()) >= 3]
                if new_state.braid_word:
                    path_ells = [odd_primes[abs(g_idx) % len(odd_primes)] for g_idx in new_state.braid_word[:6]]
                else:
                    path_ells = odd_primes[:min(3, len(odd_primes))]
                seed_x = max(2, (int(new_state.crt_index) + int(new_state.step)) % 431)
                isogeny_trace = self.step_isogeny_kummer_walk(seed_x=seed_x, path_ells=path_ells, p=431)
                self._last_isogeny_trace = isogeny_trace
            except Exception:
                isogeny_trace = None

        #  4. ManifoldClock tick (breathing time) & Speculative Routing Timings  #
        # High switching pressure  smaller dt (seriousness)
        # Interior / low pressure  larger dt (play)
        import time
        from src.core.hardware_monitor import HardwareMonitor
        t_route_start_ns = getattr(self, '_route_start_ns', time.perf_counter_ns())
        routing_latency_ms = max(0.001, (time.perf_counter_ns() - t_route_start_ns) / 1e6)
        spec_timing = HardwareMonitor.get_instance().evaluate_speculative_routing_timings(
            execution_ms=routing_latency_ms,
            h_spec=float(entropy) if isinstance(entropy, (int, float)) else 0.3,
            pas_h=pas_h_est,
        )

        clock_dt = None
        proper_time_tau = None
        if self._clock is not None:
            pressure_tensor = torch.tensor(grazing_pressure, device=x.device, dtype=x.dtype)
            try:
                raw_dt = float(self._clock.tick(pressure_tensor))
                clock_dt = raw_dt * float(spec_timing.get("recommended_dt_scale", 1.0))
                proper_time_tau = float(self._clock.tau.item())
            except Exception:
                pass

        #  5. ValenceFunctional  hunger for resolution  #
        valence = None
        if self._valence is not None:
            try:
                pressure_t = torch.tensor([grazing_pressure], device=x.device, dtype=x.dtype)
                entropy_t = torch.tensor([float(entropy) if isinstance(entropy, (int, float)) else 0.5], device=x.device, dtype=x.dtype)
                valence = float(self._valence(pressure_t, entropy=entropy_t).mean().item())
            except Exception:
                pass

        #  5b. Refresh-Triggered Play (t_RFC Stall / 500ms Thermal Guard -> RP^4 Void Lazarus Transition)  #
        if spec_timing.get("routing_mode") == "rp4_void_lazarus_play" and self._archetype is not None:
            try:
                if hasattr(self._archetype, "rp4_router"):
                    x_rp4, _ = self._archetype.rp4_router(x, x.flip(-1))
                    x = 0.85 * x + 0.15 * x_rp4
            except Exception:
                pass

        #  6. NonCommutativity curvature diagnostics & Shortcut  #
        nc_curvature = None
        curvature_threshold = 0.35 # Boundary between Palindromic and Non-Commutative logic
        load = tadc_kwargs.get('load', 0.0) if tadc_kwargs else 0.0
        
        if self._nc_curvature is not None and mode in ('switching', 'grazing'):
            # AFFORDANCE & THERMAL LATENCY GUARD:
            # Check real-time hardware affordance, thermal throttle, and predicted latency
            hw = HardwareMonitor.get_instance()
            feelers = hw.probe_compute_feelers()
            is_thermal = bool(
                getattr(hw, 'thermal_runaway', False)
                or feelers.get('thermal_spike_detected', False)
                or feelers.get('t_rfc_stall_detected', False)
            )
            from src.core.hardware_monitor import ComputeAffordanceType
            affordance_score = 1.0 if hw.has_compute_affordance(ComputeAffordanceType.ALGORITHMIC) else 0.5
            routing_mode = spec_timing.get("routing_mode", "normal") if spec_timing else "normal"
            pred_latency = spec_timing.get("execution_ms", routing_latency_ms) if spec_timing else routing_latency_ms

            if is_thermal or load > 0.8 or grazing_pressure > 0.9 or pred_latency > 500.0 or routing_mode == "rp4_void_lazarus_play":
                # High pressure / thermal throttle bypass: use EMA fallback to respect 500ms restless thermal latency guard
                nc_curvature = float(self._nc_curvature.curvature_ema.item())
            else:
                try:
                    # Coherent operator selection:
                    # If transitioning facets in switching mode and affordance is ALGORITHMIC (>= 0.7),
                    # construct actual pre- and post-switch facet normal operators in state space:
                    # A_pre = W^T @ alpha_prev @ W, A_post = W^T @ alpha_new @ W
                    alpha_changed = not torch.equal(state.alpha_tensor, new_state.alpha_tensor)
                    if alpha_changed and affordance_score >= 0.70 and hasattr(self, 'switch_gate'):
                        W = self.switch_gate.weight.to(x.device, x.dtype) # [M, dim]
                        a_prev = state.alpha_tensor.to(x.device, x.dtype) # [M, M]
                        a_new = new_state.alpha_tensor.to(x.device, x.dtype) # [M, M]
                        op_A = torch.matmul(W.T, torch.matmul(a_prev, W)) # [dim, dim]
                        op_B = torch.matmul(W.T, torch.matmul(a_new, W)) # [dim, dim]
                    else:
                        # Otherwise evaluate spatial covariance vs. rolling temporal covariance
                        self.gyroid_cov.update_buffer(x)
                        op_B = self.gyroid_cov.compute_covariance()
                        op_A = torch.mm(x.T, x) if x.dim() == 2 else torch.outer(x, x)

                    nc_res = self._nc_curvature.compute_curvature(op_A, op_B)
                    nc_curvature = float(nc_res['curvature_norm'].item())
                    
                    # Symmetric Tensor Shortcut (Love Invariant)
                    # If curvature is low, enforce exact palindromic symmetry
                    if nc_res['relative_curvature'] < curvature_threshold:
                        # Collapse to pure symmetric trace-stable state
                        diag_residues = torch.diagonal(new_state.alpha_tensor)
                        r_col = diag_residues.unsqueeze(1)
                        r_row = diag_residues.unsqueeze(0)
                        collapsed_tensor = 0.5 * (r_col + r_row)
                        collapsed_tensor.view(-1)[::self.M + 1] = diag_residues
                        
                        new_state = new_state.switched(
                            new_alpha_tensor=collapsed_tensor,
                            new_level=new_state.level,
                            mode=mode,
                            boundary=boundary
                        )
                except Exception:
                    pass

        #  7. Non-Abelian Temporal Inverse Kinematics  #
        # Steering the trajectory based on the new Braid/CS state
        x_steered = self.temporal_inverse_kinematics(new_state, x)

        diag = self._build_diagnostics(
            g, grazing_mask, mode, state, new_state,
            clock_dt=clock_dt, valence=valence, nc_curvature=nc_curvature,
            grazing_pressure=grazing_pressure,
            proper_time_tau=proper_time_tau,
            spec_timing=spec_timing,
            isogeny_trace=isogeny_trace,
        )
        self._current_state = new_state
        out_steered = x_steered.squeeze(0) if is_1d and x_steered.dim() == 2 and x_steered.shape[0] == 1 else x_steered
        return mode, new_state, diag, out_steered

    # ------------------------------------------------------------------ #
    # Diagnostics builder                                                  #
    # ------------------------------------------------------------------ #
    def _build_diagnostics(
        self,
        g: torch.Tensor,
        grazing_mask: torch.Tensor,
        mode: str,
        prev_state: ZeitgeistState,
        new_state: ZeitgeistState,
        clock_dt: Optional[float] = None,
        valence: Optional[float] = None,
        nc_curvature: Optional[float] = None,
        grazing_pressure: float = 0.0,
        proper_time_tau: Optional[float] = None,
        spec_timing: Optional[Dict] = None,
        isogeny_trace: Optional[Dict] = None,
    ) -> Dict:
        """Build the diagnostics dictionary embedded in the metrics payload."""
        spec_timing = spec_timing or {}
        gibbs = getattr(self, '_last_gibbs_routing', None)
        if not gibbs or len(gibbs.get('facet_dwell_occupation_probs', [])) != self.M:
            gibbs = self.compute_affordance_dwell_gibbs_routing(g=g, grazing_pressure=grazing_pressure)
            self._last_gibbs_routing = gibbs
        d = {
            # Core state
            'mode': mode,
            'nav_mode': {'interior': 'SLERP', 'grazing': 'SLERP', 'switching': 'LERP'}.get(mode, 'VOID'),
            'prev_alpha_diag': torch.diagonal(prev_state.alpha_tensor).long().tolist(),
            'new_alpha_diag': torch.diagonal(new_state.alpha_tensor).long().tolist(),
            'prev_crt_index': prev_state.crt_index,
            'new_crt_index': new_state.crt_index,
            'alpha_changed': not torch.equal(prev_state.alpha_tensor, new_state.alpha_tensor),
            'level': new_state.level,
            'step': new_state.step,
            # Geometry
            'grazing_dims': int(grazing_mask.sum().item()),
            'grazing_pressure': grazing_pressure,
            'facet_norms_mean': float(g.abs().mean().item()),
            'betti_routing_bias': float(new_state.cs_phase), 
            # Optional enrichments & Speculative Routing Timings
            'clock_dt': clock_dt,
            'proper_time_tau': proper_time_tau,
            'valence': valence,
            'nc_curvature': nc_curvature,
            'speculative_routing_mode': spec_timing.get('routing_mode', 'scccg_gravity_well'),
            'routing_latency_ms': spec_timing.get('execution_ms', 0.0),
            't_rfc_feeler_ns': spec_timing.get('t_rfc_feeler_ns', 0),
            't_rfc_stall_detected': spec_timing.get('t_rfc_stall_detected', False),
            'speculative_horizon_steps': spec_timing.get('speculative_horizon_steps', 1),
            'catalan_associahedron_bound': spec_timing.get('catalan_associahedron_bound', 1),
            # Braid Automaton diagnostics
            'braid_word': new_state.braid_word,
            'cs_phase': new_state.cs_phase,
            'word_length': len(new_state.braid_word),
            'gasket_tension': len(new_state.braid_word) / self.M,
            'f_void': getattr(self, '_current_f_void', 0.0),
            # Affordance-Reset Dwell-Time Gibbs Routing (docs/2611.02220v1.pdf)
            'dwell_occupation_probs': gibbs.get('mode_occupation_probs', [1.0, 0.0, 0.0]),
            'facet_dwell_occupation_probs': gibbs.get('facet_dwell_occupation_probs', [1.0 / self.M] * self.M),
            'coexistence_beta_star': gibbs.get('coexistence_beta_star', 0.0),
            'partition_clock_z0': gibbs.get('partition_clock_z0', 1.0),
            'helmholtz_free_energy': gibbs.get('helmholtz_free_energy', 0.0),
            # Supersingular Isogeny Kummer Walk (Bridge 1)
            'isogeny_walk': isogeny_trace,
            'isogeny_final_x': isogeny_trace.get('final_x') if isogeny_trace else None,
            'isogeny_final_A': isogeny_trace.get('final_A') if isogeny_trace else None,
            'isogeny_non_commutative_signature': isogeny_trace.get('non_commutative_signature') if isogeny_trace else None,
            # Serialised state for payload
        }
        d['state'] = new_state.to_dict()
        self._last_diag = d
        return d

    def get_diagnostics(self) -> Dict:
        """Returns the last computed diagnostics dictionary."""
        return self._last_diag

    def step_isogeny_kummer_walk(self, seed_x: int, path_ells: List[int], p: int = 431) -> Dict[str, object]:
        """Executes a non-commutative supersingular Kummer-line isogeny walk."""
        from src.safety.esoteric_elliptic_crypto import SupersingularIsogenyWalker

        walker = SupersingularIsogenyWalker(p=p)
        return walker.ramanujan_walk(seed_x=seed_x, path_ells=path_ells)

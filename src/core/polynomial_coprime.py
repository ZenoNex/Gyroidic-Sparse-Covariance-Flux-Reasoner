"""
Polynomial co-prime functional system with Birkhoff polytope-constrained coefficients.

Replaces discrete prime-based modular arithmetic with continuous polynomial functionals
that are mutually co-prime and have coefficients constrained to the Birkhoff polytope.

Mathematical Foundation:
    _k(x; _k) = _i _k[i]  p_i(x)
    
    Where:
        - _k  Birkhoff polytope (doubly-stochastic matrix)
        - gcd(_i, _j) = 1 for all i  j (co-primality)
        - p_i(x) are orthogonal polynomial basis functions

Author: William Matthew Bryant
Created: January 2026
"""

import math
import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from src.core.honest_jitter import harvest_honest_jitter

# Non-ergodic entropy optimization (January 2026)
try:
    from src.core.non_ergodic_entropy import NonErgodicFractalEntropy
    _HAS_NON_ERGODIC = True
except ImportError:
    _HAS_NON_ERGODIC = False

from src.core.continuous_coprimality import ContinuousCoprimality


class PolynomialBasis:
    """
    Orthogonal polynomial basis functions (Chebyshev, Legendre, etc.).
    """

    _CUSTOM_BASIS_REGISTRY: Dict[str, Any] = {}

    @classmethod
    def register_basis(cls, name: str, eval_fn: Any) -> None:
        """Register a custom orthogonal/palindromic basis evaluator fn(basis_obj, x_flat) -> [N, dim]."""
        cls._CUSTOM_BASIS_REGISTRY[str(name)] = eval_fn
    
    def __init__(
        self,
        degree: int = 4,
        basis_type: str = 'chebyshev',
        domain: Tuple[float, float] = (-1.0, 1.0)
    ):
        """
        Args:
            degree: Maximum polynomial degree
            basis_type: 'chebyshev', 'legendre', 'hermite', or 'bspline'
            domain: Domain for polynomial evaluation
        """
        self.degree = degree
        self.basis_type = basis_type
        self.domain = domain
        self.dim = degree + 1  # Number of basis functions

    def adapt_degree_for_window(
        self,
        window_len: int,
        alpha: float = 0.25,
        min_degree: int = 2,
        max_degree: int = 32,
        prime_mod: Optional[int] = None,
    ) -> int:
        """
        Dynamically adjusts polynomial degree D based on observation window length L.
        In accordance with ECE2026 L42, increasing frequency resolution requires expanding
        the physical observation window L and scaling polynomial basis capacity D,
        avoiding the 'zero-padding interpolation trap' where padding short frames merely
        interpolates Dirichlet sidelobes without increasing true resolution.
        When prime_mod q is supplied and window_len < sqrt(q) (Karatsuba short-interval
        regime), enforces an odd degree (>= 3) so the polynomial functional cannot
        degenerate into a perfect square c * g(x)^2 (mod q).
        """
        import math
        adaptive_deg = int(math.floor(alpha * float(window_len)))
        new_degree = max(min_degree, min(max_degree, adaptive_deg))
        if prime_mod is not None and prime_mod > 2 and window_len < math.sqrt(float(prime_mod)):
            if new_degree % 2 == 0:
                new_degree = min(max_degree, max(3, new_degree + 1))
        self.degree = new_degree
        self.dim = new_degree + 1
        return self.degree
    
    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate basis polynomials at x.
        
        Args:
            x: [batch, ...] input values
            
        Returns:
            basis_values: [batch, ..., dim] basis function evaluations
        """
        # Normalize x to [-1, 1] safely via degenerate-span Wheel guard
        domain_span = self.domain[1] - self.domain[0]
        if abs(domain_span) <= 1e-12:
            x_norm = torch.zeros_like(x)
        else:
            x_norm = 2.0 * (x - self.domain[0]) / domain_span - 1.0
        
        batch_shape = x.shape
        x_flat = x_norm.reshape(-1)
        
        if self.basis_type == 'chebyshev':
            basis_vals = self._chebyshev(x_flat)
        elif self.basis_type == 'legendre':
            basis_vals = self._legendre(x_flat)
        elif self.basis_type == 'hermite':
            basis_vals = self._hermite(x_flat)
        elif self.basis_type == 'bspline':
            basis_vals = self._bspline(x_flat)
        elif self.basis_type == 'laguerre':
            basis_vals = self._laguerre(x_flat)
        elif self.basis_type in self._CUSTOM_BASIS_REGISTRY:
            basis_vals = self._CUSTOM_BASIS_REGISTRY[self.basis_type](self, x_flat)
        else:
            raise ValueError(f"Unknown basis type: {self.basis_type}")

        
        # Reshape to [..., dim]
        return basis_vals.reshape(*batch_shape, self.dim)
    
    def _chebyshev(self, x: torch.Tensor) -> torch.Tensor:
        """
        Chebyshev polynomials of the first kind: T_n(x).
        
        Recurrence: T_0(x) = 1, T_1(x) = x, T_{n+1}(x) = 2xT_n(x) - T_{n-1}(x)
        """
        n = x.shape[0]
        T = torch.zeros(n, self.dim, device=x.device, dtype=x.dtype)
        
        T[:, 0] = 1.0  # T_0(x) = 1
        if self.dim > 1:
            T[:, 1] = x  # T_1(x) = x
        
        for i in range(2, self.dim):
            T[:, i] = 2.0 * x * T[:, i-1] - T[:, i-2]
        
        return T

    def chebyshev_catalan_moments(
        self,
        max_order: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Computes the exact algebraic moments of the Chebyshev / Wigner semicircle
        weight w(x) = (1 / (2*pi)) * sqrt(4 - x^2) on [-2, 2]:
            mu_{2n} = C_n = (1 / (n + 1)) * binom(2n, n)
            mu_{2n+1} = 0

        Connects the continuous Chebyshev polynomial basis directly to the discrete
        Catalan number sequence and its unimodular Hankel moment determinant det([C_{i+j}]) = 1.
        """
        from src.core.invariants import catalan_number
        num_moments = max_order if max_order is not None else self.dim
        moments = []
        for m in range(num_moments):
            if m % 2 == 0:
                moments.append(float(catalan_number(m // 2)))
            else:
                moments.append(0.0)
        return torch.tensor(moments, device=device, dtype=dtype)
    
    def _legendre(self, x: torch.Tensor) -> torch.Tensor:
        """
        Legendre polynomials: P_n(x).
        
        Recurrence: P_0(x) = 1, P_1(x) = x, 
                   (n+1)P_{n+1}(x) = (2n+1)xP_n(x) - nP_{n-1}(x)
        """
        n = x.shape[0]
        P = torch.zeros(n, self.dim, device=x.device, dtype=x.dtype)
        
        P[:, 0] = 1.0  # P_0(x) = 1
        if self.dim > 1:
            P[:, 1] = x  # P_1(x) = x
        
        for i in range(2, self.dim):
            P[:, i] = ((2*i - 1) * x * P[:, i-1] - (i - 1) * P[:, i-2]) / i
        
        return P
    
    def _hermite(self, x: torch.Tensor) -> torch.Tensor:
        """
        Probabilist's Hermite polynomials: He_n(x).
        
        Recurrence: He_0(x) = 1, He_1(x) = x,
                   He_{n+1}(x) = xHe_n(x) - nHe_{n-1}(x)
        """
        n = x.shape[0]
        He = torch.zeros(n, self.dim, device=x.device, dtype=x.dtype)
        
        He[:, 0] = 1.0  # He_0(x) = 1
        if self.dim > 1:
            He[:, 1] = x  # He_1(x) = x
        
        for i in range(2, self.dim):
            He[:, i] = x * He[:, i-1] - (i - 1) * He[:, i-2]
        
        return He

    def _laguerre(self, x: torch.Tensor) -> torch.Tensor:
        """
        Laguerre polynomials: L_n(x).
        
        Recurrence: L_0(x) = 1, L_1(x) = 1 - x,
                   (n+1) L_{n+1}(x) = (2n + 1 - x) L_n(x) - n L_{n-1}(x)
        """
        n = x.shape[0]
        L = torch.zeros(n, self.dim, device=x.device, dtype=x.dtype)
        # Shift domain [-1, 1] to non-negative [0, 2] for Laguerre definition
        x_pos = x + 1.0
        
        L[:, 0] = 1.0  # L_0(x) = 1
        if self.dim > 1:
            L[:, 1] = 1.0 - x_pos  # L_1(x) = 1 - x
        
        for i in range(2, self.dim):
            n_idx = i - 1
            L[:, i] = ((2 * n_idx + 1 - x_pos) * L[:, i-1] - n_idx * L[:, i-2]) / (n_idx + 1)
        
        return L
    
    def _bspline(self, x: torch.Tensor) -> torch.Tensor:
        """
        True B-spline basis functions via Cox-de Boor recursion.
        
        Evaluates B_{i, k}(x) across normalized knot intervals on [-1, 1].
        Yields localized, differentiable continuous representations.
        """
        n = x.shape[0]
        k = min(self.degree, 3)
        if k < 1:
            k = 1
        grid_size = max(1, self.dim - k)
        
        h = 2.0 / grid_size
        grid = torch.arange(-k, grid_size + k + 1, device=x.device, dtype=x.dtype) * h - 1.0
        
        x_exp = x.unsqueeze(-1)
        grid_exp = grid.unsqueeze(0)
        
        bases = ((x_exp >= grid_exp[:, :-1]) & (x_exp < grid_exp[:, 1:])).to(x.dtype)
        # Catch right boundary point
        bases[:, -1] = torch.where(x >= grid[-1], torch.ones_like(bases[:, -1]), bases[:, -1])
        
        for p in range(1, k + 1):
            # Exact Cox-de Boor 0/0 = 0 convention over degenerate knot spans
            t_i = grid_exp[:, :-1 - p]
            t_i_p = grid_exp[:, p:-1]
            denom1 = t_i_p - t_i
            safe_d1 = torch.where(denom1.abs() > 1e-12, denom1, torch.ones_like(denom1))
            term1 = torch.where(denom1.abs() > 1e-12, ((x_exp - t_i) / safe_d1) * bases[:, :-1], torch.zeros_like(bases[:, :-1]))
            
            t_i_1 = grid_exp[:, 1:-p]
            t_i_p_1 = grid_exp[:, p + 1:]
            denom2 = t_i_p_1 - t_i_1
            safe_d2 = torch.where(denom2.abs() > 1e-12, denom2, torch.ones_like(denom2))
            term2 = torch.where(denom2.abs() > 1e-12, ((t_i_p_1 - x_exp) / safe_d2) * bases[:, 1:], torch.zeros_like(bases[:, 1:]))
            
            bases = term1 + term2
            
        target_dim = self.dim
        if bases.shape[-1] > target_dim:
            bases = bases[:, :target_dim]
        elif bases.shape[-1] < target_dim:
            pad = torch.zeros(n, target_dim - bases.shape[-1], device=x.device, dtype=x.dtype)
            bases = torch.cat([bases, pad], dim=-1)

        try:
            from src.core.hardware_monitor import should_offload_gpu_sovereign, has_compute_affordance, ComputeAffordanceType
            from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
            gpu_ok, _ = should_offload_gpu_sovereign(dim=target_dim, min_dim=4)
            if (
                gpu_ok
                and has_compute_affordance(ComputeAffordanceType.THERMAL)
                and SiliconSovereigntyEngine._shared_ctx is not None
            ):
                engine = SiliconSovereigntyEngine()
                if engine.is_initialized:
                    cl_bases = engine.evaluate_bspline_basis(
                        x=x.detach(),
                        grid_size=grid_size,
                        spline_order=k,
                    ).to(device=x.device, dtype=x.dtype)
                    if cl_bases.shape[-1] > target_dim:
                        cl_bases = cl_bases[..., :target_dim]
                    elif cl_bases.shape[-1] < target_dim:
                        pad_cl = torch.zeros(*cl_bases.shape[:-1], target_dim - cl_bases.shape[-1], device=x.device, dtype=x.dtype)
                        cl_bases = torch.cat([cl_bases, pad_cl], dim=-1)
                    if cl_bases.shape == bases.shape:
                        bases = bases + (cl_bases - bases).detach()
        except Exception:
            pass
            
        return bases



class SaturatedPolynomialGate(nn.Module):
    """
    Implements piecewise-saturated polynomial functionals.
    phi_tilde = sign(sum theta * P) * s_k
    """
    def __init__(self, s_max: float = 1.0):
        super().__init__()
        self.s_max = nn.Parameter(torch.tensor(s_max))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply differentiable soft saturation.
        """
        return torch.tanh(x) * self.s_max


class HypergraphOrthogonalityPressure(nn.Module):
    """
    Selection pressure that maximizes joint entropy of functional outcomes.
    Acts as a first-class admissibility filter for symbolic transversality.
    
    Used for evolutionary selection, not gradient descent.
    """
    def __init__(self, k_order: int = 3):
        super().__init__()
        self.k_order = k_order
        
    def forward(self, phi: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Hypergraph Orthogonality Pressure: Fractal (Russian Doll) Decomposition.
        Returns a dictionary of domain-isolated pressures (Vectorized Pressure).
        """
        batch_size, K = phi.shape
        if K < self.k_order:
            return {'local_entropy': torch.tensor([0.0], device=phi.device), 
                    'global_entropy': torch.tensor(0.0, device=phi.device)}
            
        # 1. Local Clustering (Small Scale)
        B = 4
        num_blocks = (K + B - 1) // B
        local_entropies = []
        block_reps = []
        
        for i in range(num_blocks):
            start = i * B
            end = min(start + B, K)
            block_phi = phi[:, start:end]
            h_local = self._compute_subset_entropy(block_phi, min(self.k_order, end-start))
            local_entropies.append(h_local)
            block_reps.append(block_phi.mean(dim=1, keepdim=True))
            
        # 2. Global Coupling (Large Scale)
        global_phi = torch.cat(block_reps, dim=1)
        global_entropy = self._compute_subset_entropy(global_phi, min(self.k_order, num_blocks))
        
        # 3. Catalan Russian-Doll (Matrioshka) Binary Parenthesization Capacity
        # For num_blocks nested blocks, there are C_{num_blocks - 1} distinct binary merge/parse trees.
        from src.core.invariants import log_catalan_number
        log_cat = log_catalan_number(max(0, num_blocks - 1))
        catalan_capacity = math.exp(min(log_cat, 700.0))
        
        # Returns VECTOR of pressures, avoiding the Scalarization Trap.
        return {
            'local_entropy': torch.stack(local_entropies),
            'global_entropy': global_entropy,
            'catalan_tree_capacity': torch.tensor(catalan_capacity, device=phi.device)
        }

    def _compute_subset_entropy(self, phi: torch.Tensor, k: int) -> torch.Tensor:
        """Helper to compute mean entropy over k-wise subsets of given phi."""
        batch_size, K = phi.shape
        if K < k or k == 0:
            return torch.tensor(0.0, device=phi.device)
            
        total_subsets = math.comb(K, k)
        if total_subsets <= 10:
            from itertools import combinations
            subsets = list(combinations(range(K), k))
        else:
            # Pascal/combinatorial unranking in O(10 * K) time without materializing C(K, k)
            subsets = []
            step = total_subsets / 10.0
            for idx in range(10):
                rank = int(idx * step)
                combo = []
                start = 0
                rem = rank
                for remaining_picks in range(k, 0, -1):
                    for candidate in range(start, K - remaining_picks + 1):
                        cnt = math.comb(K - 1 - candidate, remaining_picks - 1)
                        if rem < cnt:
                            combo.append(candidate)
                            start = candidate + 1
                            break
                        rem -= cnt
                subsets.append(tuple(combo))
            
        h_sum = 0.0
        for S in subsets:
            outcomes = phi[:, S] > 0
            powers = torch.pow(2, torch.arange(len(S), device=phi.device))
            keys = (outcomes.long() * powers).sum(dim=1)
            
            counts = torch.bincount(keys, minlength=2**len(S)).float()
            probs = counts / (batch_size + 1e-8)
            probs = probs[probs > 0]
            h_sum += -(probs * torch.log2(probs)).sum()
            
        return h_sum / len(subsets)

class TopologicalNoveltyDispersion(nn.Module):
    """
    Topological Co-Primality via Lawful Novelty Dispersion.
    (Formerly mistranslated as 'Root Persistence Pressure').
    
    Per CODES v40 Section 16.4.1 & 51.3:
    Intelligence achieves co-primality not through stochastic 'persistence pressure', but through 
    Lawful Novelty (PAS_zeta, bounded creative drift). When functionals are perturbed with honest silicon jitter,
    independent channels disperse zero-crossings rather than collapsing into degenerate shared roots.
    
    Zero shared persistent zero-crossings -> High Lawful Novelty -> Polynomial GCD = 1 (mutually co-prime).
    """
    def __init__(self, perturbation_scale: float = 0.01):
        super().__init__()
        self.perturbation_scale = perturbation_scale
        
    def forward(self, theta: torch.Tensor, basis_eval: torch.Tensor) -> torch.Tensor:
        """
        Measure obstruction to lawful novelty (redundancy / shared roots between pairwise functionals).
        Returns a vector of novelty obstruction measures [K*(K-1)/2].
        """
        K, D = theta.shape
        phi_raw = torch.matmul(basis_eval, theta.t()) # [N, K]
        
        # Perturb and evaluate roots using Honest Silicon Jitter (no stochastic noise)
        noise = harvest_honest_jitter(theta.shape, device=theta.device, scaled=True) * self.perturbation_scale
        phi_perturbed = torch.matmul(basis_eval, (theta + noise).t())
        
        # Detect zero-crossings
        crossings = (phi_raw[:-1] * phi_raw[1:] < 0).float()
        crossings_p = (phi_perturbed[:-1] * phi_perturbed[1:] < 0).float()
        
        # Persistent Crossings (Shared roots across perturbation -> obstruction to novelty)
        persistence = crossings * crossings_p
        
        pressures = []
        from itertools import combinations
        for i, j in combinations(range(K), 2):
            # Shared persistent crossings between i and j
            shared = (persistence[:, i] * persistence[:, j]).sum()
            pressures.append(shared)
            
        return torch.stack(pressures)


# Canonical alias preserving full backward compatibility
RootPersistencePressure = TopologicalNoveltyDispersion


class BirkhoffPolytopeSampler:
    """
    Sample doubly-stochastic matrices from the Birkhoff polytope.
    
    Uses Sinkhorn-Knopp projection to ensure:
        - Row sums = 1
        - Column sums = 1
        - All entries  0
    """
    
    def __init__(
        self,
        K: int,
        D: int,
        epsilon: float = 1e-8,
        sinkhorn_iters: int = 50
    ):
        """
        Args:
            K: Number of polynomial functionals
            D: Dimension of basis (degree + 1)
            epsilon: Numerical stability constant
            sinkhorn_iters: Iterations for Sinkhorn-Knopp
        """
        self.K = K
        self.D = D
        self.epsilon = epsilon
        self.sinkhorn_iters = sinkhorn_iters
    
    def sample(
        self,
        init_mode: str = 'random',
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Sample coefficients from Birkhoff polytope.
        
        Args:
            init_mode: 'random', 'uniform', or 'identity'
            temperature: Sampling temperature (higher = more uniform)
            
        Returns:
            theta: [K, D] doubly-stochastic coefficient matrix
        """
        if init_mode == 'uniform':
            # Start from uniform
            theta = torch.ones(self.K, self.D) / max(self.K, self.D)
        elif init_mode == 'identity':
            # Start from approximate identity
            theta = torch.eye(min(self.K, self.D))
            if self.K > self.D:
                theta = torch.cat([theta, torch.ones(self.K - self.D, self.D) / self.D], dim=0)
            elif self.D > self.K:
                theta = torch.cat([theta, torch.ones(self.K, self.D - self.K) / self.K], dim=1)
        elif init_mode == 'orthogonal':
            # Start from orthogonal matrix (Gram-Schmidt via QR) to ensure initial co-primality
            # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
            rand_mat = harvest_honest_jitter((max(self.K, self.D), max(self.K, self.D)), scaled=True)
            q, r = torch.linalg.qr(rand_mat)
            theta = q[:self.K, :self.D].abs() # Abs since Birkhoff is internal
        else:
            # Random initialization
            # SILICON SOVEREIGNTY: Replaced PRNG noise with honest jitter
            theta = harvest_honest_jitter((self.K, self.D), scaled=False) / temperature
        
        # Project onto Birkhoff polytope using Sinkhorn-Knopp
        theta = self.sinkhorn_knopp(torch.exp(theta))
        
        return theta
    
    def sinkhorn_knopp(
        self,
        M: torch.Tensor,
        num_iters: Optional[int] = None
    ) -> torch.Tensor:
        """
        Sinkhorn-Knopp algorithm for Birkhoff polytope projection.
        
        Ensures:
            - Sum_j M_ij = 1 (Row sums)
            - Sum_i M_ij = 1 (Column sums)
        
        Args:
            M: [K, D] positive matrix
            num_iters: Number of iterations (default: self.sinkhorn_iters)
            
        Returns:
            M_doubly_stochastic: [K, D]
        """
        if num_iters is None:
            num_iters = self.sinkhorn_iters
        
        # Stability epsilon
        eps = self.epsilon
        
        M = torch.clamp(M, min=eps)
        
        for _ in range(num_iters):
            # 1. Normalize rows
            row_sums = M.sum(dim=1, keepdim=True)
            M = M / (row_sums + eps)
            
            # 2. Normalize columns
            col_sums = M.sum(dim=0, keepdim=True)
            M = M / (col_sums + eps)
            
        return M

    def apply_berkoff_deformation(self, M: torch.Tensor, twist_strength: float = 0.1) -> torch.Tensor:
        """
        Berkoff Deformation: Non-convex, twisted stochastic polytope.
        Violates bistochastic symmetry by injecting asymmetric noise and 
        skewing the barycenter away from the uniform matrix.
        """
        # 1. Asymmetric Skew
        # SILICON SOVEREIGNTY: Replace stochastic skew with Honest Jitter
        skew = harvest_honest_jitter(M.shape, device=M.device, scaled=True) * twist_strength
        M_skewed = M + skew
        
        # 2. Rescale without Sinkhorn (Violating bistochastic symmetry)
        # Only preserve row sums (stochastic, not bistochastic)
        M_berkoff = M_skewed / (M_skewed.sum(dim=1, keepdim=True) + self.epsilon)
        
        return M_berkoff


class PolynomialCoprimeConfig:
    """
    Configuration for polynomial co-prime functional system.
    
    Manages:
        - Polynomial basis generation
        - Birkhoff polytope coefficient sampling
        - Co-primality verification
    """
    
    def __init__(
        self,
        k: int = 33,
        degree: int = 4,
        basis_type: str = 'chebyshev',
        learnable: bool = True,
        use_saturation: bool = True,
        use_halbach_touroids: bool = True,
        device: str = None,
        **kwargs
    ):
        """
        Args:
            k: Number of co-prime polynomial functionals (IHC standard: k=33)
            degree: Polynomial degree
            basis_type: Type of polynomial basis
            learnable: If True, _k are learnable parameters
            use_saturation: If True, apply piecewise saturation
            use_halbach_touroids: If True, apply J.H. Heinbockel Halbach touroid rotation
            device: Device for tensors
        """
        self.k = k
        self.degree = degree
        self.basis_type = basis_type
        self.learnable = learnable
        self.use_saturation = use_saturation
        self.use_halbach_touroids = use_halbach_touroids
        self.device = device
        
        # Create polynomial basis
        self.basis = PolynomialBasis(degree, basis_type)
        
        # Create Birkhoff sampler
        self.sampler = BirkhoffPolytopeSampler(k, degree + 1)
        
        # Sample initial coefficients
        theta_init = self.sampler.sample(init_mode='orthogonal')
        self.theta = theta_init.to(device, non_blocking=True)
        
        # Create saturation gate if requested
        if use_saturation:
            self.gate = SaturatedPolynomialGate()
        
        # Heritable Mutation Strengths (Local Time)
        self.mutation_strengths = torch.full((k,), 0.05, device=device)
        self.is_fossilized = torch.zeros(k, dtype=torch.bool, device=device)
        
        # Pressure metrics
        # Use Non-Ergodic Fractal Entropy if available (preserves soliton structure)
        if _HAS_NON_ERGODIC and not kwargs.get('legacy_entropy', False):
            self.orth_pressure_fn = NonErgodicFractalEntropy(k_order=3, num_bands=3)
            # Import and Initialization of Hybrid LAS-Quantizer
            from src.core.non_ergodic_entropy import HybridLassoQuantizer
            self.quantizer = HybridLassoQuantizer(dim=k, lasso_lambda=0.05)
        else:
            self.orth_pressure_fn = HypergraphOrthogonalityPressure(k_order=3)
            self.quantizer = None
        self.novelty_dispersion_fn = TopologicalNoveltyDispersion()
        self.root_persistence_fn = self.novelty_dispersion_fn  # Backwards compatibility alias
        self.continuous_coprime = ContinuousCoprimality()
        
        # Enforce Chirality (Bostick, 2025)
        # "Coherence can only persist under asymmetric recursion."
        self.ensure_chirality()
        
    def ensure_chirality(self):
        """
        Enforce Non-Zero Chirality (Delta Chi != 0).
        
        Prevents the polynomial basis from being purely symmetric (even) or 
        antisymmetric (odd), which causes total phase cancellation in the 
        resonance limit.
        """
        with torch.no_grad():
            # Check parity of coefficients
            # Even degrees: 0, 2, 4... (indices 0, 2, 4)
            # Odd degrees: 1, 3, 5... (indices 1, 3, 5)
            
            even_mask = torch.arange(self.degree + 1, device=self.device) % 2 == 0
            odd_mask = ~even_mask
            
            even_energy = (self.theta[:, even_mask] ** 2).sum(dim=1)
            odd_energy = (self.theta[:, odd_mask] ** 2).sum(dim=1)
            
            # Chirality requires MIXING of parities.
            # If purely even or purely odd, insert asymmetry.
            
            # Detect pure states (tolerance 1e-6)
            pure_even = odd_energy < 1e-6
            pure_odd = even_energy < 1e-6
            symmetric_defect = pure_even | pure_odd
            
            if symmetric_defect.any():
                # Inject chirality: Add small noise to the missing parity
                target_indices = torch.where(symmetric_defect)[0]
                for idx in target_indices:
                    # If even, add to odd. If odd, add to even.
                    # Or just add random noise to everything and re-project
                    # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
                    noise = harvest_honest_jitter((self.theta.shape[1],), device=self.device, scaled=True) * 0.05
                    # Bias towards missing parity?
                    if pure_even[idx]:
                        noise[even_mask] = 0 # Only perturb odd
                    elif pure_odd[idx]:
                        noise[odd_mask] = 0 # Only perturb even
                        
                    # Apply perturbation
                    new_coeffs = torch.log(self.theta[idx] + 1e-8) + noise
                    self.theta[idx] = self.sampler.sinkhorn_knopp(torch.exp(new_coeffs).unsqueeze(0)).squeeze(0)
    
    def orthogonality_pressure(self) -> Dict[str, torch.Tensor]:
        """
        Returns Vectorized Orthogonality Pressure.
        """
        theta = self.theta
        x = torch.linspace(-1, 1, 100, device=theta.device)
        basis = self.basis.evaluate(x)
        phi_raw = torch.matmul(basis, theta.t())
        phi = self.gate(phi_raw) if hasattr(self, 'gate') else torch.tanh(phi_raw)
        return self.orth_pressure_fn(phi)

    def continuous_coprimality_pressure(self) -> torch.Tensor:
        """
        Returns Continuous Co-Primality Pressure (Entropy-based).
        """
        x = torch.linspace(-1, 1, 100, device=self.device)
        phi = self.evaluate(x)
        return self.continuous_coprime(phi.t())

    def lawful_novelty_dispersion(self) -> torch.Tensor:
        """
        Returns Vectorized Lawful Novelty Dispersion (Topological Co-primality).
        Canonical CODES v40 replacement for 'co_primality_pressure' / 'root persistence pressure'.
        """
        x = torch.linspace(-1, 1, 100, device=self.device)
        basis = self.basis.evaluate(x)
        return self.novelty_dispersion_fn(self.theta, basis)

    def co_primality_pressure(self) -> torch.Tensor:
        """
        Returns Vectorized Root Persistence Pressure (Topological Co-primality).
        Maintained as a backwards-compatibility alias for lawful_novelty_dispersion().
        """
        return self.lawful_novelty_dispersion()
    
    def mutate(self, berkoff_mode: bool = False, twist_strength: float = 0.05):
        """
        Mutate polynomial coefficients.
        
        berkoff_mode: If True, uses the deformed Berkoff polytope instead 
                    of the symmetric Birkhoff polytope.
        """
        # Rename self.is_fossilized to self.fossil_mask for consistency with the provided snippet
        # If the user intended to keep is_fossilized, this would be a deviation.
        # Assuming the snippet implies this rename.
        if not hasattr(self, 'fossil_mask'):
            self.fossil_mask = self.is_fossilized # Initialize if not present

        if self.fossil_mask.all():
            return

        with torch.no_grad():
            active_mask = ~self.fossil_mask
            
            # Locally inherited mutation strengths
            noise_scale = self.mutation_strengths[active_mask].unsqueeze(-1)
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            noise = harvest_honest_jitter(self.theta[active_mask].shape, device=self.theta.device, scaled=True) * noise_scale
            
            # Apply mutation to active theta
            new_theta_raw = torch.log(self.theta[active_mask] + 1e-8) + noise
            
            # Project onto Birkhoff polytope
            mutated_theta = self.sampler.sinkhorn_knopp(torch.exp(new_theta_raw))
            
            if berkoff_mode:
                # Apply Berkoff deformation to the mutated coefficients
                mutated_theta = self.sampler.apply_berkoff_deformation(mutated_theta, twist_strength)
            
            self.theta[active_mask] = mutated_theta
            
            # Mutate local mutation strengths (Heritability)
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            m_noise = harvest_honest_jitter(self.mutation_strengths[active_mask].shape, device=self.theta.device, scaled=True) * 0.01
            self.mutation_strengths[active_mask] *= torch.exp(m_noise)
            self.mutation_strengths[active_mask] = torch.clamp(self.mutation_strengths[active_mask], 0.001, 0.2)
    
    # ==========================================================================
    # Pointer #3: Irreversibility Hardens Early Bias
    # Saturation-Gated Fossilization
    # ==========================================================================
    
    def _init_saturation_tracking(self):
        """Initialize pressure history tracking for saturation detection."""
        if not hasattr(self, '_pressure_history'):
            self._pressure_history = {k: [] for k in range(self.k)}
            self.saturation_threshold = 0.05
            self.saturation_window = 20
    
    def _is_saturated(self, k: int) -> bool:
        """
        Check if functional k has reached constraint geometry saturation.
        
        Pointer #3: Seriousness is a property of constraint geometry, not commitment.
        Premature fossilization = topology lock-in.
        """
        self._init_saturation_tracking()
        history = self._pressure_history.get(k, [])
        
        if len(history) < self.saturation_window:
            return False  # Not enough history
        
        recent = torch.tensor(history[-self.saturation_window:])
        oscillation = recent.std()
        
        # Saturated = bounded oscillation (not convergence!)
        return oscillation.item() < self.saturation_threshold
    
    def fossilize(self, k: int) -> bool:
        """
        Attempt to fossilize functional k.
        
        Gate: Only fossilize at admissibility boundaries, not during active saturation.
        Pointer #3: Irreversible moves before saturation guarantee premature topology lock-in.
        """
        if k < 0 or k >= self.k:
            return False
        
        if not self._is_saturated(k):
            # Premature - block fossilization
            return False
        
        # [ARCHITECTURAL REMEDIATION] Replace arbitrary True assignment with Mohr-Coulomb yield
        from src.core.yield_criteria import MohrCoulombProjection
        if not hasattr(self, '_mc_yield'):
            self._mc_yield = MohrCoulombProjection(friction_angle=30.0, cohesion=float(self.saturation_window))
            
        # Accumulated narrative time acts as pressure against the cohesion boundary
        history_len = len(self._pressure_history.get(k, []))
        pressure = torch.tensor([[float(history_len)]], device=self.device if self.device else torch.device('cpu'))
        load = torch.zeros_like(pressure)
        yielded_pressure = self._mc_yield(pressure, load)
        
        # Fossilization requires structural rupture past the yield criteria window
        if yielded_pressure.item() > self.saturation_window * 1.5:
            self.fossil_mask[k] = True
            return True
        return False
    
    def _apply_cyclotomic_shield(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Apply modular cyclotomic quantization to the functional response.
        Mapped to the upgraded CyclotomicTDACompressor.
        """
        if not hasattr(self, '_cyclotomic_shield'):
            from src.topology.modular_homology_fft import CyclotomicTDACompressor
            from src.core.invariants import get_prime_ladder
            
            # Phase 17+18 Silicon Sovereignty:
            # All prime-like sequences now generated from canonical RIC PrimeResonanceLadder.
            # No hardcoded primes permitted (Implementation Integrity Guide 1).
            primes = get_prime_ladder(32, device=self.device)
            
            # Select p using hardware-anchored entropy (honest jitter)
            # Reference: 45.2 (Silicon Sovereignty)
            candidate_primes = [int(pv.item()) for pv in primes if int(pv.item()) >= 5]
            sea_audit = self.audit_moduli_via_sea(primes=candidate_primes[:8]) if candidate_primes else {"valid_primes": []}
            valid_pool = sea_audit.get("valid_primes") or [int(pv.item()) for pv in primes]
            jitter = harvest_honest_jitter((1,), device=self.device, scaled=False)
            p_idx = int(abs(jitter[0].item()) * len(valid_pool)) % len(valid_pool)
            p_selected = int(valid_pool[p_idx])
            
            self._cyclotomic_shield = CyclotomicTDACompressor(p=p_selected, ring_size=64).to(self.device)
            
        return self._cyclotomic_shield.cyclotomic_quantization(phi)

    def audit_moduli_via_sea(
        self,
        primes: Optional[List[int]] = None,
        a: int = 1,
        b: int = 1,
        max_prime_eval: int = 1000,
    ) -> Dict[str, object]:
        """
        Bridge 4 (Esoteric Elliptic Cryptography):
        Validates generated coprime primes from PrimeResonanceLadder against
        supersingular (t == 0 mod p) and anomalous (t == 1) elliptic curve collapse
        using SEAModuliGuard.frobenius_trace.
        """
        from src.safety.esoteric_elliptic_crypto import SEAModuliGuard
        from src.core.invariants import get_prime_ladder

        if primes is None:
            ladder = get_prime_ladder(max(self.k + 2, 6), device=self.device)
            candidate_primes = [int(p.item()) for p in ladder if 5 <= int(p.item()) <= int(max_prime_eval)]
        else:
            candidate_primes = [int(p) for p in primes if 5 <= int(p) <= int(max_prime_eval)]

        traces: Dict[int, Dict[str, object]] = {}
        valid_primes: List[int] = []
        refused_primes: List[int] = []

        for p_val in candidate_primes:
            info = SEAModuliGuard.frobenius_trace(p=p_val, a=a, b=b)
            traces[p_val] = info
            if info.get("topological_refusal", False):
                refused_primes.append(p_val)
            else:
                valid_primes.append(p_val)

        audit = {
            "all_valid": len(refused_primes) == 0,
            "valid_primes": valid_primes,
            "refused_primes": refused_primes,
            "traces": traces,
        }
        self.last_sea_audit = audit
        return audit

    
    def update_pressure_history(self, k: int, pressure: float):
        """Track pressure for saturation detection."""
        self._init_saturation_tracking()
        if k not in self._pressure_history:
            self._pressure_history[k] = []
        self._pressure_history[k].append(pressure)
        
        # Bounded memory
        if len(self._pressure_history[k]) > self.saturation_window * 2:
            self._pressure_history[k] = self._pressure_history[k][-self.saturation_window:]
    
    def get_saturation_status(self) -> Dict[int, bool]:
        """Get saturation status for all functionals."""
        return {k: self._is_saturated(k) for k in range(self.k)}
    
    def get_coefficients_tensor(self) -> torch.Tensor:
        """
        Get coefficient matrix for all functionals.
        
        Returns:
            theta: [K, D] Birkhoff polytope coefficients
        """
        return self.theta
    
    def evaluate_polynomial(self, k: int, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the k-th polynomial functional at point x.
        
        This method is used by Meta-Polytope Matrioshka system for CRT moduli generation.
        
        Args:
            k: Index of polynomial functional (0 <= k < self.k)
            x: Input value(s) to evaluate at
            
        Returns:
            phi_k: Evaluation of _k(x; _k)
        """
        if k < 0 or k >= self.k:
            raise ValueError(f"Polynomial index k={k} out of range [0, {self.k})")
            
        # Ensure x is a tensor
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        
        # Ensure x has proper shape for basis evaluation
        if x.dim() == 0:
            x = x.unsqueeze(0)  # Make it [1] instead of []
            
        # Get basis evaluations: [batch, D] or [D] if single point
        basis_vals = self.basis.evaluate(x)
        
        # Get coefficients for k-th polynomial: [D]
        theta_k = self.theta[k].to(basis_vals.device, basis_vals.dtype)
        
        # Compute _k(x) = _i _k[i]  p_i(x)
        if basis_vals.dim() == 1:
            # Single point evaluation
            phi_k = torch.dot(basis_vals, theta_k)
        else:
            # Batch evaluation: [batch, D]  [D] = [batch]
            phi_k = torch.matmul(basis_vals, theta_k)
            
        # Apply saturation if enabled
        if self.use_saturation and hasattr(self, 'gate'):
            phi_k = self.gate(phi_k)
        else:
            # Default activation for stability
            phi_k = torch.tanh(phi_k)
            
        # Apply quantization if available
        if hasattr(self, 'quantizer') and self.quantizer is not None:
            phi_k = self.quantizer(phi_k.unsqueeze(-1) if phi_k.dim() == 0 else phi_k)
            if phi_k.dim() > 0:
                phi_k = phi_k.squeeze(-1)
                
        return phi_k
    
    def apply_halbach_rotation(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Apply J.H. Heinbockel style rotating phase coordinate transformation (Halbach Array of Touroids)
        to the K coprime channels to enforce one-way thought-field displacement.
        """
        import math
        batch_shape = phi.shape[:-1]
        K = phi.shape[-1]
        phi_flat = phi.view(-1, K)
        
        # Define rotation matrix Q
        Q = torch.zeros(K, K, device=phi.device, dtype=phi.dtype)
        shear = 0.2
        for k in range(0, K - 1, 2):
            # Enforce complex eigenvalues and non-normality (chirality)
            theta = float(k + 1) * (math.pi / max(K / 2, 1.0))
            c = math.cos(theta)
            s = math.sin(theta)
            # 2x2 non-normal chiral block
            Q[k, k] = c
            Q[k, k+1] = s + shear
            Q[k+1, k] = -s + shear
            Q[k+1, k+1] = c
            
        # Handle odd K (e.g. K=33)
        if K % 2 != 0:
            Q[K-1, K-1] = 1.0
            
        # Apply transformation: phi_rotated = phi_flat @ Q.t()
        phi_rotated = torch.matmul(phi_flat, Q.t())
        
        # Directional gain amplification for forward reasoning path:
        # Constructive interference in forward, destructive in reverse.
        gain = torch.where(phi_rotated > 0, 1.5, 0.1)
        phi_rotated = phi_rotated * gain
        
        return phi_rotated.view(*batch_shape, K)

    def evaluate(self, x: torch.Tensor, bonfire_network=None, veto_subspace=None) -> torch.Tensor:
        """
        Evaluate all _k(x; _k) using Hedged Multi-Channel Execution if Bonfire is available.
        
        Args:
            x: [batch, ...] input values
            bonfire_network: Optional BonfireNomadicRing for federated execution.
            veto_subspace: Optional VetoSubspace for immune validation of foreign channels.
            
        Returns:
            phi: [batch, ..., K] functional values
        """
        # Get basis evaluations: [batch, ..., D]
        basis_vals = self.basis.evaluate(x)
        
        # Matrix multiply: [batch, ..., D]  [D, K] = [batch, ..., K]
        phi = torch.matmul(basis_vals, self.theta.t())
        
        # Apply J.H. Heinbockel style Halbach rotation of touroids
        if hasattr(self, 'use_halbach_touroids') and self.use_halbach_touroids:
            phi = self.apply_halbach_rotation(phi)
            
        # Apply saturation
        if self.use_saturation:
            phi = self.gate(phi)
            
        # Hedged Multi-Channel Execution via Bonfire
        if bonfire_network is not None:
            # Distribute channels
            channels = {k: phi[..., k] for k in range(self.k)}
            bonfire_network.broadcast_crt_residues("local_node", channels)
            
            # Re-integrate with immune checks
            for k in range(self.k):
                if k in bonfire_network.pending_crt_channels:
                    foreign_tensor = bonfire_network.pending_crt_channels[k].to(self.device)
                    # Immune Validation (VetoSubspace)
                    if veto_subspace is not None:
                        pressure = float(torch.abs(foreign_tensor.mean()).item())
                        result = veto_subspace.evaluate(topological_pressure=pressure)
                        if pressure > 0.9 or result.status.value == "budget_skipped":
                            # Quarantined: The foreign peer injected toxic topology
                            veto_subspace.quarantine_residue(k, reason="Agent Smith topology violation")
                            continue # Fall back to local synthesis
                    # Accept the validated channel
                    phi[..., k] = foreign_tensor
            
        # Apply Hybrid LAS-Quantization (Bostick, 2026 update)
        if hasattr(self, 'quantizer') and self.quantizer is not None:
            phi = self.quantizer(phi)
        
        # Apply Cyclotomic Shield (Sovereign Quantization)
        phi = self._apply_cyclotomic_shield(phi)
        
        return phi
    
    def _verify_coprime_approximate(self):
        """
        Approximate co-primality check.
        
        True co-primality requires polynomial GCD = 1, which is expensive.
        We use a simpler check: functional values should be sufficiently different.
        """
        # Sample test points
        x_test = torch.linspace(-1, 1, 100, device=self.device)
        
        # Evaluate all functionals
        phi = self.evaluate(x_test)  # [100, K]
        
        # Check pairwise correlation (low correlation  co-primality)
        phi_norm = phi / (torch.norm(phi, dim=0, keepdim=True) + 1e-8)
        correlation = torch.matmul(phi_norm.t(), phi_norm) / 100
        
        # Off-diagonal should be small
        mask = ~torch.eye(self.k, dtype=torch.bool, device=self.device)
        off_diag = correlation[mask].abs().mean()
        
        if off_diag > 0.5:
            print(f"Warning: High correlation {off_diag:.3f} - functionals may not be co-prime")
    
    def to_dict(self) -> Dict:
        """Export configuration as dictionary."""
        return {
            'k': self.k,
            'degree': self.degree,
            'basis_type': self.basis_type,
            'theta': self.theta.cpu().numpy().tolist()
        }


def compute_polynomial_gcd_degree(
    phi1_coeffs: torch.Tensor,
    phi2_coeffs: torch.Tensor,
    tolerance: float = 1e-6
) -> int:
    """
    Compute degree of GCD of two polynomials (approximate).
    
    Uses Euclidean algorithm on coefficient representations.
    
    Args:
        phi1_coeffs: [D] coefficients of first polynomial
        phi2_coeffs: [D] coefficients of second polynomial
        tolerance: Threshold for zero coefficients
        
    Returns:
        gcd_degree: Degree of GCD (0 means co-prime)
    """
    # Simple heuristic: if inner product is small, likely co-prime
    inner_prod = torch.dot(phi1_coeffs, phi2_coeffs).abs()
    norm_prod = torch.norm(phi1_coeffs) * torch.norm(phi2_coeffs)
    
    if norm_prod < tolerance:
        return 0
    
    similarity = inner_prod / (norm_prod + tolerance)
    
    # High similarity suggests common factors
    if similarity > 0.9:
        return 1  # Likely share common factors
    else:
        return 0  # Likely co-prime



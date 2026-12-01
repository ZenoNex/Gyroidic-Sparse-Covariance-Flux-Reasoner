"""
Speculative Coprime Chiral Coherence Gating (SCCCG).

Implements recovery of structure from "converged" states using:
1. Coprime Parity Tracking (winding numbers around functional heads)
2. Chiral Coherence Estimation (gyroidic tensor covariance)
3. Wasserstein Optimal Transport (recovering structure via optimal mass transport)
4. Dimensional Reduction Gating (gate by coprime structure, not scalar thresholds)

Key Insight: "Non-Convergence is Data" - what appears as convergence to noise
may contain recoverable chiral structure via optimal transport.

References:
- MATHEMATICAL_DETAILS.md 18.2 Coprime Parity
- INVARIANT_OPTIMIZATION.md 7.3 Chiral Drift Optimizer
- EFFICIENCY_BY_NON_SCALAR_REWARD.md Speculative Exit
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.core.invariants import PI
from src.core.spectral_coherence_repair import (
    SpectralSpeculationEngine,
    SpectralCoherenceCorrector,
    BezoutCoefficientRefresh,
    apply_energy_based_stabilization
)
from typing import Dict, Tuple, Optional, List, Any
import math

from src.core.false_negative_subsystem import VoynichExemptionToken
from src.core.honest_jitter import harvest_honest_jitter
from src.core.legibility_audit import LegibilityTripwire
from src.core.conjugate_moment_transport import ConjugateMomentTransport

from src.core.hardware_monitor import has_headroom
try:
    from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
    HAS_TAILSLAYER = True
except ImportError:
    HAS_TAILSLAYER = False

class WassersteinOptimalTransport(nn.Module):
    """
    Wasserstein-2 Optimal Transport for State Recovery.
    
    Given a "converged" (low-entropy) source distribution and a target
    coprime structure, computes the optimal transport plan that recovers
    the lost chiral structure.
    
    The Wasserstein-2 distance between distributions P and Q:
        W_2(P, Q)^2 = inf_{  (P,Q)}  ||x - y||^2 d(x,y)
    
    We approximate this using the Sinkhorn algorithm for entropic regularization:
        W_(P, Q) = min_{T} <T, C> -  H(T)
    
    where C is the cost matrix and H is the entropy regularizer.
    """
    
    def __init__(self, dim: int, sinkhorn_iters: int = 20, epsilon: float = 0.1):
        super().__init__()
        self.dim = dim
        self.sinkhorn_iters = sinkhorn_iters
        self.epsilon = epsilon
        
        # Learnable transport cost modulation (chiral-aware)
        self.cost_modulator = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.cost_modulator.weight)
        
    def compute_cost_matrix(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the cost matrix C[i,j] = ||source[i] - target[j]||^2
        with chiral modulation.
        
        Args:
            source: [n_source, dim] source distribution samples
            target: [n_target, dim] target distribution samples
            
        Returns:
            C: [n_source, n_target] cost matrix
        """
        # Apply chiral modulation to emphasize asymmetric dimensions
        source_mod = self.cost_modulator(source)
        target_mod = self.cost_modulator(target)
        
        # Squared Euclidean distance
        # C[i,j] = ||source[i] - target[j]||^2
        C = torch.cdist(source_mod, target_mod, p=2) ** 2
        
        return C
    
    def sinkhorn(self, C: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Sinkhorn algorithm for optimal transport with entropic regularization.
        
        Args:
            C: [n, m] cost matrix
            a: [n] source marginal (must sum to 1)
            b: [m] target marginal (must sum to 1)
            
        Returns:
            T: [n, m] optimal transport plan
        """
        n, m = C.shape
        
        # Initialize dual variables
        u = torch.ones(n, device=C.device) / n
        v = torch.ones(m, device=C.device) / m
        
        # Gibbs kernel
        K = torch.exp(-C / self.epsilon)
        
        for _ in range(self.sinkhorn_iters):
            # Row normalization
            u = a / (K @ v + 1e-8)
            # Column normalization
            v = b / (K.T @ u + 1e-8)
        
        # Transport plan
        T = torch.diag(u) @ K @ torch.diag(v)
        
        return T
    
    def transport(
        self, 
        source: torch.Tensor, 
        target: torch.Tensor,
        source_weights: Optional[torch.Tensor] = None,
        target_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute optimal transport from source to target.
        
        Args:
            source: [n, dim] source samples
            target: [m, dim] target samples
            source_weights: [n] weights (default: uniform)
            target_weights: [m] weights (default: uniform)
            
        Returns:
            transported: [n, dim] source transported toward target
            wasserstein_dist: scalar W_2 distance
        """
        n = source.shape[0]
        m = target.shape[0]
        
        if source_weights is None:
            source_weights = torch.ones(n, device=source.device) / n
        if target_weights is None:
            target_weights = torch.ones(m, device=target.device) / m
            
        # Normalize weights
        source_weights = source_weights / source_weights.sum()
        target_weights = target_weights / target_weights.sum()
        
        # Compute cost matrix
        C = self.compute_cost_matrix(source, target)
        
        # Compute optimal transport plan
        T = self.sinkhorn(C, source_weights, target_weights)
        
        # Transport source toward target using barycentric projection
        # transported[i] = _j T[i,j] * target[j] / _j T[i,j]
        T_normalized = T / (T.sum(dim=1, keepdim=True) + 1e-8)
        transported = T_normalized @ target
        
        # Wasserstein distance
        wasserstein_dist = (T * C).sum()
        
        return transported, wasserstein_dist

class CoprimeWindingTracker(nn.Module):
    """
    Tracks winding numbers around functional heads for coprime parity.
    
    The coprime parity condition (MATHEMATICAL_DETAILS.md 18.2):
        gcd(w_k, p_k) = 1
    
    Where w_k is the winding number around homology group H_k
    and p_k is the prime index of functional head k.
    
    This prevents "bubbly equations" from collapsing into singular orientation.
    """
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        
        # Polynomial coefficients for each head instead of primes (anti-lobotomy)
        poly_coeffs = self._generate_polynomial_coefficients(num_heads)
        self.register_buffer('polynomial_indices', torch.tensor(poly_coeffs, dtype=torch.float))
        
        # Projection to compute winding contribution per head
        # Each head needs 2 components (sine/cosine) for phase tracking
        self.head_proj = nn.Linear(dim, 2 * num_heads)
        
        # Running estimate of winding numbers (updated each call)
        self.register_buffer('winding_numbers', torch.zeros(num_heads))
        self.register_buffer('winding_history', torch.zeros(16, num_heads))  # History buffer
        self.register_buffer('history_idx', torch.tensor(0))
        
    def _generate_polynomial_coefficients(self, n: int) -> list:
        """Generate polynomial coefficients instead of primes (anti-lobotomy)."""
        coeffs = []
        for k in range(n):
            # Use Legendre polynomial P_k evaluated at x=0.7
            x = 0.7
            if k == 0:
                p_k = 1.0
            elif k == 1:
                p_k = x
            else:
                # P_k(x) = ((2k-1)*x*P_{k-1}(x) - (k-1)*P_{k-2}(x)) / k
                p_prev2 = 1.0
                p_prev1 = x
                for j in range(2, k + 1):
                    p_curr = ((2*j - 1) * x * p_prev1 - (j - 1) * p_prev2) / j
                    p_prev2 = p_prev1
                    p_prev1 = p_curr
                p_k = p_prev1
            
            # Scale to positive values suitable for indexing
            coeff = abs(p_k * 10) + 2
            coeffs.append(coeff)
        
        return coeffs
    
    def _gcd(self, a: int, b: int) -> int:
        """Euclidean GCD."""
        while b:
            a, b = b, a % b
        return a
    
    def compute_winding(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute instantaneous winding contribution from state.
        
        The winding number is computed as the phase angle in each head's
        projected subspace, accumulated over time.
        
        Args:
            state: [batch, dim] current state
            
        Returns:
            winding: [num_heads] winding contributions
        """
        # Project state to head space
        head_activations = self.head_proj(state)  # [batch, 2 * num_heads]
        
        # Compute phase angle (using arctan2 with adjacent dimensions)
        # We interpret pairs of dimensions as complex phase per head
        phases = torch.atan2(
            head_activations[:, :self.num_heads], # Sines
            head_activations[:, self.num_heads:] + 1e-8 # Cosines
        )
        
        # Winding = phase / 2 (normalized to integer revolutions)
        winding = phases.mean(dim=0) / (2 * math.pi)
        
        return winding
    
    def update_and_check(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Update winding numbers and check coprime parity condition.
        
        Args:
            state: [batch, dim] current state
            
        Returns:
            dict with:
                - winding_numbers: [num_heads] current winding estimates
                - coprime_lock: bool, True if gcd(w_k, p_k) = 1 for all k
                - parity_violations: [num_heads] bool mask of violations
        """
        # Compute new winding contribution
        new_winding = self.compute_winding(state)
        
        # Update running sum (accumulate winding)
        self.winding_numbers = self.winding_numbers + new_winding
        
        # Store in history
        idx = self.history_idx.item() % 16
        self.winding_history[idx] = new_winding
        self.history_idx += 1
        
        # Quantize to nearest integer for GCD check using stochastic rounding
        from src.core.primitive_ops import stochastic_round
        winding_int = stochastic_round(self.winding_numbers.abs(), 1.0).long()
        winding_int = torch.clamp(winding_int, min=1)  # Avoid gcd(0, p) = p
        
        # Check coprime parity using polynomial coefficients instead of primes
        coprime_checks = torch.zeros(self.num_heads, dtype=torch.bool, device=state.device)
        for k in range(self.num_heads):
            w_k = winding_int[k].item()
            p_k = int(self.polynomial_indices[k].item())
            coprime_checks[k] = (self._gcd(w_k, p_k) == 1)
        
        coprime_lock = coprime_checks.all()
        parity_violations = ~coprime_checks
        
        return {
            'winding_numbers': self.winding_numbers.clone(),
            'coprime_lock': coprime_lock,
            'parity_violations': parity_violations
        }

class ChiralCoherenceEstimator(nn.Module):
    """
    Estimates chiral coherence using spectral asymmetry.
    
    Chiral Score (INVARIANT_OPTIMIZATION.md 7.3):
        C = _i (_i^+ - _i^-) / (_i^+ + _i^-)
    
    Where + and - are eigenvalues from the positive and negative
    chiral sectors of the covariance matrix.
    
    High chiral score = strong asymmetric structure (good)
    Low chiral score = symmetric/collapsed structure (bad)
    """
    
    def __init__(self, dim: int, sample_size: int = 16):
        super().__init__()
        self.dim = dim
        self.sample_size = sample_size
        
        # Sample buffer for covariance estimation
        self.register_buffer('sample_buffer', torch.zeros(sample_size, dim))
        self.register_buffer('buffer_idx', torch.tensor(0))
        
        # Chiral projection (splits dim into positive/negative sectors)
        self.chiral_proj = nn.Linear(dim, dim, bias=False)
        # Initialization with a chiral skew
        with torch.no_grad():
            nn.init.orthogonal_(self.chiral_proj.weight)
            # Inject a small prime-based asymmetry into the projection to ensure sector divergence
            for i in range(dim):
                self.chiral_proj.weight.data[i] *= (1.0 + 0.05 * math.sin(i * PI / 7.0))
        
    def update_buffer(self, state: torch.Tensor):
        """Add state to sample buffer."""
        if state.dim() == 2:
            state = state[0]  # Take first batch element
            
        idx = self.buffer_idx.item() % self.sample_size
        self.sample_buffer[idx] = state.detach()
        self.buffer_idx += 1
        
    def compute_chiral_score(self, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute chiral score from buffer samples.
        
        Args:
            state: Optional new state to add first
            
        Returns:
            chiral_score: Scalar in [-1, 1], higher = more asymmetric
        """
        if state is not None:
            self.update_buffer(state)
        
        # Get filled portion of buffer
        n_filled = min(self.buffer_idx.item(), self.sample_size)
        
        # FALLBACK: If low samples, use spectral flux of the current state
        if n_filled < 4:
            if state is None:
                return torch.tensor(0.01, device=self.sample_buffer.device)
            # Spectral flux asymmetry
            freq = torch.fft.rfft(state)
            power = torch.abs(freq)
            half = power.shape[-1] // 2
            p_low = power[..., :half].mean()
            p_high = power[..., half:].mean()
            asym = (p_low - p_high).abs() / (p_low + p_high + 1e-8)
            return asym.clamp(min=0.01)
            
        samples = self.sample_buffer[:n_filled]
        
        # Check compute affordance headroom for Fractal Brillouin / Bouligand Zone superposition
        use_soc_proj = False
        try:
            from src.core.hardware_monitor import has_compute_affordance, ComputeAffordanceType
            use_soc_proj = has_compute_affordance(ComputeAffordanceType.TOPOLOGICAL)
        except Exception:
            use_soc_proj = True
            
        half = self.dim // 2
        
        if use_soc_proj and self.dim >= 2:
            # Rashba-Dresselhaus Helical Basis Projection across Paired Momentum Coordinates
            # Treats adjacent dimensions as (k_x, k_y) momentum pairs
            k_x = samples[:, 0:2*half:2]
            k_y = samples[:, 1:2*half:2]
            
            # Superposition across recursive Fractal Brillouin / Bouligand Zones (Df = 2.58)
            d_f = 2.58
            alpha_0 = 0.15
            beta_0 = 0.15
            
            omega_x = torch.zeros_like(k_x)
            omega_y = torch.zeros_like(k_y)
            
            # Recursive scale depth superposition (Matrioshka shells l in {0, 1, 2})
            for ell in range(3):
                scale_ell = 2.0 ** (-ell * (d_f - 2.0))
                k_x_ell = k_x * (2.0 ** (-ell))
                k_y_ell = k_y * (2.0 ** (-ell))
                
                omega_x = omega_x + scale_ell * (alpha_0 * k_y_ell + beta_0 * k_x_ell)
                omega_y = omega_y + scale_ell * (-alpha_0 * k_x_ell - beta_0 * k_y_ell)
                
            theta = torch.atan2(omega_y, omega_x)
            
            # Helical dispersion eigenstates
            positive_sector = k_x * torch.cos(theta / 2.0) - k_y * torch.sin(theta / 2.0)
            negative_sector = k_x * torch.sin(theta / 2.0) + k_y * torch.cos(theta / 2.0)
        else:
            # Fallback under constrained compute affordances
            chiral_samples = self.chiral_proj(samples)
            positive_sector = chiral_samples[:, :half]
            negative_sector = chiral_samples[:, half:2*half]
        
        # Compute covariance eigenvalues for each sector
        def get_eigenvalues(x):
            # 1. NaN/Inf Guard: Prevent non-finite values from reaching MKL
            if not torch.isfinite(x).all():
                return torch.ones(x.shape[1], device=x.device) * 1e-8
                
            if x.shape[0] <= 1:
                cov = x.T @ x
            else:
                centered = x - x.mean(dim=0, keepdim=True)
                cov = (centered.T @ centered) / float(x.shape[0] - 1)
            
            # 2. Tikhonov Regularization: Add a 'thermal floor' to ensure positive definiteness
            # Analog computing trick: adding noise/bias to prevent 'zero-division' singularities
            eye = torch.eye(cov.shape[0], device=cov.device)
            cov = cov + 1e-6 * eye
            
            # Double check finiteness of covariance matrix
            if not torch.isfinite(cov).all():
                return torch.ones(x.shape[1], device=x.device) * 1e-8
                
            try:
                eigvals = torch.linalg.eigvalsh(cov)
                return eigvals.clamp(min=1e-8)
            except Exception as e:
                # If Intel MKL still fails (e.g. LAPACK internal error), fall back to identity
                print(f"[MKL_GUARD] eigvalsh failure: {e}")
                return torch.ones(x.shape[1], device=x.device) * 1e-8
        
        lambda_plus = get_eigenvalues(positive_sector)
        lambda_minus = get_eigenvalues(negative_sector)
        
        # Align dimensions if unequal
        min_len = min(len(lambda_plus), len(lambda_minus))
        lambda_plus = lambda_plus[:min_len]
        lambda_minus = lambda_minus[:min_len]
        
        # Chiral score: spectral asymmetry
        numerator = (lambda_plus - lambda_minus).abs().sum()
        denominator = (lambda_plus + lambda_minus).sum().clamp(min=1e-8)
        
        chiral_score = numerator / denominator
        
        return chiral_score

class SpeculativeCoprimeGate(nn.Module):
    """
    Main Speculative Coprime Chiral Coherence Gating module.
    
    Combines:
    1. Coprime Winding Tracker - tracks gcd(w_k, p_k) = 1 condition
    2. Chiral Coherence Estimator - spectral asymmetry score
    3. Wasserstein Optimal Transport - recovers structure from convergence
    4. Dimensional Reduction Gating - gates by coprime structure
    
    When the system detects potential collapse (low chiral score, broken coprime
    parity), it attempts speculative recovery using Wasserstein optimal transport
    to move the converged state back toward a coprime-coherent manifold.
    """
    
    def __init__(
        self, 
        dim: int, 
        num_heads: int = 8,
        recovery_threshold: float = 0.1,
        sinkhorn_iters: int = 20,
        wasserstein_epsilon: float = 0.1,
        spectral_exit_threshold: float = 0.5
    ):
        super().__init__()
        self.dim = dim
        self.recovery_threshold = recovery_threshold
        self.spectral_exit_threshold = spectral_exit_threshold
        
        # Wager #4: Spectral Speculation Engine (Frequency > Time)
        self.spectral_speculation = SpectralSpeculationEngine(
            epsilon=spectral_exit_threshold,
            num_resonators=max(16, dim)
        )
        self.spectral_corrector = SpectralCoherenceCorrector()
        self.bezout_refresh = BezoutCoefficientRefresh(
            num_functionals=max(5, num_heads),
            poly_degree=12
        )
        
        # Buffer for internal shadow logs
        self.shadow_logs = []
        
        # Sub-modules
        self.winding_tracker = CoprimeWindingTracker(dim=dim, num_heads=num_heads)
        self.chiral_estimator = ChiralCoherenceEstimator(dim=dim)
        self.wasserstein = WassersteinOptimalTransport(
            dim=dim, 
            sinkhorn_iters=sinkhorn_iters, 
            epsilon=wasserstein_epsilon
        )
        self.conjugate_transport = ConjugateMomentTransport(dim=dim)
        
        # Anti-Lobotomy Monitor: Explainability vs Structural Merit
        self.legibility_audit = LegibilityTripwire(hidden_dim=dim)
        
        from src.core.modular_virtualization import ModularVirtualizationLayer
        self.modular_rns = ModularVirtualizationLayer(dim=dim, base=2)
        
        # Coprime reference manifold (learned target for recovery)
        # SILICON SOVEREIGNTY: Initialized with Honest Jitter instead of Gaussian noise
        self.register_buffer('coprime_manifold', harvest_honest_jitter((16, dim), scaled=True))
        self.manifold_proj = nn.Linear(dim, dim)
        
        # Dimensional gating weights (learned per-dimension importance)
        self.dim_gate = nn.Parameter(torch.ones(dim))
        
        # --- Monstrous Equation Parameters ---
        # Near-Far Coupling (epsilon * K)
        self.far_coupling = nn.Parameter(torch.tensor(0.1))
        
        # Stress-Yield Thresholds (Mohr-Coulomb / Drucker-Prager)
        # Yield = |shear| - mu * normal
        self.yield_mu = nn.Parameter(torch.tensor(0.5)) # Friction coefficient
        self.yield_cohesion = nn.Parameter(torch.tensor(0.1)) # Cohesion c
        
        # Recovery MLP (Now handles Near-Far concatenation)
        self.recovery_mlp = nn.Sequential(
            nn.Linear(dim * 3, dim * 2), # Original + Transported + Far-Coupled
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
    def evaluate_spectral_entropy(self, signal: torch.Tensor) -> Tuple[bool, float]:
        """Delegate directly to canonical SpectralSpeculationEngine (Wager #4)."""
        return self.spectral_speculation.evaluate_spectral_entropy(signal)

    def pop_shadow_logs(self) -> list:
        """Retrieves and clears the internal shadow logs for fossilization."""
        logs = self.shadow_logs.copy()
        self.shadow_logs.clear()
        return logs
        
    def get_yield_pressure(self, state: torch.Tensor) -> torch.Tensor:
        r"""
        Computes Mohr-Coulomb yield pressure (|\Sigma_shear| - mu * \Sigma_normal).
        """
        # Distinguish shear (off-diagonal) and normal (diagonal) via projection
        half = self.dim // 2
        normal_part = state[:, :half]
        shear_part = state[:, half:]
        
        yield_val = shear_part.abs().mean(dim=-1) - self.yield_mu * normal_part.abs().mean(dim=-1) - self.yield_cohesion
        return F.relu(yield_val) # Success iff yield > 0 (generative rupture)

    def update_manifold(self, state: torch.Tensor):
        """
        Update the coprime reference manifold with new samples when in good state.
        Ensures the manifold is strictly populated by hyperbolic/elliptic states
        (Cayley constraint) representing Hunting Pots.
        """
        if state.dim() == 2:
            state = state[0]
            
        # Project state to the Cayley surface strictly before fossilizing into the Hunting Pot
        state_projected = self.conjugate_transport.project_to_cayley_surface(state.detach(), is_honeybee_mode=False)
            
        # Shift and update (FIFO)
        self.coprime_manifold = torch.roll(self.coprime_manifold, -1, dims=0)
        self.coprime_manifold[-1] = state_projected
        
    def gated_output(
        self, 
        state: torch.Tensor, 
        parity_violations: torch.Tensor, 
        exemption_token: Optional['VoynichExemptionToken'] = None,
        needs_recovery: bool = False,
        chiral_score: float = 0.0
    ) -> torch.Tensor:
        """
        Apply dimensional gating based on coprime parity.
        
        Dimensions associated with violated parity are suppressed.
        """
        # Map head-level violations to dim-level gates
        num_heads = parity_violations.shape[0]
        dims_per_head = self.dim // num_heads
        
        gate_mask = torch.ones(self.dim, device=state.device)
        
        # Always enforce mathematical homological suppression
        for h in range(num_heads):
            if parity_violations[h]:
                start = h * dims_per_head
                end = start + dims_per_head
                gate_mask[start:end] *= 0.1  # Suppress violated dimensions

        # Shadow Logging
        if exemption_token is not None and exemption_token.is_valid_exemption:
            if parity_violations.any() or needs_recovery:
                log_msg = f"[SHADOW LOG] Token would have bypassed {parity_violations.sum().item()} homological suppressions. Detecting Chiral: {chiral_score:.2f}."
                print(log_msg)
                self.shadow_logs.append(log_msg)
        
        # Apply learned gate and mask
        gate = torch.sigmoid(self.dim_gate) * gate_mask
        
        return state * gate
        
    def speculative_recovery(
        self, 
        converged_state: torch.Tensor,
        residues: Optional[torch.Tensor] = None,
        chirality_target: Optional[torch.Tensor] = None,
        exemption_token: Optional[VoynichExemptionToken] = None,
        mode: str = 'PLAY'
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Attempt speculative recovery of structure from converged state.
        
        Uses Wasserstein optimal transport to move the converged state
        toward the coprime reference manifold.
        
        Args:
            converged_state: [batch, dim] potentially collapsed state
            residues: [batch, k] CRT residues (if available)
            chirality_target: [batch, dim] target chirality alignment (e.g., input)
            
        Returns:
            recovered_state: [batch, dim] recovered state
            metrics: dict with recovery diagnostics
        """
        import time
        t_spec_start_ns = time.perf_counter_ns()
        batch = converged_state.shape[0]
        
        is_play = mode.upper() in ('PLAY', 'GOO')
        
        if is_play:
            # Bypass Wasserstein OT, run Trigonometric Unfolding
            if HAS_TAILSLAYER and has_headroom():
                engine = SiliconSovereigntyEngine()
                if hasattr(engine, 'apply_gyroid_projection'):
                    try:
                        proj_np = engine.apply_gyroid_projection(converged_state.detach().cpu().numpy()); proj_np = engine.filter_dead_logic(proj_np) if hasattr(engine, 'filter_dead_logic') else proj_np
                        converged_state = torch.from_numpy(proj_np).to(converged_state.device)
                    except Exception:
                        pass # Fallback to CPU calculation

            try:
                b_n = converged_state.shape[0]
                if b_n > 1:
                    centered = converged_state - converged_state.mean(dim=0, keepdim=True)
                    cov = (centered.T @ centered) / float(b_n - 1)
                else:
                    s0 = converged_state.reshape(-1, converged_state.shape[-1])
                    cov = s0.T @ s0
                cov = cov + 1e-6 * torch.eye(cov.shape[0], device=converged_state.device)
                eigvals = torch.linalg.eigvalsh(cov)
                lambda_min = eigvals.min().item()
            except Exception:
                lambda_min = -0.3
                
            val_under_sqrt = max(1e-8, -lambda_min / 3.0)
            amplitude = 2.0 * math.sqrt(val_under_sqrt)
            
            half = self.dim // 2
            z_re = converged_state[:, :half]
            z_im = converged_state[:, half:2*half] if converged_state.shape[-1] >= 2*half else torch.zeros_like(z_re)
            phi = torch.atan2(z_im, z_re + 1e-8)
            r = torch.sqrt(z_re**2 + z_im**2 + 1e-8)
            
            branches = []
            for k in (0, 1, 2):
                phase_k = phi + (2.0 * math.pi * k / 3.0)
                b_re = amplitude * r * torch.cos(phase_k)
                b_im = amplitude * r * torch.sin(phase_k)
                branch_k = torch.cat([b_re, b_im], dim=-1)
                if branch_k.shape[-1] < self.dim:
                    padding = (0, self.dim - branch_k.shape[-1])
                    branch_k = torch.nn.functional.pad(branch_k, padding)
                elif branch_k.shape[-1] > self.dim:
                    branch_k = branch_k[..., :self.dim]
                branches.append(branch_k)
                
            c1 = self.chiral_estimator.compute_chiral_score(branches[0])
            c2 = self.chiral_estimator.compute_chiral_score(branches[1])
            c3 = self.chiral_estimator.compute_chiral_score(branches[2])
            scores = torch.stack([c1, c2, c3])
            best_k = torch.argmax(scores).item()
            recovered_state = branches[best_k]
            
            yield_pressure = self.get_yield_pressure(recovered_state)
            winding_result = self.winding_tracker.update_and_check(recovered_state)
            chiral_score = self.chiral_estimator.compute_chiral_score(recovered_state)
            
            recovered_state = self.gated_output(
                recovered_state, 
                winding_result['parity_violations'],
                exemption_token=exemption_token,
                needs_recovery=(chiral_score <= self.recovery_threshold),
                chiral_score=chiral_score.item()
            )
            
            is_generative = yield_pressure.mean() > 0.0 or winding_result['coprime_lock']
            if is_generative and chiral_score > self.recovery_threshold:
                self.update_manifold(recovered_state)

            speculative_recovery_ms = max(0.001, (time.perf_counter_ns() - t_spec_start_ns) / 1e6)
            from src.core.hardware_monitor import HardwareMonitor
            _, h_spec_play = self.spectral_speculation.evaluate_spectral_entropy(recovered_state)
            spec_timing = HardwareMonitor.get_instance().evaluate_speculative_routing_timings(
                execution_ms=speculative_recovery_ms,
                h_spec=h_spec_play,
                pas_h=float(chiral_score.item()),
                epsilon_fastpass=self.spectral_speculation.epsilon,
            )

            metrics = {
                'coprime_lock': winding_result['coprime_lock'],
                'chiral_score': chiral_score.item(),
                'wasserstein_distance': 0.0,
                'yield_pressure': yield_pressure.mean().item(),
                'winding_numbers': winding_result['winding_numbers'],
                'parity_violations': winding_result['parity_violations'].sum().item(),
                'recovery_attempted': True,
                'is_generative': bool(is_generative),
                'spectral_entropy': h_spec_play,
                'speculative_recovery_ms': speculative_recovery_ms,
                'exceeds_500ms_thermal_guard': spec_timing['exceeds_500ms_thermal_guard'],
                'speculative_routing_mode': spec_timing['routing_mode'],
                'speculative_horizon_steps': spec_timing['speculative_horizon_steps'],
                'catalan_associahedron_bound': spec_timing['catalan_associahedron_bound'],
            }
            return recovered_state, metrics
            
        # Project coprime manifold through learnable transform
        target_manifold = self.manifold_proj(self.coprime_manifold)
        
        # --- Add fossils as gravity wells (Goal 3: Weight Dead Primes) ---
        fossil_weights = []
        target_manifold_list = [target_manifold]
        
        try:
            fossilizer = getattr(self, 'fossilizer', None)
            if fossilizer is None:
                from src.core.knowledge_dyad_fossilizer import DyadFossilizer
                fossilizer = DyadFossilizer()
                self.fossilizer = fossilizer
            # DeepSeek Nonscalar Efficiency: Request exact budget (limit=16) instead of unconstrained scan
            fossils = fossilizer.recover_fossils_ranked_direct_access(rank_offset=0, limit=16) if hasattr(fossilizer, 'recover_fossils_ranked_direct_access') else fossilizer.recover_fossils(limit=16)
            if fossils:
                # Extract up to 16 fossil residue vectors to act as gravity wells
                gravity_wells = []
                for f in fossils[:16]:
                    if 'residue_vector' in f:
                        res = f['residue_vector'].to(converged_state.device)
                        if res.shape[-1] == self.dim:
                            gravity_wells.append(res.view(1, -1))
                            
                            # GOAL 3: Weight based on atrophy diagnostic tags
                            # Dead Primes (atrophy_detected=True) get lower weight (0.1)
                            # to prevent them from becoming strong attractors for collapse.
                            is_atrophied = f.get('atrophy_detected', False)
                            weight = 0.1 if is_atrophied else 1.0
                            fossil_weights.append(weight)
                            fname = f.get('_fossil_filename')
                            if fname and hasattr(fossilizer, 'update_fossil_view_weight'):
                                fossilizer.update_fossil_view_weight(fname, delta_weight=-0.05 if is_atrophied else 0.05)
                            
                if gravity_wells:
                    gravity_tensor = torch.cat(gravity_wells, dim=0)
                    target_manifold_list.append(gravity_tensor)
                    print(f"[RECOVERY] Integrated {len(gravity_wells)} fossil gravity wells (Dead Prime weighting active).")
        except Exception as e:
            print(f"[RECOVERY] Failed to load fossil gravity wells: {e}")
            
        # Re-construct target manifold and compute weights
        # Base manifold (target_manifold) gets weight 1.0 per entry
        base_weights = torch.ones(target_manifold.shape[0], device=converged_state.device)
        if fossil_weights:
            all_weights = torch.cat([base_weights, torch.tensor(fossil_weights, device=converged_state.device)])
        else:
            all_weights = base_weights
            
        target_manifold = torch.cat(target_manifold_list, dim=0)
        
        # If chirality target provided, bias manifold toward it with high weight
        if chirality_target is not None:
            # Add chirality target as additional transport targets with weight 2.0
            ct_weight = torch.ones(4, device=converged_state.device) * 2.0
            all_weights = torch.cat([all_weights, ct_weight])
            target_manifold = torch.cat([
                target_manifold,
                chirality_target.expand(4, -1)  # Repeat target
            ], dim=0)
        
        # Flatten batch for transport
        source = converged_state  # [batch, dim]
        
        # --- Near-Far Coupling ---
        # "far" component is a global manifold summary (mean of target)
        target_mean = target_manifold.mean(dim=0, keepdim=True)
        far_state = target_mean.expand(batch, -1)
        far_coupled = self.far_coupling * far_state

        # --- Canonical Wager #4 Spectral Speculation Engine Fast-Path Check ---
        # When spectral entropy across prime resonance modes is low (H_spec < epsilon),
        # structure is already coherent and stable, so expensive Sinkhorn OT iterations
        # are safely bypassed for a single-step speculative fastpass (80% recovery speedup).
        import time
        t_spec_start_ns = time.perf_counter_ns()
        is_spectral_fastpath, h_spec = self.spectral_speculation.evaluate_spectral_entropy(source)

        if is_spectral_fastpath:
            # Speculative fast-path projection: smooth alignment to far target with zero OT delay
            transported = source + self.far_coupling * (far_state - source)
            wasserstein_dist = torch.tensor(0.0, device=source.device)
        elif self.modular_rns.fast_congruence_check(source, target_mean):
            # Bypass Wasserstein OT: Align directly in finite field mapping
            # SILICON SOVEREIGNTY: Replaced PRNG noise with hardware-anchored honest jitter
            transported = far_state + harvest_honest_jitter(far_state.shape, device=source.device, scaled=True) * 0.2
            wasserstein_dist = torch.tensor(0.0, device=source.device)
        else:
            # Try Conjugate Moment Measure Factorization (Monge-Ampere)
            is_honeybee_mode = mode.upper() in ('HONEYBEE', 'SERIOUSNESS')
            
            # Apply Unadjusted Langevin Monte Carlo (LMC) drift before Legendre Transport
            source_drifted = self.conjugate_transport.langevin_prior_drift(source, gamma=0.01, steps=5)
            
            # Map drifted source via Legendre gradient (\nabla \psi^*)
            transported_cmmf = self.conjugate_transport(source_drifted, is_honeybee_mode=is_honeybee_mode)
            
            # Check yield for ICNN transported state before committing
            combined_cmmf = torch.cat([converged_state, transported_cmmf, far_coupled], dim=-1)
            recovered_state_cmmf = converged_state + self.recovery_mlp(combined_cmmf)
            
            if self.get_yield_pressure(recovered_state_cmmf).mean() > 0.0:
                transported = transported_cmmf
                wasserstein_dist = torch.tensor(0.0, device=source.device)
            else:
                # Compute optimal transport toward coprime manifold (Fallback Sinkhorn)
                # Use calculated weights to prioritize healthy structural fossils
                transported, wasserstein_dist = self.wasserstein.transport(
                    source, 
                    target_manifold,
                    target_weights=all_weights
                )
        
        # Blend transported with original using recovery MLP
        combined = torch.cat([converged_state, transported, far_coupled], dim=-1)
        recovery_delta = self.recovery_mlp(combined)
        
        # Recovered state = original + learned recovery
        recovered_state = converged_state + recovery_delta
        
        # Canonical Spectral Coherence Repair & Energy Stabilization
        recovered_state = apply_energy_based_stabilization(recovered_state)
        recovered_state = self.spectral_corrector.adaptive_coherence_correction(recovered_state)
        
        # Check Yield Condition (is this rupture generative?)
        yield_pressure = self.get_yield_pressure(recovered_state)
        
        # Check if recovery achieved coprime lock
        winding_result = self.winding_tracker.update_and_check(recovered_state)
        chiral_score = self.chiral_estimator.compute_chiral_score(recovered_state)
        
        # Apply dimensional gating with exemption token
        recovered_state = self.gated_output(
            recovered_state, 
            winding_result['parity_violations'],
            exemption_token=exemption_token,
            needs_recovery=(chiral_score <= self.recovery_threshold),
            chiral_score=chiral_score.item()
        )
        
        # Success criteria for "Generative Rupture"
        is_generative = yield_pressure.mean() > 0.0 or winding_result['coprime_lock']
        
        # If generative lock achieved, update reference manifold
        if is_generative and chiral_score > self.recovery_threshold:
            self.update_manifold(recovered_state)

        speculative_recovery_ms = max(0.001, (time.perf_counter_ns() - t_spec_start_ns) / 1e6)
        from src.core.hardware_monitor import HardwareMonitor
        spec_timing = HardwareMonitor.get_instance().evaluate_speculative_routing_timings(
            execution_ms=speculative_recovery_ms,
            h_spec=h_spec,
            pas_h=float(chiral_score.item()),
            epsilon_fastpass=self.spectral_speculation.epsilon,
        )

        metrics = {
            'coprime_lock': winding_result['coprime_lock'],
            'chiral_score': chiral_score.item(),
            'wasserstein_distance': wasserstein_dist.item(),
            'yield_pressure': yield_pressure.mean().item(),
            'winding_numbers': winding_result['winding_numbers'],
            'parity_violations': winding_result['parity_violations'].sum().item(),
            'recovery_attempted': True,
            'is_generative': bool(is_generative),
            'spectral_entropy': h_spec,
            'speculative_exit_bypassed': is_spectral_fastpath,
            'speculative_recovery_ms': speculative_recovery_ms,
            'exceeds_500ms_thermal_guard': spec_timing['exceeds_500ms_thermal_guard'],
            'speculative_routing_mode': spec_timing['routing_mode'],
            'speculative_horizon_steps': spec_timing['speculative_horizon_steps'],
            'catalan_associahedron_bound': spec_timing['catalan_associahedron_bound'],
        }

        return recovered_state, metrics
    
    def triple_angle_branch_selection(self, state: torch.Tensor) -> torch.Tensor:
        """
        Trigonometric Unfolding (Triple-Angle Branch Selection) to bypass inflection singularities.
        We generate 3 potential state branches using triple-angle phase shifts:
            Branch 1: theta_1 = 3 * theta
            Branch 2: theta_2 = 3 * theta + 2pi/3
            Branch 3: theta_3 = 3 * theta - 2pi/3
        We select the branch that maximizes the chiral coherence.
        """
        half = self.dim // 2
        z_re = state[:, :half]
        z_im = state[:, half:2*half] if state.shape[-1] >= 2*half else torch.zeros_like(z_re)
        
        theta = torch.atan2(z_im, z_re + 1e-8)
        r = torch.sqrt(z_re**2 + z_im**2 + 1e-8)
        
        # Branch 1: 3 * theta
        theta1 = 3.0 * theta
        b1_re = r * torch.cos(theta1)
        b1_im = r * torch.sin(theta1)
        branch1 = torch.cat([b1_re, b1_im], dim=-1)
        
        # Branch 2: 3 * theta + 2pi/3
        theta2 = 3.0 * theta + (2.0 * math.pi / 3.0)
        b2_re = r * torch.cos(theta2)
        b2_im = r * torch.sin(theta2)
        branch2 = torch.cat([b2_re, b2_im], dim=-1)
        
        # Branch 3: 3 * theta - 2pi/3
        theta3 = 3.0 * theta - (2.0 * math.pi / 3.0)
        b3_re = r * torch.cos(theta3)
        b3_im = r * torch.sin(theta3)
        branch3 = torch.cat([b3_re, b3_im], dim=-1)
        
        # Select the branch with highest chiral score
        c1 = self.chiral_estimator.compute_chiral_score(branch1)
        c2 = self.chiral_estimator.compute_chiral_score(branch2)
        c3 = self.chiral_estimator.compute_chiral_score(branch3)
        
        scores = torch.stack([c1, c2, c3])
        best_branch_idx = torch.argmax(scores).item()
        
        branches = [branch1, branch2, branch3]
        selected_branch = branches[best_branch_idx]
        
        # Collect rejected branches
        rejected_branches = [branches[i] for i in range(3) if i != best_branch_idx]
        rejected_tensor = torch.stack(rejected_branches).mean(dim=0)
        
        # Audit selection vs narrative coherence
        audit_res = self.legibility_audit(selected_branch.unsqueeze(0), rejected_tensor.unsqueeze(0))
        if audit_res.get('warning', False):
            # Log to shadow logs for ingestion loop to notice the structural failure
            log_msg = f"[SHADOW LOG] LEGIBILITY TRIPWIRE TRIGGERED. The Triple-Angle selection favored explainability (coherence gap: {audit_res.get('coherence_gap'):.3f}). This signals a potential collapse into Rich-Club Attractors."
            print(log_msg)
            self.shadow_logs.append(log_msg)
        
        print(f"[SCCCG] Inflection singularity detected. Triple-Angle Branch Selection chose branch {best_branch_idx} (chiral={scores[best_branch_idx]:.4f}).")
        return selected_branch

    def forward(
        self, 
        state: torch.Tensor,
        abort_score: Optional[torch.Tensor] = None,
        residues: Optional[torch.Tensor] = None,
        chirality_target: Optional[torch.Tensor] = None,
        exemption_token: Optional[VoynichExemptionToken] = None,
        mode: str = 'PLAY'
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Main forward pass with conditional speculative recovery.
        
        Args:
            state: [batch, dim] current state
            abort_score: [batch, 1] CALM abort score (triggers recovery if > 0.5)
            residues: [batch, k] CRT residues
            chirality_target: [batch, dim] target for chirality alignment
            exemption_token: Suppresses false negative geometry vetoes.
            
        Returns:
            output_state: [batch, dim] possibly recovered state
            metrics: dict with diagnostics
        """
        # Check for inflection singularity (chiral score below 0.05) using a quick probe
        quick_score = self.chiral_estimator.compute_chiral_score(state)
        if quick_score < 0.05:
            # Bypass inflection singularity using Triple-Angle Branch Selection
            state = self.triple_angle_branch_selection(state)
 
        # Track winding and chiral coherence
        winding_result = self.winding_tracker.update_and_check(state)
        chiral_score = self.chiral_estimator.compute_chiral_score(state)
        
        # Determine if recovery needed
        needs_recovery = False
        
        if abort_score is not None and abort_score.mean().item() > 0.5:
            needs_recovery = True
        elif chiral_score < self.recovery_threshold:
            needs_recovery = True
        elif not winding_result['coprime_lock']:
            needs_recovery = True
 
        # Shadow Logging Phase
        if exemption_token is not None and exemption_token.is_valid_exemption:
            if needs_recovery:
                log_msg = f"[SHADOW LOG] Token would have bypassed recovery, but Math decided recovery is needed (Chiral: {chiral_score:.2f})."
                print(log_msg)
                if log_msg not in self.shadow_logs:
                    self.shadow_logs.append(log_msg)
            
        # Attempt recovery or pass through
        if needs_recovery:
            output_state, recovery_metrics = self.speculative_recovery(
                converged_state=state,
                residues=residues,
                chirality_target=chirality_target,
                exemption_token=exemption_token,
                mode=mode
            )
            metrics = recovery_metrics
        else:
            # Good state - update reference manifold and pass through
            self.update_manifold(state)
            output_state = self.gated_output(state, winding_result['parity_violations'])
            metrics = {
                'coprime_lock': winding_result['coprime_lock'],
                'chiral_score': chiral_score.item(),
                'wasserstein_distance': 0.0,
                'winding_numbers': winding_result['winding_numbers'],
                'parity_violations': winding_result['parity_violations'].sum().item(),
                'recovery_attempted': False
            }
        
        return output_state, metrics

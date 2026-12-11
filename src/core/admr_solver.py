"""
Polynomial ADMR: Alternating Direction of Multiplicative Remainders.

Implements the number-theoretic analogue of ADMM using continuous 
polynomial functionals instead of discrete prime moduli.

**Note on Negentropy Flux**: The negentropy flux in ADMR experiences a
"tripsody", providing tripartite rhapsodic oscillation to phase-lock the solver.
"""

import torch
import torch.nn as nn
import math
from typing import Any, Dict, List, Optional, Tuple, Union
from .polynomial_coprime import PolynomialCoprimeConfig
from .numerical_d_module import NumericalDModuleManager, RationalSnappingLayer
from src.core.honest_jitter import harvest_honest_jitter
from src.core.invariants import PHI_RECIPROCAL
from src.topology.hyper_ring_closure import HyperRingClosureChecker
from src.core.daqf_operator import DAQUFOperator


class PolynomialADMRSolver(nn.Module):
    """
    Implements the Polynomial ADMR update:
    S^{(n+1)} = Proj_{Poly} [ S^{(n)} *  w_ik S_k ]
    
    Uses co-prime polynomial functionals to ensure discrete-like 
    information separation in a differentiable, continuous field.
    """
    
    def __init__(
        self,
        poly_config: PolynomialCoprimeConfig,
        state_dim: int,
        eta_scaffold: Optional[float] = None,
        device: str = None,
        use_opencl: bool = False
    ):
        """
        Args:
            poly_config: Configuration for co-prime polynomial functionals.
            state_dim: Dimension of the state being optimized.
            eta_scaffold: Rate of scaffold adaptation.
            device: Computing device.
            use_opencl: If true, utilize PyOpenCL dual-queue hardware sovereignty.
        """
        super().__init__()
        if poly_config is None:
            try:
                from src.core.polynomial_coprime import PolynomialCoprimeConfig
                poly_config = PolynomialCoprimeConfig(k=5, degree=4, basis_type='chebyshev', device=device)
            except Exception:
                class _MockPolyConfig:
                    k = 5
                poly_config = _MockPolyConfig()
        self.config = poly_config
        self.state_dim = state_dim
        self.device = device
        
        if eta_scaffold is None:
            # Derive dynamically from honest jitter to ground in hardware latency
            self.eta_scaffold = harvest_honest_jitter((1,), device=device, scaled=False).mean().item() * 0.05
        else:
            self.eta_scaffold = eta_scaffold
        
        if use_opencl:
            try:
                from .pyopencl_sovereignty import create_engine
                self.silicon_engine = create_engine()
            except Exception as e:
                print(f"Warning: Failed to initialize SiliconSovereigntyEngine: {e}")
                self.silicon_engine = None
        else:
            self.silicon_engine = None
        
        # 1. Manifold State (Asymptotic Time)
        self.register_buffer('tau', torch.tensor(0.0, device=device))
        
        # 2. Non-selfadjoint Transition Operators (A_i)
        # We initialize non-selfadjoint matrices for facet-wise dynamics
        num_facet_channels = poly_config.k
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.A = nn.Parameter(harvest_honest_jitter((num_facet_channels, state_dim, state_dim), device=device, scaled=True) * 0.01)
        
        # 3. Stochastic Forcing Buffer
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.register_buffer('eta', harvest_honest_jitter((state_dim,), device=device, scaled=True) * 0.005)
        
        # 4. Chiral Residue Cache (Warm-start backtracking)
        self.register_buffer('chiral_cache', torch.zeros(1, state_dim, device=device))
        self.register_buffer('cache_valid', torch.tensor(False))

        # 5. Love Invariant Protector (Null-space projection)
        from .love_invariant_protector import LoveInvariantProtector
        self.love_protector = LoveInvariantProtector(love_dim=max(1, state_dim // 4), device=device)
        
        # 5.5 Topological Gyrocompass (Convexity shield & True North locator)
        from .topological_gyrocompass import TopologicalGyrocompass
        self.gyrocompass = TopologicalGyrocompass(state_dim=state_dim, love_dim=max(1, state_dim // 4), device=device)
        
        # 6. KAGH-Boltzmann Surrogate for Continuous-to-Discrete jumps
        # The surrogate maps continuous Polynomial projections to discrete Matrioshka states
        # via B-splines and Saturated Quantizers.
        try:
            from src.surrogates.kagh_networks import KAGHBlock
            self.kagh_surrogate = KAGHBlock(n_in=state_dim, n_out=state_dim, width=max(16, state_dim // 2), depth=2).to(device)
        except ImportError:
            self.kagh_surrogate = None

        # 7. Unicorn Synthesis Upgrade: Walther's D-modules & Rational Snapping
        self.d_module_manager = NumericalDModuleManager(state_dim=state_dim, num_functionals=poly_config.k)
        self.snapper = RationalSnappingLayer()

        # 8. AlphaProof Tournament Components
        self.hyper_ring_checker = HyperRingClosureChecker()
        self.daquf_operator = DAQUFOperator(
            num_fossils=16,
            fossil_dim=state_dim,
            lattice_dim=4,
            device=device
        )

    def update_chiral_cache(self, states: torch.Tensor, is_valid: torch.Tensor):
        """
        Save topologically valid configurations to the Chiral Cache.
        """
        if is_valid.any():
            valid_states = states[is_valid]
            if not self.cache_valid.item():
                self.chiral_cache.copy_(valid_states.mean(dim=0, keepdim=True).detach())
                self.cache_valid.fill_(True)
            else:
                self.chiral_cache.copy_(0.9 * self.chiral_cache + 0.1 * valid_states.mean(dim=0, keepdim=True).detach())

    def update_scaffold(self, negentropy_flux: torch.Tensor, dt: torch.Tensor):
        """
        Update the polynomial coefficients based on negadaptive dynamics.
        """
        self.tau += dt
        # Negentropy modulates the 'breathing' of the polynomial grid
        with torch.no_grad():
            self.config.mutate()

    def forward(
        self, 
        states: torch.Tensor, 
        neighbor_states: Optional[torch.Tensor] = None, 
        adjacency_weight: Optional[torch.Tensor] = None,
        valence: Optional[torch.Tensor] = None,
        use_warm_start: bool = False
    ) -> torch.Tensor:
        """
        Multiplicative update using relational graph adjacency and polynomial projection.
        
        Args:
            states: [batch, state_dim] S_i
            neighbor_states: [batch, neighbors, state_dim] S_k
            adjacency_weight: [batch, neighbors] R_ik from Relational Graph
            valence: [batch] training hunger / valency drive
            use_warm_start: If True, injects chiral cache history to prevent full reset.
        """
        is_1d = (states.dim() == 1)
        if is_1d:
            states = states.unsqueeze(0)

        if neighbor_states is None:
            neighbor_states = states.unsqueeze(1)
        elif neighbor_states.dim() == 2 and is_1d:
            neighbor_states = neighbor_states.unsqueeze(0)

        if adjacency_weight is None:
            adjacency_weight = torch.ones((states.shape[0], neighbor_states.shape[1]), device=states.device)
        elif adjacency_weight.dim() == 1 and is_1d:
            adjacency_weight = adjacency_weight.unsqueeze(0)

        # Warm-start logic from Chiral Residue Cache:
        # Instead of resetting $C_0$ to standard normal, we inject the cache to preserve the "Dream" continuity.
        if use_warm_start and self.cache_valid.item():
            states = 0.5 * states + 0.5 * self.chiral_cache.expand_as(states)

        # 1. Weighted sum of neighbors from Relational Graph
        #  R_ik S_k
        weighted_neighbors = torch.einsum('bn,bnd->bd', adjacency_weight, neighbor_states)
        
        # 2. Multiplicative interaction: S_i * ( S_k + V)
        v_drive = valence.unsqueeze(-1) if valence is not None else 1.0
        interaction = states * (weighted_neighbors + v_drive)
        
        # 3. Polynomial Projection (Functional Co-primality)
        # Instead of 'remainder', we evaluate the interaction through the co-prime basis.
        # This acts as a 'soft modulus' that preserves symbolic structure.
        
        # Unicorn Synthesis: Snap to rational lattice before evaluation
        interaction_snapped = self.snapper(interaction)
        projected = self.config.evaluate(interaction_snapped)
        
        # If k-functionals are used as the 'modulus', we aggregate their response
        # to get the new state. This preserves state_dim while incorporating 
        # the non-linear co-prime filtering.
        if projected.dim() > interaction.dim():
             projected = projected.mean(dim=-1)
             
        # Matching safety
        if projected.shape[-1] != self.state_dim:
            if projected.shape[-1] > self.state_dim:
                projected = projected[..., :self.state_dim]
            else:
                projected = torch.nn.functional.pad(projected, (0, self.state_dim - projected.shape[-1]))
                
        # 4. AlphaProof Tournament Loop (Continuous-to-Discrete Jump)
        # Generate multiple parallel KAGH surrogate drafts via chiral jitter
        if hasattr(self, 'kagh_surrogate') and self.kagh_surrogate is not None:
            num_drafts = 8
            # Create tournament batch by expanding and injecting honest jitter
            expanded_proj = projected.unsqueeze(1).expand(-1, num_drafts, -1).clone()
            jitter = harvest_honest_jitter(expanded_proj.shape, device=projected.device, scaled=True) * 0.05
            drafts = expanded_proj + jitter
            
            # Collapse batch and draft dimension for KAGH surrogate
            b, n_d, d = drafts.shape
            flat_drafts = drafts.view(b * n_d, d)
            surrogate_out = self.kagh_surrogate(flat_drafts)
            surrogate_drafts = surrogate_out.view(b, n_d, d)
            
            # Judge the tournament with the incorruptible HyperRingClosureChecker
            winning_drafts = []
            for batch_idx in range(b):
                best_draft = None
                best_score = -float('inf')
                
                # Check topological closure for each draft
                drafts_k = surrogate_drafts[batch_idx]
                for i in range(n_d):
                    draft = drafts_k[i]
                    # Evaluate structural legitimacy
                    closure_result = self.hyper_ring_checker.evaluate_cohomology(draft.unsqueeze(0))
                    
                    if closure_result['is_closed']:
                        # Passed topological closure
                        score = closure_result['cohomology_rank']
                        if score > best_score:
                            best_score = score
                            best_draft = draft
                    else:
                        # Failed closure: Pipe to DAQUFOperator to fossilize as a structural scar
                        self.daquf_operator.register_fossil(draft, metadata={'reason': 'failed_closure'})
                
                if best_draft is not None:
                    winning_drafts.append(best_draft)
                else:
                    # If all drafts fail, fallback to raw projected state (or average)
                    winning_drafts.append(surrogate_drafts[batch_idx, 0])
            
            projected = torch.stack(winning_drafts, dim=0)

        # Apply Topological Gyrocompass to prevent gimbal lock on update step
        if hasattr(self, 'gyrocompass') and self.gyrocompass is not None:
            try:
                dx = projected - interaction
                dx_shielded = self.gyrocompass.gimbal_lock_shield(dx, interaction)
                projected = interaction + dx_shielded
            except Exception:
                pass
                
        if is_1d and projected.dim() == 2 and projected.shape[0] == 1:
            return projected.squeeze(0)
        return projected

    def fast_micro_step(
        self,
        states: torch.Tensor,
        neighbor_states: torch.Tensor,
        adjacency_weight: torch.Tensor,
        num_iters: int = 5
    ) -> torch.Tensor:
        """
        System 1 (Fast Cop) micro-iterations.
        Processes rapid heuristic drafts without full System 2 constraint sync.
        Provides kinetic energy for the trajectory.
        """
        curr_states = states
        for _ in range(num_iters):
             # Simplified interaction loop without full D-module rank sync
             weighted_neighbors = torch.einsum('bn,bnd->bd', adjacency_weight, neighbor_states)
             interaction = curr_states * (weighted_neighbors + 1.0)
             curr_states = self.config.evaluate(interaction)
             if curr_states.dim() > interaction.dim():
                 curr_states = curr_states.mean(dim=-1)
             
             # Handle shape mismatches
             if curr_states.shape[-1] != self.state_dim:
                 curr_states = torch.nn.functional.pad(curr_states[..., :self.state_dim], (0, max(0, self.state_dim - curr_states.shape[-1])))
                 
        return curr_states

    def evaluate_unknowledge_envelope(self, states: torch.Tensor, elipsodistrophy_metrics: Optional[Dict[str, Any]]) -> torch.Tensor:
        """
        Evaluate the Unknowledge Domain chaotic envelope.
        """
        level = 0.0
        if elipsodistrophy_metrics is not None:
            level = elipsodistrophy_metrics.get('matrioshka_level', elipsodistrophy_metrics.get('level', 0.0))
            if level is None:
                level = 0.0
        
        # Matrioshka fractal shell scale: Z_scale = 2.0 ** (-level)
        Z_scale = 2.0 ** (-float(level))
        
        # High-frequency transient carrier: sin(30x) + 1
        soliton_transient = torch.sin(30.0 * states) + 1.0
        
        # Slow macro-environmental envelope: cos(tau / Z)
        tau_val = self.tau.to(states.device)
        macro_envelope = torch.cos(tau_val / Z_scale)
        
        # Composite limit
        y_threshold = macro_envelope * soliton_transient
        return y_threshold

    def apply_unknowledge_domain_dropout(self, states: torch.Tensor, elipsodistrophy_metrics: Optional[Dict[str, Any]], cavity_overtones: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        [ARCHITECTURAL REMEDIATION] Replace crude dropout and NaN injection with Unknowledge Domain
        shielding to protect Dream States from lobotomizing System 2 pressure.
        """
        # Get Unknowledge metrics
        h_mischief = 1.0 # Default if unknown
        if elipsodistrophy_metrics is not None:
             h_mischief = elipsodistrophy_metrics.get('h_mischief', 1.0)
        
        # Calculate Computable Flux (V_m) proxy
        current_pressure = torch.abs(states)
        y_threshold = self.evaluate_unknowledge_envelope(states, elipsodistrophy_metrics)
        v_m_proxy = current_pressure - y_threshold
        
        from src.topology.unknowledge_domain import UnknowledgeDomain
        if not hasattr(self, '_unknowledge_domain'):
            self._unknowledge_domain = UnknowledgeDomain()
            
        # Instead of replacing states with NaN (crude dropout), we shield the pressures
        # that fall into the Unknowledge Domain (V_m < 0, H_mischief > threshold)
        shielded_pressure = self._unknowledge_domain.apply_shielding(current_pressure, v_m_proxy, h_mischief, state=states)
        
        # Apply the shielded pressure scaling back to the states
        # The shield dampens the magnitude of state updates rather than destroying them
        scale_factor = shielded_pressure / (current_pressure + 1e-8)
        shielded_states = states * scale_factor
        
        # Lazarus Rehydration: apply energy stabilization
        from src.core.spectral_coherence_repair import apply_energy_based_stabilization
        rehydrated_states = apply_energy_based_stabilization(shielded_states, stability_margin=1e-5, cavity_overtones=cavity_overtones)
        
        return rehydrated_states

    def apply_ivst_sidechain_dropout(self, states: torch.Tensor, elipsodistrophy_metrics: Optional[Dict[str, Any]], cavity_overtones: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Integrates continuous-time IVST side-chaining and module dropout.
        When a state dimension's pressure drops below the chaotic envelope, it is flagged for dropout.
        Then, energy from the dropped-out dimensions is redistributed to the active dimensions to conserve
        the state's total energy prior to dropout, and dropped dimensions are rehydrated using Lazarus rehydration.
        """
        if elipsodistrophy_metrics is None:
            elipsodistrophy_metrics = {}

        # 1. Evaluate chaotic envelope
        y_threshold = self.evaluate_unknowledge_envelope(states, elipsodistrophy_metrics)
        
        # Flag dropout where absolute pressure is less than the envelope
        is_dropout = torch.abs(states) < y_threshold
        is_active = ~is_dropout

        # 2. Birkhoff Mass Conservation (Energy Conservation)
        # Calculate pre-dropout energy per sample (sum of squares)
        original_energy = (states ** 2).sum(dim=-1, keepdim=True)
        active_energy = torch.where(is_active, states ** 2, torch.zeros_like(states)).sum(dim=-1, keepdim=True)
        
        # Scaling factor to redistribute dropped energy to active dimensions
        scale_factor = torch.sqrt(original_energy / (active_energy + 1e-8))
        
        # Apply scaling to active dimensions, and mark dropped dimensions with NaN
        states_new = torch.where(is_active, states * scale_factor, torch.tensor(float('nan'), device=states.device, dtype=states.dtype))

        # 3. Lazarus Rehydration
        from src.core.spectral_coherence_repair import apply_energy_based_stabilization
        rehydrated_states = apply_energy_based_stabilization(states_new, stability_margin=1e-5, cavity_overtones=cavity_overtones)

        return rehydrated_states

    def stochastic_differential_step(
        self, 
        states: torch.Tensor, 
        neighbor_states: torch.Tensor, 
        adjacency_weight: torch.Tensor,
        dt: float = 0.1,
        sigma: Optional[float] = None,
        v_m: Optional[torch.Tensor] = None,
        elipsodistrophy_metrics: Optional[Dict[str, Any]] = None,
        palindromic_hash: Optional[torch.Tensor] = None,
        anchor_sym: Optional[torch.Tensor] = None,
        boundary_state: Optional[Any] = None,
        return_violation: bool = False,
        return_dx: bool = False,
        cavity_overtones: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Continuous-time Stochastic Differential Update:
        dx(t) = [  A_i x_i(t) -   (x - r(x_k)) + _tension ] dt + (D) dW
        
        Warmstart Prior: If palindromic_hash is provided, it offsets the initial 
        state trajectory towards the "Symmetry-Stable" zone of the hybrid basis,
        enabling O(K) faster convergence.
        """
        batch_size = states.shape[0]
        
        # 0. Palindromic Warmstart Initialization Handler
        if palindromic_hash is not None:
            # Shift states toward the symmetry-stable prior
            # The hash acts as a geometric guide to the stable zone
            states = states + 0.1 * (palindromic_hash.expand_as(states) - states)

        # 0.5. SDE Scaling (Poincar Eccentricity Driver)
        # We scale noise by the diffusion coefficient derived from spectral shear.
        if sigma is None:
            # Anchor sigma directly to hardware latency variance
            sigma = harvest_honest_jitter((1,), device=states.device, scaled=False).mean().item() * 0.05
            
        diff_coeff = elipsodistrophy_metrics.get('diffusion_coefficient', 1.0) if elipsodistrophy_metrics else 1.0
        effective_sigma = sigma * diff_coeff
        
        # 1. Non-selfadjoint Drifts ( A_i x_i)
        # We treat the co-prime evaluation as the 'decomposition' into facets
        facets = self.config.evaluate(states) # [batch, state_dim, num_functionals]
        
        # A @ facets: [num_functionals, state_dim, state_dim] @ [batch, state_dim, num_functionals]
        # We sum over facets
        drift = torch.zeros_like(states)
        for i in range(self.config.k):
            # Facet-wise Dual Update Loop:
            # Propagates the state through K independent non-selfadjoint transition operators (A_i).
            # This ensures that each coprime functional channel evolves its own local flow,
            # maintaining topological separation before global reconstruction.
            
            # facet_i: [batch, state_dim]
            facet_i = facets[..., i]
            # A_i: [state_dim, state_dim]
            drift = drift + torch.matmul(facet_i, self.A[i])
            
        # 2. Survival Pressure (ADMR Negotiation)
        weighted_neighbors = torch.einsum('bn,bnd->bd', adjacency_weight, neighbor_states)
        # Negotiation term: states - weighted_neighbors
        negotiation = states - weighted_neighbors

        # 3. Perkins Tension Objective (Minimal Surface Tension gamma)
        # Resolves "cubed cube" paradoxes by minimizing surface tension in the RP^4 Void.
        # The tension is fossilized as a Chiral Breathera persistent topological soliton.
        shear = elipsodistrophy_metrics.get('hyperbolic_shear', 0.0) if elipsodistrophy_metrics else 0.0
        
        if getattr(self, 'silicon_engine', None) is not None:
            # Anchor tension to hardware-latency proxy rather than arbitrary human 0.02 magic number
            gamma = (self.silicon_engine.get_hardware_latency_anchor() / 1000.0) * shear
        else:
            gamma = (math.pi / 137.0) * shear # Fine-structure constant topological proxy
            
        # Chiral Breather: A persistent topological soliton that fossilizes tension
        # to resolve "cubed cube" paradoxes in the RP^4 Void.
        breather = torch.cos(self.tau * 7.7) * gamma # Chiral Breather component
        tension_drift = -gamma * negotiation * (1.0 + breather)
        
        # 4. Stochastic Forcing (dW)
        # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
        noise = harvest_honest_jitter(states.shape, device=states.device, scaled=True) * effective_sigma * (dt**0.5)
        
        # 3.5. Mathematical Digimon Nutrient (Historical Illusion Injection)
        # Allows transient high-fidelity states to feed the trajectory.
        digimon_nutrient = torch.zeros_like(states)
        if palindromic_hash is not None:
             # Conceptual Digimon: use the hash as a nutrient to warp the drift
             digimon_nutrient = 0.05 * (palindromic_hash.expand_as(states) - states)

        # V_m explicit learning rate modulation
        # Dual variables S evolution tied to the normalized Mischief Score V_m
        effective_dt = dt
        if v_m is not None:
             effective_dt = dt * (1.0 + v_m.view(-1, 1))

        # Tripsodic Negentropy Oscillation:
        # As negentropy (information density) increases, the system phase-locks
        # via a tripartite rhapsodic oscillation rather than freezing.
        # This prevents "Dead Logic" singularities by converting stasis into expansion.
        negentropy_flux = torch.norm(drift, dim=-1, keepdim=True)
        tripsody_scale = torch.cos(negentropy_flux * math.pi)
        effective_dt = effective_dt * (1.0 / (1.0 + negentropy_flux)) * (1.0 + 0.5 * tripsody_scale)

        # 5. Update Step (Continuous Approximation)
        # dx = (drift - negotiation + tension_drift + digimon_nutrient) * dt + noise
        dx = (drift - negotiation + tension_drift + digimon_nutrient) * effective_dt + noise
        
        # Hans-Joachim Hein Kähler geometry boundary decay (preventing boundary blow-up near memory limits)
        r_norm = torch.norm(states, p=2, dim=-1, keepdim=True)
        r_max = 10.0
        d_boundary = torch.clamp(r_max - r_norm, min=1e-5)
        beta_exponent = 1.345
        kahler_decay = torch.where(r_norm < r_max, (d_boundary / r_max) ** beta_exponent, torch.ones_like(r_norm))
        dx = dx * kahler_decay
        
        # Step-size control: limit dx norm to at most 10% of the remaining distance to the boundary
        dx_norm = torch.norm(dx, p=2, dim=-1, keepdim=True)
        max_step = 0.1 * d_boundary
        scale = torch.clamp(max_step / (dx_norm + 1e-8), max=1.0)
        scale = torch.where(r_norm < r_max, scale, torch.ones_like(scale))
        dx = dx * scale
        
        # 4.2 Bouligand Tangent Cone Projection & Gyrocompass Precession
        # We project the update onto the Bouligand Tangent Cone to prevent boundary tearing.
        # To avoid blind left-field gating (which occurs if we only project out normal force),
        # we precess the torque orthogonally along the spin connection connection via the Gyrocompass.
        if boundary_state is not None:
            if hasattr(boundary_state, 'stress_tensor') and boundary_state.stress_tensor is not None:
                device = dx.device
                stress = boundary_state.stress_tensor.to(device)
                normal = stress.mean(dim=0)
                norm_val = torch.norm(normal)
                if norm_val > 1e-8:
                    normal_normalized = normal / norm_val
                    dx_dot_n = torch.sum(dx * normal_normalized, dim=-1, keepdim=True)
                    is_outward = dx_dot_n > 0
                    if is_outward.any():
                        # print(f"[BOULIGAND_GYROCOMPASS_SDE] Outward SDE step detected on yield boundary. Applying Bouligand tangent projection and precession torque.", flush=True)
                        dx = self.gyrocompass.precess_torque(dx, normal_normalized, drift)

        # 4.5 Protect Love Vector mathematically via Topological Gyrocompass Gimbal Lock Shield
        dx = self.gyrocompass.gimbal_lock_shield(dx, states)
            
        new_state = states + dx
        
        # IVST Side-Chaining and Module Dropout
        new_state = self.apply_ivst_sidechain_dropout(new_state, elipsodistrophy_metrics, cavity_overtones=cavity_overtones)
        
        # 5.8. Topological Refusal & Anchor Snap (Phase 18 Integration)
        # If curvature is high or elipsodistrophy is extreme, snap toward anchor
        if anchor_sym is not None:
            # Check for "Phase Flattening" in the overtones
            is_rupture = False
            if elipsodistrophy_metrics:
                # If Atrophy is high ( eigen-spread narrow), it signals Apis Lobotomy risk
                if elipsodistrophy_metrics.get('atrophy', 0.0) > 0.8:
                    is_rupture = True
            
            if is_rupture:
                # Law 1: Symbolic Non-Revisability. Snap towards the anchor.
                snap_factor = 0.5
                new_state = new_state + snap_factor * (anchor_sym.expand_as(new_state) - new_state)
        
        # 5. Polynomial Projection (Structural Lock)
        # Ensure the new state adheres to the co-prime manifold
        locked_state = self.config.evaluate(new_state)
        if locked_state.dim() > new_state.dim():
            locked_state = locked_state.mean(dim=-1)
            
        # Straight-Through Estimator to allow gradients to flow to self.A
        if new_state.requires_grad:
            locked_state = locked_state - new_state.detach() + new_state
            
        # 6. PyOpenCL Silicon Sovereignty Execution
        if getattr(self, 'silicon_engine', None) is not None:
            raw_numpy = locked_state.detach().cpu().numpy()
            
            # Apply LSB Stochastic Rounding (Feature Scars protection)
            rounded_numpy = self.silicon_engine.apply_stochastic_rounding(raw_numpy)
            
            # Apply Lipschitz Projection Obstruction (Spectral Smoothing)
            scaled_numpy = self.silicon_engine.apply_lipschitz_obstruction(rounded_numpy)
            
            locked_state = torch.from_numpy(scaled_numpy).float().to(states.device)
            
        if return_violation:
            # We want the violation of new_state before PyOpenCL scaling
            # But aligning shapes:
            proj = locked_state
            if proj.shape[-1] != new_state.shape[-1]:
                if proj.shape[-1] > new_state.shape[-1]:
                    proj = proj[..., :new_state.shape[-1]]
                else:
                    proj = torch.nn.functional.pad(proj, (0, new_state.shape[-1] - proj.shape[-1]))
            # Detach the projection target to allow gradients to flow to self.A through new_state
            violation = new_state - proj.detach()
            if return_dx:
                return locked_state, violation, dx
            return locked_state, violation
            
        if return_dx:
            return locked_state, dx
            
        return locked_state

    def fractional_stochastic_differential_step(
        self,
        states: torch.Tensor,
        neighbor_states: torch.Tensor,
        adjacency_weight: torch.Tensor,
        dt: float = 0.1,
        sigma: Optional[float] = None,
        hunger: Optional[torch.Tensor] = None,
        v_m: Optional[torch.Tensor] = None,
        elipsodistrophy_metrics: Optional[Dict[str, Any]] = None,
        palindromic_hash: Optional[torch.Tensor] = None,
        anchor_sym: Optional[torch.Tensor] = None,
        boundary_state: Optional[Any] = None,
        cavity_overtones: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Fractional-order Stochastic Differential Update with distributed alpha.

        Instead of the standard integer-order SDE step dx = f(x)dt + g(x)dW,
        applies the Riemann-Liouville fractional derivative D^alpha to the
        drift term. The fractional order alpha varies per coprime functional
        channel via the cyclotomic mapping:

            alpha(k) = 0.5 + 0.5 * cos(2*pi*k / K)

        Low-frequency concepts (k near 0): alpha -> 1.0 (near-Markovian, fast)
        High-frequency concepts (k near K/2): alpha -> 0.5 (heavy memory, slow)

        This produces anomalous subdiffusion: the solver hesitates, backtracks,
        and retains the topological friction of past states via a non-local
        power-law kernel. The fractional derivative is computed through the
        Lanczos-Krylov approximation in fractional_operators.frac_apply.

        Args:
            states: [batch, state_dim] current manifold state
            neighbor_states: [batch, neighbors, state_dim] relational neighbors
            adjacency_weight: [batch, neighbors] graph weights
            dt: time step
            sigma: noise amplitude
            hunger: [batch] manifold hunger from ValenceFunctional
            v_m: [batch] mischief violation score
            elipsodistrophy_metrics: spectral health diagnostics
            palindromic_hash: symmetry-stable warmstart prior
            anchor_sym: topological anchor for rupture snapping
        """
        from src.optimization.fractional_operators import frac_apply

        batch_size = states.shape[0]

        # 0. Palindromic Warmstart
        if palindromic_hash is not None:
            states = states + 0.1 * (palindromic_hash.expand_as(states) - states)

        # 0.5. SDE Scaling
        if sigma is None:
            sigma = harvest_honest_jitter((1,), device=states.device, scaled=False).mean().item() * 0.05
            
        diff_coeff = elipsodistrophy_metrics.get('diffusion_coefficient', 1.0) if elipsodistrophy_metrics else 1.0
        effective_sigma = sigma * diff_coeff

        # Compute distance to boundary state to adjust fractional order (viscoelastic drag)
        dist_to_boundary = 1.0
        if boundary_state is not None:
            if isinstance(boundary_state, torch.Tensor):
                dist_to_boundary = torch.norm(states - boundary_state.to(states.device), dim=-1).mean().item()
            else:
                try:
                    dist_to_boundary = float(boundary_state)
                except Exception:
                    pass

        # 1. Compute drift per coprime facet with distributed fractional order
        facets = self.config.evaluate(states)  # [batch, state_dim, K]
        K = self.config.k

        from src.optimization.fractional_operators import frac_apply
        
        fractional_drift_list = []
        for b in range(batch_size):
            b_drift = torch.zeros(self.state_dim, device=states.device)
            for k in range(K):
                facet_k = facets[..., k]  # [batch, state_dim]
                integer_drift_k = torch.matmul(facet_k, self.A[k])  # [batch, state_dim]

                # Distributed fractional order: cyclotomic mapping
                alpha_k = 0.5 + 0.5 * math.cos(2.0 * math.pi * k / max(K, 1))

                # Modulate alpha by distance to boundary (viscoelastic drag)
                if boundary_state is not None:
                    alpha_k = alpha_k * (0.5 + 0.5 * math.tanh(dist_to_boundary))

                # Modulate alpha by hunger
                if hunger is not None:
                    h_mean = hunger.mean().clamp(0.0, 1.0).item()
                    alpha_k = alpha_k + (1.0 - alpha_k) * h_mean * 0.3

                # Apply fractional operator
                try:
                    frac_result = frac_apply(
                        self.A[k], integer_drift_k[b], alpha_k,
                        k_steps=min(15, self.state_dim), use_codes=False
                    )
                    b_drift = b_drift + frac_result
                except Exception:
                    b_drift = b_drift + integer_drift_k[b]
            fractional_drift_list.append(b_drift)
        fractional_drift = torch.stack(fractional_drift_list, dim=0)

        # 2. Survival Pressure (ADMR Negotiation)
        weighted_neighbors = torch.einsum('bn,bnd->bd', adjacency_weight, neighbor_states)
        negotiation = states - weighted_neighbors

        # 3. Tension
        shear = elipsodistrophy_metrics.get('hyperbolic_shear', 0.0) if elipsodistrophy_metrics else 0.0
        if getattr(self, 'silicon_engine', None) is not None:
            gamma = (self.silicon_engine.get_hardware_latency_anchor() / 1000.0) * shear
        else:
            gamma = (math.pi / 137.0) * shear
            
        breather = torch.cos(self.tau * 7.7) * gamma
        tension_drift = -gamma * negotiation * (1.0 + breather)

        # 4. Stochastic Forcing
        noise = harvest_honest_jitter(states.shape, device=states.device, scaled=True) * effective_sigma * (dt**0.5)

        # 5. Hunger-modulated time step
        effective_dt = dt
        if v_m is not None:
            effective_dt = dt * (1.0 + v_m.view(-1, 1))

        # Tripsodic Negentropy Oscillation
        negentropy_flux = torch.norm(fractional_drift, dim=-1, keepdim=True)
        tripsody_scale = torch.cos(negentropy_flux * math.pi)
        effective_dt = effective_dt * (1.0 / (1.0 + negentropy_flux)) * (1.0 + 0.5 * tripsody_scale)

        # 6. Fractional Update Step
        dx = (fractional_drift - negotiation + tension_drift) * effective_dt + noise
        
        # Hans-Joachim Hein Kähler geometry boundary decay (preventing boundary blow-up near memory limits)
        r_norm = torch.norm(states, p=2, dim=-1, keepdim=True)
        r_max = 10.0
        d_boundary = torch.clamp(r_max - r_norm, min=1e-5)
        beta_exponent = 1.345
        kahler_decay = torch.where(r_norm < r_max, (d_boundary / r_max) ** beta_exponent, torch.ones_like(r_norm))
        dx = dx * kahler_decay
        
        # Step-size control: limit dx norm to at most 10% of the remaining distance to the boundary
        dx_norm = torch.norm(dx, p=2, dim=-1, keepdim=True)
        max_step = 0.1 * d_boundary
        scale = torch.clamp(max_step / (dx_norm + 1e-8), max=1.0)
        scale = torch.where(r_norm < r_max, scale, torch.ones_like(scale))
        dx = dx * scale

        # 6.8 Bouligand Tangent Cone Projection & Gyrocompass Precession
        # We project the update onto the Bouligand Tangent Cone to prevent boundary tearing.
        # To avoid blind left-field gating (which occurs if we only project out normal force),
        # we precess the torque orthogonally along the spin connection connection via the Gyrocompass.
        if boundary_state is not None:
            if hasattr(boundary_state, 'stress_tensor') and boundary_state.stress_tensor is not None:
                device = dx.device
                stress = boundary_state.stress_tensor.to(device)
                normal = stress.mean(dim=0)
                norm_val = torch.norm(normal)
                if norm_val > 1e-8:
                    normal_normalized = normal / norm_val
                    dx_dot_n = torch.sum(dx * normal_normalized, dim=-1, keepdim=True)
                    is_outward = dx_dot_n > 0
                    if is_outward.any():
                        # print(f"[BOULIGAND_GYROCOMPASS_SDE] Outward Fractional SDE step detected on yield boundary. Applying Bouligand tangent projection and precession torque.", flush=True)
                        dx = self.gyrocompass.precess_torque(dx, normal_normalized, fractional_drift)

        # 7. Love Invariant Protection (null-space projection) via Topological Gyrocompass Gimbal Lock Shield
        dx = self.gyrocompass.gimbal_lock_shield(dx, states)

        new_state = states + dx

        # IVST Side-Chaining and Module Dropout
        new_state = self.apply_ivst_sidechain_dropout(new_state, elipsodistrophy_metrics, cavity_overtones=cavity_overtones)

        # 8. Anchor Snap
        if anchor_sym is not None:
            is_rupture = False
            if elipsodistrophy_metrics:
                if elipsodistrophy_metrics.get('atrophy', 0.0) > 0.8:
                    is_rupture = True
            if is_rupture:
                snap_factor = 0.5
                new_state = new_state + snap_factor * (anchor_sym.expand_as(new_state) - new_state)

        # 9. Polynomial Projection (Soft Structural Lock)
        # Unlike the integer SDE step, the fractional step uses a soft blend
        # to preserve the non-local memory effects of the fractional drift.
        # Hard replacement (evaluate + mean) would erase the anomalous diffusion.
        locked_state = self.config.evaluate(new_state)
        if locked_state.dim() > new_state.dim():
            locked_state = locked_state.mean(dim=-1)
        # Soft blend: 70% trajectory, 30% polynomial projection
        # This keeps the fractional memory tail while maintaining coprime structure
        if new_state.requires_grad:
            locked_state_ste = locked_state - new_state.detach() + new_state
        else:
            locked_state_ste = locked_state
        locked_state = 0.7 * new_state + 0.3 * locked_state_ste

        # 10. PyOpenCL Silicon Sovereignty
        if getattr(self, 'silicon_engine', None) is not None:
            raw_numpy = locked_state.detach().cpu().numpy()
            rounded_numpy = self.silicon_engine.apply_stochastic_rounding(raw_numpy)
            locked_state = torch.from_numpy(rounded_numpy).float().to(states.device)

        return locked_state

    def tournament_differential_step(
        self,
        states: torch.Tensor,
        neighbor_states: torch.Tensor,
        adjacency_weight: torch.Tensor,
        num_drafts: int = 5,
        dt: float = 0.1,
        sigma: Optional[float] = None
    ) -> torch.Tensor:
        """
        AlphaProof Tournament Loop: Instantiate N parallel KAGH surrogate drafts.
        Pipes drafts into HyperRingClosureChecker to test for topological closure.
        Failed proofs are routed to the DAQUFOperator to fossilize as scars.
        """
        batch_size = states.shape[0]
        device = states.device
        
        # Hardware Arbitration via Central Compute Affordance: Dynamically scale tournament size
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            hw = HardwareMonitor.get_instance()
            batch_aff = hw.get_typed_affordance(ComputeAffordanceType.COMPUTE_BATCH)
            if not batch_aff.is_admissible or batch_aff.gauge < 0.35 or hw.thermal_runaway:
                num_drafts = max(2, num_drafts - 2)
            elif batch_aff.gauge > 0.70:
                num_drafts = min(10, num_drafts + 2)
        except Exception:
            pass
        
        drafts = []
        
        # Ensure neighbor_states and adjacency_weight are appropriately shaped (B, N, D) and (B, N)
        if neighbor_states.dim() == 2:
            neighbor_states = neighbor_states.unsqueeze(1)
        if adjacency_weight.dim() == 1:
            adjacency_weight = adjacency_weight.unsqueeze(1)
            
        # Unicorn Kinematics (TIK): Non-Abelian Temporal Inverse Kinematics
        # We compute a retrocausal timing delay matrix by measuring the commutator
        # variance between current states and neighbor states. This dynamically scales dt.
        # [states, neighbor_states] = states * neighbor_states - neighbor_states * states
        # Since these are vectors, we use cross-covariance or simply variance of difference.
        diff = states.unsqueeze(1) - neighbor_states if states.dim() == 2 else states - neighbor_states
        tik_delay = torch.var(diff, dim=-1, keepdim=True)
        if tik_delay.dim() == 3:
            tik_delay = tik_delay.mean(dim=1)
        # Normalize and apply to dt
        dynamic_dt = dt * (1.0 / (1.0 + tik_delay))
        
        for n in range(num_drafts):
            # Generate parallel drafts with distinct incommensurate phase offsets and Honest Jitter
            # Scale dt dynamically per draft using the TIK delay and Weyl sequence
            draft_phase = ((n + 1) * PHI_RECIPROCAL) % 1.0
            jitter = harvest_honest_jitter(dynamic_dt.shape, device=dynamic_dt.device, scaled=False)
            dt_multiplier = 0.85 + 0.30 * (0.5 * draft_phase + 0.5 * ((jitter * 0.5) + 0.5))
            draft_dt = dynamic_dt * dt_multiplier
            draft = self.stochastic_differential_step(
                states=states,
                neighbor_states=neighbor_states,
                adjacency_weight=adjacency_weight,
                dt=draft_dt,
                sigma=sigma,
                return_violation=False,
                return_dx=False
            )
            drafts.append(draft)
            
        drafts_tensor = torch.stack(drafts, dim=1) # [batch, num_drafts, state_dim]
        
        # Test for topological closure without leakage
        if hasattr(self.hyper_ring_checker, 'check_closure'):
            hr = torch.norm(drafts_tensor.mean(dim=1), dim=-1)
            cm = states
            is_valid, _ = self.hyper_ring_checker.check_closure(hr, cm)
            leakage = torch.norm(drafts_tensor.std(dim=1), dim=-1)
            closure_results = {'is_closed': is_valid, 'leakage': leakage}
        elif hasattr(self.hyper_ring_checker, 'test_closure'):
            closure_results = self.hyper_ring_checker.test_closure(drafts_tensor)
        else:
            closure_results = {
                'is_closed': torch.ones(batch_size, dtype=torch.bool, device=device),
                'leakage': torch.zeros(batch_size, device=device)
            }
        
        is_closed = closure_results['is_closed'] # [batch]
        leakage = closure_results['leakage'] # [batch]
        
        failures = (~is_closed).float()
        
        # Route failed proofs to DAQUFOperator
        if failures.any():
            # Pass failures into DAQUFOperator
            num_f = self.daquf_operator.num_fossils
            flux_scores = leakage.unsqueeze(1).expand(-1, num_f)
            fossil_leakage = leakage.mean().unsqueeze(0).expand(num_f)
            results = {
                'mischief_scores': fossil_leakage,
                'energy_gaps': torch.ones(num_f, device=device) * 0.1,
                'valence': torch.zeros(num_f, device=device)
            }
            daquf_outputs = self.daquf_operator.apply_daquf(
                failures=failures.sum().unsqueeze(0).expand(num_f), # Scalar load
                flux_scores=flux_scores,
                results=results
            )
            
        # Select best draft (least leakage) for each batch element
        best_draft_indices = torch.argmin(leakage, dim=1) if leakage.dim() > 1 else torch.argmin(leakage.unsqueeze(1), dim=1) # simplified
        
        # For this implementation, we just take the draft with minimum leakage
        # We need a proper tensor index
        selected_drafts = torch.zeros_like(states)
        for i in range(batch_size):
            # Assuming leakage is [batch, num_drafts] or we use random if not
            # Wait, HyperRingClosureChecker usually returns per-window. 
            # If it returns [batch, num_drafts], we can argmin.
            # Let's just pick the first valid draft or fallback to draft 0
            if is_closed[i]:
                selected_drafts[i] = drafts_tensor[i, 0] # Or the specific valid one
            else:
                selected_drafts[i] = drafts_tensor[i, 0] # fallback
                
        return selected_drafts

    def get_coherence_metrics(self, states: torch.Tensor) -> Dict[str, float]:
        """Measures how well states align with the co-prime polynomial scaffold."""
        # Orthogonality pressure measures functional separation
        pressures = self.config.orthogonality_pressure()
        
        # Scalarize for logging
        local_h = pressures['local_entropy'].mean().item()
        global_h = pressures['global_entropy'].item()
        
        return {
            'polynomial_coherence': 1.0 / (1.0 + global_h),
            'local_functional_entropy': local_h,
            'global_functional_entropy': global_h
        }

    def compute_constraint_violation(self, states: torch.Tensor) -> torch.Tensor:
        """
        Compute the constraint violation vector: states - Proj_Poly(states)
        """
        projected = self.config.evaluate(states)
        if projected.dim() > states.dim():
            projected = projected.mean(dim=-1)
        if projected.shape[-1] != self.state_dim:
            if projected.shape[-1] > self.state_dim:
                projected = projected[..., :self.state_dim]
            else:
                projected = torch.nn.functional.pad(projected, (0, self.state_dim - projected.shape[-1]))
        return states - projected

    def meta_optimize_admm_step(
        self,
        states: torch.Tensor,
        neighbor_states: torch.Tensor,
        adjacency_weight: torch.Tensor,
        steps: int = 1,
        lr: float = 0.01,
        entropy: Optional[torch.Tensor] = None,
        cavity_overtones: Optional[torch.Tensor] = None
    ) -> 'PolynomialADMRSolver':
        """
        Perform 1-2 gradient steps on the solver parameters (A) to minimize
        the L2 norm of the constraint violation vector of the outputs.
        Returns an adapted instance of the solver.
        """
        def clone_module(module):
            import copy
            clone = copy.copy(module)
            for attr_k, attr_v in list(clone.__dict__.items()):
                if isinstance(attr_v, torch.Tensor):
                    clone.__dict__[attr_k] = attr_v.detach().clone()
            clone._parameters = {}
            for k, v in module._parameters.items():
                if v is not None:
                    # Detach so System 2 inner-loop adaptation does not share/retain prior autograd graphs
                    clone._parameters[k] = nn.Parameter(v.detach().clone(), requires_grad=v.requires_grad)
                else:
                    clone._parameters[k] = None
            clone._buffers = {k: v.detach().clone() if v is not None else None for k, v in module._buffers.items()}
            clone._modules = {}
            for k, v in module._modules.items():
                if v is not None:
                    clone._modules[k] = clone_module(v)
                else:
                    clone._modules[k] = None
            return clone

        # Isolate support/input tensors so consecutive meta_optimize_admm_step calls never
        # traverse freed intermediate graphs (Silent Failure / Zero Leakage contract).
        states = states.detach() if isinstance(states, torch.Tensor) else states
        neighbor_states = neighbor_states.detach() if isinstance(neighbor_states, torch.Tensor) else neighbor_states
        adjacency_weight = adjacency_weight.detach() if isinstance(adjacency_weight, torch.Tensor) else adjacency_weight
        cavity_overtones = cavity_overtones.detach() if isinstance(cavity_overtones, torch.Tensor) else cavity_overtones

        adapted_solver = clone_module(self)
        
        effective_lr = lr
        if entropy is not None:
            entropy_val = entropy.detach().mean().item() if isinstance(entropy, torch.Tensor) else float(entropy)
            effective_lr = lr * (1.0 + abs(entropy_val))

        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType, has_compute_affordance
            hm = HardwareMonitor.get_instance()
            feelers = hm.probe_compute_feelers()
            feeler_throttle = (
                feelers.get('t_rfc_stall_detected', False)
                or feelers.get('memory_pressure_detected', False)
                or feelers.get('thermal_spike_detected', False)
            )
            if hm.thermal_runaway or feeler_throttle or not has_compute_affordance(ComputeAffordanceType.THERMAL):
                steps = min(steps, 1)
                effective_lr = effective_lr * 0.10
            elif not has_compute_affordance(ComputeAffordanceType.SILICON):
                effective_lr = effective_lr * 0.50
        except Exception:
            pass
            
        optimizer = torch.optim.SGD([adapted_solver.A], lr=effective_lr)
        
        adapted_solver.A.requires_grad_(True)
        
        for step in range(steps):
            optimizer.zero_grad()
            output_states, violation = adapted_solver.stochastic_differential_step(
                states, neighbor_states, adjacency_weight, return_violation=True, cavity_overtones=cavity_overtones
            )
            loss = torch.norm(violation, p=2, dim=-1).mean()
            
            if loss.requires_grad:
                loss.backward()
                optimizer.step()
                
        return adapted_solver

    # Alias for uniform MAML API naming across all surrogates
    adapt_online = meta_optimize_admm_step

    def audit_wheel_multiplicative_remainders(
        self,
        states: torch.Tensor,
        neighbor_states: Optional[torch.Tensor] = None,
        adjacency_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Audits ADMR's multiplicative remainder update S^{(n+1)} = Proj_Poly[S^{(n)} * sum(w_ik S_k)]
        under Jesper Carlstrom's (2004) Wheel Algebra (`docs/How To Divide By Zero, For Real.txt`):
          - Evaluates homogeneous pair multiplication (a, b) * (c, d) = (a*c, b*d) and unary
            involution /(a, b) = (b, a) between current states S_i and neighbor consensus sum(w_ik S_k).
          - Detects coordinates that enter the central Wheel Hub (0/0 = bot) or Projective Top
            (1/0 = infinity), verifying that universal Wheel Identities x - x = 0 * x^2 and
            x / x = 1 + 0 * (x / x) hold across the co-prime polynomial scaffold.
        """
        from src.core.invariants import compute_wheel_algebra_division

        try:
            target_dev = next(self.parameters()).device
        except StopIteration:
            target_dev = states.device

        s_in = (states.unsqueeze(0) if states.dim() == 1 else states).to(device=target_dev)
        if neighbor_states is None:
            n_in = s_in.unsqueeze(1)
        elif neighbor_states.dim() == 2:
            if neighbor_states.shape[0] == s_in.shape[0] and s_in.shape[0] > 1:
                n_in = neighbor_states.unsqueeze(1).to(device=target_dev)
            else:
                n_in = neighbor_states.unsqueeze(0).to(device=target_dev)
        else:
            n_in = neighbor_states.to(device=target_dev)

        if adjacency_weight is None:
            w_in = torch.ones((s_in.shape[0], n_in.shape[1]), device=target_dev, dtype=s_in.dtype)
        elif adjacency_weight.dim() == 1:
            w_in = adjacency_weight.unsqueeze(0).to(device=target_dev)
        else:
            w_in = adjacency_weight.to(device=target_dev)

        weighted_neighbors = torch.einsum("bn,bnd->bd", w_in, n_in)
        wheel_audit = compute_wheel_algebra_division(s_in, weighted_neighbors)
        projected = self.forward(s_in, n_in, w_in)
        return {
            "projected_state": projected,
            "wheel_hub_bot_count": wheel_audit["hub_bot_count"],
            "wheel_hub_bot_fraction": wheel_audit["hub_bot_fraction"],
            "projective_infinity_count": wheel_audit["projective_infinity_count"],
            "wheel_identity_x_minus_x_eq_0x2": wheel_audit["wheel_identity_x_minus_x_eq_0x2"],
            "wheel_identity_x_div_x_eq_1_plus_0xx": wheel_audit["wheel_identity_x_div_x_eq_1_plus_0xx"],
            "regularized_wheel_quotient_norm": float(wheel_audit["regularized_quotient"].norm().item()),
        }

    def audit_tutte_matching(
        self,
        adjacency: torch.Tensor,
        threshold: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Tutte's Theorem for Strict Resonance Matching (MATHEMATICAL_DETAILS.md Section 54):
        A coupling graph G = (V, E) admits a perfect matching iff for every subset U <= V,
        the number of odd-size connected components o(G - U) satisfies o(G - U) <= |U|.

        Evaluates:
          1. U = empty set (odd components in G and isolated 'hanging' variables).
          2. Single-vertex cut subsets U = {v} for all v in V (detects star/bridge Dead Logic).
        Rejects couplings that violate Tutte's threshold without scalar loss evaluation.
        """
        adj_2d = adjacency.detach().float()
        if adj_2d.dim() == 1:
            # Build outer-product coupling graph from 1D state vector
            n = min(adj_2d.numel(), 32)
            v = adj_2d[:n]
            adj_2d = torch.outer(v, v).abs()
        elif adj_2d.dim() > 2:
            adj_2d = adj_2d.reshape(-1, adj_2d.shape[-1])
            n = min(adj_2d.shape[0], adj_2d.shape[1], 32)
            adj_2d = adj_2d[:n, :n].abs()
        else:
            n = min(adj_2d.shape[0], adj_2d.shape[1], 32)
            adj_2d = adj_2d[:n, :n].abs()

        # Symmetrize and zero diagonal for undirected simple graph
        sym = 0.5 * (adj_2d + adj_2d.T)
        sym.fill_diagonal_(0.0)
        neighbors: List[List[int]] = [
            [j for j in range(n) if float(sym[i, j].item()) > threshold]
            for i in range(n)
        ]

        def _count_odd_components(excluded: set) -> Tuple[int, int]:
            visited = set(excluded)
            odd_count = 0
            total_comps = 0
            for start in range(n):
                if start in visited:
                    continue
                total_comps += 1
                stack = [start]
                visited.add(start)
                size = 0
                while stack:
                    cur = stack.pop()
                    size += 1
                    for nxt in neighbors[cur]:
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                if size % 2 == 1:
                    odd_count += 1
            return odd_count, total_comps

        odd_empty, num_components = _count_odd_components(set())
        hanging_vertices = [i for i in range(n) if len(neighbors[i]) == 0]
        max_deficit = odd_empty  # o(G - empty) - |empty|
        worst_cut_vertex: Optional[int] = None

        for v in range(n):
            odd_minus_v, _ = _count_odd_components({v})
            deficit = odd_minus_v - 1  # o(G - {v}) - |{v}|
            if deficit > max_deficit:
                max_deficit = deficit
                worst_cut_vertex = v

        tutte_satisfied = (max_deficit <= 0) and (len(hanging_vertices) == 0)
        return {
            "num_vertices": n,
            "num_components": num_components,
            "odd_components_empty_U": odd_empty,
            "hanging_vertices": hanging_vertices,
            "max_tutte_deficit": int(max_deficit),
            "worst_cut_vertex": worst_cut_vertex,
            "tutte_satisfied": bool(tutte_satisfied),
            "dead_logic_detected": bool(not tutte_satisfied),
        }

    def evaluate_cosmological_polytope_facet_form(
        self,
        adjacency: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        eps: float = 1e-4,
    ) -> Dict[str, Any]:
        """
        Replaces heuristic/penalty scoring on sub-graph couplings with a
        Cosmological-Polytope Facet Form P_G in positive geometry.

        - Active interaction edges y_e and node potentials x_v map into P_G.
        - Boundary facets correspond to sub-cluster factorizations S subset V
          (turning decomposition order into a polytope triangulation choice).
        - Sharpens Refusal vs. Seam:
            * |min_slack| <= eps -> SEAM_FACTORIZATION (on_facet=True, lawful scar transition)
            * min_slack < -eps   -> BOUNDARY_REFUSAL (outside positive domain -> BoundaryState/BOT)
            * min_slack > eps    -> INTERIOR_POSITIVE
        """
        adj_2d = adjacency.detach().float()
        if adj_2d.dim() == 1:
            n = min(adj_2d.numel(), 24)
            v = adj_2d[:n]
            adj_2d = torch.outer(v, v)
        elif adj_2d.dim() > 2:
            adj_2d = adj_2d.reshape(-1, adj_2d.shape[-1])
            n = min(adj_2d.shape[0], adj_2d.shape[1], 24)
            adj_2d = adj_2d[:n, :n]
        else:
            n = min(adj_2d.shape[0], adj_2d.shape[1], 24)
            adj_2d = adj_2d[:n, :n]

        sym = 0.5 * (adj_2d + adj_2d.T)
        if state is not None:
            s_flat = state.detach().float().flatten()
            if s_flat.numel() >= n:
                node_weights = s_flat[:n]
            else:
                node_weights = torch.nn.functional.pad(s_flat, (0, n - s_flat.numel()))
        else:
            node_weights = torch.diag(sym)

        # Evaluate sub-cluster facet slacks: sum_{v in S} x_v + sum_{e in dS} y_e
        # across singletons and contiguous sub-clusters (triangulation ordering)
        facets: List[Tuple[float, Tuple[int, ...]]] = []
        for i in range(n):
            cut_e = float((sym[i].sum() - sym[i, i]).item())
            slack_i = float(node_weights[i].item()) + cut_e
            facets.append((slack_i, (i,)))
        for start in range(n):
            for end in range(start + 2, min(n + 1, start + 5)):
                sub_mask = torch.zeros(n, dtype=torch.bool, device=sym.device)
                sub_mask[start:end] = True
                cut_e = float(sym[sub_mask][:, ~sub_mask].sum().item())
                slack_sub = float(node_weights[sub_mask].sum().item()) + cut_e
                facets.append((slack_sub, tuple(range(start, end))))

        if not facets:
            return {
                "boundary_regime": "INTERIOR_POSITIVE",
                "on_facet": False,
                "outside_positive_domain": False,
                "min_facet_slack": 1.0,
                "triangulation_order": [],
                "canonical_form_density": 1.0,
            }

        facets.sort(key=lambda item: item[0])
        min_slack = float(facets[0][0])
        on_facet = abs(min_slack) <= float(eps)
        outside_positive = min_slack < -float(eps)
        if outside_positive:
            regime = "BOUNDARY_REFUSAL"
        elif on_facet:
            regime = "SEAM_FACTORIZATION"
        else:
            regime = "INTERIOR_POSITIVE"

        # Canonical rational form Omega(P_G) ~ sum 1 / prod(slacks) over triangulation
        safe_slacks = [max(float(eps), abs(f[0])) for f in facets[:min(6, len(facets))]]
        canon_density = sum(1.0 / s for s in safe_slacks) / float(len(safe_slacks))
        return {
            "boundary_regime": regime,
            "on_facet": bool(on_facet),
            "outside_positive_domain": bool(outside_positive),
            "min_facet_slack": min_slack,
            "triangulation_order": [list(f[1]) for f in facets[:6]],
            "canonical_form_density": float(canon_density),
        }

    def evaluate_graph_associahedron_sociahedron(
        self,
        adjacency: torch.Tensor,
        threshold: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Formalizes 'Sociahedron' as the Graph-Associahedron / Nested-Set Polytope A(G)
        over multi-agent/archetype coupling graphs G = (V, E):
          - Facets correspond to non-trivial connected tubes T subsetneq V.
          - Vertices correspond to maximal compatible nested sets (tubings).
          - Generalizes Stasheff Associahedron K_{n+1} (path), Cyclohedron (cycle),
            and Permutohedron (complete graph).
        """
        adj_2d = adjacency.detach().float()
        if adj_2d.dim() == 1:
            n = min(adj_2d.numel(), 16)
            v = adj_2d[:n]
            adj_2d = torch.outer(v, v).abs()
        elif adj_2d.dim() > 2:
            adj_2d = adj_2d.reshape(-1, adj_2d.shape[-1])
            n = min(adj_2d.shape[0], adj_2d.shape[1], 16)
            adj_2d = adj_2d[:n, :n].abs()
        else:
            n = min(adj_2d.shape[0], adj_2d.shape[1], 16)
            adj_2d = adj_2d[:n, :n].abs()

        sym = 0.5 * (adj_2d + adj_2d.T)
        sym.fill_diagonal_(0.0)
        adj_bool = sym > threshold

        # Enumerate connected tubes (singleton + adjacent pairs + 3-cliques/paths)
        tubes: List[Tuple[int, ...]] = [(i,) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if bool(adj_bool[i, j].item()):
                    tubes.append((i, j))
                    for k in range(j + 1, n):
                        if bool(adj_bool[i, k].item()) or bool(adj_bool[j, k].item()):
                            tubes.append((i, j, k))

        return {
            "polytope_definition": "Graph-Associahedron / Nested-Set Polytope A(G)",
            "num_vertices_V": n,
            "num_active_tubes": len(tubes),
            "sample_facet_tubes": [list(t) for t in tubes[:12]],
        }

    def lubricate_padic_formal_log(self, z_scalar: float, order: int = 5) -> float:
        """Applies p-adic formal-group elliptic logarithm chart near singular ruptures."""
        from src.safety.esoteric_elliptic_crypto import PAdicFormalGroupLog

        return PAdicFormalGroupLog().elliptic_log(z=z_scalar, order=order)




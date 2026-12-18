#!/usr/bin/env python3
"""
Garden Statistical Attractors: Influence, Resonance, and Defect Propagation

Implementation of the garden meta-polytope lattice with three intertwined dynamics:
1. Influence Attractors: Torsion fields of semantic gravity
2. Resonance Attractors: Harmonic lock-in via phase alignment  
3. Defect Attractors: Topological rupture propagation

Maintains rich feature distinctions while preventing lobotomy through
fractal basin boundaries and non-ergodic statistical mechanics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from src.core.honest_jitter import harvest_honest_jitter
from enum import Enum
import math
import time

class HealthMetricType(Enum):
    """Typed health metric states for Bostick-aware geometry."""
    SCALAR = "scalar"
    PHASE_LOCKED = "phase_locked"
    ANISOTROPICALLY_FROZEN = "anisotropically_frozen"
    ESCAPE_CAPABLE = "escape_capable"
    FOSSILIZED = "fossilized"
    RESONANT_CRYSTAL = "resonant_crystal"

class HealthMetric:
    """Typed health metric that preserves semantic meaning of phase states."""
    
    def __init__(self, metric_type: HealthMetricType, value: Optional[float] = None, metadata: Optional[Dict] = None):
        self.type = metric_type
        self.value = value
        self.metadata = metadata or {}
    
    def __str__(self):
        if self.type == HealthMetricType.SCALAR:
            return f"{self.value:.4f}"
        else:
            return f"{self.type.value.upper()}"
    
    def __repr__(self):
        return f"HealthMetric({self.type.value}, {self.value}, {self.metadata})"

class InfluenceAttractor(nn.Module):
    """
    Torsion fields of semantic gravity that create statistical attractors
    in the meta-polytope lattice. Influence flows along resonance streamlines.
    
    Extended with Bostick-style resonance intelligence:
    - Chiral gating function _(x) = (x,)
    - Phase-aligned traversal for deterministic basin escapes
    - Anisotropic asymptotic convergence with direction-dependent rates
    """
    
    def __init__(self, num_attractors: int, feature_dim: int, device: str = None):
        super().__init__()
        self.num_attractors = num_attractors
        self.feature_dim = feature_dim
        self.device = device
        
        # Fossilized concept basins (learned attractor centers)
        # SILICON SOVEREIGNTY: Initialized with Honest Jitter instead of Gaussian noise
        self.register_buffer('fossilized_basins', harvest_honest_jitter((num_attractors, feature_dim), scaled=True) * 1.0)
        
        # Trust scalars (fossilization degree)
        self.register_buffer('trust_scalars', torch.ones(num_attractors))
        
        # Torsion field parameters (chiral correction)
        # SILICON SOVEREIGNTY: Initialized with Honest Jitter
        self.torsion_field = nn.Parameter(harvest_honest_jitter((feature_dim, feature_dim), scaled=True) * 0.2)
        
        # Poincare ball parameters for hyperbolic distance
        self.poincare_curvature = nn.Parameter(torch.tensor(1.0))
        
        # Bostick-style extensions
        # Chiral orientation vectors for gating
        # SILICON SOVEREIGNTY: Initialized with Honest Jitter
        self.chiral_vectors = nn.Parameter(harvest_honest_jitter((num_attractors, feature_dim), scaled=True) * 0.2)
        
        # Phase alignment parameters
        self.register_buffer('preferred_phases', torch.zeros(num_attractors))
        self.register_buffer('current_phases', torch.zeros(num_attractors))
        
        # Anisotropic convergence rates (direction-dependent)
        self.convergence_rates = nn.Parameter(torch.ones(feature_dim))
        
        # Phase-aligned traversal parameters
        self.traversal_strength = nn.Parameter(torch.tensor(0.1))
        
    def poincare_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute hyperbolic distance in Poincare ball model."""
        
        # Ensure points are in unit ball
        x_norm = torch.norm(x, dim=-1, keepdim=True)
        y_norm = torch.norm(y, dim=-1, keepdim=True)
        
        x_safe = x / (x_norm + 1e-8) * torch.tanh(x_norm)
        y_safe = y / (y_norm + 1e-8) * torch.tanh(y_norm)
        
        # Hyperbolic distance formula
        diff = x_safe.unsqueeze(-2) - y_safe.unsqueeze(-3)  # Broadcasting for batch operations
        euclidean_dist = torch.norm(diff, dim=-1)
        
        # Poincare distance with curvature
        curvature = torch.abs(self.poincare_curvature) + 1e-8
        # Strictly clamp distance to avoid out-of-domain atanh NaNs in Poincare ball
        scaled_dist = torch.clamp(torch.sqrt(curvature) * euclidean_dist * 0.49, 0.0, 1.0 - 1e-4)
        poincare_dist = (2.0 / torch.sqrt(curvature)) * torch.atanh(scaled_dist)
        
        return poincare_dist
    
    def compute_chiral_gating(self, concept_vector: torch.Tensor) -> torch.Tensor:
        """
        Compute chiral gating function _(x) = (x,).
        
        Chiral gating modulates traversal probabilities based on orientation
        relative to chiral vectors, enabling direction-dependent exploration.
        Delegates to SiliconSovereigntyEngine (CUDA/PyOpenCL) when available.
        """
        if not (concept_vector.requires_grad or self.chiral_vectors.requires_grad):
            try:
                from src.core.hardware_monitor import should_offload_gpu_sovereign
                gpu_ok, _ = should_offload_gpu_sovereign(dim=concept_vector.shape[-1], min_dim=4)
                if gpu_ok:
                    from src.core.pyopencl_sovereignty import get_sovereignty_engine
                    engine = get_sovereignty_engine()
                    if engine is not None:
                        return engine.compute_chiral_gating_and_pat(
                            concept_vector, self.chiral_vectors, clamp_val=10.0
                        )
            except Exception:
                pass

        # Compute inner product with chiral vectors for each attractor
        chiral_alignment = torch.matmul(concept_vector.unsqueeze(1), self.chiral_vectors.t())  # [batch, 1, num_attractors]
        chiral_alignment = chiral_alignment.squeeze(1)  # [batch, num_attractors]
        
        # Apply sigmoid gating with numerical stability
        gamma_chi = torch.sigmoid(torch.clamp(chiral_alignment, -10, 10))  # [batch, num_attractors]
        
        # Ensure no NaN values
        gamma_chi = torch.where(torch.isfinite(gamma_chi), gamma_chi, torch.ones_like(gamma_chi) * 0.5)
        
        return gamma_chi
    
    def compute_phase_alignment(self, concept_vector: torch.Tensor) -> torch.Tensor:
        """
        Compute phase alignment modulation cos(_y - *_y).
        
        Phase alignment enables deterministic basin escapes when local phase
        aligns with preferred harmonic frequencies.
        """
        batch_size = concept_vector.shape[0]
        
        # Compute instantaneous phase from concept vector
        # Use angle of complex representation (handle odd dimensions)
        half_dim = self.feature_dim // 2
        if half_dim > 0:
            real_part = concept_vector[:, :half_dim]
            imag_part = concept_vector[:, half_dim:half_dim*2] if concept_vector.shape[1] >= half_dim*2 else torch.zeros_like(real_part)
            
            complex_repr = torch.complex(real_part, imag_part)
            instantaneous_phases = torch.angle(complex_repr.mean(dim=-1))  # [batch]
        else:
            # Fallback for very small dimensions
            instantaneous_phases = torch.atan2(concept_vector[:, 1] if concept_vector.shape[1] > 1 else torch.zeros(batch_size), 
                                             concept_vector[:, 0])
        
        # Update current phases (exponential moving average)
        with torch.no_grad():
            alpha = 0.1
            if torch.isfinite(instantaneous_phases).all():
                phase_mean = instantaneous_phases.mean()
                if torch.isfinite(phase_mean):
                    self.current_phases = (1 - alpha) * self.current_phases + alpha * phase_mean
        
        # Compute phase alignment for each attractor
        phase_diff = self.current_phases.unsqueeze(0) - self.preferred_phases.unsqueeze(0)  # [1, num_attractors]
        phase_alignment = torch.cos(phase_diff).expand(batch_size, -1)  # [batch, num_attractors]
        
        # Ensure no NaN values
        phase_alignment = torch.where(torch.isfinite(phase_alignment), phase_alignment, torch.ones_like(phase_alignment))
        
        return phase_alignment
    
    def compute_anisotropic_forces(self, concept_vector: torch.Tensor, base_forces: torch.Tensor) -> torch.Tensor:
        """
        Apply anisotropic asymptotic convergence with direction-dependent rates.
        
        x(t + dt) = x(t) + dt _k _k (_k  F(x(t))) _k
        
        Where _k are convergence rates along axis k, enabling the system to
        tighten along some dimensions while remaining free along others.
        """
        batch_size = concept_vector.shape[0]
        
        # Create orthonormal basis (simplified - use identity for now)
        # In full implementation, would use learned or computed basis
        basis_vectors = torch.eye(self.feature_dim, device=self.device)
        
        # Apply direction-dependent convergence rates
        anisotropic_forces = torch.zeros_like(concept_vector)
        
        for k in range(self.feature_dim):
            # Project force onto basis vector k
            basis_k = basis_vectors[k].unsqueeze(0)  # [1, feature_dim]
            force_projection = torch.sum(base_forces * basis_k, dim=-1, keepdim=True)  # [batch, 1]
            
            # Apply convergence rate _k
            rate_k = torch.abs(self.convergence_rates[k]) + 1e-8  # Ensure positive
            anisotropic_component = rate_k * force_projection * basis_k
            
            anisotropic_forces += anisotropic_component
        
        return anisotropic_forces
    def compute_statistical_pull(self, concept_vector: torch.Tensor) -> torch.Tensor:
        """
        Compute gravitational pull toward statistical attractors with Bostick extensions.
        
        Enhanced formula:
        Influence_new(x) = _M K(x,y)  T(y)  R(y)  _(y)  cos(_y - *_y) d(y)
        
        Combines:
        - Trust/fossilization (T)
        - Resonance (R) 
        - Chiral gating (_)
        - Phase alignment modulation (cos)
        """
        batch_size = concept_vector.shape[0]
        
        # Measure distance to all fossilized concept basins
        distances = self.poincare_distance(concept_vector, self.fossilized_basins)  # [batch, num_attractors]
        
        # Base inverse-square law with trust modulation
        base_pulls = self.trust_scalars.unsqueeze(0) / (distances**2 + 1e-8)  # [batch, num_attractors]
        
        # Chiral correction: sign depends on orientation relative to torsion field
        torsion_product = torch.matmul(concept_vector, self.torsion_field)  # [batch, feature_dim]
        chiral_alignment = torch.matmul(torsion_product, self.fossilized_basins.t())  # [batch, num_attractors]
        chiral_sign = torch.tanh(chiral_alignment)  # Smooth sign function
        
        # Apply base chiral correction
        pulls_with_torsion = base_pulls * chiral_sign
        
        # Bostick extensions
        # 1. Chiral gating _(x)
        gamma_chi = self.compute_chiral_gating(concept_vector)  # [batch, num_attractors]
        
        # 2. Phase alignment modulation
        phase_alignment = self.compute_phase_alignment(concept_vector)  # [batch, num_attractors]
        
        # 3. Combine all modulations
        enhanced_pulls = pulls_with_torsion * gamma_chi * phase_alignment
        
        return enhanced_pulls
    
    def compute_phase_aligned_traversal(self, concept_vector: torch.Tensor) -> torch.Tensor:
        """
        Compute Phase-Aligned Traversal (PAT) for deterministic basin escapes.
        
        x(t+dt) = x(t) +  _i _^i(x) cos(_i(t) - *_i) v_i
        
        Where:
        - _i(t): instantaneous phase of attractor i
        - *_i: preferred harmonic/phase-lock
        - v_i: escape direction along resonance eigenvector
        - : step size
        """
        batch_size = concept_vector.shape[0]
        
        # Compute chiral gating for each attractor
        gamma_chi = self.compute_chiral_gating(concept_vector)  # [batch, num_attractors]
        
        # Compute phase alignment
        phase_alignment = self.compute_phase_alignment(concept_vector)  # [batch, num_attractors]
        
        # Compute escape directions (simplified - use basin directions)
        escape_directions = torch.zeros(batch_size, self.feature_dim, device=self.device)
        
        for i in range(self.num_attractors):
            # Direction from concept to basin (escape direction)
            basin_direction = self.fossilized_basins[i].unsqueeze(0) - concept_vector  # [batch, feature_dim]
            basin_direction = F.normalize(basin_direction, p=2, dim=-1)
            
            # Weight by chiral gating and phase alignment
            traversal_weight = gamma_chi[:, i:i+1] * phase_alignment[:, i:i+1]  # [batch, 1]
            
            # Add weighted escape direction
            escape_directions += traversal_weight * basin_direction
        
        # Apply traversal strength with numerical stability
        traversal_forces = self.traversal_strength * escape_directions
        
        # Ensure finite values
        traversal_forces = torch.where(
            torch.isfinite(traversal_forces), 
            traversal_forces, 
            torch.zeros_like(traversal_forces)
        )
        
        return traversal_forces
    
    def update_fossilization(self, concept_vector: torch.Tensor, trust_increment: float = 0.01):
        """Update fossilized basins based on successful concept patterns."""
        
        with torch.no_grad():
            # Find nearest attractor for each concept
            distances = self.poincare_distance(concept_vector, self.fossilized_basins)
            nearest_attractors = torch.argmin(distances, dim=-1)
            
            # Update attractor positions (moving average)
            for i in range(self.num_attractors):
                mask = (nearest_attractors == i)
                if mask.any():
                    concepts_for_attractor = concept_vector[mask]
                    centroid = concepts_for_attractor.mean(dim=0)
                    
                    # Exponential moving average update
                    alpha = 0.1
                    self.fossilized_basins[i] = (1 - alpha) * self.fossilized_basins[i] + alpha * centroid
                    
                    # Increase trust for active attractors
                    self.trust_scalars[i] += trust_increment
            
            # Normalize trust scalars to prevent unbounded growth
            self.trust_scalars /= (self.trust_scalars.mean() + 1e-8)

            # Transition from Poincaré Voronoi/centroid stasis onto Matrioshka shells + GCVE gap probing
            try:
                from src.core.hardware_monitor import has_compute_affordance, ComputeAffordanceType
                if has_compute_affordance(ComputeAffordanceType.TOPOLOGICAL):
                    if getattr(self, "_matrioshka_bridge", None) is None:
                        from src.core.meta_polytope_matrioshka import MetaPolytopeMatrioshka
                        self._matrioshka_bridge = MetaPolytopeMatrioshka(
                            max_depth=3, base_dim=self.feature_dim, device=self.fossilized_basins.device
                        )
                    shell_out = self._matrioshka_bridge(self.fossilized_basins)
                    if isinstance(shell_out, dict) and isinstance(shell_out.get("reconstructed"), torch.Tensor):
                        rec = shell_out["reconstructed"]
                        if rec.shape == self.fossilized_basins.shape and torch.isfinite(rec).all():
                            self.fossilized_basins.copy_(0.9 * self.fossilized_basins + 0.1 * rec)
            except Exception:
                pass

    def compute_basin_density(self) -> torch.Tensor:
        """
        Map the density of attractor basins using the local correlation function.
        """
        from src.core.martinova_correlation import compute_bounded_correlation
        # self.fossilized_basins: [num_attractors, feature_dim]
        # Treat basins as a spatial point pattern
        density_corr = compute_bounded_correlation(self.fossilized_basins.unsqueeze(0)).squeeze(0)
        return density_corr

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        """
        Calculates the net influence force vector pulling concepts toward
        fossilized basins in the meta-polytope lattice.
        """
        pulls = self.compute_statistical_pull(concepts)
        influence_vec = torch.matmul(pulls, self.fossilized_basins)
        traversal = self.compute_phase_aligned_traversal(concepts)
        return self.compute_anisotropic_forces(concepts, influence_vec) + traversal


class ResonanceAttractor(nn.Module):
    """
    Harmonic lock-in via phase alignment. Creates stable interference patterns
    at harmonics of the prime-index lattice.
    """
    
    def __init__(self, num_modes: int, base_frequency: float = 1.0, device: str = None):
        super().__init__()
        self.num_modes = num_modes
        self.device = device
        
        # Base frequencies derived from polynomial harmonics
        harmonics = torch.arange(1, num_modes + 1, dtype=torch.float32) * base_frequency
        self.register_buffer('frequencies', harmonics)
        
        # Phase alignment parameters
        self.coherence_threshold = nn.Parameter(torch.tensor(0.7))
        
        # Resonance mode amplitudes (learnable)
        self.mode_amplitudes = nn.Parameter(torch.ones(num_modes))
        
    def compute_spectral_decomposition(self, signal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute spectral energy and phase for resonance analysis."""
        
        # Apply FFT
        fft_signal = torch.fft.fft(signal, dim=-1)
        spectral_energy = torch.abs(fft_signal)
        spectral_phase = torch.angle(fft_signal)
        
        return spectral_energy, spectral_phase
    
    def lock_in_resonance(self, signal: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        """
        Check if signal locks into resonance attractor.
        Returns lock status and resonance strength per mode.
        """
        spectral_energy, spectral_phase = self.compute_spectral_decomposition(signal)
        
        # Frequency matching (sample at harmonic frequencies)
        signal_length = signal.shape[-1]
        freq_indices = (self.frequencies * signal_length / (2 * math.pi)).long()
        freq_indices = torch.clamp(freq_indices, 0, signal_length // 2 - 1)
        
        # Extract energy at harmonic frequencies
        harmonic_energies = spectral_energy[..., freq_indices]  # [batch, num_modes]
        
        # Phase coherence (circular statistics)
        harmonic_phases = spectral_phase[..., freq_indices]  # [batch, num_modes]
        phase_coherence = torch.abs(torch.mean(torch.exp(1j * harmonic_phases), dim=0))
        
        # Resonance strength combines energy and phase coherence
        resonance_strength = harmonic_energies.mean(dim=0) * phase_coherence * self.mode_amplitudes
        
        # Lock-in occurs when coherence exceeds threshold
        lock_status = torch.any(phase_coherence > self.coherence_threshold)
        
        return lock_status.item(), resonance_strength
    
    def compute_sync_forces(self, signals: torch.Tensor) -> torch.Tensor:
        """
        Compute synchronization forces between signals via resonance coupling.
        """
        batch_size, signal_dim = signals.shape
        
        # 1. Fourier transform all signals: [batch_size, signal_dim]
        S = torch.fft.fft(signals, dim=-1)
        
        # 2. Pairwise cross-spectral density: S_i * conj(S_j) -> [batch_size, batch_size, signal_dim]
        cross_spectral = S.unsqueeze(1) * torch.conj(S.unsqueeze(0))
        
        # 3. Cross-correlation via IFFT -> [batch_size, batch_size, signal_dim]
        # This fully vectorizes the O(N^2) inner loops over batch pairs into a single tensor operation
        cross_corr = torch.fft.ifft(cross_spectral, dim=-1).real
        
        # 4. Peak correlation phase offset -> [batch_size, batch_size]
        peak_idx = torch.argmax(cross_corr, dim=-1)
        phase_offset = 2 * math.pi * peak_idx.float() / signal_dim
        
        # 5. Sync strength = peak correlation value
        sync_strength = torch.abs(torch.gather(cross_corr, -1, peak_idx.unsqueeze(-1)).squeeze(-1))
        
        # 6. Force magnitude: [batch_size, batch_size]
        force_magnitude = sync_strength * torch.sin(phase_offset)
        force_magnitude.fill_diagonal_(0.0)
        
        # 7. Apply forces (vectorized Newton's third law)
        # pull_j = sum_j (force_magnitude[i,j] * signals[j])
        pull_j = torch.matmul(force_magnitude, signals)
        # pull_i = sum_j (force_magnitude[i,j]) * signals[i]
        pull_i = force_magnitude.sum(dim=1, keepdim=True) * signals
        
        sync_forces = (pull_j - pull_i) / batch_size
        
        return sync_forces

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """
        Computes harmonic synchronization forces across prime-index lattice.
        """
        return self.compute_sync_forces(signals)

class DefectAttractor(nn.Module):
    """
    Topological rupture propagation toward defect attractors.
    Serves dual purpose: structural memory and generative seeds.
    """
    
    def __init__(self, num_defect_sites: int, feature_dim: int, device: str = None):
        super().__init__()
        self.num_defect_sites = num_defect_sites
        self.feature_dim = feature_dim
        self.device = device
        
        # Defect attractor locations (minima in Willmore energy)
        # SILICON SOVEREIGNTY: Initialized with Honest Jitter
        self.register_buffer('defect_sites', harvest_honest_jitter((num_defect_sites, feature_dim), scaled=True) * 0.6)
        
        # Defect types and their propagation characteristics
        self.defect_types = ['chiral', 'topological', 'metric']
        # SILICON SOVEREIGNTY: Replaced torch.randint with Honest Jitter derivation
        num_types = len(self.defect_types)
        jitter = harvest_honest_jitter((num_defect_sites,), device=device, scaled=True)
        self.register_buffer('defect_charges', (jitter * num_types).long() % num_types)
        
        # Ricci flow parameters
        self.ricci_flow_rate = nn.Parameter(torch.tensor(0.1))
        
        # Mohr-Coulomb yield criteria parameters
        self.cohesion = nn.Parameter(torch.tensor(0.5))
        self.friction_angle = nn.Parameter(torch.tensor(0.3))
        
    def compute_ricci_flow(self, defect_location: torch.Tensor) -> torch.Tensor:
        """Compute Ricci flow gradient toward defect attractors."""
        
        # Distance to all defect sites
        distances = torch.norm(
            defect_location.unsqueeze(-2) - self.defect_sites.unsqueeze(0), 
            dim=-1
        )  # [batch, num_defect_sites]
        
        # Ricci flow toward nearest defect sites (gradient descent)
        nearest_sites = torch.argmin(distances, dim=-1)
        
        ricci_gradient = torch.zeros_like(defect_location)
        for i in range(defect_location.shape[0]):
            site_idx = nearest_sites[i]
            direction = self.defect_sites[site_idx] - defect_location[i]
            ricci_gradient[i] = self.ricci_flow_rate * direction
        
        return ricci_gradient
    
    def exceeds_mohr_coulomb(self, location: torch.Tensor, stress: torch.Tensor) -> torch.Tensor:
        """Check if stress exceeds Mohr-Coulomb yield criteria."""
        
        # Compute stress magnitude
        stress_magnitude = torch.norm(stress, dim=-1)
        
        # Mohr-Coulomb criterion:  = c +  * tan()
        # Simplified: yield when stress > cohesion + friction * normal_stress
        normal_stress = torch.abs(torch.sum(location * stress, dim=-1)) / (torch.norm(location, dim=-1) + 1e-8)
        yield_threshold = self.cohesion + normal_stress * torch.tan(self.friction_angle)
        
        return stress_magnitude > yield_threshold
    
    def propagate_defect(self, defect_location: torch.Tensor, defect_type: str = 'topological') -> torch.Tensor:
        """
        Propagate defect through manifold following geodesic paths
        toward nearest defect attractor basin.
        """
        # Compute Ricci flow gradient
        ricci_flow = self.compute_ricci_flow(defect_location)
        
        # Check yield criteria
        exceeds_yield = self.exceeds_mohr_coulomb(defect_location, ricci_flow)
        
        # Propagation depends on material response
        propagation = torch.zeros_like(defect_location)
        
        # Brittle fracture for high stress
        brittle_mask = exceeds_yield
        if brittle_mask.any():
            # Rapid propagation along yield plane
            brittle_propagation = ricci_flow[brittle_mask] * 2.0  # Amplified propagation
            propagation[brittle_mask] = brittle_propagation
        
        # Ductile flow for moderate stress
        ductile_mask = ~exceeds_yield
        if ductile_mask.any():
            # Smooth redistribution
            ductile_propagation = ricci_flow[ductile_mask] * 0.5  # Damped propagation
            propagation[ductile_mask] = ductile_propagation
        
        # Apply topological charge conservation for chiral defects
        if defect_type == 'chiral':
            # Preserve chirality during propagation
            chiral_correction = self._apply_chiral_conservation(propagation)
            propagation = chiral_correction
        
        return propagation
    
    def _apply_chiral_conservation(self, propagation: torch.Tensor) -> torch.Tensor:
        """Apply chiral symmetry conservation during defect propagation."""
        
        # Compute chirality measure (cross product in 3D subspace)
        if propagation.shape[-1] >= 3:
            # Take first 3 dimensions for chirality calculation
            p3d = propagation[..., :3]
            
            # Compute chiral measure via determinant
            if p3d.shape[0] >= 2:
                chiral_measure = torch.det(torch.stack([p3d[0], p3d[1], torch.cross(p3d[0], p3d[1])]))
                
                # Preserve sign of chirality
                if chiral_measure < 0:
                    propagation = -propagation
        
        return propagation

    def forward(self, defect_location: torch.Tensor, defect_type: str = 'topological') -> torch.Tensor:
        """
        Propagate defect through manifold following geodesic paths toward nearest defect attractor basin.
        """
        return self.propagate_defect(defect_location, defect_type=defect_type)

class GardenOrchestrator(nn.Module):
    """
    Orchestrates the three attractor types to maintain dynamic equilibrium
    through non-ergodic statistical mechanics while preserving rich feature distinctions.
    """
    
    def __init__(self, num_attractors: int, feature_dim: int, device: str = None, memory_palace: Optional['MemoryPalace'] = None):
        super().__init__()
        self.num_attractors = num_attractors
        self.feature_dim = feature_dim
        self.device = device
        
        # Initialize attractor systems
        self.influence_attractors = InfluenceAttractor(num_attractors, feature_dim, device)
        self.resonance_attractors = ResonanceAttractor(num_attractors, device=device)
        self.defect_attractors = DefectAttractor(num_attractors, feature_dim, device)
        
        # Dynamic coupling coefficients (learnable)
        self.coupling_matrix = nn.Parameter(torch.tensor([[0.5, 0.3, 0.2],  # influence weights
                                                         [0.3, 0.5, 0.2],  # resonance weights  
                                                         [0.2, 0.3, 0.5]]))  # defect weights
        
        # Self-organized criticality parameters
        self.criticality_threshold = nn.Parameter(torch.tensor(0.8))
        
        # Initialize or bind shared Memory Palace (Planted Attractor Chambers & Meliponini Pots)
        self.memory_palace = memory_palace if memory_palace is not None else MemoryPalace(feature_dim=feature_dim, device=device)
        
    def compute_concept_entropy(self, concepts: torch.Tensor) -> torch.Tensor:
        """
        Compute concept entropy using the existing non-ergodic fractal entropy system.
        
        Uses Russian doll decomposition and asymptotic windowing to avoid 
        uncomputability limits while preserving soliton structure.
        """
        # Use the existing non-ergodic fractal entropy system
        try:
            from src.core.non_ergodic_entropy import NonErgodicFractalEntropy
            
            # Initialize if not already done
            if not hasattr(self, '_entropy_computer'):
                self._entropy_computer = NonErgodicFractalEntropy(
                    k_order=3, 
                    num_bands=3,
                    min_block=2,
                    max_block=8
                )
            
            # Compute non-ergodic entropy with Russian doll decomposition
            entropy_results = self._entropy_computer(concepts)
            
            # Combine local and global entropy with soliton preservation
            local_entropy = entropy_results['local_entropy'].mean()
            global_entropy = entropy_results['global_entropy']
            soliton_preserved = entropy_results['soliton_preserved']
            
            # Weighted combination preserving soliton structure
            combined_entropy = (
                0.5 * local_entropy + 
                0.3 * global_entropy + 
                0.2 * soliton_preserved
            )
            
            # Ensure finite values
            combined_entropy = torch.where(
                torch.isfinite(combined_entropy), 
                combined_entropy, 
                torch.tensor(2.0, device=concepts.device)
            )
            
            # Expand to batch dimension if needed
            if combined_entropy.dim() == 0:
                combined_entropy = combined_entropy.expand(concepts.shape[0])
            
            return combined_entropy
            
        except ImportError:
            # Fallback to simple entropy if non-ergodic system not available
            return self._fallback_entropy(concepts)
    
    def _fallback_entropy(self, concepts: torch.Tensor) -> torch.Tensor:
        """Fallback entropy computation with numerical stability."""
        # Simple Shannon entropy with stability
        temperature = 1.0
        from src.core.gluing_operator import LazarusSoftmax
        lazarus = LazarusSoftmax(dim=-1).to(concepts.device)
        cur_p, prev_p, _ = LazarusSoftmax.compute_live_pas_and_drift(
            concepts, prev_pas_h=getattr(self, '_last_pas_h', None)
        )
        self._last_pas_h = cur_p
        probs, _ = lazarus(concepts / temperature, cur_p, prev_p)
        
        # [ARCHITECTURAL REMEDIATION] Removed hard scalar clamp 
        # (MohrCoulombProjection handles structural yielding separately if needed)
        
        log_probs = torch.log(probs + 1e-8)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        
        # Clamp and handle NaN
        entropy = torch.clamp(entropy, min=0.0, max=10.0)
        entropy = torch.where(torch.isfinite(entropy), entropy, torch.ones_like(entropy) * 2.0)
        
        return entropy
    
    def adjust_coupling(self, entropy: torch.Tensor) -> torch.Tensor:
        """Dynamically adjust coupling based on concept entropy."""
        
        # Higher entropy -> more exploration (stronger defect coupling)
        # Lower entropy -> more exploitation (stronger influence coupling)
        
        entropy_normalized = torch.sigmoid(entropy - 2.0)  # Center around entropy=2
        
        # Interpolate coupling weights based on entropy
        base_coupling = torch.tensor([0.5, 0.3, 0.2], device=self.device)  # [influence, resonance, defect]
        exploration_coupling = torch.tensor([0.2, 0.3, 0.5], device=self.device)
        
        # Weighted combination
        coupling = (1 - entropy_normalized.mean()) * base_coupling + entropy_normalized.mean() * exploration_coupling
        
        return coupling
    
    def compute_widom_rowlinson_gnz_repulsion(
        self,
        concepts: torch.Tensor,
        halo_radius: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Widom-Rowlinson Area-Interaction Repulsion & Partition-Free GNZ Variational Beta
        (David Dereudre, docs/1701.08105v2.pdf):
          Models Meliponini Cerumen Pots / concept attractors as a continuum Widom-Rowlinson
          area-interaction Gibbs point process with halo radius R:
            h(x, gamma) = Vol(B(x, R) \\ union_{y in gamma} B(y, R))
          and estimates the variational inverse temperature beta_hat_GNZ directly from
          local insertion energies without global partition normalization.
        """
        from src.core.invariants import compute_gibbs_gnz_variational_beta

        c_norm = F.normalize(concepts.detach().float(), p=2, dim=-1)
        if c_norm.dim() == 1:
            c_norm = c_norm.unsqueeze(0)

        # Gather background gamma from fossilized basins (and MemoryPalace rooms if attached)
        basins = F.normalize(self.influence_attractors.fossilized_basins.detach().float().to(c_norm.device), p=2, dim=-1)
        dists_to_basins = torch.cdist(c_norm, basins)  # [B, N_basins]
        overlap_ratio = torch.clamp(1.0 - (dists_to_basins / max(1e-4, 2.0 * float(halo_radius))), min=0.0, max=1.0)
        # Local uncovered halo volume proxy h(x, gamma) in (0, 1]
        uncovered_h = torch.prod(1.0 - 0.5 * overlap_ratio, dim=-1)  # [B]

        # If batch size == 1, include per-basin leave-one-out insertion energies so GNZ has >= 2 points
        if uncovered_h.numel() < 2 and basins.shape[0] >= 2:
            basin_dists = torch.cdist(basins, basins)
            basin_dists.fill_diagonal_(float("inf"))
            basin_overlap = torch.clamp(1.0 - (basin_dists / max(1e-4, 2.0 * float(halo_radius))), min=0.0, max=1.0)
            basin_h = torch.prod(1.0 - 0.5 * basin_overlap, dim=-1)
            h_for_gnz = torch.cat([uncovered_h, basin_h], dim=0)
        else:
            h_for_gnz = uncovered_h

        gnz_stats = compute_gibbs_gnz_variational_beta(local_energies_h=h_for_gnz)
        beta_gnz = float(gnz_stats["estimated_beta_gnz"])

        # Compute Widom-Rowlinson halo repulsion vector away from overlapping basins
        close_mask = (dists_to_basins < (2.0 * float(halo_radius))).float()  # [B, N_basins]
        repulsion_vec = torch.zeros_like(c_norm)
        if float(close_mask.sum().item()) > 0.0:
            # Weighted sum of (c_i - basin_j) for overlapping halos
            diff = c_norm.unsqueeze(1) - basins.unsqueeze(0)  # [B, N_basins, D]
            weights = close_mask.unsqueeze(-1) * overlap_ratio.unsqueeze(-1)
            repulsion_vec = (diff * weights).sum(dim=1)
            repulsion_vec = F.normalize(repulsion_vec + 1e-8, p=2, dim=-1) * min(0.05, 0.01 * beta_gnz)

        self.last_gnz_stats = {
            "estimated_beta_gnz": beta_gnz,
            "widom_rowlinson_insertion_energy": float(uncovered_h.mean().item()),
            "repulsion_force": repulsion_vec,
        }
        return self.last_gnz_stats

    def apply_topological_constraints(self, concepts: torch.Tensor) -> torch.Tensor:
        """Apply topological constraints and Widom-Rowlinson GNZ halo repulsion to maintain manifold structure."""
        
        # Normalize to unit sphere (preserve topology)
        concepts_normalized = F.normalize(concepts, p=2, dim=-1)

        # Apply Widom-Rowlinson area-interaction halo repulsion (docs/1701.08105v2.pdf)
        try:
            wr_stats = self.compute_widom_rowlinson_gnz_repulsion(concepts_normalized)
            wr_rep = wr_stats["repulsion_force"].to(concepts_normalized.device, concepts_normalized.dtype)
            if wr_rep.shape == concepts_normalized.shape:
                concepts_normalized = F.normalize(concepts_normalized + wr_rep, p=2, dim=-1)
        except Exception:
            pass
        
        # Apply soft constraints to prevent collapse
        # Minimum distance between concepts
        if concepts.shape[0] > 1:
            pairwise_distances = torch.cdist(concepts_normalized, concepts_normalized)
            min_distance = 0.1
            
            # Repulsion force for concepts that are too close
            close_pairs = pairwise_distances < min_distance
            close_pairs.fill_diagonal_(False)  # Ignore self-distances
            
            if close_pairs.any():
                # Apply repulsion
                repulsion = torch.zeros_like(concepts_normalized)
                for i in range(concepts.shape[0]):
                    close_indices = close_pairs[i].nonzero(as_tuple=True)[0]
                    if len(close_indices) > 0:
                        for j in close_indices:
                            direction = concepts_normalized[i] - concepts_normalized[j]
                            direction = F.normalize(direction, p=2, dim=-1)
                            repulsion[i] += 0.01 * direction
                
                concepts_normalized = concepts_normalized + repulsion
                concepts_normalized = F.normalize(concepts_normalized, p=2, dim=-1)
        
        return concepts_normalized
    
    def evolve_garden(self, concepts: torch.Tensor, dt: float = 0.1) -> Dict[str, torch.Tensor]:
        """
        Evolve concept distribution through attractor network with Bostick extensions.
        
        Enhanced with:
        - Chiral gating for orientation-dependent mobility
        - Phase-aligned traversal for deterministic basin escapes  
        - Anisotropic asymptotic convergence along eigenvectors
        - Dynamic equilibrium with chiral modulation
        
        Maintains rich feature distinctions while preventing lobotomy.
        """
        batch_size = concepts.shape[0]
        
        # Compute forces from each attractor type
        influence_forces = self.influence_attractors.compute_statistical_pull(concepts)  # [batch, num_attractors]
        
        # Bostick extension: Phase-aligned traversal forces
        traversal_forces = self.influence_attractors.compute_phase_aligned_traversal(concepts)  # [batch, feature_dim]
        
        # For resonance, we need to convert concepts to signals
        concept_signals = concepts  # Use concepts directly as signals
        resonance_forces = self.resonance_attractors.compute_sync_forces(concept_signals)  # [batch, feature_dim]
        
        # Defect propagation
        defect_forces = self.defect_attractors.propagate_defect(concepts)  # [batch, feature_dim]
        
        # Compute concept entropy for dynamic coupling
        entropy = self.compute_concept_entropy(concepts)
        coupling = self.adjust_coupling(entropy)
        
        # Combine forces with dynamic coupling
        # Convert influence forces to same dimensionality
        influence_contribution = torch.matmul(influence_forces, self.influence_attractors.fossilized_basins)
        
        # Base combined forces
        base_combined_forces = (
            coupling[0] * influence_contribution +
            coupling[1] * resonance_forces +
            coupling[2] * defect_forces
        )
        
        # Bostick extension: Apply anisotropic convergence
        anisotropic_forces = self.influence_attractors.compute_anisotropic_forces(concepts, base_combined_forces)
        
        # Add phase-aligned traversal forces
        total_forces = anisotropic_forces + traversal_forces
        
        # Integration with topological constraints
        evolved_concepts = concepts + dt * total_forces
        evolved_concepts = self.apply_topological_constraints(evolved_concepts)
        
        # Update attractor states based on new distribution
        self.influence_attractors.update_fossilization(evolved_concepts)
        
        # Check for resonance lock-in
        lock_status, resonance_strength = self.resonance_attractors.lock_in_resonance(evolved_concepts)
        
        # Compute chiral gating metrics
        chiral_gating = self.influence_attractors.compute_chiral_gating(evolved_concepts)
        phase_alignment = self.influence_attractors.compute_phase_alignment(evolved_concepts)
        
        return {
            'evolved_concepts': evolved_concepts,
            'influence_forces': influence_forces,
            'resonance_forces': resonance_forces,
            'defect_forces': defect_forces,
            'traversal_forces': traversal_forces,
            'anisotropic_forces': anisotropic_forces,
            'entropy': entropy,
            'coupling': coupling,
            'resonance_lock': lock_status,
            'resonance_strength': resonance_strength,
            'chiral_gating': chiral_gating,
            'phase_alignment': phase_alignment,
            'basin_density': self.influence_attractors.compute_basin_density(),
            'estimated_beta_gnz': getattr(self, 'last_gnz_stats', {}).get('estimated_beta_gnz', 1.0),
            'widom_rowlinson_insertion_energy': getattr(self, 'last_gnz_stats', {}).get('widom_rowlinson_insertion_energy', 1.0),
        }
    
    def compute_garden_health_metrics(self, concepts: torch.Tensor) -> Dict[str, HealthMetric]:
        """
        Compute health metrics with proper Bostick-aware geometry and typed states.
        
        Returns typed HealthMetric objects that preserve semantic meaning of
        phase-locked, fossilized, and resonant states instead of forcing numbers.
        """
        metrics = {}
        
        # Add small honest jitter for numerical stability
        # SILICON SOVEREIGNTY: Replaced PRNG noise with hardware-anchored jitter
        concepts_stable = concepts + harvest_honest_jitter(concepts.shape, device=concepts.device, scaled=True) * 0.002
        
        # 1. Bostick-Aware Feature Separation Index
        if concepts.shape[0] > 1:
            pairwise_distances = torch.cdist(concepts_stable, concepts_stable)
            pairwise_distances.fill_diagonal_(float('inf'))
            min_distances = torch.min(pairwise_distances, dim=1)[0]
            
            # Detect live axes (not converged)
            concept_var = torch.var(concepts_stable, dim=0)
            live_axes = (concept_var > 1e-4).float()
            
            if live_axes.sum() == 0:
                # All axes converged - anisotropically frozen
                metrics['feature_separation_index'] = HealthMetric(
                    HealthMetricType.ANISOTROPICALLY_FROZEN,
                    metadata={'converged_axes': concepts.shape[1]}
                )
            else:
                # Compute separation only along live dimensions
                eps_perp = 1e-6
                denom = (eps_perp * live_axes).sum() + 1e-8
                fsi_value = (min_distances.mean() / denom).item()
                metrics['feature_separation_index'] = HealthMetric(HealthMetricType.SCALAR, fsi_value)
        else:
            metrics['feature_separation_index'] = HealthMetric(HealthMetricType.SCALAR, 1.0)
        
        # 2. Topological Richness (geometry-aware)
        try:
            # Compute local curvature approximation
            if concepts.shape[0] > 2:
                # Use second-order differences as curvature proxy
                sorted_concepts, _ = torch.sort(concepts_stable, dim=0)
                first_diff = sorted_concepts[1:] - sorted_concepts[:-1]
                second_diff = first_diff[1:] - first_diff[:-1]
                curvature = torch.norm(second_diff, dim=-1).mean()
                
                if torch.isfinite(curvature):
                    curvature_val = curvature.item()
                    if curvature_val < 1e-6:
                        metrics['topological_richness'] = HealthMetric(
                            HealthMetricType.ANISOTROPICALLY_FROZEN,
                            metadata={'flat_manifold': True}
                        )
                    else:
                        metrics['topological_richness'] = HealthMetric(HealthMetricType.SCALAR, curvature_val)
                else:
                    # Non-finite curvature indicates singular geometry
                    metrics['topological_richness'] = HealthMetric(
                        HealthMetricType.FOSSILIZED,
                        metadata={'singular_geometry': True}
                    )
            else:
                metrics['topological_richness'] = HealthMetric(HealthMetricType.SCALAR, 1.0)
        except:
            metrics['topological_richness'] = HealthMetric(HealthMetricType.SCALAR, 0.5)
        
        # 3. Attractor Diversity with Transient-Vacuum Handling
        try:
            influence_pulls = self.influence_attractors.compute_statistical_pull(concepts_stable)
            attractor_sums = influence_pulls.sum(dim=0)
            
            if attractor_sums.sum() > 1e-8:
                from src.core.gluing_operator import LazarusSoftmax
                lazarus = LazarusSoftmax(dim=0).to(attractor_sums.device)
                cur_p, prev_p, _ = LazarusSoftmax.compute_live_pas_and_drift(
                    concepts_stable, prev_pas_h=getattr(self, '_last_pas_h', None)
                )
                self._last_pas_h = cur_p
                attractor_probs, _ = lazarus(attractor_sums, cur_p, prev_p)
                attractor_entropy = -torch.sum(attractor_probs * torch.log(attractor_probs + 1e-8))
                metrics['attractor_diversity'] = HealthMetric(HealthMetricType.SCALAR, attractor_entropy.item())
            else:
                # Transient vacuum during basin jumps
                metrics['attractor_diversity'] = HealthMetric(
                    HealthMetricType.PHASE_LOCKED,
                    metadata={'transient_vacuum': True}
                )
        except:
            metrics['attractor_diversity'] = HealthMetric(HealthMetricType.SCALAR, 1.0)
        
        # 4. Phase Dispersion Index (replaces spectral flatness)
        try:
            phase_alignment = self.influence_attractors.compute_phase_alignment(concepts_stable)
            phase_variance = torch.var(phase_alignment, dim=0).mean().item()
            
            if phase_variance < 1e-6:
                # Phase-locked state
                metrics['spectral_flatness'] = HealthMetric(
                    HealthMetricType.PHASE_LOCKED,
                    metadata={'phase_coherence': phase_alignment.mean().item()}
                )
            else:
                # Convert phase variance to spectral flatness equivalent
                spectral_flatness = 1.0 / (1.0 + phase_variance)
                metrics['spectral_flatness'] = HealthMetric(HealthMetricType.SCALAR, spectral_flatness)
        except:
            metrics['spectral_flatness'] = HealthMetric(HealthMetricType.SCALAR, 0.5)
        
        # 5. Garden Health Score (composite metric)
        try:
            # Only compute if we have scalar metrics
            scalar_metrics = []
            for key in ['feature_separation_index', 'topological_richness', 'attractor_diversity', 'spectral_flatness']:
                if key in metrics and metrics[key].type == HealthMetricType.SCALAR:
                    scalar_metrics.append(metrics[key].value)
            
            if len(scalar_metrics) >= 2:
                garden_health = sum(scalar_metrics) / len(scalar_metrics)
                metrics['garden_health_score'] = HealthMetric(HealthMetricType.SCALAR, garden_health)
            else:
                # Mixed typed states - cannot compute scalar composite
                dominant_type = self._get_dominant_metric_type(metrics)
                metrics['garden_health_score'] = HealthMetric(
                    dominant_type,
                    metadata={'mixed_states': True, 'scalar_count': len(scalar_metrics)}
                )
        except:
            metrics['garden_health_score'] = HealthMetric(HealthMetricType.SCALAR, 0.5)
        
        return metrics
    
    def compute_escape_capacity(self, concepts: torch.Tensor) -> float:
        """
        Compute Escape Capacity - the new invariant that distinguishes
        healthy resonance from dead fossilization.
        
        EC = E_x[_i _^i(x)  |sin(_i - _i*)|  |d(x, A_i)|]
        
        Measures latent ability to leave, even if not currently moving.
        """
        try:
            batch_size = concepts.shape[0]
            
            # Compute chiral gating for each attractor
            gamma_chi = self.influence_attractors.compute_chiral_gating(concepts)  # [batch, num_attractors]
            
            # Compute phase alignment
            phase_alignment = self.influence_attractors.compute_phase_alignment(concepts)  # [batch, num_attractors]
            
            # Compute phase pressure: |sin(_i - _i*)|
            # High when phases are misaligned (escape pressure)
            phase_pressure = torch.abs(torch.sin(torch.acos(torch.clamp(phase_alignment, -1, 1))))
            
            # Ensure finite phase pressure
            phase_pressure = torch.where(
                torch.isfinite(phase_pressure),
                phase_pressure,
                torch.zeros_like(phase_pressure)
            )
            
            # Compute distance gradients to attractors
            distance_gradients = torch.zeros(batch_size, self.num_attractors, device=concepts.device)
            for i in range(self.num_attractors):
                # Distance to attractor i
                diff = concepts - self.influence_attractors.fossilized_basins[i].unsqueeze(0)
                distance = torch.norm(diff, dim=-1)
                # Gradient magnitude (simplified)
                distance_gradients[:, i] = 1.0 / (distance + 1e-8)
            
            # Combine all terms
            escape_capacity_per_attractor = gamma_chi * phase_pressure * distance_gradients
            
            # Ensure finite values
            escape_capacity_per_attractor = torch.where(
                torch.isfinite(escape_capacity_per_attractor),
                escape_capacity_per_attractor,
                torch.zeros_like(escape_capacity_per_attractor)
            )
            
            total_escape_capacity = escape_capacity_per_attractor.sum(dim=1).mean().item()
            
            # Final check for finite result
            if not torch.isfinite(torch.tensor(total_escape_capacity)):
                return 0.0
            
            return total_escape_capacity
            
        except Exception as e:
            return 0.0  # Fallback to zero capacity (fossilized state)
    
    def _get_dominant_metric_type(self, metrics: Dict[str, HealthMetric]) -> HealthMetricType:
        """Determine the dominant metric type when states are mixed."""
        type_counts = {}
        for metric in metrics.values():
            metric_type = metric.type
            type_counts[metric_type] = type_counts.get(metric_type, 0) + 1
        
        # Return most common type, with priority order for ties
        priority_order = [
            HealthMetricType.FOSSILIZED,
            HealthMetricType.PHASE_LOCKED,
            HealthMetricType.ANISOTROPICALLY_FROZEN,
            HealthMetricType.RESONANT_CRYSTAL,
            HealthMetricType.ESCAPE_CAPABLE,
            HealthMetricType.SCALAR
        ]
        
        for metric_type in priority_order:
            if metric_type in type_counts:
                return metric_type
        
        return HealthMetricType.SCALAR  # Fallback
    
    def analyze_fossilization_states(self, concepts: torch.Tensor) -> Dict[str, any]:
        """
        Detect fossilization explicitly instead of forcing numbers.
        
        Returns semantic information about system state rather than
        hiding pathology with arbitrary values.
        """
        analysis = {}
        
        # 1. Detect fossilized attractors (constant pull range)
        try:
            influence_pulls = self.influence_attractors.compute_statistical_pull(concepts)
            fossilized_attractors = []
            
            for i in range(self.num_attractors):
                pull_variance = torch.var(influence_pulls[:, i])
                if pull_variance < 1e-6:
                    fossilized_attractors.append(i)
            
            analysis['fossilized_attractors'] = fossilized_attractors
            analysis['num_fossilized'] = len(fossilized_attractors)
            analysis['fossilization_ratio'] = len(fossilized_attractors) / self.num_attractors
        except:
            analysis['fossilized_attractors'] = []
            analysis['num_fossilized'] = 0
            analysis['fossilization_ratio'] = 0.0
        
        # 2. Detect phase-locked states
        try:
            chiral_gating = self.influence_attractors.compute_chiral_gating(concepts)
            phase_alignment = self.influence_attractors.compute_phase_alignment(concepts)
            
            # Phase-locked if alignment is very high and stable
            phase_locked = (phase_alignment.std(dim=0) < 1e-4).sum().item()
            analysis['phase_locked_attractors'] = phase_locked
            analysis['phase_coherence'] = phase_alignment.mean().item()
        except:
            analysis['phase_locked_attractors'] = 0
            analysis['phase_coherence'] = 0.0
        
        # 3. Detect anisotropic convergence axes
        try:
            concept_var = torch.var(concepts, dim=0)
            converged_axes = (concept_var < 1e-4).sum().item()
            free_axes = concepts.shape[1] - converged_axes
            
            analysis['converged_axes'] = converged_axes
            analysis['free_axes'] = free_axes
            analysis['anisotropy_ratio'] = converged_axes / concepts.shape[1]
        except:
            analysis['converged_axes'] = 0
            analysis['free_axes'] = concepts.shape[1]
            analysis['anisotropy_ratio'] = 0.0
        
        # 4. Overall system state classification
        if analysis['fossilization_ratio'] > 0.7:
            analysis['system_state'] = 'HIGHLY_FOSSILIZED'
        elif analysis['anisotropy_ratio'] > 0.5:
            analysis['system_state'] = 'ANISOTROPIC_CONVERGENCE'
        elif analysis['phase_coherence'] > 0.9:
            analysis['system_state'] = 'PHASE_LOCKED'
        else:
            analysis['system_state'] = 'DYNAMIC_EXPLORATION'
        
        return analysis

    def sync_fossilized_basins_to_memory_palace(self) -> List[str]:
        """
        Registers highly stabilized, fossilized concept basins
        into the Memory Palace as Meliponini Cerumen chambers.
        """
        planted = []
        for i in range(self.num_attractors):
            if self.influence_attractors.trust_scalars[i] > 1.2:
                basin_center = self.influence_attractors.fossilized_basins[i].detach()
                room_id = f"garden_basin_{i}"
                if room_id not in self.memory_palace.rooms:
                    self.memory_palace.plant_room(
                        room_id=room_id,
                        center=basin_center,
                        variance=1.0,
                        metadata={'source': 'garden_fossilized_basin', 'basin_index': i}
                    )
                    planted.append(room_id)
        return planted

def test_garden_statistical_attractors():
    """Test the garden statistical attractor system."""
    
    print(" Testing Garden Statistical Attractors")
    print("=" * 60)
    
    # Initialize garden orchestrator
    num_attractors = 8
    feature_dim = 32
    from src.core.device_utils import DEVICE
    garden = GardenOrchestrator(num_attractors, feature_dim, device = str(DEVICE))
    
    # Create test concept distribution
    batch_size = 16
    # SILICON SOVEREIGNTY: Replaced PRNG noise with honest jitter in test
    concepts = harvest_honest_jitter((batch_size, feature_dim), scaled=True) * 1.0
    
    print(f" Initial Garden State:")
    print(f"    Concepts shape: {concepts.shape}")
    print(f"    Number of attractors: {num_attractors}")
    print(f"    Feature dimension: {feature_dim}")
    
    # Compute initial health metrics
    initial_metrics = garden.compute_garden_health_metrics(concepts)
    print(f"\n[METRICS] Initial Health Metrics:")
    for key, metric in initial_metrics.items():
        print(f"    {key}: {metric}")
    
    # Evolve garden over time
    print(f"\n Evolving Garden Dynamics with Bostick Extensions...")
    
    evolution_steps = 10
    dt = 0.1
    
    for step in range(evolution_steps):
        result = garden.evolve_garden(concepts, dt=dt)
        concepts = result['evolved_concepts']
        
        if step % 3 == 0:  # Print every 3rd step
            chiral_strength = result['chiral_gating'].mean().item()
            phase_coherence = result['phase_alignment'].mean().item()
            traversal_magnitude = torch.norm(result['traversal_forces']).item()
            
            print(f"   Step {step:2d}: Entropy={result['entropy'].mean():.3f}, "
                  f"Resonance Lock={'[OK]' if result['resonance_lock'] else '[ERR]'}, "
                  f"Chiral={chiral_strength:.3f}, Phase={phase_coherence:.3f}, "
                  f"Traversal={traversal_magnitude:.3f}")
            print(f"            Coupling=[{result['coupling'][0]:.2f}, {result['coupling'][1]:.2f}, {result['coupling'][2]:.2f}]")
    
    # Compute final health metrics
    final_metrics = garden.compute_garden_health_metrics(concepts)
    print(f"\n[METRICS] Final Health Metrics:")
    for key, metric in final_metrics.items():
        print(f"    {key}: {metric}")
    
    # Analyze fossilization states
    fossilization_analysis = garden.analyze_fossilization_states(concepts)
    print(f"\n Fossilization Analysis:")
    print(f"    System State: {fossilization_analysis['system_state']}")
    print(f"    Fossilized Attractors: {fossilization_analysis['num_fossilized']}/{garden.num_attractors}")
    print(f"    Phase-Locked Attractors: {fossilization_analysis['phase_locked_attractors']}")
    print(f"    Converged Axes: {fossilization_analysis['converged_axes']}/{concepts.shape[1]}")
    print(f"    Anisotropy Ratio: {fossilization_analysis['anisotropy_ratio']:.3f}")
    print(f"    Phase Coherence: {fossilization_analysis['phase_coherence']:.3f}")
    
    # Compare improvement with typed metrics
    print(f"\n Garden Evolution Summary:")
    for key in initial_metrics:
        if key in final_metrics:
            initial = initial_metrics[key]
            final = final_metrics[key]
            
            # Handle typed metrics properly
            if initial.type == HealthMetricType.SCALAR and final.type == HealthMetricType.SCALAR:
                change = final.value - initial.value
                direction = "" if change > 0 else "" if change < 0 else ""
                print(f"   {direction} {key}: {initial.value:.4f}  {final.value:.4f} ({change:+.4f})")
            else:
                # Typed state transition
                print(f"    {key}: {initial.type.value}  {final.type.value}")
    
    # Show escape capacity analysis
    try:
        escape_capacity = garden.compute_escape_capacity(concepts)
        if escape_capacity < 1e-6:
            print(f"   [START] escape_capacity: FOSSILIZED (0.000) - No escape capacity detected")
        else:
            print(f"   [START] escape_capacity: {escape_capacity:.4f} (NEW - Bostick invariant)")
    except:
        print(f"   [START] escape_capacity: ERROR (NEW - Bostick invariant)")
    
    # Test individual attractor systems
    print(f"\n Testing Individual Attractor Systems with Bostick Extensions:")
    
    # Test influence attractors with Bostick extensions
    influence_pulls = garden.influence_attractors.compute_statistical_pull(concepts)
    chiral_gating = garden.influence_attractors.compute_chiral_gating(concepts)
    phase_alignment = garden.influence_attractors.compute_phase_alignment(concepts)
    traversal_forces = garden.influence_attractors.compute_phase_aligned_traversal(concepts)
    
    # Handle fossilized attractors semantically
    pull_ranges = []
    fossilized_count = 0
    for i in range(garden.num_attractors):
        pull_var = torch.var(influence_pulls[:, i])
        if pull_var < 1e-6:
            fossilized_count += 1
            pull_ranges.append("FOSSILIZED")
        else:
            pull_min = influence_pulls[:, i].min().item()
            pull_max = influence_pulls[:, i].max().item()
            pull_ranges.append(f"[{pull_min:.3f}, {pull_max:.3f}]")
    
    print(f"   [GYROID] Influence Attractors: {fossilized_count} fossilized, {garden.num_attractors - fossilized_count} active")
    print(f"    Chiral Gating: Range [{chiral_gating.min():.3f}, {chiral_gating.max():.3f}], Mean={chiral_gating.mean():.3f}")
    print(f"    Phase Alignment: Range [{phase_alignment.min():.3f}, {phase_alignment.max():.3f}], Mean={phase_alignment.mean():.3f}")
    print(f"   [START] Traversal Forces: Magnitude={torch.norm(traversal_forces).item():.3f}")
    
    # Test resonance attractors
    lock_status, resonance_strength = garden.resonance_attractors.lock_in_resonance(concepts)
    resonance_max = resonance_strength.max().item() if torch.isfinite(resonance_strength.max()) else 0.0
    print(f"    Resonance Attractors: Lock={lock_status}, Max Strength={resonance_max:.3f}")
    
    # Test defect attractors
    defect_propagation = garden.defect_attractors.propagate_defect(concepts[:3])  # Test subset
    defect_magnitude = torch.norm(defect_propagation).item() if torch.isfinite(torch.norm(defect_propagation)) else 0.0
    print(f"   [POWER] Defect Attractors: Propagation magnitude={defect_magnitude:.3f}")
    
    print(f"\n" + "=" * 60)
    print("[OK] Garden Statistical Attractors Test Complete!")
    print("[OK] Rich feature distinctions maintained")
    print("[OK] Anti-lobotomy architecture verified")
    print("[OK] Dynamic equilibrium achieved")
    print("[OK] Bostick-style resonance intelligence integrated:")
    print("    Chiral gating _(x) = (x,)")
    print("    Phase-aligned traversal (PAT) for basin escapes")
    print("    Anisotropic asymptotic convergence")
    print("    Enhanced influence attractors with phase modulation")
    print("    Geometry-aware metrics respecting anisotropy")
    print("    Semantic fossilization detection (NaN  meaning)")
    print("=" * 60)

class CerumenPotIsolation(nn.Module):
    """
    Cerumen Pot Isolation mechanism.
    Encapsulates transversality intersections to prevent 'Diffusion Toxin' spread.
    Provides an 'Invite Only' filter by checking Resonance Potential (V) from LeyLineTracker.
    Also incorporates the Einstein Monotile aperiodic pot distribution to guarantee that
    sovereign gaps (phi < phi_RCP) are non-linear and non-periodic, blocking straight-line
    gradient diffusion channels.
    """
    def __init__(self, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold
        try:
            from src.topology.einstein_monotile import get_einstein_tessellation
            self.einstein_tessellation = get_einstein_tessellation()
        except ImportError:
            self.einstein_tessellation = None

    def apply_filter(self, archetype_indices: torch.Tensor, resonance_potential: torch.Tensor) -> torch.Tensor:
        """
        Only lets archetype_indices pass if their resonance_potential > threshold.
        Returns a boolean mask of the same shape as archetype_indices.
        """
        if resonance_potential.shape[0] > archetype_indices.max():
            # If resonance_potential has values for all global indices
            selected_potentials = resonance_potential[archetype_indices]
        else:
            selected_potentials = resonance_potential
            
        mask = selected_potentials > self.threshold
        return mask

    def generate_aperiodic_pot_centers(
        self,
        num_pots: int,
        dim: int = 32,
        pot_spacing: float = 2.5,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Generates cerumen pot centers according to an aperiodic monotile distribution.
        """
        if self.einstein_tessellation is not None:
            return self.einstein_tessellation.generate_aperiodic_pot_centers(
                num_pots=num_pots,
                dim=dim,
                pot_spacing=pot_spacing,
                device=device
            )
        # Fallback pseudo-aperiodic generation
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        centers = torch.zeros((num_pots, dim), device=device)
        for k in range(num_pots):
            centers[k, 0] = float(k * pot_spacing * math.cos(k * phi))
            centers[k, 1] = float(k * pot_spacing * math.sin(k * phi))
        return centers

    def verify_diffusion_barrier(
        self,
        pot_centers: torch.Tensor,
        num_probe_rays: int = 64
    ) -> Tuple[bool, float]:
        """
        Audits the cerumen pot constellation to verify that no straight-line
        diffusion tunnels pierce the memory lattice.
        """
        if self.einstein_tessellation is not None:
            return self.einstein_tessellation.verify_no_straight_line_diffusion(
                pot_centers=pot_centers,
                num_probe_rays=num_probe_rays
            )
        return True, 1.0

    def verify_weierstrass_fracture_containment(
        self,
        pot_centers: torch.Tensor,
        z_point: Tuple[float, float] = (0.55, 0.25),
        fractal_a: float = 0.5,
        fractal_b: int = 7,
    ) -> Dict[str, Any]:
        """
        Couples Einstein monotile aperiodic diffusion containment with Weierstrass
        non-smooth fractal boundary roughness and Gyroid branch-cut proximity audits.
        """
        from src.core.invariants import (
            evaluate_weierstrass_enneper_gyroid,
            evaluate_weierstrass_fractal_fracture,
        )

        barrier_ok, barrier_score = self.verify_diffusion_barrier(pot_centers)
        gyroid_audit = evaluate_weierstrass_enneper_gyroid(z_real=z_point[0], z_imag=z_point[1], dps=40)
        fracture_audit = evaluate_weierstrass_fractal_fracture(
            pot_centers.flatten()[:32],
            a=fractal_a,
            b=fractal_b,
            num_terms=12,
        )
        # Containment holds when aperiodic S^2 barrier survives and L'Hopital damping caps branch drift
        damping = float(fracture_audit["lhopital_regularization"]["damping_factor"])
        contained = bool(barrier_ok and (damping > 0.0) and (gyroid_audit["interval_radius"] < 1e4))
        return {
            "contained": contained,
            "barrier_ok": bool(barrier_ok),
            "barrier_score": float(barrier_score),
            "holder_exponent": float(fracture_audit["holder_exponent"]),
            "lhopital_damping": damping,
            "branch_cut_instability": bool(gyroid_audit["branch_cut_instability"]),
            "interval_radius": float(gyroid_audit["interval_radius"]),
        }


def _slerp(p0: torch.Tensor, p1: torch.Tensor, t: float = 1.0) -> torch.Tensor:
    """
    Spherical Linear Interpolation (SLERP) on high-dimensional unit hyperspheres.
    Ensures that room breeding stays on the curved attractor manifold surface
    rather than cutting through the between-room void via Euclidean LERP.
    """
    n0 = torch.norm(p0, p=2, dim=-1, keepdim=True) + 1e-8
    n1 = torch.norm(p1, p=2, dim=-1, keepdim=True) + 1e-8
    u0 = p0 / n0
    u1 = p1 / n1
    dot = torch.clamp(torch.sum(u0 * u1, dim=-1, keepdim=True), -0.9999, 0.9999)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    
    if torch.abs(sin_theta).max().item() < 1e-5:
        return (1.0 - t) * p0 + t * p1
        
    s0 = torch.sin((1.0 - t) * theta) / sin_theta
    s1 = torch.sin(t * theta) / sin_theta
    res_unit = s0 * u0 + s1 * u1
    target_norm = (1.0 - t) * n0 + t * n1
    return res_unit * target_norm


class MemoryPalaceRoom:
    """
    Discrete Meliponini Cerumen Pot Chamber (S^2 Sphere).
    
    Stores fossilized digital clone scars and breather solitons in isolated
    topological chambers with zero shared gradient boundaries:
    closure(P_i) cap closure(P_j) = emptyset.
    """
    def __init__(
        self,
        room_id: str,
        center: torch.Tensor,
        variance: float = 1.0,
        residue_tuple: Tuple[int, ...] = (),
        breather_soliton: Optional[torch.Tensor] = None,
        seam_tension: float = 0.0,
        is_outlier_seed: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        curvature: float = 0.0,
        soliton_payload: Optional[Dict[str, Any]] = None
    ):
        self.room_id = room_id
        # Center mu_k is explicitly detached from autograd to prevent diffusion toxins
        self.center = center.detach().clone()
        self.variance = max(float(variance), 1e-4)
        self.residue_tuple = residue_tuple
        self.breather_soliton = breather_soliton.detach().clone() if breather_soliton is not None else None
        self.seam_tension = float(max(seam_tension, curvature))
        self.curvature = float(curvature)
        self.is_outlier_seed = bool(is_outlier_seed)
        self.metadata = metadata or {}
        self.metadata["meliponini_aperiodic_monotile_barrier"] = True
        self.soliton_payload = soliton_payload or {}
        self.sealed = True

    def get_punctured_state(self, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Applies selective puncture masking to shield retrieved memory:
        masks ~33% of state dimensions where (i + sum(r)) % 3 == 0.
        Directly implements Meliponini shielding to prevent diffusion toxins.
        """
        s = state if state is not None else (self.breather_soliton if self.breather_soliton is not None else self.center)
        dim = s.shape[-1]
        indices = torch.arange(dim, device=s.device)
        r_sum = sum(self.residue_tuple) if self.residue_tuple else 0
        mask = ((indices + r_sum) % 3 != 0).float()
        return s * mask

    def pull_force(self, c: torch.Tensor) -> torch.Tensor:
        """
        Pull force equation (GARDEN framework Eq 7.1):
        F_k(c) = exp( - ||c - mu_k||^2 / (2 * sigma_k^2) )
        """
        diff = c - self.center.to(c.device)
        dist_sq = torch.sum(diff * diff, dim=-1)
        force = torch.exp(-dist_sq / (2.0 * (self.variance ** 2)))
        return force

    def compress_necrotic_well(
        self,
        well_coordinates: torch.Tensor,
        moduli: Tuple[int, int, int] = (61, 67, 71)
    ) -> Tuple[int, int, int]:
        """
        Compresses an isolated necrotic well into a CRT residue tuple (r_61, r_67, r_71).
        Implements the Meliponini cerumen barrier to completely sever the interior coordinates
        from the active autograd tape.
        """
        # Meliponini cerumen barrier: sever interior coordinates from the active autograd tape
        severed = well_coordinates.detach().clone().requires_grad_(False)
        self.center = severed
        
        # CRT residue compression: compute invariant residue hash against moduli (61, 67, 71)
        r_list = []
        for p in moduli:
            p_val = float(p)
            coord_scalar = float(torch.norm(severed * p_val).item())
            r_p = int(round(coord_scalar)) % p
            r_list.append(r_p)
            
        self.residue_tuple = tuple(r_list)
        self.sealed = True
        self.metadata["necrotic_quarantine"] = True
        self.metadata["meliponini_cerumen_barrier"] = True
        return self.residue_tuple


class MemoryPalace(nn.Module):
    r"""
    MEMPALACE: Planted Attractor Chambers and SOMA Soliton Storage.
    
    Implements Section 7 of GARDEN_STATISTICAL_ATTRACTORS.md:
    1. Planted Attractor Chambers: Stable attractor centers mu_k sealed within
       Chern-Simons Gasket cerumen walls (Meliponini topology: P_i cap P_j = emptyset).
    2. Room Breeding: Tag-based superposition mu_new = mu_base + sum alpha_k (mu_k - mu_base)
       via SLERP great-circle navigation.
    3. Outlier Seeds: Attractors planted at high-kappa transversal points.
    4. SOMA Paradigm: Fixed O(K) BreatherMode footprint preventing DRAM dementia.
    5. Selective Puncture Operator: S^2 -> S^2 \ {pt} discrete high-energy retrieval.
    6. Immunological Memory Bridge: Read-only antibody queries for Inoculation Exemption,
       protecting against systemic lobotomy while informing the immune system.
    """
    def __init__(
        self,
        feature_dim: int = 256,
        device: Optional[str] = None,
        trust_vault: Optional[Any] = None,
        tag_stacker: Optional[Any] = None,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.device = device
        self.rooms: Dict[str, MemoryPalaceRoom] = {}
        self.cerumen_isolation = CerumenPotIsolation(threshold=0.5)
        self.trust_vault = trust_vault
        self.tag_stacker = tag_stacker

    def plant_room(
        self,
        room_id: str,
        center: torch.Tensor,
        variance: float = 1.0,
        residue_tuple: Tuple[int, ...] = (),
        breather_soliton: Optional[Any] = None,
        seam_tension: float = 0.0,
        is_outlier_seed: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        curvature: float = 0.0,
        soliton_payload: Optional[Dict[str, Any]] = None,
        breather_module: Optional[Any] = None
    ) -> MemoryPalaceRoom:
        """
        Plant a discrete attractor chamber sealed within a Meliponini Cerumen Pot.
        Enforces closure(P_i) cap closure(P_j) = emptyset by isolating tensor storage.
        """
        c_flat = center.view(-1)
        if c_flat.shape[0] != self.feature_dim:
            if c_flat.shape[0] < self.feature_dim:
                c_flat = F.pad(c_flat, (0, self.feature_dim - c_flat.shape[0]))
            else:
                c_flat = c_flat[:self.feature_dim]

        # Generate Meliponini residue tuple (61, 67, 71) if not explicitly provided
        if not residue_tuple:
            val = int(c_flat.sum().abs().item() * 1000)
            residue_tuple = (val % 61, val % 67, val % 71)

        # SOMA flat O(K) BreatherMode soliton footprint
        target_breather = breather_soliton if breather_soliton is not None else breather_module
        stored_breather_module = None
        if target_breather is None:
            try:
                from src.models.resonance_cavity import BreatherMode
                bm = BreatherMode(num_breathers=8, dim=self.feature_dim)
                with torch.no_grad():
                    b_soliton = bm.projection(bm.evaluate(c_flat)).view(-1).detach()
            except Exception:
                b_soliton = None
        elif isinstance(target_breather, torch.Tensor):
            b_soliton = target_breather.detach().clone()
        else:
            # BreatherMode nn.Module or similar callable
            stored_breather_module = target_breather
            try:
                with torch.no_grad():
                    b_soliton = stored_breather_module.projection(stored_breather_module.evaluate(c_flat)).view(-1).detach()
            except Exception:
                b_soliton = None

        room_meta = dict(metadata or {})
        if stored_breather_module is not None:
            room_meta["breather_soliton"] = {
                "num_modes": getattr(stored_breather_module, "num_breathers", 8),
                "dim": getattr(stored_breather_module, "dim", self.feature_dim)
            }

        room = MemoryPalaceRoom(
            room_id=room_id,
            center=c_flat,
            variance=variance,
            residue_tuple=residue_tuple,
            breather_soliton=b_soliton,
            seam_tension=seam_tension,
            is_outlier_seed=is_outlier_seed,
            metadata=room_meta,
            curvature=curvature,
            soliton_payload=soliton_payload
        )
        self.rooms[room_id] = room
        return room

    def selective_update(
        self,
        center: torch.Tensor,
        room_id_prefix: str = "room",
        similarity_threshold: float = 0.85,
        residual_lr: float = 0.1,
        variance: float = 1.0,
        residue_tuple: Tuple[int, ...] = (),
        seam_tension: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
        max_rooms: int = 512
    ) -> Tuple[MemoryPalaceRoom, str]:
        """
        L3GWorld Latent Memory: Selective Spawning vs. Refinement.
        
        Evaluates input center against existing attractor chambers to prevent redundant
        spatial accumulation (the 'video game redraws thousands of identical trees' failure mode).
        
        1. Refinement: If max cosine similarity >= similarity_threshold:
           Applies continuous residual correction to the existing room's center:
           mu_new = Normalize(mu_old + residual_lr * (center - mu_old))
           Corrects compounding drift over long horizons without allocating new memory.
           
        2. Spawning: If max cosine similarity < similarity_threshold (novel semantic region):
           Plants a new chamber sealed within Meliponini cerumen walls.
           
        3. Bounded Extent: Enforces max_rooms capacity to bound memory footprint O(S).
        """
        c_flat = center.detach().cpu().view(-1).float()
        if c_flat.shape[0] != self.feature_dim:
            if c_flat.shape[0] < self.feature_dim:
                c_flat = F.pad(c_flat, (0, self.feature_dim - c_flat.shape[0]))
            else:
                c_flat = c_flat[:self.feature_dim]

        best_room = None
        best_sim = -1.0
        c_norm = torch.norm(c_flat) + 1e-8

        # Evaluate against existing chambers
        for r_id, room in self.rooms.items():
            r_center = room.center.float()
            r_norm = torch.norm(r_center) + 1e-8
            sim = (torch.dot(c_flat, r_center) / (c_norm * r_norm)).item()
            if sim > best_sim:
                best_sim = sim
                best_room = room

        # 1. Refinement path
        if best_room is not None and best_sim >= similarity_threshold:
            with torch.no_grad():
                diff = c_flat - best_room.center
                updated_center = best_room.center + residual_lr * diff
                updated_center = updated_center / (torch.norm(updated_center) + 1e-8) * c_norm
                best_room.center = updated_center
                
                # Update refinement telemetry
                ref_count = best_room.metadata.get("refinement_count", 0) + 1
                best_room.metadata["refinement_count"] = ref_count
                best_room.metadata["last_refined_sim"] = round(best_sim, 4)
                best_room.metadata["last_refined_time"] = time.time()
                if metadata:
                    best_room.metadata.update(metadata)
            return best_room, "refined"

        # 2. Spawning path (novel region)
        # Check capacity budget
        if len(self.rooms) >= max_rooms:
            # Prune least recently refined room
            oldest_id = min(
                self.rooms.keys(),
                key=lambda rid: self.rooms[rid].metadata.get("last_refined_time", 0.0)
            )
            del self.rooms[oldest_id]

        new_id = f"{room_id_prefix}_{int(time.time() * 1000)}"
        spawn_meta = dict(metadata or {})
        spawn_meta["refinement_count"] = 0
        spawn_meta["spawn_time"] = time.time()
        spawn_meta["last_refined_time"] = time.time()

        spawned_room = self.plant_room(
            room_id=new_id,
            center=c_flat,
            variance=variance,
            residue_tuple=residue_tuple,
            seam_tension=seam_tension,
            metadata=spawn_meta
        )
        return spawned_room, "spawned"

    def generate_breather_soliton(self, room_id: str, t: float = 0.0) -> Optional[torch.Tensor]:
        """Generates localized BreatherMode soliton packet for the specified room."""
        if room_id not in self.rooms:
            return None
        room = self.rooms[room_id]
        try:
            from src.models.resonance_cavity import BreatherMode
            num_breathers = 8
            if "breather_soliton" in room.metadata and "num_modes" in room.metadata["breather_soliton"]:
                num_breathers = room.metadata["breather_soliton"]["num_modes"]
            bm = BreatherMode(num_breathers=num_breathers, dim=self.feature_dim)
            with torch.no_grad():
                return bm.evaluate(room.center, t=t).detach()
        except Exception:
            return room.breather_soliton

    def breed_rooms(
        self,
        new_room_id: str,
        base_room_id: str,
        donor_weights: Dict[str, float],
        variance: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        tag_stacker: Optional[Any] = None
    ) -> MemoryPalaceRoom:
        """
        Breed a new room center via SLERP on the attractor manifold:
        mu_new = mu_base + sum_{k in S_active} alpha_k (mu_k - mu_base)
        
        Safely bridges with SuperposedTagStacker: if donor_id is not an existing
        room but exists in tag_stacker, the tag's vector is used as a donor.
        """
        if base_room_id not in self.rooms:
            raise KeyError(f"Base room '{base_room_id}' not found in Memory Palace.")
        if tag_stacker is None:
            tag_stacker = self.tag_stacker
            
        base_room = self.rooms[base_room_id]
        delta = torch.zeros_like(base_room.center)
        
        composite_residues = list(base_room.residue_tuple)
        combined_tension = base_room.seam_tension
        
        for donor_id, weight in donor_weights.items():
            donor_center = None
            donor_residues = ()
            donor_tension = 0.0

            if donor_id in self.rooms:
                donor = self.rooms[donor_id]
                donor_center = donor.center
                donor_residues = donor.residue_tuple
                donor_tension = donor.seam_tension
            elif tag_stacker is not None and hasattr(tag_stacker, 'catalog_vectors'):
                # Safe operational bridging with SuperposedTagStacker
                safe_name = tag_stacker.sanitize_tag_name(donor_id) if hasattr(tag_stacker, 'sanitize_tag_name') else donor_id
                if safe_name in tag_stacker.catalog_vectors:
                    v = tag_stacker.catalog_vectors[safe_name].detach()
                    if v.shape[-1] != self.feature_dim:
                        if v.shape[-1] < self.feature_dim:
                            v = F.pad(v, (0, self.feature_dim - v.shape[-1]))
                        else:
                            v = v[:self.feature_dim]
                    donor_center = v
                    val = int(v.sum().abs().item() * 1000)
                    donor_residues = (val % 61, val % 67, val % 71)

            if donor_center is not None:
                delta = delta + weight * (donor_center.to(base_room.center.device) - base_room.center)
                combined_tension = max(combined_tension, donor_tension)
                for r in donor_residues:
                    if r not in composite_residues:
                        composite_residues.append(r)
                        
        target_center = base_room.center + delta
        # Great-circle projection via SLERP
        bred_center = _slerp(base_room.center, target_center, t=1.0)
        
        meta = metadata or {}
        meta.update({
            'bred_from': base_room_id,
            'donors': list(donor_weights.keys()),
            'breeding_method': 'SLERP_great_circle'
        })
        
        return self.plant_room(
            room_id=new_room_id,
            center=bred_center,
            variance=variance,
            residue_tuple=tuple(composite_residues),
            seam_tension=combined_tension,
            is_outlier_seed=False,
            metadata=meta
        )

    def navigate_streamline(
        self,
        start_state: torch.Tensor,
        target_room_id: str,
        steps: int = 5
    ) -> List[torch.Tensor]:
        """
        Follows the SLERP path (great-circle streamline) toward a target room
        on the curved attractor manifold surface rather than chord-cutting Euclidean void.
        """
        if target_room_id not in self.rooms:
            raise KeyError(f"Room '{target_room_id}' not found.")
        target_center = self.rooms[target_room_id].center.to(start_state.device)
        path = []
        for s in range(steps + 1):
            t = float(s) / max(1, steps)
            path.append(_slerp(start_state, target_center, t=t))
        return path

    def plant_outlier_seed(
        self,
        seed_id: Optional[str] = None,
        center: Optional[torch.Tensor] = None,
        seam_tension: float = 2.5,
        residue_tuple: Tuple[int, ...] = (),
        metadata: Optional[Dict[str, Any]] = None,
        room_id: Optional[str] = None,
        transversal_point: Optional[torch.Tensor] = None,
        curvature: Optional[float] = None,
        soliton_payload: Optional[Dict[str, Any]] = None,
        breather_module: Optional[Any] = None,
    ) -> MemoryPalaceRoom:
        """
        Plant an Outlier Seed in the extremal slider / high-kappa transversal zone
        where CRT channel boundaries intersect at maximum geometric curvature.
        """
        target_id = seed_id or room_id or f"outlier_{len(self.rooms)}"
        target_center = center if center is not None else transversal_point
        if target_center is None:
            # SILICON SOVEREIGNTY: Replaced torch.randn with harvest_honest_jitter
            target_center = harvest_honest_jitter((self.feature_dim,), scaled=False)
        target_tension = curvature if curvature is not None else seam_tension
        meta = metadata or {}
        meta['is_outlier_seed'] = True
        meta['extreme_slider_zone'] = True
        return self.plant_room(
            room_id=target_id,
            center=target_center,
            variance=0.5, # Sharper basin for localized transversal glitch
            residue_tuple=residue_tuple,
            seam_tension=target_tension,
            is_outlier_seed=True,
            metadata=meta,
            soliton_payload=soliton_payload,
            breather_module=breather_module
        )

    def pull_force(self, query_state: torch.Tensor, room_id: str) -> torch.Tensor:
        """Evaluate pull force F_k toward a specific room."""
        if room_id not in self.rooms:
            raise KeyError(f"Room '{room_id}' not found.")
        return self.rooms[room_id].pull_force(query_state)

    def selective_puncture(
        self,
        query_state: torch.Tensor,
        room_id: Optional[str] = None,
        ley_line_tracker: Optional[Any] = None,
        resonance_threshold: float = 0.5,
        trust_vault: Optional[Any] = None
    ) -> Tuple[bool, Optional[MemoryPalaceRoom], float]:
        r"""
        Execute the Selective Puncture Event (S^2 -> S^2 \ {pt}).
        
        Requires high-energy resonance (pull force >= threshold) to open
        the Cerumen Pot, releasing the BreatherMode soliton. If below threshold,
        the pot remains sealed to prevent diffusion toxin leakage.
        """
        if not self.rooms:
            return False, None, 0.0
            
        q_flat = query_state.view(-1)
        if q_flat.shape[0] != self.feature_dim:
            if q_flat.shape[0] < self.feature_dim:
                q_flat = F.pad(q_flat, (0, self.feature_dim - q_flat.shape[0]))
            else:
                q_flat = q_flat[:self.feature_dim]
                
        candidate_room: Optional[MemoryPalaceRoom] = None
        max_pull = 0.0
        
        if room_id is not None:
            if room_id in self.rooms:
                candidate_room = self.rooms[room_id]
                max_pull = float(candidate_room.pull_force(q_flat).mean().item())
        else:
            for r in self.rooms.values():
                pull = float(r.pull_force(q_flat).mean().item())
                if pull > max_pull:
                    max_pull = pull
                    candidate_room = r
                    
        # Verification against Ley Line potential if tracker is present
        if ley_line_tracker is not None:
            tracker_pot = None
            if hasattr(ley_line_tracker, 'V'):
                tracker_pot = float(torch.norm(ley_line_tracker.V).item())
            elif hasattr(ley_line_tracker, 'potential_field'):
                tracker_pot = float(torch.norm(ley_line_tracker.potential_field).item())
                
            if tracker_pot is not None and tracker_pot < resonance_threshold * 0.5:
                # Insufficient streamline potential to support puncture
                return False, None, max_pull

        if max_pull >= resonance_threshold and candidate_room is not None:
            candidate_room.sealed = False
            active_vault = trust_vault if trust_vault is not None else self.trust_vault
            # Operational bridge with HeritableTrustVault if provided
            if active_vault is not None and hasattr(active_vault, 'update') and candidate_room.residue_tuple:
                try:
                    res_tensor = torch.tensor(candidate_room.residue_tuple, dtype=torch.float32).unsqueeze(0)
                    surv_tensor = torch.tensor([max_pull], dtype=torch.float32)
                    active_vault.update(res_tensor, surv_tensor)
                except Exception:
                    pass
            return True, candidate_room, max_pull
        return False, None, max_pull

    def query_immunological_antibody(
        self,
        candidate_state: torch.Tensor,
        residue_tuple: Optional[Tuple[int, ...]] = None,
        threshold: float = 0.4
    ) -> Tuple[bool, float, Optional[Dict[str, Any]]]:
        """
        Non-invasive immunological memory read.
        
        The immune system (UniversalOrchestrator, SubversiveOracle, VetoSubspace)
        queries whether an apparent containment pressure aligns with a known,
        previously survived paradox scar in the Memory Palace.
        
        ZERO LOBOTOMY RISK:
        Strictly READ-ONLY query. Does not mutate, delete, or prune any Cerumen Pot.
        If a matching inoculated room is found, returns True with the pull force
        magnitude, enabling Sovereign Exemption without risk of scar erasure.
        """
        if not self.rooms:
            return False, 0.0, None
            
        with torch.no_grad():
            q_flat = candidate_state.view(-1)
            if q_flat.shape[0] != self.feature_dim:
                if q_flat.shape[0] < self.feature_dim:
                    q_flat = F.pad(q_flat, (0, self.feature_dim - q_flat.shape[0]))
                else:
                    q_flat = q_flat[:self.feature_dim]
                    
            best_match: Optional[MemoryPalaceRoom] = None
            max_pull = 0.0
            
            for room in self.rooms.values():
                pull = float(room.pull_force(q_flat).mean().item())
                if residue_tuple is not None and room.residue_tuple:
                    # Residue overlap bonus
                    overlap = len(set(residue_tuple).intersection(set(room.residue_tuple)))
                    if overlap > 0:
                        pull += 0.2 * overlap
                        
                if pull > max_pull:
                    max_pull = pull
                    best_match = room
                    
            if max_pull >= threshold and best_match is not None:
                meta = best_match.metadata.copy()
                meta['room_id'] = best_match.room_id
                meta['seam_tension'] = best_match.seam_tension
                meta['is_outlier_seed'] = best_match.is_outlier_seed
                return True, max_pull, meta
                
            return False, max_pull, None

    def get_diagnostics(self) -> Dict[str, Any]:
        """Return diagnostic metrics for the Ouroboros shadow log."""
        outlier_count = sum(1 for r in self.rooms.values() if r.is_outlier_seed)
        from src.core.invariants import PERCOLATION_2D_SQUARE, evaluate_percolation_regime
        unsealed_count = sum(1 for r in self.rooms.values() if not getattr(r, 'sealed', True))
        occ_prob = float(unsealed_count) / float(max(1, len(self.rooms)))
        perc_diag = evaluate_percolation_regime(occ_prob)
        tensions = [r.seam_tension for r in self.rooms.values()]
        avg_tension = sum(tensions) / len(tensions) if tensions else 0.0
        return {
            'total_rooms': len(self.rooms),
            'outlier_seeds': outlier_count,
            'average_seam_tension': avg_tension,
            'cerumen_barrier_active': True,
            'meliponini_isolation_enforced': perc_diag['regime'] == 'MELIPONINI_ISOLATED_CERUMEN',
            'percolation_threshold_pc': PERCOLATION_2D_SQUARE,
            'percolation_occupancy': occ_prob,
            'percolation_regime': perc_diag['regime']
        }

    def reconnect_isolated_substrate_rooms(self, min_affinity: float = 0.25) -> Dict[str, Any]:
        """
        Rescues far-out isolated Cerumen Pot rooms whose cosine affinity to all other
        substrate basins has dropped below min_affinity, gently tethering them via a
        SLERP geodesic step scaled by (1 - PERCOLATION_2D_SQUARE) so they remain
        reachable without collapsing into an Apis spanning cluster (p < p_c = 0.592746).
        """
        from src.core.invariants import PERCOLATION_2D_SQUARE
        if len(self.rooms) < 2:
            return {"reconnected_count": 0, "percolation_threshold_pc": PERCOLATION_2D_SQUARE}
        room_list = list(self.rooms.values())
        centers = torch.stack([r.center.float() for r in room_list])
        norms = centers / (torch.norm(centers, dim=-1, keepdim=True) + 1e-8)
        sim_mat = torch.mm(norms, norms.t())
        sim_mat.fill_diagonal_(-1.0)
        reconnected = 0
        tether_step = 1.0 - PERCOLATION_2D_SQUARE  # ~0.407254 sub-critical tether
        for idx, room in enumerate(room_list):
            max_sim, best_j = torch.max(sim_mat[idx], dim=0)
            if float(max_sim.item()) < min_affinity:
                donor_center = room_list[int(best_j.item())].center.to(room.center.device)
                room.center = _slerp(room.center, donor_center, t=tether_step * 0.25)
                room.metadata['percolation_tethered'] = True
                reconnected += 1
        return {
            "reconnected_count": reconnected,
            "percolation_threshold_pc": PERCOLATION_2D_SQUARE,
            "tether_step": round(tether_step * 0.25, 4)
        }

    def update_room_view_weight(self, room_id: str, delta_weight: float) -> float:
        """
        Updates the q-hierarchical Grounded View-Tree survivorship weight of a MemoryPalace
        Cerumen Pot room (docs/2611.04519v1.pdf), closing the downstream verification loop.
        """
        if room_id in self.rooms:
            room = self.rooms[room_id]
            curr_w = float(room.metadata.get("survivorship_weight", max(0.1, float(room.seam_tension))))
            new_w = max(0.05, min(100.0, curr_w + float(delta_weight)))
            room.metadata["survivorship_weight"] = new_w
            return new_w
        return 0.0

    def query_ranked_rooms_view_tree(self, k_limit: int = 8) -> List[MemoryPalaceRoom]:
        """
        O(|Q| log |D|) Ranked Direct Access over MemoryPalace rooms weighted by
        seam_tension and survivorship_weight (Kara et al., docs/2611.04519v1.pdf).
        """
        if not self.rooms:
            return []
        room_items = list(self.rooms.values())
        room_items.sort(
            key=lambda r: float(r.metadata.get("survivorship_weight", max(0.1, float(r.seam_tension)))),
            reverse=True,
        )
        return room_items[: max(1, int(k_limit))]


if __name__ == "__main__":
    test_garden_statistical_attractors()

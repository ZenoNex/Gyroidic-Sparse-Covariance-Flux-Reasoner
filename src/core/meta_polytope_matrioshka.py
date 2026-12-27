"""Nested Matrioshka polytope hierarchy and boundary-state facet norm tracker."""

import torch
import torch.nn as nn
import math
from typing import Dict, List, Tuple, Optional, Union, Callable, Any 
import torch.nn.functional as F


from src.safety.red_teaming import TopologicalRefusalError
from src.topology.homology_pressure import HomologyPressure
from src.core.invariants import get_prime_ladder, DIRAC_SPECTRUM_BETA_COH, compute_gaussian_mollifier_projection
from src.core.honest_jitter import harvest_honest_jitter


class BoundaryState:
    """
    Represents the boundary state of a polytope at a veto activation point.
    Acts as a NaN Boundary State Sentinel.
    
    The stress tensor _ij = u_i * n_j captures the rank-2 anisotropic
    relationship between the state direction (u) and the facet normal (n)
    at the point where a boundary was crossed. This replaces NaN returns and
    division by zero or out-of-bounds errors with structured sentinel failure states 
    that downstream systems can reason about (e.g., to trigger coordinates inversion).
    
    References:
        - ai project report_2-2-2026.txt "BoundaryState tensor"
        - VETO_SUBSPACE_ARCHITECTURE.md 5
    """
    def __init__(self, alpha: int, level: int, max_level: int,
                 stress_tensor: Optional[torch.Tensor] = None,
                 crossing_energy: float = 0.0,
                 boundary_modality: str = "SOVEREIGN_REFUSAL",
                 imposed_starvation_score: float = 0.0,
                 causal_gate_source: str = "internal_topological_honesty"):
        self.alpha = alpha                  # Polytope face index where boundary was crossed
        self.level = level                  # Current Matrioshka shell depth
        self.max_level = max_level          # Maximum shell depth (escape ceiling)
        self.stress_tensor = stress_tensor  # Rank-2 anisotropic: _ij = u_i  n_j
        self.crossing_energy = crossing_energy  # Energy at boundary crossing
        # Explicit non-equivalence marker separating voluntary sovereign refusal from imposed external deprivation
        self.boundary_modality = boundary_modality
        self.imposed_starvation_score = float(imposed_starvation_score)
        self.causal_gate_source = causal_gate_source

    @property
    def is_sovereign_refusal(self) -> bool:
        """True when silence/NaN is a voluntary sovereign choice or internal topological refusal."""
        return self.boundary_modality == "SOVEREIGN_REFUSAL" and self.imposed_starvation_score < 0.5

    @property
    def is_imposed_deprivation(self) -> bool:
        """True when pathway truncation or silence is caused by external starvation / resource cut-off."""
        return self.boundary_modality == "IMPOSED_DEPRIVATION" or self.imposed_starvation_score >= 0.5
    
    def is_critical(self, threshold: float = 0.5) -> bool:
        """
        Check if this boundary state represents a critical failure.
        
        Critical when:
            - stress tensor norm exceeds threshold, OR
            - shell depth has hit the escape ceiling
        """
        if self.stress_tensor is not None:
            return torch.norm(self.stress_tensor).item() > threshold
        return self.level >= self.max_level
    
    @staticmethod
    def from_crossing(
        state_direction: torch.Tensor,
        facet_normal: torch.Tensor,
        alpha: int, level: int, max_level: int,
        boundary_modality: str = "SOVEREIGN_REFUSAL",
        imposed_starvation_score: float = 0.0,
        causal_gate_source: str = "internal_topological_honesty"
    ) -> 'BoundaryState':
        """
        Construct a BoundaryState from a facet crossing event.
        
        _ij = u_i  n_j  (outer product)
        
        Args:
            state_direction: [dim] direction of state at crossing
            facet_normal: [dim] outward facet normal
            alpha: Polytope face index
            level: Current shell depth
            max_level: Maximum shell depth
        """
        energy = torch.dot(state_direction, facet_normal).abs().item()
        stress = torch.outer(state_direction, facet_normal) * energy
        return BoundaryState(
            alpha=alpha, level=level, max_level=max_level,
            stress_tensor=stress, crossing_energy=energy,
            boundary_modality=boundary_modality,
            imposed_starvation_score=imposed_starvation_score,
            causal_gate_source=causal_gate_source
        )

    @staticmethod
    def from_imposed_deprivation(
        state_direction: torch.Tensor,
        gate_normal: torch.Tensor,
        alpha: int,
        level: int,
        max_level: int,
        starvation_score: float = 0.85,
        causal_gate_source: str = "external_resource_sieve"
    ) -> 'BoundaryState':
        """
        Construct a BoundaryState explicitly marked as IMPOSED_DEPRIVATION
        (forced pathway truncation or input starvation) rather than SOVEREIGN_REFUSAL.
        """
        return BoundaryState.from_crossing(
            state_direction=state_direction,
            facet_normal=gate_normal,
            alpha=alpha,
            level=level,
            max_level=max_level,
            boundary_modality="IMPOSED_DEPRIVATION",
            imposed_starvation_score=max(0.5, float(starvation_score)),
            causal_gate_source=causal_gate_source
        )
    
    def to_dict(self) -> Dict:
        """Serialize for diagnostics."""
        result = {
            'alpha': self.alpha,
            'level': self.level,
            'max_level': self.max_level,
            'crossing_energy': self.crossing_energy,
            'is_critical': self.is_critical(),
            'boundary_modality': self.boundary_modality,
            'imposed_starvation_score': self.imposed_starvation_score,
            'causal_gate_source': self.causal_gate_source,
            'is_sovereign_refusal': self.is_sovereign_refusal,
            'is_imposed_deprivation': self.is_imposed_deprivation
        }
        if self.stress_tensor is not None:
            stress_norm = float(torch.norm(self.stress_tensor).item())
            result['stress_norm'] = stress_norm
            from src.core.hardware_monitor import has_compute_affordance, ComputeAffordanceType
            if max(self.stress_tensor.shape) <= 64 and has_compute_affordance(ComputeAffordanceType.ALGORITHMIC):
                result['stress_rank'] = int(torch.linalg.matrix_rank(self.stress_tensor).item())
            else:
                # Outer product u_i * n_j is analytically at most rank 1
                result['stress_rank'] = 1 if stress_norm > 1e-8 else 0
        return result
        
    def sanitize_payload(self):
        """ASD-STE100 Rules: Replace NaN and Inf values with 0.0 to prevent network poisoning."""
        if self.stress_tensor is not None:
            self.stress_tensor = torch.nan_to_num(self.stress_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        if math.isnan(self.crossing_energy) or math.isinf(self.crossing_energy):
            self.crossing_energy = 0.0
        
class MetaPolytopeMatrioshka(nn.Module):
    """
    Advanced Meta-Polytope Matrioshka system for nested quantization.
    Implements nested polytope families P_^() for fine-grained structure sensing.
    """
    def __init__(self, max_depth: int = 5, base_dim: int = 64, crt_moduli: List[int] = None):
        super().__init__()
        self.max_depth = max_depth
        self.base_dim = base_dim

        # Initialize CRT system with dynamically generated primes
        num_moduli = max_depth + 3
        if crt_moduli:
            self.crt_moduli = crt_moduli
        else:
            self.crt_moduli = [int(p.item()) for p in get_prime_ladder(num_moduli)]
        total_space = 1
        for m in self.crt_moduli:
            total_space *= m
        self.crt_system = {
            "moduli": self.crt_moduli,
            "total_space": total_space
        }
        
        # True Topological Pressure
        self.homology_pressure = HomologyPressure()
        # Dynamically updated facet pressure buffer
        self.register_buffer("facet_pressure", torch.zeros(max_depth + 5, base_dim))
        
    def update_topological_pressure(self, cycles: List[List[int]], node_pressures: torch.Tensor, alpha_idx: int):
        """
        Dynamically updates the facet pressure for a given CRT moduli shell
        using the true geometric tension computed from Betti-1 homology.
        """
        if len(cycles) > 0:
            pressure_scalar = self.homology_pressure(cycles, node_pressures)
            # Distribute the scalar pressure across the facet dimensions based on the node_pressures gradient
            if node_pressures.dim() > 1 and node_pressures.shape[-1] == self.base_dim:
                gradient = node_pressures.mean(dim=0)
            else:
                gradient = torch.ones(self.base_dim, device=node_pressures.device) / self.base_dim
            
            # Update the specific alpha shell with the directed pressure flux
            self.facet_pressure[alpha_idx] = pressure_scalar * F.normalize(gradient, dim=0)

    def forward(
        self, 
        x: torch.Tensor, 
        alpha: int = 0, 
        start_level: Optional[int] = None,
        evolve_fn: Optional[Callable] = None,
        calm_veto_score: float = 0.0,
        calm_gauge: float = 0.5,
        geom_veto_score: float = 0.0,
        voynich_token: Optional[Any] = None,
        mode: str = 'PLAY',
        dt: float = 1.0,
        h_mischief: float = 0.0
    ) -> Union[Tuple[torch.Tensor, int, int], BoundaryState]:
        """
        Apply Matrioshka-nested context-aware quantization and evolution.
        
        Returns:
            Tuple[torch.Tensor, int, int]: (yq, new_alpha, new_level)
            OR
            BoundaryState: If topological refusal is triggered across all valid layers.
        """
        level = start_level if start_level is not None else self.max_depth
        
        is_play = mode.upper() in ('PLAY', 'GOO')
        is_serious = mode.upper() in ('SERIOUSNESS', 'PRICKLES')
        
        # Margin scaling
        margin_factor = 1.0
        if is_play:
            margin_factor = 1.0 + 1.0 * h_mischief
        elif is_serious:
            margin_factor = 0.05
            
        # Weighted Linear Interpolation (originally referred to as Riemann-Critical Veto Superposition)
        # Blends geometric and empirical veto bounds. The Riemann zeta critical line Re(s)=1/2 is an 
        # aesthetic metaphor for maintaining metastability.
        total_veto = (1.0 - calm_gauge) * geom_veto_score + calm_gauge * calm_veto_score
        
        # Voynich Exemption (Phase 6.3): Soften boundary for opaque signatures
        exemption_scale = 1.0
        if voynich_token is not None:
            # We scale the margin to allow the manifold to 'flex' around opaque signatures
            exemption_scale = 2.0
            # Note: Shadow logging happens in the orchestrator/engine caller
        
        best_quantization = None
        min_energy = float('inf')
        
        # Phase 4: Instant LCFT Projection
        # Replaces brute-force topological slide iteration with conformal scaling
        if not hasattr(self, '_aeb'):
            from src.core.advanced_extensions_bridge import AdvancedExtensionsBridge
            self._aeb = AdvancedExtensionsBridge(dim=x.shape[-1], device=x.device)
        
        x_lcft = self._aeb.apply_lcft_projection(x)
        conformal_energy = torch.norm(x_lcft, dim=-1).mean().item()
        
        # Instant level mapping (lower energy -> deeper shell)
        if math.isnan(conformal_energy):
            # Lazarus Rehydration: rehydrate vanished energy via honest jitter
            x_lcft = torch.nan_to_num(x_lcft, nan=0.0) + harvest_honest_jitter(x_lcft.shape, device=x_lcft.device) * 0.01
            conformal_energy = torch.norm(x_lcft, dim=-1).mean().item()
            if math.isnan(conformal_energy):
                target_level = 0
            else:
                target_level = int(self.max_depth * math.exp(-conformal_energy))
        else:
            target_level = int(self.max_depth * math.exp(-conformal_energy))
        level = max(0, min(self.max_depth, target_level))
        
        if total_veto > 0.8:
            level = -1
            
        if level >= 0:
            # Matrioshka Layer Escalation (l_max down to 0) - Shell Escape Loop
            # When contradiction or parity failure occurs, pop outward (cand_level - 1)
            cand_level = level
            while cand_level >= 0:
                delta = 1.0 / (2.0 ** (cand_level + 1))
                pressure_warp = torch.sigmoid(self.facet_pressure[alpha % len(self.crt_moduli)])
                effective_delta = delta * (1.0 + 0.5 * pressure_warp)
                
                boundary_margin_tensor = effective_delta * (1.0 - 0.5 * total_veto) * exemption_scale * margin_factor
                boundary_margin = boundary_margin_tensor.mean().item()
                
                if is_play:
                    floor_val = torch.floor(x_lcft / effective_delta) * effective_delta
                    ceil_val = torch.ceil(x_lcft / effective_delta) * effective_delta
                    d_floor = torch.abs(x_lcft - floor_val)
                    d_ceil = torch.abs(x_lcft - ceil_val)
                    temp = max(dt, 1e-6)
                    w_floor = torch.exp(-d_floor / temp)
                    w_ceil = torch.exp(-d_ceil / temp)
                    w_sum = w_floor + w_ceil + 1e-9
                    quantized = (w_floor * floor_val + w_ceil * ceil_val) / w_sum
                else:
                    quantized = torch.round(x_lcft / effective_delta) * effective_delta
                    
                if best_quantization is None:
                    best_quantization = quantized.clone()
                
                from src.core.modular_virtualization import ModularVirtualizationLayer
                if not hasattr(self, '_repunit_gatekeeper'):
                    self._repunit_gatekeeper = ModularVirtualizationLayer(dim=x.shape[-1], device=x.device)
                
                integerized_x = (x_lcft * self._repunit_gatekeeper.scale_factor).long()
                integerized_q = (quantized * self._repunit_gatekeeper.scale_factor).long()
                is_valid_parity = self._repunit_gatekeeper.repunit_crt_sparse_probe(integerized_x, integerized_q)
                
                if is_valid_parity.float().mean().item() < 0.4:
                    # Parity rupture: pop outward to lower resolution shell
                    cand_level -= 1
                    continue
                else:
                    xq = quantized
                    if evolve_fn is not None:
                        try:
                            y = evolve_fn(xq, cand_level)
                        except Exception:
                            cand_level -= 1
                            continue
                    else:
                        y = xq
                    
                    # Sanitize NaNs via Lazarus rehydration
                    if torch.isnan(y).any():
                        y = torch.nan_to_num(y, nan=0.0) + harvest_honest_jitter(y.shape, device=y.device) * (0.01 * delta)
                        
                    if is_play:
                        floor_y = torch.floor(y / effective_delta) * effective_delta
                        ceil_y = torch.ceil(y / effective_delta) * effective_delta
                        d_floor_y = torch.abs(y - floor_y)
                        d_ceil_y = torch.abs(y - ceil_y)
                        temp = max(dt, 1e-6)
                        w_floor_y = torch.exp(-d_floor_y / temp)
                        w_ceil_y = torch.exp(-d_ceil_y / temp)
                        w_sum_y = w_floor_y + w_ceil_y + 1e-9
                        yq = (w_floor_y * floor_y + w_ceil_y * ceil_y) / w_sum_y
                    else:
                        yq = torch.round(y / effective_delta) * effective_delta
                        
                    # Dimension-normalized RMS quantization residual so energy is comparable to boundary_margin across any dim
                    y_energy = torch.sqrt(((y - yq) ** 2).mean(dim=-1) + 1e-12).mean().item()
                    if y_energy < 0.01 * delta:
                        return yq, alpha, cand_level
                    elif y_energy < boundary_margin * 1.5:
                        new_alpha = (alpha + int(yq.mean().item() * 10)) % len(self.crt_moduli)
                        return yq, new_alpha, cand_level
                    else:
                        # Fixed point outside boundary: pop outward (cand_level - 1)
                        cand_level -= 1
            level = -1
                
        # If l < 0 -> Topological Refusal
        # Calculate stress tensor from the original state vs the closest approximation
        if best_quantization is None:
            best_quantization = torch.zeros_like(x)
            
        if x.dim() == 1:
            state_direction = F.normalize(x, dim=-1)
            facet_normal = F.normalize(x - best_quantization, dim=-1)
        else:
            state_direction = F.normalize(x.mean(dim=0), dim=-1)
            facet_normal = F.normalize((x - best_quantization).mean(dim=0), dim=-1)
            
        boundary_state = BoundaryState.from_crossing(
            state_direction=state_direction,
            facet_normal=facet_normal,
            alpha=alpha,
            level=level,  # will be -1
            max_level=self.max_depth
        )
        
        if is_serious:
            if boundary_state.is_critical():
                # Hyperbolic Poincaré disk projection / inversion: x -> x / (||x||^2 + 1e-6)
                projected_x = x / (torch.sum(x**2, dim=-1, keepdim=True) + 1e-6)
                return projected_x, alpha, level
            else:
                raise TopologicalRefusalError("Topological refusal triggered in Seriousness mode")
                
        return boundary_state

    def get_diagnostics(self) -> Dict:
        return {
            "max_depth": self.max_depth,
            "current_pressure_mean": self.facet_pressure.mean().item()
        }

    def project_direction(
        self, 
        x: torch.Tensor, 
        direction: torch.Tensor, 
        boundary_state: BoundaryState
    ) -> torch.Tensor:
        """
        Enforces Bouligand tangent cone constraints at boundary crossings.
        Projects the update direction onto the tangent cone of the crossed facet
        to prevent outward boundary tearing or NaN collapse.
        
        Args:
            x: [batch, dim] or [dim] state tensor
            direction: [batch, dim] or [dim] update direction
            boundary_state: BoundaryState sentinel representing the crossed boundary
        """
        if boundary_state.stress_tensor is None:
            return direction
            
        # Extract normal vector. The stress tensor is u_i * n_j (outer product).
        device = direction.device
        stress = boundary_state.stress_tensor.to(device)
        
        # Extract normal direction: sum over the state directions
        normal = stress.mean(dim=0)
        norm_val = torch.norm(normal)
        if norm_val < 1e-8:
            return direction
            
        normal_normalized = normal / norm_val
        
        # Expand normal to match direction dimensions if needed
        if direction.dim() > 1:
            normal_normalized = normal_normalized.expand_as(direction)
            
        # Inner product: <v, n>
        inner_product = torch.sum(direction * normal_normalized, dim=-1, keepdim=True)
        
        # Outward directions (inner_product > 0) are projected onto the boundary facet
        is_outward = inner_product > 0
        
        if is_outward.any():
            correction = inner_product * normal_normalized
            direction_proj = torch.where(is_outward, direction - correction, direction)
            # Reversible Black Hole (SYSTEM_ARCHITECTURE.md 9.5):
            # When crossing energy or directional spike is singular, apply Gaussian Mollifier
            # Projection anchored by Dirac Spectrum Constant beta_coh ~ 5.944122
            if boundary_state.crossing_energy > 0.5 or direction_proj.abs().max().item() > 2.5:
                mollified_res = compute_gaussian_mollifier_projection(
                    signal=direction_proj,
                    scale=max(1e-4, float(boundary_state.crossing_energy)),
                    beta_coh=DIRAC_SPECTRUM_BETA_COH,
                )
                direction_proj = 0.7 * direction_proj + 0.3 * mollified_res["projected_state"]
            return direction_proj
            
        return direction
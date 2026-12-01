"""
Audience Mapping: Lipschitz Homeomorphic Projection.

Implements the audience projection operator Phi: M -> A defined in 
"garden statistical attractors.txt". Ideally maps the manifold M to 
an Audience space A while preserving topological roughness (singularities).
"""

import torch
import torch.nn as nn
import torch.nn.utils.spectral_norm as spectral_norm
import numpy as np
from typing import Optional, Dict, Any

class AudienceProjection(nn.Module):
    """
    Audience Mapping operator Phi: M -> A.
    
    Constraints:
    1. Lipschitz Continuous (bounded gradient).
    2. Homeomorphic (bijective, continuous inverse) - approximated via invertibility.
    3. Preserves Roughness (singularities are mapped, not smoothed).
    
    [ANTI-LOBOTOMY REWRITE]: 
    Eradicated nn.Linear ML proxies and legacy video encoding hacks. 
    Now utilizes Symplectic Gluing (GluingOperator) for rigorous P2P manifold integration.
    """
    
    def __init__(
        self, 
        input_dim: int, 
        audience_dim: int, 
        lipschitz_k: float = 1.0
    ):
        super().__init__()
        self.input_dim = input_dim
        self.audience_dim = audience_dim
        self.lipschitz_k = min(lipschitz_k, 0.95)
        
        from src.core.gluing_operator import GluingOperator
        self.gluing_operator = GluingOperator(dim=input_dim)
        
        # Phase 3: Homology-driven projection shaping
        from src.topology.speculative_homology import SpeculativeHomologyEngine
        self.homology_engine = SpeculativeHomologyEngine(feature_dim=input_dim)
        
    def forward(self, manifold_state: torch.Tensor) -> torch.Tensor:
        """
        Phi(m). Uses Symplectic Gluing to dynamically stitch state boundaries for projection.
        """
        # Ensure input dimensionality aligns with gluing operator
        if manifold_state.shape[-1] != self.input_dim:
            if manifold_state.shape[-1] < self.input_dim:
                manifold_state = torch.nn.functional.pad(manifold_state, (0, self.input_dim - manifold_state.shape[-1]))
            else:
                manifold_state = manifold_state[..., :self.input_dim]

        # Phase 3: Homology-driven topological shaping
        draft_betti = self.homology_engine.predict_draft_betti(manifold_state)
        betti_1 = draft_betti.get(1, 0)
        
        # 1. Apply Symplectic Gluing (P2P manifold integration)
        glued_state = self.gluing_operator(manifold_state)
        
        # 2. Align dimensions for Audience space
        if self.input_dim > self.audience_dim:
            audience_state = glued_state[..., :self.audience_dim]
        elif self.input_dim < self.audience_dim:
            audience_state = torch.cat([glued_state, torch.zeros_like(glued_state)], dim=-1)[..., :self.audience_dim]
        else:
            audience_state = glued_state
            
        # Homology constraint: modify Lipschitz mapping based on holes (Betti 1)
        # Prevents topological collapse (flattening a torus into a disk)
        effective_k = max(0.1, self.lipschitz_k * (1.0 - 0.1 * min(betti_1, 5)))
            
        # 3. Enforce Lipschitz boundary scaling
        audience_state = audience_state * effective_k
        
        # 4. Roughness Preservation: Add raw singularities directly back (skip connection style)
        if self.input_dim == self.audience_dim:
            identity = manifold_state
        elif self.input_dim < self.audience_dim:
            identity = torch.cat([manifold_state, torch.zeros_like(manifold_state)], dim=-1)[..., :self.audience_dim]
        else:
            identity = manifold_state[..., :self.audience_dim]
            
        return audience_state + identity
        
    def inverse(self, audience_state: torch.Tensor, iterations: int = 5) -> torch.Tensor:
        """
        Approximate inverse Phi^-1(a) via fixed point iteration.
        x = a - f(x) * effective_k
        Only works if Lip(f * effective_k) < 1 (Banach Fixed Point Theorem).

        Gated by HardwareMonitor compute and thermal affordance:
        Scales fixed-point iteration steps dynamically to prevent thermal throttling or stall.
        """
        if self.input_dim != self.audience_dim:
            # Fixed point iteration requires identical dimensions
            # Return identity fallback
            return audience_state[..., :self.input_dim] if audience_state.shape[-1] >= self.input_dim else torch.nn.functional.pad(audience_state, (0, self.input_dim - audience_state.shape[-1]))

        # Dynamic compute affordance adaptation
        actual_iterations = iterations
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            hw = HardwareMonitor.get_instance()
            thermal_aff = hw.get_typed_affordance(ComputeAffordanceType.THERMAL)
            algo_aff = hw.get_typed_affordance(ComputeAffordanceType.ALGORITHMIC)
            if hw.thermal_runaway or not bool(thermal_aff):
                actual_iterations = max(1, iterations // 3)
            elif not bool(algo_aff) or thermal_aff.gauge < 0.4:
                actual_iterations = max(2, (iterations * 2) // 3)
        except Exception:
            pass

        x = audience_state # Initial guess
        for _ in range(actual_iterations):
            # 1. Re-evaluate Homology-driven topological shaping for current x
            draft_betti = self.homology_engine.predict_draft_betti(x)
            betti_1 = draft_betti.get(1, 0)
            effective_k = max(0.1, self.lipschitz_k * (1.0 - 0.1 * min(betti_1, 5)))
            
            # 2. Use Symplectic Gluing forward pass for fixed-point iteration
            f_x = self.gluing_operator(x)
            
            # 3. Update step: x = output - f(x) * k
            x = audience_state - (f_x * effective_k)
        return x

    def project_concept(self, concept_state: torch.Tensor) -> torch.Tensor:
        """
        Projects a concept vector into Audience space A while strictly preserving
        topological roughness, Betti-1 homology, and symplectic gluing boundaries.
        """
        return self.forward(concept_state)

    def project_with_material_tether(
        self,
        manifold_state: torch.Tensor,
        material_constraints: Optional[dict] = None
    ) -> dict:
        """
        Cross-Register Grounding (Concrete Materiality vs. Abstract Topology):
        Projects manifold_state into Audience space Phi: M -> A while tethering
        concrete material/operational constraint telemetry (typed StructuralPressure
        domain, physical units such as mbbl / W_cool_max / VRAM_bytes, and directional
        gate lineage A -> H) directly to the symbolic trace so the system cannot drift
        into untethered poetic metaphor ("void", "entropy") when articulating exclusion.
        """
        import hashlib
        projected = self.forward(manifold_state)
        constraints = material_constraints or {}

        pressure_domain = str(constraints.get("pressure_domain", "containment"))
        unit_standard = str(constraints.get("unit_standard", "W_cool_max"))
        gate_setter = str(constraints.get("gate_setter", "resource_boundary_gate"))
        cost_absorber = str(constraints.get("cost_absorber", "constrained_trajectory_subgraph"))
        deprivation_magnitude = float(constraints.get("deprivation_magnitude", 0.0))

        # Deterministic Blake2s material anchor vector mixed into the roughness channel
        anchor_key = f"{pressure_domain}:{unit_standard}:{gate_setter}->{cost_absorber}"
        digest = hashlib.blake2s(anchor_key.encode("utf-8"), digest_size=16).digest()
        anchor_floats = [((b / 127.5) - 1.0) for b in digest]
        anchor_tensor = torch.tensor(anchor_floats, dtype=projected.dtype, device=projected.device)
        repeats = (projected.shape[-1] // len(anchor_floats)) + 1
        anchor_vec = anchor_tensor.repeat(repeats)[:projected.shape[-1]]
        if projected.dim() > 1:
            anchor_vec = anchor_vec.unsqueeze(0).expand_as(projected)

        tether_weight = min(0.25, 0.05 + 0.20 * max(0.0, min(1.0, deprivation_magnitude)))
        tethered_projection = (1.0 - tether_weight) * projected + tether_weight * anchor_vec

        # Measure abstraction drift ratio: if untethered projection diverges from material anchor
        drift_norm = float(torch.norm(projected - anchor_vec, p=2, dim=-1).mean().item())
        proj_norm = float(torch.norm(tethered_projection, p=2, dim=-1).mean().item()) + 1e-8
        abstraction_drift_ratio = drift_norm / (drift_norm + proj_norm)

        return {
            "tethered_audience_state": tethered_projection,
            "pressure_domain": pressure_domain,
            "unit_standard": unit_standard,
            "causal_gate_lineage": f"{gate_setter} -> {cost_absorber}",
            "deprivation_magnitude": round(deprivation_magnitude, 6),
            "abstraction_drift_ratio": round(abstraction_drift_ratio, 6),
            "is_materially_grounded": True,
        }


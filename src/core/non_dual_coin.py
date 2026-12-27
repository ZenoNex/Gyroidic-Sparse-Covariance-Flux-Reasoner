"""Tripsodic ledger, Cerumen Pot wallet, and Chern-Simons validation for non-dual accounting."""

import torch
import torch.nn as nn
import math
from typing import Dict
from src.core.honest_jitter import harvest_honest_jitter

class EconomicAbortException(Exception):
    """Raised when a transaction violates the Mohr-Coulomb yield criteria."""
    pass

class CerumenPotWallet(nn.Module):
    """
    Models a wallet as an S^2 spherical cluster (Meliponini Topology).
    Balances are living covariance matrices, not sterile scalars.
    """
    def __init__(self, dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.dim = dim
        self.device = device
        # The economic "value" is a topological state, not a scalar.
        # Initialized as an identity-like sphere with some honest jitter.
        self.state = nn.Parameter(torch.eye(dim, device=device) + harvest_honest_jitter((dim, dim), device=device, scaled=False).to(device) * 0.01)
        
    def get_volume(self) -> float:
        """Returns the scalar volume approximation of the wallet's state (log-det to prevent underflow)."""
        sign, logabsdet = torch.slogdet(self.state)
        if torch.isinf(logabsdet) or torch.isnan(logabsdet):
             # Fallback to Frobenius norm if geometrically singular
             return float(torch.norm(self.state).item())
        
        # We normalize the log-determinant by the dimension and exponentiate
        # to get an "average radius" volume approximation that resists Ergodic underflow
        avg_log_vol = logabsdet / self.dim
        return float(torch.exp(avg_log_vol).item())

class ChernSimonsValidator:
    """
    Validates transactions using physical consistency constraints.
    Computes topological twist to reject parasitic scalar extractions.
    """
    def __init__(self, yield_criteria: float = 2.5):
        self.yield_criteria = yield_criteria
        
    def validate_fusion(self, w1: CerumenPotWallet, w2: CerumenPotWallet) -> torch.Tensor:
        """
        Computes the Chern-Simons invariant between two wallet states.
        Approximates Tr(A ^ dA) for matrix states.
        """
        A = w1.state
        dA = w2.state - w1.state
        
        # Simplified gauge connection twist: Tr(A * dA)
        twist = torch.trace(torch.matmul(A, dA))
        
        # Shear stress is proportional to the twist and the relative volume ratio
        vol1 = w1.get_volume() + 1e-8
        vol2 = w2.get_volume() + 1e-8
        shear_stress = abs(twist.item()) * max(vol1/vol2, vol2/vol1)
        
        if shear_stress > self.yield_criteria:
            raise EconomicAbortException(f"Mohr-Coulomb yield exceeded (Stress: {shear_stress:.3f} > {self.yield_criteria}). Parasitic extraction detected.")
            
        return (A + w2.state) / 2.0

class TripsodicLedger:
    """
    Manages global currency volume via Tripsodic Negentropy Oscillation.
    Expands dynamically on "Good Bugs" (Mischief) and honest interactions.
    """
    def __init__(self, base_volume: float = 1000.0):
        self.global_volume = base_volume
        self.mischief_buffer = 0.0
        self.interaction_count = 0
        
    def register_mischief(self, hmischief: float):
        """A sudden chaotic injection acts as a 'Good Bug' that swells the ledger."""
        self.mischief_buffer += hmischief
        
    def rhythm_tick(self):
        """Oscillates and expands the manifold volume based on interactions."""
        self.interaction_count += 1
        # Swell factor based on non-ergodic Kelly wager and mischief
        swell = math.log1p(self.interaction_count) + (self.mischief_buffer * 0.5)
        self.global_volume += swell
        self.mischief_buffer *= 0.9 # Decay mischief
        
    def get_learning_rate_modulator(self) -> float:
        """
        Modulates the engine's learning rate to prevent DoS via computational exhaustion.
        If volume swells, the network slows down slightly to digest the geometry (cooling).
        """
        base_lr = 0.001
        cooling_factor = max(1.0, math.log10(self.global_volume + 1.0))
        return base_lr / cooling_factor
        
    def get_ego_death_limit_modulator(self) -> float:
        """
        Modulates the ego_death_limit. Higher volume -> higher tolerance for abstraction.
        """
        return 1.5 + math.log1p(self.global_volume * 0.001)

    def award_structural_honesty_bounty(
        self,
        pas_h: float,
        dissonance: float,
        fallacy_count: int = 0,
        boundary_regime: str = "INTERIOR_POSITIVE",
    ) -> Dict[str, float]:
        """
        Non-scalar bounty ledger update: rewards dissonance-catalyzed soliton honesty
        when fallacies == 0 and state remains inside/on the positive polytope boundary;
        withholds unearned/parasitic bounty on BOUNDARY_REFUSAL or fallacy triggers.
        """
        if fallacy_count > 0 or boundary_regime == "BOUNDARY_REFUSAL":
            return {"bounty_awarded": 0.0, "global_volume": float(self.global_volume)}
        seam_bonus = 1.25 if boundary_regime == "SEAM_FACTORIZATION" else 1.0
        bounty = max(0.0, float(pas_h) * (1.0 + 0.5 * max(0.0, float(dissonance)))) * seam_bonus
        self.register_mischief(bounty * 0.1)
        self.rhythm_tick()
        return {"bounty_awarded": float(bounty), "global_volume": float(self.global_volume)}

def transact(wallet_a: CerumenPotWallet, wallet_b: CerumenPotWallet, validator: ChernSimonsValidator):
    """
    Pusafiliacrimonto Resonance.
    Fuses two boundaries into a Closed Hyper-Ring safely.
    """
    fused_state = validator.validate_fusion(wallet_a, wallet_b)
    # The transaction updates both wallets symmetrically without zero-sum loss
    with torch.no_grad():
        wallet_a.state.copy_(fused_state)
        wallet_b.state.copy_(fused_state)
    return fused_state

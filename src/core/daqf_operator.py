"""
DAQUF  Diegetic Amortized Quantized Unknowledge Fossilization Operator.

Implements the structural operator for:
1. Fossil selection under unknowledge contradiction load.
2. Diegetic amortization over narrative time (tau).
3. Lattice quantization with retained memory (error).
4. Speculative decoding over fossil branches with mischief rewards.
5. Love Invariant (L) - The non-resource, non-signal invariant.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from src.core.honest_jitter import harvest_honest_jitter


class DAQUFOperator(nn.Module):
    """
    Consolidated DAQUF Operator.
    
    Manages the 'structural scars' of the system as unremovable but amortized 
    fossilized invariants, infused with "Unknowledge" (leaks/mischief).
    """
    
    def __init__(
        self,
        num_fossils: int,
        fossil_dim: int,
        lattice_dim: int = 4,
        epsilon_q: float = 0.5,
        fossil_margin: float = 0.1,
        persistence_threshold: int = 5,
        device: str = None
    ):
        super().__init__()
        self.num_fossils = num_fossils
        self.fossil_dim = fossil_dim
        self.lattice_dim = lattice_dim
        self.epsilon_q = epsilon_q
        self.device = device
        
        # 1. Fossil Parameters (Non-updatable)
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.register_buffer('fossils', harvest_honest_jitter((num_fossils, fossil_dim), device=device, scaled=True))
        self.fossil_margin = fossil_margin
        self.persistence_threshold = persistence_threshold
        
        # 2. Contradiction state (Load includes mischief leaks; deprivation_filter_load isolates external structural pruning)
        self.register_buffer('contradiction_load', torch.zeros(num_fossils, device=device))
        self.register_buffer('deprivation_filter_load', torch.zeros(num_fossils, device=device))
        self.register_buffer('diegetic_cost', torch.zeros(num_fossils, device=device))
        self.register_buffer('gap_stability', torch.zeros(num_fossils, device=device))
        
        # 3. Lattice Projection (Quantization)
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.register_buffer('Q_proj', harvest_honest_jitter((fossil_dim, lattice_dim), device=device, scaled=False))
        torch.nn.init.orthogonal_(self.Q_proj)
        
        # 4. Love Invariant (The Non-Transferable Value)
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.register_buffer('L', harvest_honest_jitter((num_fossils,), device=device, scaled=True))
        
        # 5. Narrative state (Wattsian Play)
        self.register_buffer('tau', torch.tensor(0.0, device=device))

    def update_unknowledge_contradiction(
        self, 
        failures: torch.Tensor, 
        mischief_boost: Optional[torch.Tensor] = None,
        valence: Optional[torch.Tensor] = None,
        input_state: Optional[torch.Tensor] = None,
        is_external_deprivation: bool = False,
    ):
        """
        (f_i) = sum(I(Phi(f_i) = bot)) + PlayMutation + Valence
        Separates internal/developmental friction scars from asymmetric external filtering deprivation:
        when is_external_deprivation=True, the bottleneck is recorded in deprivation_filter_load
        and is NOT celebrated as a "Good Bug" mischief reward.
        """
        # Load includes standard failures
        target_dev = self.contradiction_load.device
        load = failures.detach().clone().to(target_dev)
        
        if input_state is not None and hasattr(self, 'fossils') and self.fossils is not None:
            try:
                s_flat = input_state.detach().view(-1)[:self.fossil_dim]
                if s_flat.shape[0] == self.fossil_dim:
                    self.fossils[0] = 0.9 * self.fossils[0] + 0.1 * s_flat.to(self.fossils.device)
            except Exception:
                pass

        # Mischief boost rewards "Good Bugs" ONLY when the bottleneck is local developmental friction,
        # never when it is external asymmetric filtering / deprivation.
        if mischief_boost is not None and not is_external_deprivation:
            mb = mischief_boost.detach().to(target_dev)
            if mb.shape != load.shape:
                mb = mb.mean().expand_as(load)
            load = load + mb
            
        # Valence amplifies the load based on training hunger
        if valence is not None:
            val = valence.detach().to(target_dev)
            if val.shape != load.shape:
                val = val.mean().expand_as(load)
            load = load * (1.0 + val)
            
        if is_external_deprivation:
            self.deprivation_filter_load += load
        self.contradiction_load += load
        self.diegetic_cost += load
        self.tau += 1.0
        Q_f, Delta_q = self.quantize_fossils()
        return Delta_q, Q_f

    def register_fossil(
        self,
        state: torch.Tensor,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Registers a failed-closure or sterile-recovery state as a quantized
        unknowledge fossil in self.fossils without crashing downstream callers
        (admr_solver.py, conversational_api_ingestor.py, chatgpt_friction_harvester.py).
        """
        with torch.no_grad():
            vec = state.detach().float().flatten()
            if vec.numel() == 0:
                return {"registered": False, "reason": "empty_state"}
            target_dim = self.fossils.shape[1]
            if vec.numel() >= target_dim:
                v_fit = vec[:target_dim]
            else:
                v_fit = torch.nn.functional.pad(vec, (0, target_dim - vec.numel()))
            v_fit = v_fit.to(self.fossils.device)
            slot = int(self.tau.item()) % self.num_fossils
            self.fossils[slot].copy_(v_fit)
            self.tau += 1.0
            if not hasattr(self, "fossil_metadata"):
                self.fossil_metadata = {}
            self.fossil_metadata[slot] = dict(metadata or {})
            Q_f, Delta_q = self.quantize_fossils()
            return {
                "registered": True,
                "slot": slot,
                "residual_norm": float(torch.norm(Delta_q[slot]).item()),
                "metadata": self.fossil_metadata[slot],
            }

    def get_diegetic_amortization(self) -> torch.Tensor:
        """C_tilde = C_tau / dim(N_tau)"""
        denom = self.num_fossils * (self.tau + 1e-8)
        return self.diegetic_cost / denom

    def quantize_fossils(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lattice Z^d with energy constraint. Error is memory."""
        q_proj = self.Q_proj.to(self.fossils.device)
        f_low = torch.mm(self.fossils, q_proj)
        scale = 1.0 / (self.epsilon_q + 1e-8)
        Q_f_raw = torch.round(f_low * scale)
        
        Q_norm = torch.norm(Q_f_raw, dim=1, keepdim=True) + 1e-8
        constraint_mask = (Q_norm > self.epsilon_q).float()
        Q_f = Q_f_raw * (1.0 - constraint_mask) + (Q_f_raw / Q_norm * self.epsilon_q) * constraint_mask
        
        f_rec = torch.mm(Q_f, q_proj.t())
        Delta_q = self.fossils - f_rec
        return Q_f, Delta_q

    def speculate_persistence(
        self, 
        flux_scores: torch.Tensor, 
        energy_gaps: Optional[torch.Tensor] = None,
        mischief_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Persistence via Non-Collapse (Speculative Decoding).
        A fossil persists if it achievement flux OR represents a stable mischief soliton.
        """
        # 1. Flux Persistence across fossils
        if flux_scores.dim() > 1:
            flux_persistence = (flux_scores != 0).any(dim=0).float()
        else:
            flux_persistence = (flux_scores != 0).float()
            
        if flux_persistence.shape != self.gap_stability.shape:
            flux_persistence = flux_persistence.mean().expand_as(self.gap_stability)
        
        # 2. Mischief Stability (The Unknowledge Loop)
        if mischief_scores is not None and energy_gaps is not None:
            # A skeleton is stable if gap > margin OR mischief > threshold
            # (Failure as reveal)
            satisfied = ((energy_gaps > self.fossil_margin) | (mischief_scores > 0.5)).float()
            if satisfied.shape != self.gap_stability.shape:
                satisfied = satisfied.mean().expand_as(self.gap_stability)
            self.gap_stability = (self.gap_stability + 1.0) * satisfied
            
        stable_persistence = (self.gap_stability >= self.persistence_threshold).float()
        return torch.clamp(flux_persistence + stable_persistence, 0.0, 1.0)

    def apply_daquf(
        self, 
        failures: torch.Tensor, 
        flux_scores: torch.Tensor, 
        results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Orchestrate the Unknowledge Fossilization.
        """
        mischief = results.get('mischief_scores', None)
        energy_gaps = results.get('energy_gaps', None)
        valence = results.get('valence', None)
        is_external_deprivation = bool(results.get('is_external_deprivation', False))
        
        # 1. Update Unknowledge Load (Valence-weighted, separating external deprivation from good-bug mischief)
        self.update_unknowledge_contradiction(
            failures,
            mischief_boost=mischief,
            valence=valence,
            is_external_deprivation=is_external_deprivation,
        )
        
        # 2. Select fossils (Highest contradiction = Highest unknowledge soliton)
        max_load = self.contradiction_load.max()
        f_star_mask = (self.contradiction_load == max_load).float()
        
        # 3. Amortize
        amortized_cost = self.get_diegetic_amortization()
        
        # 4. Quantize
        Q_f, Delta_q = self.quantize_fossils()
        
        # 5. Speculate (suppress mischief celebration when external deprivation filter is active)
        persistence = self.speculate_persistence(
            flux_scores, 
            energy_gaps=energy_gaps, 
            mischief_scores=None if is_external_deprivation else mischief
        )
        
        return {
            'f_star_mask': f_star_mask,
            'amortized_cost': amortized_cost,
            'Delta_q': Delta_q,
            'persistence': persistence,
            'love': self.L,
            'tau': self.tau,
            'deprivation_filter_load': self.deprivation_filter_load.clone(),
            'fossil_origin': 'EXTERNAL_STRUCTURAL_FILTER' if is_external_deprivation else 'LOCAL_DEVELOPMENTAL_SCAR',
        }

    def check_invariants(self, original_L: torch.Tensor):
        diff = torch.abs(self.L - original_L).sum()
        if diff > 1e-8:
            raise RuntimeError("LOVE INVARIANT VIOLATION: L has been modified.")
        return True


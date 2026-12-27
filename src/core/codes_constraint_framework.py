"""
CODES: Constraint-Oriented Differential Equation System
Based on Energy-Based Learning and Number Theory

NOTE ON OVERLOADED TAXONOMY:
The acronym CODES is overloaded in this codebase. This file implements the:
- Constraint-Oriented Differential Equation System (EBM solver/learning framework).
For the other variants, see:
- Chirality of Dynamic Emergent Systems (universal grand theory: docs/Codes v40.md)
- Coherence-Oriented Deterministic Execution System (GPU driver: src/optimization/codes_driver.py)
- Constraint Oscillation Driven Evolutionary Selection (evolutionary selector)
For full details, see docs/CODES_RESOLUTIONS.md.

Implements constraint satisfaction through energy minimization:
1. Constraints as energy functions
2. Differential equations for constraint evolution
3. Number-theoretic stability guarantees
4. Margin-based robustness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable, Any
from src.core.honest_jitter import harvest_honest_jitter


@dataclass
class ConstraintFieldState:
    """Snapshot of a CODESConstraintFramework energy and violation state."""
    energy: float = 0.0
    violation_norm: float = 0.0
    active_constraints: int = 0
    converged: bool = False
    step: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

class CODESConstraintFramework(nn.Module):
    """
    CODES framework for constraint-oriented learning.
    
    Core principles:
    - Each constraint defines an energy landscape
    - System evolves to minimize total energy
    - Stable states satisfy all constraints
    - Number-theoretic methods ensure convergence
    """
    
    def __init__(self, 
                 state_dim: int = 64,
                 max_constraints: int = 32,
                 energy_margin: float = 1.0,
                 convergence_threshold: float = 1e-4):
        super().__init__()
        
        self.state_dim = state_dim
        self.max_constraints = max_constraints
        self.energy_margin = energy_margin
        self.convergence_threshold = convergence_threshold
        
        # Constraint energy functions
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.constraint_weights = nn.ParameterList([
            nn.Parameter(harvest_honest_jitter((state_dim, state_dim)) * 0.01)
            for _ in range(max_constraints)
        ])
        
        self.constraint_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(state_dim))
            for _ in range(max_constraints)
        ])
        
        # Constraint importance weights
        self.constraint_importance = nn.Parameter(torch.ones(max_constraints))
        
        # Active constraints mask
        self.register_buffer('active_constraints', torch.zeros(max_constraints, dtype=torch.bool))
        
        # Differential equation solver parameters
        self.dt = 0.01  # Time step
        self.damping = 0.1  # Damping coefficient
        
        from src.core.device_utils import DEVICE
        # Use polynomial co-prime system instead of hardcoded primes
        from src.core.polynomial_coprime import PolynomialCoprimeConfig
        self.polynomial_config = PolynomialCoprimeConfig(
            k=min(10, state_dim // 4),  # Dynamic based on state dimension
            degree=4,
            basis_type='chebyshev',
            learnable=True,
            device = str(DEVICE)
        )
        
        # Chern-Simons gasket for coprime bypass routing when F_void > 0.80
        from src.core.chern_simons_gasket import ChernSimonsGasket
        self.chern_simons_gasket = ChernSimonsGasket(manifold_dim=state_dim, device=str(DEVICE))
        
    _CUSTOM_CONSTRAINT_INITIALIZERS: Dict[str, Any] = {}

    @classmethod
    def register_constraint_initializer(cls, name: str, init_fn: Any) -> None:
        """Register a custom constraint initializer fn(framework, constraint_id) -> Tensor[state_dim, state_dim]."""
        cls._CUSTOM_CONSTRAINT_INITIALIZERS[str(name)] = init_fn

    def add_constraint(self, constraint_id: int, constraint_type: str = 'quadratic'):
        """Add a new constraint to the system."""
        if constraint_id >= self.max_constraints:
            raise ValueError(f"Constraint ID {constraint_id} exceeds maximum {self.max_constraints}")
        
        # Initialize constraint based on type before activating slot
        if constraint_type == 'quadratic':
            # Positive definite quadratic form
            # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
            W = harvest_honest_jitter((self.state_dim, self.state_dim)) * 0.01
            self.constraint_weights[constraint_id].data = W @ W.t() + torch.eye(self.state_dim) * 0.01
        elif constraint_type == 'harmonic':
            # Harmonic oscillator constraint
            self.constraint_weights[constraint_id].data = torch.eye(self.state_dim) * 0.1
        elif constraint_type == 'polynomial_coprime':
            # Polynomial co-prime constraint using existing system
            # SILICON SOVEREIGNTY: Replace stochastic evaluation with Honest Jitter
            phi_values = self.polynomial_config.evaluate(harvest_honest_jitter((1, self.state_dim)))
            W = torch.zeros(self.state_dim, self.state_dim)
            
            # Create constraint matrix based on polynomial functional structure
            for i in range(min(phi_values.shape[-1], self.state_dim)):
                # Access the i-th functional value and ensure it's a scalar via mean().item()
                # Use -1 index for functional dimension to handle batching gracefully
                val = phi_values[..., i].mean().item()
                W[i, i] = 1.0 / (abs(val) + 1e-8)
            
            self.constraint_weights[constraint_id].data = W
        elif constraint_type in self._CUSTOM_CONSTRAINT_INITIALIZERS:
            W = self._CUSTOM_CONSTRAINT_INITIALIZERS[constraint_type](self, constraint_id)
            self.constraint_weights[constraint_id].data = W
        else:
            raise ValueError(f"Unknown constraint_type: {constraint_type!r}")

        self.active_constraints[constraint_id] = True
    
    def compute_constraint_energy(self, state: torch.Tensor, constraint_id: int) -> torch.Tensor:
        """Compute energy for a specific constraint."""
        if not self.active_constraints[constraint_id]:
            return torch.zeros(state.shape[0], device=state.device)
        
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        W = self.constraint_weights[constraint_id]
        b = self.constraint_biases[constraint_id]
        
        # Quadratic energy: E = x^T W x + b^T x
        quadratic_term = torch.sum(state * torch.mm(state, W), dim=1)
        linear_term = torch.sum(state * b.unsqueeze(0), dim=1)
        
        return quadratic_term + linear_term
    
    def compute_total_energy(self, state: torch.Tensor) -> torch.Tensor:
        """Compute total energy across all active constraints."""
        total_energy = torch.zeros(state.shape[0] if state.dim() > 1 else 1, device=state.device)
        
        for i in range(self.max_constraints):
            if self.active_constraints[i]:
                constraint_energy = self.compute_constraint_energy(state, i)
                importance = torch.sigmoid(self.constraint_importance[i])  # Normalize importance
                total_energy += importance * constraint_energy
        
        return total_energy
    
    def compute_energy_gradient(self, state: torch.Tensor) -> torch.Tensor:
        """Compute gradient of total energy for constraint forces."""
        state.requires_grad_(True)
        energy = self.compute_total_energy(state)
        
        grad = torch.autograd.grad(energy.sum(), state, create_graph=True)[0]
        return grad

    def monitor_void_friction(
        self,
        state: torch.Tensor,
        f_void: float,
        poly_coeffs: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Monitors void friction F_void. If F_void > 0.80, triggers routing through coprime
        bypass channels via the Chern-Simons gasket rather than getting trapped in the well.
        """
        bypassed = False
        routed_state = state
        
        if f_void > 0.80:
            bypassed = True
            if poly_coeffs is None:
                poly_coeffs = self.polynomial_config.evaluate(state)
                
            batch_size = state.shape[0] if state.dim() > 1 else 1
            state_2d = state.view(batch_size, -1)
            k_dim = self.polynomial_config.k
            state_3d = state_2d.unsqueeze(1).expand(-1, k_dim, -1)
            
            repaired = self.chern_simons_gasket.plug_logic_leak(state_3d, poly_coeffs)
            routed_state = repaired.mean(dim=1).view_as(state)
            
        return routed_state, {
            "f_void": f_void,
            "coprime_bypass_active": bypassed,
            "trap_averted": bypassed,
            "gasket_diagnostics": self.chern_simons_gasket.get_diagnostics() if bypassed else {},
            "gnz_local_insertion_energy": self.compute_gnz_local_insertion_energy(routed_state)["mean_local_insertion_energy"],
            "estimated_beta_gnz": getattr(self, "last_gnz_diagnostics", {}).get("estimated_beta_gnz", 1.0),
            "partition_free_gnz": True,
        }
    
    def compute_gnz_local_insertion_energy(
        self,
        state: torch.Tensor,
        configuration_gamma: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Partition-Free Georgii-Nguyen-Zessin (GNZ) Local Insertion Energy & Variational Beta
        (David Dereudre, docs/1701.08105v2.pdf):
          Computes local insertion energy h(x, gamma) = E(x union gamma) - E(gamma) across
          active constraint channels or batch points without evaluating the intractable
          global partition function Z_Lambda^{z, beta}, and estimates variational beta_hat.
        """
        from src.core.invariants import compute_gibbs_gnz_variational_beta

        s = state.detach().float()
        if s.dim() == 1:
            s = s.unsqueeze(0)
        if s.shape[-1] != self.state_dim:
            if s.shape[-1] > self.state_dim:
                s = s[..., :self.state_dim]
            else:
                pad = torch.zeros((s.shape[0], self.state_dim - s.shape[-1]), dtype=s.dtype, device=s.device)
                s = torch.cat([s, pad], dim=-1)

        if configuration_gamma is not None:
            gamma = configuration_gamma.detach().float().to(s.device)
            if gamma.dim() == 1:
                gamma = gamma.unsqueeze(0)
            if gamma.shape[-1] != self.state_dim:
                gamma = gamma[..., :self.state_dim] if gamma.shape[-1] > self.state_dim else F.pad(gamma, (0, self.state_dim - gamma.shape[-1]))
        else:
            gamma = 0.85 * s.mean(dim=0, keepdim=True).expand_as(s)

        # Affordance-governed constraint channel evaluation budget (TOPOLOGICAL)
        max_eval_channels = self.max_constraints
        try:
            from src.core.hardware_monitor import ComputeAffordanceType, get_affordance_budget
            max_eval_channels, _ = get_affordance_budget(
                ComputeAffordanceType.TOPOLOGICAL, self.max_constraints, min_steps=min(4, self.max_constraints)
            )
        except Exception:
            max_eval_channels = self.max_constraints

        local_h_list = []
        with torch.no_grad():
            for i in range(max_eval_channels):
                if self.active_constraints[i]:
                    e_union = self.compute_constraint_energy(0.5 * (s + gamma), i)
                    e_bg = self.compute_constraint_energy(gamma, i)
                    h_i = (e_union - e_bg).mean()
                    local_h_list.append(h_i)

        if len(local_h_list) >= 2:
            h_tensor = torch.stack(local_h_list)
        else:
            half = max(1, s.shape[-1] // 2)
            h_tensor = (s[..., :half] - gamma[..., :half]).pow(2).mean(dim=0)

        gnz_res = compute_gibbs_gnz_variational_beta(local_energies_h=h_tensor)
        gnz_res["local_energies_h"] = [float(v) for v in h_tensor.detach().cpu().tolist()[:8]]
        self.last_gnz_diagnostics = gnz_res
        return gnz_res

    def evolve_state(self, state: torch.Tensor, num_steps: int = 10, f_void: float = 0.0) -> Tuple[torch.Tensor, Dict]:
        """
        Evolve state using constraint-oriented differential equations.
        If F_void > 0.80, routes state through coprime bypass channels via Chern-Simons gasket.
        
        Implements damped gradient descent:
        dx/dt = -grad(E(x)) - gamma * (dx/dt)
        """
        # Monitor void friction and route through coprime bypass if trapped in well (F_void > 0.80)
        state, bypass_diag = self.monitor_void_friction(state, f_void)
        original_shape = state.shape
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        current_state = state.clone()
        velocity = torch.zeros_like(current_state)
        
        energy_history = []
        convergence_history = []
        
        for step in range(num_steps):
            # Compute constraint forces (negative gradient)
            forces = -self.compute_energy_gradient(current_state)
            
            # Update velocity with damping
            velocity = velocity * (1 - self.damping) + forces * self.dt
            
            # Update state
            current_state = current_state + velocity * self.dt
            
            # Numerical stabilization
            current_state = torch.clamp(current_state, -10.0, 10.0)
            
            # Track convergence
            energy = self.compute_total_energy(current_state)
            energy_history.append(energy.mean().item())
            
            force_magnitude = torch.norm(forces).item()
            convergence_history.append(force_magnitude)
            
            # Check convergence
            if force_magnitude < self.convergence_threshold:
                break
        
        # Restore original shape
        if len(original_shape) == 1:
            current_state = current_state.squeeze(0)
        
        # Compute diagnostics
        hessian_diagnostics = self.compute_boundary_curvature_ledger(current_state)
        diagnostics = {
            'final_energy': energy_history[-1] if energy_history else 0.0,
            'energy_reduction': energy_history[0] - energy_history[-1] if len(energy_history) > 1 else 0.0,
            'convergence_steps': len(energy_history),
            'converged': convergence_history[-1] < self.convergence_threshold if convergence_history else False,
            'stability_score': hessian_diagnostics.get('stability_score', 1.0),
            'hessian_8x8_ledger': hessian_diagnostics,
            'gnz_local_insertion_energy': bypass_diag.get('gnz_local_insertion_energy', 0.0),
            'estimated_beta_gnz': bypass_diag.get('estimated_beta_gnz', 1.0),
            'partition_free_gnz': True,
            'constraint_satisfaction': self._compute_constraint_satisfaction(current_state)
        }
        
        return current_state, diagnostics
    
    def compute_boundary_curvature_ledger(self, state: torch.Tensor) -> Dict:
        """
        Compute full 8x8 Hessian curvature ledger with Coxeter D_4 gauge quotienting,
        Bouligand directional kinks, cyclotomic roots of unity harmonics, and spectral decomposition.
        """
        if not hasattr(self, '_hessian_engine') or self._hessian_engine is None:
            from src.core.hessian_8x8_curvature_ledger import Hessian8x8CurvatureLedger
            self._hessian_engine = Hessian8x8CurvatureLedger(dim=8, device=str(state.device))
        res = self._hessian_engine.compute_boundary_curvature_ledger(state, grad_fn=self.compute_energy_gradient)
        if isinstance(res, dict):
            return res
        return {
            'stability_score': float(res.stability_score),
            'bouligand_kink_intensity': float(res.bouligand_kink_intensity),
            'trace': float(res.trace),
            'trace_curvature': float(res.trace_curvature),
            'condition_number': float(res.condition_number),
            'determinant': float(res.determinant),
            'morse_index': int(res.morse_index),
            'is_minimal_surface': bool(res.is_minimal_surface),
            'multiharmonic_coherence': float(res.multiharmonic_coherence),
            'attractor_regime': str(res.attractor_regime),
            'active_indices': list(res.active_indices),
        }

    def _compute_stability_score(self, state: torch.Tensor) -> float:
        """Compute stability score based on energy landscape curvature (8x8 Hessian Trick)."""
        ledger = self.compute_boundary_curvature_ledger(state)
        return float(ledger.get('stability_score', 1.0))
    
    def _compute_constraint_satisfaction(self, state: torch.Tensor) -> Dict:
        """Compute how well each constraint is satisfied."""
        satisfaction = {}
        
        for i in range(self.max_constraints):
            if self.active_constraints[i]:
                energy = self.compute_constraint_energy(state, i)
                # Constraint is satisfied if energy is below margin
                satisfied = (energy < self.energy_margin).float().mean().item()
                satisfaction[f'constraint_{i}'] = satisfied
        
        # Overall satisfaction
        if satisfaction:
            satisfaction['overall'] = np.mean(list(satisfaction.values()))
        else:
            satisfaction['overall'] = 1.0
        
        return satisfaction
    
    def apply_number_theoretic_stabilization(self, state: torch.Tensor) -> torch.Tensor:
        """
        Apply number-theoretic stabilization using polynomial co-prime functionals.
        
        This ensures the state remains in a stable numerical range using the
        existing polynomial co-prime system instead of hardcoded primes.
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        stabilized_state = state.clone()
        
        # Use polynomial co-prime functionals for stabilization
        phi_values = self.polynomial_config.evaluate(stabilized_state)  # [batch, k]
        
        # Apply polynomial-based modular reduction
        # Use the functional values as modulation factors
        for i in range(min(phi_values.shape[1], stabilized_state.shape[1])):
            # Modular-like reduction using polynomial functional values
            phi_i = phi_values[:, i:i+1]  # [batch, 1]
            
            # Apply smooth modular reduction (avoiding discontinuities)
            modulation = torch.tanh(phi_i) * 0.1  # Bounded modulation
            stabilized_state[:, i:i+1] = stabilized_state[:, i:i+1] + modulation
        
        # Normalize to prevent drift
        stabilized_state = F.normalize(stabilized_state, p=2, dim=1)
        
        if state.shape[0] == 1 and len(state.shape) == 1:
            stabilized_state = stabilized_state.squeeze(0)
        
        return stabilized_state
    
    def train_constraints(
        self,
        positive_states: torch.Tensor,
        negative_states: torch.Tensor,
        loss_type: str = 'hinge',
    ) -> Dict[str, Any]:
        """
        Train constraint parameters using Contrastive Energy-Based Learning (LeCun et al. 2006).
        Delegates loss evaluation and Condition 3 no-collapse verification to StructuralEnergyMonitor.
        Supports: 'hinge', 'log', 'lvq2', 'mce', 'square_square', 'square_exp', 'nll', 'mee'.
        """
        if len(positive_states) == 0 or len(negative_states) == 0:
            return {'trained': False, 'loss': 0.0}

        # Compute energies
        pos_energy = self.compute_total_energy(positive_states)
        neg_energy = self.compute_total_energy(negative_states)

        from src.core.energy_monitor import StructuralEnergyMonitor
        if not hasattr(self, '_ebm_monitor') or self._ebm_monitor is None:
            self._ebm_monitor = StructuralEnergyMonitor(margin=self.energy_margin, device=str(positive_states.device))
        self._ebm_monitor.margin = self.energy_margin

        ebm_losses = self._ebm_monitor.compute_ebm_loss_functionals(pos_energy, neg_energy)
        loss_tensor = ebm_losses['tensors'].get(loss_type, ebm_losses['tensors']['hinge'])

        if loss_tensor.item() > 0 and loss_tensor.requires_grad:
            loss_tensor.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            with torch.no_grad():
                for param in self.parameters():
                    if param.grad is not None:
                        param -= 0.01 * param.grad
                        param.grad.zero_()

        return {
            'trained': True,
            'loss_type': loss_type,
            'loss': float(loss_tensor.detach().item()),
            'condition_3_no_collapse_satisfied': ebm_losses['condition_3_no_collapse_satisfied'],
            'energy_gap': ebm_losses['energy_gap'],
            'helmholtz_free_energy': ebm_losses['helmholtz_free_energy'],
        }
    
    def get_system_status(self) -> Dict:
        """Get current system status and diagnostics."""
        active_count = self.active_constraints.sum().item()
        
        # Compute constraint importance distribution
        importance_weights = torch.sigmoid(self.constraint_importance)
        active_importance = importance_weights[self.active_constraints]
        
        return {
            'active_constraints': active_count,
            'total_constraints': self.max_constraints,
            'avg_importance': active_importance.mean().item() if active_count > 0 else 0.0,
            'importance_std': active_importance.std().item() if active_count > 0 else 0.0,
            'system_complexity': active_count / self.max_constraints,
            'convergence_threshold': self.convergence_threshold,
            'energy_margin': self.energy_margin
        }

def create_codes_framework(state_dim: int = 64, max_constraints: int = 32) -> CODESConstraintFramework:
    """Factory function to create CODES constraint framework."""
    framework = CODESConstraintFramework(
        state_dim=state_dim,
        max_constraints=max_constraints,
        energy_margin=1.0,
        convergence_threshold=1e-4
    )
    
    # Add some default constraints
    framework.add_constraint(0, 'quadratic')  # Stability constraint
    framework.add_constraint(1, 'harmonic')   # Oscillation constraint
    framework.add_constraint(2, 'polynomial_coprime')  # Polynomial co-prime constraint
    
    return framework


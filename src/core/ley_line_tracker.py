"""
Ley Line Tracker: Emergent Resonance Streamlines.

Formalizes preferred-flow vectors as the gradient of resonance potential 
along the non-Euclidean gyroidic manifold.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple


class LeyLineTracker(nn.Module):
    """
    Computes streamlines of the preferred-flow vector l_i = _M V(x_i).
    
    Resonance Potential V(x) combines relational adjacency, love 
    oscillation, and defect amplification.
    """
    
    def __init__(
        self,
        num_samples: int,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.2,
        device: str = None
    ):
        super().__init__()
        self.num_samples = num_samples
        self.alpha = alpha # Relational adjacency weight
        self.beta = beta   # Love tensor weight
        self.gamma = gamma # Defect amplification weight
        self.device = device
        
        # 1. Resonance Potential Field V [num_samples]
        self.register_buffer('V', torch.zeros(num_samples, device=device))
        
        # 2. Preferred-flow vectors l_i [num_samples, latent_dim]
        # In this implementation, we treat them as discrete flow probabilities 
        # or manifold gradients.
        self.register_buffer('ley_energies', torch.zeros(num_samples, device=device))

    def resize_samples(self, new_num_samples: int) -> int:
        """
        Grow-preserving resize of sample potential buffers (`V` and `ley_energies`).
        Only expands buffers when `new_num_samples > self.num_samples`, copying all
        accumulated history into the prefix. Never truncates accumulated history on
        transient smaller batches (`new_num_samples <= self.num_samples`).
        """
        target_n = max(1, int(new_num_samples))
        if target_n <= self.num_samples:
            return self.num_samples
        old_n = self.num_samples
        with torch.no_grad():
            new_v = torch.zeros(target_n, device=self.V.device, dtype=self.V.dtype)
            new_e = torch.zeros(target_n, device=self.ley_energies.device, dtype=self.ley_energies.dtype)
            copy_n = min(old_n, self.V.shape[0])
            if copy_n > 0:
                new_v[:copy_n].copy_(self.V[:copy_n])
                new_e[:copy_n].copy_(self.ley_energies[:copy_n])
            self.V = new_v
            self.ley_energies = new_e
            self.num_samples = target_n
        return self.num_samples

    def update_potential(
        self, 
        adjacency: torch.Tensor, 
        love_magnitudes: torch.Tensor, 
        defects: torch.Tensor,
        indices: Optional[torch.Tensor] = None
    ):
        """
        V(x_i) = alpha * sum_j R_ij * ||Phi_j - Phi_i||^2 + beta * ||L_i||^2 + gamma * D_i
        
        Supports both full-field updates (N == num_samples) and local batch-subset
        updates when `indices` are provided (e.g., from SituationalBatchSampler).
        
        Args:
            adjacency: Sparse or dense adjacency R_ij [B, B] or [N, N]
            love_magnitudes: Magnitude of love tensors ||L_i||^2 [B] or [N]
            defects: Sparse defect signals D_i [B] or [N]
            indices: Optional global sample indices [B] to update in-place
        """
        # Adjacency term (Influence flow)
        influence = self.alpha * torch.sum(adjacency, dim=1) if adjacency.dim() >= 2 else self.alpha * adjacency
        love_vec = love_magnitudes.view(-1).to(self.V.device, dtype=self.V.dtype)
        def_vec = defects.view(-1).to(self.V.device, dtype=self.V.dtype)
        inf_vec = influence.view(-1).to(self.V.device, dtype=self.V.dtype)
        
        n_eff = min(inf_vec.shape[0], love_vec.shape[0], def_vec.shape[0])
        v_new = inf_vec[:n_eff] + self.beta * love_vec[:n_eff] + self.gamma * def_vec[:n_eff]
        
        if indices is not None:
            idx = indices.long().to(self.V.device).view(-1)[:n_eff]
            valid_mask = (idx >= 0) & (idx < self.V.shape[0])
            if valid_mask.any():
                valid_idx = idx[valid_mask]
                valid_v = v_new[valid_mask].detach()
                self.V[valid_idx] = valid_v
                self.ley_energies[valid_idx] = self.ley_energies[valid_idx] + valid_v
        elif v_new.shape[0] == self.V.shape[0]:
            self.V.copy_(v_new.detach())
            self.ley_energies.add_(v_new.detach())
        else:
            k = min(v_new.shape[0], self.V.shape[0])
            self.V[:k] = v_new[:k].detach()
            self.ley_energies[:k] = self.ley_energies[:k] + v_new[:k].detach()

    def detect_shear_planes(self, pressure: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Identifies MC failure planes where pressure gradients are non-smooth.
        These become 'corridors of rupture' or preferred ley lines.
        """
        if pressure.shape[0] < 2:
            return torch.zeros_like(pressure)
        grad = torch.gradient(pressure)[0]
        shear_magnitude = torch.norm(grad, dim=-1) if grad.dim() > 1 else torch.abs(grad)
        return (shear_magnitude > threshold).float()

    def get_preferred_flow(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Returns the resonance gradient (Ley Line direction) for given indices.
        
        In a discrete graph, this is approximated by the softmax over 
        neighbor potentials.
        """
        idx = indices.long().to(self.V.device)
        idx = torch.clamp(idx, 0, max(0, self.V.shape[0] - 1))
        return torch.softmax(self.V[idx] * 5.0, dim=0)

    def compute_local_neighborhood_signal(
        self,
        state: torch.Tensor,
        reference_state: Optional[torch.Tensor] = None,
        pressure: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Canonical bridge allowing local parameter neighborhoods (KAGH, CALM,
        _train_mimicry, ResonanceCavity) to exchange resonance potentials and
        Mohr-Coulomb shear-plane signals with LeyLineTracker without ad-hoc duplication.
        """
        with torch.no_grad():
            s = state.detach().float().reshape(-1)
            n = min(s.shape[0], self.V.shape[0])
            if n == 0:
                return {"ley_gain": 1.0, "shear_active": False, "max_resonance": 0.0, "preferred_flow": None}
            s_slice = s[:n].to(self.V.device)
            if reference_state is not None:
                ref = reference_state.detach().float().reshape(-1)[:n].to(self.V.device)
                if ref.shape[0] < n:
                    ref = torch.nn.functional.pad(ref, (0, n - ref.shape[0]))
                love_mag = (s_slice - ref).pow(2)
            else:
                love_mag = s_slice.pow(2)
            # Lightweight local 1D neighbor coupling (O(n) tridiagonal resonance)
            s_norm = s_slice / (s_slice.norm() + 1e-8)
            left = torch.roll(s_norm, shifts=1, dims=0)
            right = torch.roll(s_norm, shifts=-1, dims=0)
            local_adj_sum = torch.abs(s_norm * left) + torch.abs(s_norm * right)
            defects = torch.abs(s_slice - s_slice.mean())
            self.update_potential(
                adjacency=local_adj_sum,
                love_magnitudes=love_mag,
                defects=defects,
                indices=torch.arange(n, device=self.V.device),
            )
            p_vec = pressure.detach().float().reshape(-1)[:n].to(self.V.device) if pressure is not None and pressure.numel() >= 2 else self.V[:n]
            shear_mask = self.detect_shear_planes(p_vec, threshold=0.5)
            shear_active = bool(shear_mask.sum().item() > 0)
            flow = self.get_preferred_flow(torch.arange(n, device=self.V.device))
            # Bounded non-teleological modulation gain in [0.5, 1.5]
            max_res = float(self.V[:n].max().item())
            ley_gain = float(max(0.5, min(1.5, 1.0 + 0.25 * torch.tanh(torch.tensor(max_res)).item() * (-1.0 if shear_active else 1.0))))
            return {
                "ley_gain": ley_gain,
                "shear_active": shear_active,
                "shear_fraction": float(shear_mask.mean().item()) if shear_mask.numel() > 0 else 0.0,
                "max_resonance": max_res,
                "preferred_flow": flow,
            }

    def get_metrics(self) -> Dict[str, float]:
        return {
            'max_resonance': self.V.max().item(),
            'mean_ley_energy': self.ley_energies.mean().item(),
            'resonance_sparsity': (self.V == 0).float().mean().item()
        }

    def compute_secant_shear_wheel_transversality(
        self,
        states: torch.Tensor,
        pressure: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Computes Secant Plane slopes (Delta P / Delta S) and Mohr-Coulomb Shear Planes,
        resolving zero-chord secant singularities (Delta S -> 0, Delta P -> 0) via
        Carlstrom's Wheel Algebra Hub (0/0 = bot) and L'Hopital boundary scaling
        (`docs/How To Divide By Zero, For Real.txt` & `docs/Recursive Fractals and L'Hôpital.txt`).
        """
        from src.core.invariants import compute_wheel_algebra_division

        shear_mask = self.detect_shear_planes(pressure, threshold=threshold)
        s_flat = states.detach().float()
        if s_flat.dim() == 1:
            s_flat = s_flat.unsqueeze(0)
        p_flat = pressure.detach().float().view(-1)

        if s_flat.shape[0] >= 2 and p_flat.numel() >= 2:
            n_pairs = min(s_flat.shape[0], p_flat.numel())
            ds_chord = torch.norm(s_flat[1:n_pairs] - s_flat[: n_pairs - 1], dim=-1)
            dp_secant = p_flat[1:n_pairs] - p_flat[: n_pairs - 1]
        else:
            ds_chord = torch.norm(s_flat, dim=-1)
            dp_secant = p_flat[: ds_chord.numel()] if p_flat.numel() >= ds_chord.numel() else torch.zeros_like(ds_chord)

        wheel_secant = compute_wheel_algebra_division(dp_secant, ds_chord)
        secant_slopes = wheel_secant["regularized_quotient"]
        transversal_ratio = float((secant_slopes.abs() > 1e-5).float().mean().item()) if secant_slopes.numel() > 0 else 1.0

        return {
            "shear_plane_mask": shear_mask,
            "active_shear_plane_count": int(shear_mask.sum().item()),
            "secant_slope_norm": float(secant_slopes.norm().item()),
            "wheel_hub_0_over_0_count": wheel_secant["hub_bot_count"],
            "wheel_projective_infinity_count": wheel_secant["projective_infinity_count"],
            "secant_shear_transversality_ratio": round(transversal_ratio, 6),
            "wheel_identities_verified": (
                wheel_secant["wheel_identity_x_minus_x_eq_0x2"]
                and wheel_secant["wheel_identity_x_div_x_eq_1_plus_0xx"]
            ),
        }



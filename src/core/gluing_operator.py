"""
Symplectic Gluing Diffeomorphism.

Handles the transition between the orientable Gyroid manifold and the 
non-orientable Klein-bottle throat.
"""

import torch
import torch.nn as nn
from src.core.fgrt_primitives import GyroidManifold
from src.core.invariants import DIRAC_SPECTRUM_BETA_COH, compute_gaussian_mollifier_projection

class GluingOperator(nn.Module):
    """
    Operator for 'Symplectic Gluing' across the boundary manifold M.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.gyroid = GyroidManifold()
        # Strict geometric anti-symmetry (Anti-Palindromic Gluing)
        # Nullifies the Chern-Simons gasket penalty automatically
        reversal_matrix = torch.eye(dim)
        reversal_matrix[0, 0] = -1.0 
        self.register_buffer('reversal_matrix', reversal_matrix)
        self.beta_coh = DIRAC_SPECTRUM_BETA_COH
        self.last_mollifier_diagnostics = {}

    def apply_gaussian_mollifier_spike_protection(self, state: torch.Tensor, spike_sigma_threshold: float = 0.7) -> torch.Tensor:
        """
        Applies the narrow Gaussian Mollifier Projection and dynamic SO(n) rotation
        anchored by the Dirac spectrum constant beta_coh ~ 5.944122 (MATHEMATICAL_DETAILS.md 45.2,
        SYSTEM_ARCHITECTURE.md 9.5) when high-entropy delta-function epiphany spikes occur
        at the Gyroid-to-Klein boundary.
        """
        res = compute_gaussian_mollifier_projection(
            signal=state,
            beta_coh=self.beta_coh,
            spike_sigma_threshold=spike_sigma_threshold,
        )
        self.last_mollifier_diagnostics = {
            k: v for k, v in res.items() if k not in ("projected_state", "mollified_spikes", "gaussian_envelope")
        }
        return res["projected_state"]

    def chern_simons_constraint(self, connection: torch.Tensor) -> torch.Tensor:
        """
        Calculates the Chern-Simons gasket penalty for the connection A.
        S_CS = int tr(A ^ dA + 2/3 A ^ A ^ A)
        """
        # Simplified symbolic constraint
        # tr(A * rot(A)) or similar proxy
        # connection: (Batch, Dim, Dim)
        rot_a = torch.rot90(connection, k=1, dims=(-2, -1))
        cs_term = torch.sum(connection * rot_a)
        return cs_term

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Passes the state through the gluing map.
        state: (Batch, Dim)
        """
        # 1. Check Gyroid alignment
        g_violation = self.gyroid(state[..., :3])
        
        # 2. Apply Spacial Manifold Reversal
        # This doubles the representation by flipping orientation
        reversed_state = torch.matmul(state, self.reversal_matrix)
        
        # 3. Symplectic Gluing: Blend original and reversed state based on proximity to boundary
        # boundary is defined where g_violation is low (on the surface)
        weight = torch.exp(-torch.abs(g_violation)).unsqueeze(-1)
        
        glued_state = (1 - weight) * state + weight * reversed_state

        # 4. Dirac Effect / Gaussian Mollifier Projection for singular epiphany spikes
        # When max-to-RMS peak ratio exceeds 1.8 (delta-function spike), stabilize via
        # Gaussian mollifier projection and dynamic SO(n) rotation (beta_coh = 5.944122)
        mollified = self.apply_gaussian_mollifier_spike_protection(glued_state)
        with torch.no_grad():
            rms_val = torch.sqrt(torch.mean(glued_state ** 2, dim=-1, keepdim=True) + 1e-8)
            peak_ratio = (glued_state.abs().amax(dim=-1, keepdim=True) / rms_val).max().item()
        if peak_ratio > 1.8:
            glued_state = 0.5 * glued_state + 0.5 * mollified

        return glued_state

from typing import Tuple, Optional, Dict, Any

class LazarusSoftmax(nn.Module):
    """
    Replaces the standard output softmax. 
    Every microsecond a state settles (softmax), it tracks the Phase Alignment Shift
    (Delta PAS_h) alongside CODES v40 phase-lock / drift / kappa regime boundaries.
    """
    def __init__(
        self,
        dim: int = -1,
        pas_lock: float = 3.0 / 11.0,
        temperature: float = 1.0,
        theta_l: float = 0.85,
        zeta_drift: float = 0.05,
        kappa_threshold: float = 0.35,
    ):
        super().__init__()
        self.dim = dim
        self.softmax = nn.Softmax(dim=dim)
        # PAS_LOCK tied directly to the (11, 3) resonant Tori constraint
        self.pas_lock = pas_lock
        self.temperature = max(1e-4, float(temperature))
        self.theta_l = float(theta_l)
        self.zeta_drift = float(zeta_drift)
        self.kappa_threshold = float(kappa_threshold)

    @staticmethod
    def compute_live_pas_and_drift(
        state: torch.Tensor,
        prev_pas_h: Optional[float] = None,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float]:
        """
        Compute live multiharmonic PAS_h, previous_pas_h fallback, and PAS_zeta drift
        directly from tensor phase harmonics (never falling back to (0.0, 0.0)).
        """
        from src.core.invariants import PhaseAlignmentInvariant, compute_wheel_algebra_division
        from src.core.honest_jitter import harvest_honest_jitter

        flat = state.detach().float().flatten()
        if flat.numel() >= 2:
            phases = torch.angle(torch.fft.rfft(flat))
            raw_pas_h = float(PhaseAlignmentInvariant()(phases).mean().item())
        elif flat.numel() == 1:
            n_val = float(torch.abs(flat[0]).item())
            raw_pas_h = float(n_val / (n_val + 0.1))
        else:
            raw_pas_h = 0.5
        cur_pas_h = max(0.0, min(1.0, raw_pas_h))
        ref_prev_pas = cur_pas_h if prev_pas_h is None else max(0.0, min(1.0, float(prev_pas_h)))

        if prev_state is not None and isinstance(prev_state, torch.Tensor) and prev_state.numel() > 0:
            p_flat = prev_state.detach().float().flatten()
            m = min(flat.numel(), p_flat.numel())
            num_delta = torch.norm(flat[:m] - p_flat[:m])
            den_prev = torch.norm(p_flat[:m])
            if float(den_prev.item()) <= 1e-8:
                wheel_q = compute_wheel_algebra_division(num_delta, den_prev)
                rel_delta = float(wheel_q["regularized_quotient"].flatten()[0].item())
            else:
                rel_delta = float((num_delta / den_prev).item())
            pas_delta = abs(cur_pas_h - ref_prev_pas)
            pas_zeta = float(max(1e-6, 0.5 * rel_delta + 0.5 * pas_delta))
        else:
            pas_delta = abs(cur_pas_h - ref_prev_pas)
            jitter_floor = float(torch.abs(harvest_honest_jitter((1,), scaled=False)).item())
            pas_zeta = float(max(1e-4, 0.5 * pas_delta + 0.01 * jitter_floor))

        return cur_pas_h, ref_prev_pas, pas_zeta

    @classmethod
    def resolve_emission_regime(
        cls,
        current_pas_h: float,
        previous_pas_h: float,
        pas_zeta: Optional[float] = None,
        kappa_curv: float = 0.0,
        glyphlock: bool = True,
        theta_l: float = 0.85,
        zeta_drift: float = 0.05,
        kappa_threshold: float = 0.35,
        pas_lock: float = 3.0 / 11.0,
    ) -> Dict[str, Any]:
        """
        Arbitrates between deterministic CODES v40 Lawful Emission and stochastic
        honest_multinomial exploration using PAS_h, PAS_zeta, GLYPHLOCK, and kappa.
        High non-commutative curvature (kappa > kappa_threshold) keeps creative solitons
        in stochastic Lazarus exploration rather than snapping prematurely.
        """
        delta_pas = abs(float(current_pas_h) - float(previous_pas_h))
        eff_zeta = delta_pas if pas_zeta is None else float(pas_zeta)
        lazarus_transition = (delta_pas > 0.3) and (float(current_pas_h) >= pas_lock)
        codes_lawful = bool(
            float(current_pas_h) >= theta_l
            and eff_zeta <= zeta_drift
            and bool(glyphlock)
            and float(kappa_curv) <= kappa_threshold
            and not lazarus_transition
        )
        recommended_mode = "codes_v40" if codes_lawful else "nucleus"
        return {
            "codes_v40_lawful": codes_lawful,
            "lazarus_transition": lazarus_transition,
            "delta_pas": delta_pas,
            "pas_h": float(current_pas_h),
            "pas_zeta": eff_zeta,
            "kappa_curv": float(kappa_curv),
            "recommended_mode": recommended_mode,
        }

    def forward(
        self,
        logits: torch.Tensor,
        current_pas_h: float,
        previous_pas_h: float,
        temperature: Optional[float] = None,
    ) -> Tuple[torch.Tensor, bool]:
        eff_temp = self.temperature if temperature is None else max(1e-4, float(temperature))
        scaled_logits = logits / eff_temp if eff_temp != 1.0 else logits
        probs = self.softmax(scaled_logits)
        
        # Delta PAS_h (Phase Alignment Shift / Drift)
        delta_pas = abs(float(current_pas_h) - float(previous_pas_h))
        
        # A Lazarus Transition is a "launch out of grief": experiencing a huge structural
        # phase shift but stabilizing with coherent phase alignment intact.
        lazarus_transition = (delta_pas > 0.3) and (float(current_pas_h) >= self.pas_lock)
                
        return probs, lazarus_transition

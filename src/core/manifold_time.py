"""
Manifold Time Dynamics: The Asymptotic Manifold Interplay.

Implements the "Breathing Time" logic where the coordinate time step (dt)
is modulated by the "Seriousness" (Pressure) of the manifold state.

Equation:
-int Seriousness * dt + int Play * dt

Thermodynamic Mapping:
dt acts as Inverse Temperature (beta). 
Free Energy F_topo = - (1/beta) * log(Z)
High Pressure -> Small dt -> High Beta (Freezing structure)
Low Pressure -> Large dt -> Low Beta (Playful flux)
"""

import torch
import torch.nn as nn
from enum import Enum
from typing import Dict, Optional, Tuple
import math
from src.core.invariants import PrimeResonanceLadder


class RegimePhase(Enum):
    """Dual-clock / Breathing-Time operational regime phases."""
    SERIOUSNESS = "seriousness"
    PLAY = "play"
    SILENCE = "silence"
    BREATHING = "breathing"


class ManifoldClock(nn.Module):
    """
    Dynamically scales coordinate time (t) relative to proper time (tau)
    based on structural pressure feedback.
    
    This is the "Watts Move": take the universe seriously enough to dance (fine steps),
    not seriously enough to freeze (infinite steps).
    """
    
    def __init__(
        self,
        dt_base: float = 1.0,
        dt_min: float = 0.001,
        dt_max: float = 2.0,
        lambda_seriousness: float = 2.0,
        lambda_play: float = 0.5,
        device: str = None
    ):
        """
        Args:
            dt_base: Default time step
            dt_min: Minimum allowable dt (prevent freezing)
            dt_max: Maximum allowable dt (prevent instability)
            lambda_seriousness: Sensitivity to pressure (high = faster shrinkage)
            lambda_play: Sensitivity to smoothness (high = faster expansion)
        """
        super().__init__()
        self.dt_base = dt_base
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.lambda_seriousness = lambda_seriousness
        self.lambda_play = lambda_play
        self.device = device
        
        # Internal state
        self.register_buffer('coordinate_time', torch.tensor(0.0, device=device))
        self.register_buffer('proper_time', torch.tensor(0.0, device=device))
        self.register_buffer('current_dt', torch.tensor(dt_base, device=device))
        self.register_buffer('accumulated_seriousness', torch.tensor(0.0, device=device))
        self.register_buffer('accumulated_play', torch.tensor(0.0, device=device))

    def tick(self, pressure: torch.Tensor) -> float:
        """
        Update clock based on observed pressure.
        
        Args:
            pressure: Scalar pressure from the manifold (e.g., Gyroid Pressure)
            
        Returns:
            dt: The calculated time step for the next iteration.
        """
        p = pressure.detach()
        
        # 1. Calculate Seriousness vs Play
        # Seriousness is high when pressure is high.
        # Play is high when pressure is low (smoothness).
        seriousness = torch.tanh(self.lambda_seriousness * p)
        play = torch.exp(-self.lambda_play * p)
        
        # 2. Update dt
        # dt = dt_base * (Play / (1 + Seriousness))
        # We clamp to ensure we stay within physical limits.
        new_dt = self.dt_base * (play / (1.0 + seriousness))
        new_dt = torch.clamp(new_dt, self.dt_min, self.dt_max)
        
        # 3. Step time
        self.current_dt.copy_(new_dt)
        self.coordinate_time += new_dt
        self.proper_time += 1.0  # Constant increment in proper time
        
        # 4. History tracking
        self.accumulated_seriousness += seriousness * new_dt
        self.accumulated_play += play * new_dt
        
        return new_dt.item()

    @property
    def dt_ratio(self) -> float:
        """The ratio of current dt to base dt."""
        return self.current_dt.item() / self.dt_base

    def get_state(self) -> Dict[str, float]:
        """Return human-readable time state."""
        return {
            't': self.coordinate_time.item(),
            'tau': self.proper_time.item(),
            'dt': self.current_dt.item(),
            'dt_ratio': self.dt_ratio,
            'dilation': (self.proper_time / self.coordinate_time).item() if self.coordinate_time > 0 else 1.0,
            'total_seriousness': self.accumulated_seriousness.item(),
            'total_play': self.accumulated_play.item()
        }

    def reset(self):
        """Reset the clock."""
        self.coordinate_time.zero_()
        self.proper_time.zero_()
        self.current_dt.fill_(self.dt_base)
        self.accumulated_seriousness.zero_()
        self.accumulated_play.zero_()

class TwoCopsSchedule(nn.Module):
    """
    Temporal Decoupling (The Two Cops).
    
    System 1 (Fast Cop): High-frequency, heuristic intuition (MPM-style).
    System 2 (Slow Cop): Low-frequency, exact constraint checking (FEM-style).
    
    They communicate via a 'Shared Bulletin Board' (EMA of force/state).
    """
    def __init__(self, macro_steps: int = 10, use_tempolock: bool = True, device: str = None, alpha: float = 0.15):
        super().__init__()
        self.macro_steps = macro_steps # Fallback step sync
        self.use_tempolock = use_tempolock
        self.alpha = alpha
        self.clock = ManifoldClock(device=device)
        
        self.register_buffer('step_counter', torch.tensor(0, dtype=torch.long, device=device))
        self.register_buffer('steps_since_sync', torch.tensor(0, dtype=torch.long, device=device))
        self.register_buffer('bulletin_board', torch.zeros(1, device=device)) # Force agreement summary
        
        if self.use_tempolock:
            # Acquire prime resonance anchors for emission gating
            self.resonance_ladder = PrimeResonanceLadder(num_resonators=20)
            # We extract primes and map them as legal sync frequencies
            self.register_buffer('prime_frequencies', self.resonance_ladder.primes)

    def step(self, pressure: torch.Tensor, curvature: float = 0.0) -> Tuple[float, bool]:
        """
        Calculates dt and determines if a System 2 (Macro) sync is required.
        
        TEMPOLOCK Prime Gate Calibration:
        System 2 (Slow Cop) is atemporal and must ONLY trigger if:
          1. The discrete step_counter shares a lattice divisor with the active
             prime resonance frequency (gcd(step_counter, active_prime) > 1), OR
          2. Non-commutativity curvature hits the Red Zone (kappa > 0.35).
        This prevents System 2 from over-firing and prematurely crushing
        System 1's hyper-rings before they mathematically close.
        
        Returns:
            dt: Current time step.
            should_sync: True if Slow Cop (System 2) must run.
        """
        dt = self.clock.tick(pressure)
        self.step_counter += 1
        self.steps_since_sync += 1
        step_val = int(self.step_counter.item())
        since_sync = int(self.steps_since_sync.item())
        is_red_zone = float(curvature) > 0.35
        
        if self.use_tempolock:
            prime_idx = int((step_val // max(1, self.macro_steps)) % len(self.prime_frequencies))
            active_prime = int(self.prime_frequencies[prime_idx].item())
            # Avoid prime=2 when macro_steps > 2 so System 2 does not micromanage every even step
            if active_prime == 2 and len(self.prime_frequencies) > 1 and self.macro_steps > 2:
                active_prime = int(self.prime_frequencies[1].item())
            shares_prime_divisor = (math.gcd(step_val, active_prime) > 1) and (step_val % active_prime == 0)
            max_starve_gap = max(self.macro_steps, min(active_prime, 2 * self.macro_steps))
            should_sync = bool(shares_prime_divisor or is_red_zone or (since_sync >= max_starve_gap))
        else:
            should_sync = bool((step_val % max(1, self.macro_steps) == 0) or is_red_zone)

        if should_sync:
            self.steps_since_sync.zero_()
            
        return dt, should_sync

    def update_board(self, system_2_forces: torch.Tensor, alpha: Optional[float] = None):
        """
        Update the shared bulletin board with exact constraints.
        Uses tuned EMA (default alpha=0.15 with shock damping) to grant System 1
        relational persistence before physical constraints overwrite the state.
        """
        base_alpha = float(alpha if alpha is not None else self.alpha)
        force_mean = system_2_forces.detach().mean()
        shock_mag = float(torch.abs(force_mean).item())
        eff_alpha = base_alpha / (1.0 + 0.25 * shock_mag)
        self.bulletin_board.copy_((1.0 - eff_alpha) * self.bulletin_board + eff_alpha * force_mean)

    def compute_rmgrit_schedule_and_anderson_acceleration(
        self,
        state_history: list,
        residual_history: list,
        total_micro_steps: int = 5,
        gamma: float = 0.2,
        window_w: int = 3,
        request_layers: Optional[list] = None,
    ) -> Dict[str, object]:
        """
        Parallel-in-Iteration Restarted MGRIT + Anderson Acceleration AA(w) + Bevy Runahead
        (Araujo et al., docs/2611.03621v1.pdf; Yu et al., docs/2611.04794v1.pdf):
          1. Truncates sequential micro-step trajectory N_t to N_bar_t = ceil(gamma * N_t)
             for 1 / sqrt(gamma) parallel-in-time speedup and groups lowest active layer l_min
             for Bevy runahead prefetching.
          2. Applies Anderson Acceleration AA(w) over the rolling micro-step history
             (x_{k-m}, ..., x_k) and residuals r_j = G(x_j) - x_j by solving the regularized
             least-squares problem min_theta ||r_k - Delta_R * theta||_2^2 + reg * ||theta||_2^2.
        """
        from src.core.invariants import compute_rmgrit_bevy_runahead_schedule

        sched = compute_rmgrit_bevy_runahead_schedule(
            total_steps_nt=total_micro_steps,
            truncation_gamma=gamma,
            request_layers=request_layers or [0, 1, 2],
        )

        if len(state_history) < 2 or len(residual_history) < 2:
            latest_state = state_history[-1] if len(state_history) > 0 else None
            return {
                "accelerated_state": latest_state,
                "anderson_applied": False,
                "anderson_window_used": 0,
                "residual_reduction_ratio": 1.0,
                "rmgrit_schedule": sched,
            }

        m = min(int(window_w), len(state_history) - 1, len(residual_history) - 1)
        x_k = state_history[-1]
        r_k = residual_history[-1]
        orig_shape = x_k.shape
        x_flat = x_k.detach().float().reshape(-1)
        r_flat = r_k.detach().float().reshape(-1)

        dx_cols = []
        dr_cols = []
        for idx in range(1, m + 1):
            dx_i = state_history[-idx].detach().float().reshape(-1) - state_history[-idx - 1].detach().float().reshape(-1)
            dr_i = residual_history[-idx].detach().float().reshape(-1) - residual_history[-idx - 1].detach().float().reshape(-1)
            dx_cols.append(dx_i)
            dr_cols.append(dr_i)

        delta_x = torch.stack(dx_cols, dim=-1)  # [D, m]
        delta_r = torch.stack(dr_cols, dim=-1)  # [D, m]

        gram = torch.matmul(delta_r.T, delta_r)
        reg_eye = 1e-4 * torch.eye(m, dtype=gram.dtype, device=gram.device)
        rhs = torch.matmul(delta_r.T, r_flat.unsqueeze(-1))
        try:
            theta = torch.linalg.solve(gram + reg_eye, rhs).squeeze(-1)
        except Exception:
            theta = torch.matmul(torch.linalg.pinv(gram + reg_eye), rhs).squeeze(-1)

        theta = torch.clamp(theta, min=-2.0, max=2.0)
        beta_mix = 0.5
        correction = beta_mix * r_flat - torch.matmul(delta_x + beta_mix * delta_r, theta.unsqueeze(-1)).squeeze(-1)
        x_aa_flat = x_flat + 0.35 * correction
        x_aa = x_aa_flat.reshape(orig_shape).to(x_k.dtype)

        if x_k.requires_grad:
            x_aa = x_k + (x_aa - x_k.detach())

        r_norm_before = float(torch.norm(r_flat).item()) + 1e-8
        r_proj_after = float(torch.norm(r_flat - torch.matmul(delta_r, theta.unsqueeze(-1)).squeeze(-1)).item())
        reduction_ratio = min(1.0, r_proj_after / r_norm_before)

        return {
            "accelerated_state": x_aa,
            "anderson_applied": True,
            "anderson_window_used": m,
            "residual_reduction_ratio": float(reduction_ratio),
            "rmgrit_schedule": sched,
        }

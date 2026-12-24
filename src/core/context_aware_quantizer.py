"""
Context-Aware Quantizer (CAQ).

Implements per-axis, context-sensitive quantization step sizes on top of
MetaPolytopeMatrioshka, realising the core quantized evolution equation:

    x_{t+1} = Q_{Z_t}(F(Q_{Z_t}(x_t)))

from ai project report_2-2-2026.txt 3 "Matrioshka Quantized Windows".

Design: 
    - delta_log: [max_depth+1, dim] learnable log-space per-axis step sizes.
      Depth 0 is the outermost shell (coarse), depth max_depth is the innermost (fine).
    - PAS anisotropy: Phase Alignment Scores from CALM modulate per-axis steps.
      High-coherence axes get finer quantization; low-coherence stays coarse.
    - Carries (alpha, level) state between calls so the quantizer "knows" which
      Matrioshka shell it is currently inhabiting.
    - Emits BoundaryState on shell crossing (level change) for downstream veto logic.

References:
    - ai project report_2-2-2026.txt 3 (CAQ, Asymptotic Windowing)
    - VETO_SUBSPACE_ARCHITECTURE.md 5 (BoundaryState)
    - ADVANCED_MATHEMATICAL_EXTENSIONS.md 1 (Meta-Polytope Matrioshka)
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, Any

from src.core.meta_polytope_matrioshka import MetaPolytopeMatrioshka, BoundaryState
from src.core.false_negative_subsystem import get_mischief_dependent_shell_depth


class ContextAwareQuantizer(nn.Module):
    """
    Context-Aware Quantizer with per-axis, depth-adaptive step sizes.

    The quantization step applied to axis j at shell depth  is:

        _{j} = exp(delta_log[, j]) * base_step / 2^

    PAS anisotropy further modulates :

        _{j} = _{j} / (1 + pas_anisotropy * PAS_j)

    where PAS_j  [0,1] is the phase-alignment score on axis j.
    High PAS  smaller step (finer resolution on coherent directions).
    Low PAS   larger step (coarse quantization on incoherent directions).
    """

    def __init__(
        self,
        dim: int,
        max_depth: int = 5,
        base_step: float = 0.1,
        pas_anisotropy: float = 2.0,
    ):
        """
        Args:
            dim:            State vector dimensionality.
            max_depth:      Number of Matrioshka shells.
            base_step:      Outermost shell base step size (before log warp).
            pas_anisotropy: Scaling factor for PAS-based anisotropy.
        """
        super().__init__()
        self.dim = dim
        self.max_depth = max_depth
        self.base_step = base_step
        self.pas_anisotropy = pas_anisotropy

        # Per-axis, per-depth step parameters (log-space  always positive)
        # Shape: [max_depth+5, dim]. Initialised to zero  step = base_step / 2^.
        # Pre-allocated to max_depth + 4 + 1 to support dynamic depth scaling without
        # replacing the nn.Parameter and resetting optimizer state.
        self.delta_log = nn.Parameter(torch.zeros(max_depth + 5, dim))

        # Underlying Matrioshka quantizer (handles CRT shell switching)
        self.matrioshka = MetaPolytopeMatrioshka(max_depth=max_depth, base_dim=dim)

        # Persistent shell state: carried between forward() calls.
        # Registered as plain Python ints (not buffers)  they're control flow,
        # not model weights, so they don't need gradient tracking.
        self._alpha: int = 0
        self._level: int = 0

        # Diagnostics cache
        self._last_diag: Dict = {
            "level": 0,
            "alpha": 0,
            "step_mean": base_step,
            "step_min": base_step,
            "step_max": base_step,
            "shell_crossed": False,
            "quant_error_rms": 0.0,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_step_sizes(
        self,
        pas_scores: Optional[torch.Tensor],
        trust_scores: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Compute the effective per-axis step tensor  for the current level.

        Returns:
            step: [1, dim] positive step sizes for element-wise quantisation.
        """
        lvl = min(self._level, self.max_depth)

        # Base step shrinks geometrically with depth
        depth_scale = self.base_step / (2.0 ** lvl)

        # Learnable log-warp for this depth level
        delta = torch.exp(self.delta_log[lvl]) * depth_scale  # [dim]

        # PAS anisotropy: finer resolution on coherent axes
        if pas_scores is not None:
            # pas_scores: [dim] scores in [0, 1]
            pas = pas_scores.to(device).view(-1)[: self.dim]
            if pas.shape[0] < self.dim:
                # Pad with zeros (unknown coherence  no anisotropy correction)
                pad = torch.zeros(self.dim - pas.shape[0], device=device)
                pas = torch.cat([pas, pad])
            # Shrink step proportional to coherence
            aniso = 1.0 + self.pas_anisotropy * pas
            delta = delta / aniso

        # Trust anisotropy: highly trusted (fossilized) axes get much finer granularity
        if trust_scores is not None:
            trust = trust_scores.to(device).view(-1)[: self.dim]
            if trust.shape[0] < self.dim:
                pad = torch.zeros(self.dim - trust.shape[0], device=device)
                trust = torch.cat([trust, pad])
            
            # Trust acts as a multiplier on precision: 0 trust -> 1x precision, 1 trust -> 4x precision
            # This implements the $\Delta_{min}$ for fossilized axes and $\Delta_{max}$ for volatile ones.
            trust_multiplier = 1.0 + 3.0 * trust
            delta = delta / trust_multiplier

        return delta.unsqueeze(0)  # [1, dim]

    # ------------------------------------------------------------------
    # Main quantisation pass
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _quantize(
        self, x: torch.Tensor, step: torch.Tensor
    ) -> torch.Tensor:
        """Round x to the nearest multiple of step (per-axis)."""
        # Avoid division by near-zero
        safe_step = step.clamp(min=1e-6)
        
        from src.core.primitive_ops import stochastic_round
        # Stochastic rounding on the normalized value
        return stochastic_round(x / safe_step, 1.0) * safe_step

    @torch.no_grad()
    def quantize_ternary_gsq_rco(
        self,
        w: torch.Tensor,
        group_size: int = 32,
        sensitivity_scores: Optional[torch.Tensor] = None,
        rco_high_precision_frac: float = 0.2,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        GSQ-RCO + PrismML 1.58-bit Ternary Quantization:
        1. Group-wise Scale Quantization (GSQ): partitions w into groups of
           `group_size`, computes AbsMean scale alpha_g = mean(|w_g|), and
           quantizes low-sensitivity groups to {-1, 0, +1} * alpha_g.
        2. Rate-Constrained Optimization (RCO): allocates higher-precision
           continuous/4-bit representation to the top `rco_high_precision_frac`
           sensitivity groups (or PAS-critical groups) while compressing the
           rest to 1.58-bit ternary.
        """
        orig_shape = w.shape
        w_flat = w.detach().float().reshape(-1)
        n = w_flat.numel()
        gs = max(1, int(group_size))
        pad = (gs - (n % gs)) % gs
        if pad > 0:
            w_flat = torch.nn.functional.pad(w_flat, (0, pad))
        groups = w_flat.view(-1, gs)  # [G, gs]
        G = groups.shape[0]

        if sensitivity_scores is not None:
            sens = sensitivity_scores.detach().float().reshape(-1)
            if sens.numel() >= G:
                group_sens = sens[:G]
            else:
                group_sens = torch.nn.functional.pad(sens, (0, G - sens.numel()), value=float(sens.mean().item()) if sens.numel() > 0 else 1.0)
        else:
            group_sens = groups.var(dim=-1, unbiased=False)

        k_high = max(0, min(G, int(round(float(rco_high_precision_frac) * G))))
        high_mask = torch.zeros(G, dtype=torch.bool, device=w.device)
        if k_high > 0:
            _, top_idx = torch.topk(group_sens, k=k_high)
            high_mask[top_idx] = True

        alpha = groups.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        ternary_codes = torch.clamp(torch.round(groups / alpha), -1.0, 1.0)
        q_ternary = ternary_codes * alpha

        out_groups = torch.where(high_mask.unsqueeze(-1), groups, q_ternary)
        out = out_groups.reshape(-1)[:n].view(orig_shape).to(dtype=w.dtype)
        avg_bits = (k_high * 16.0 + (G - k_high) * 1.58) / float(max(1, G))
        return out, {
            "num_groups": int(G),
            "ternary_groups": int(G - k_high),
            "high_precision_groups": int(k_high),
            "effective_bits_per_weight": round(avg_bits, 3),
        }

    @torch.no_grad()
    def macaq_hadamard_flip_refine(
        self,
        w: torch.Tensor,
        x_calib: Optional[torch.Tensor] = None,
        block_size: int = 16,
        max_flips: int = 4,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        MACaQ (Huawei CSL) Block-Hadamard Rotation + Hessian-Aware Flip-Refinement:
        1. Applies an orthogonal block-Hadamard transform (power-of-2 Sylvester
           matrix) to spread activation/weight outliers before ternary quantization.
        2. Runs greedy coordinate-descent Flip-Refinement in the rotated domain
           to minimize ||W x - W_hat x||_2^2 when calibration activations `x_calib`
           are provided.
        """
        orig_shape = w.shape
        w_flat = w.detach().float().reshape(-1)
        n = w_flat.numel()
        # Ensure power-of-2 block size
        bs = 1
        while bs * 2 <= max(2, int(block_size)):
            bs *= 2

        # Build Sylvester Hadamard matrix H_bs / sqrt(bs)
        H = torch.tensor([[1.0]], dtype=torch.float32, device=w.device)
        while H.shape[0] < bs:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / (float(bs) ** 0.5)

        pad = (bs - (n % bs)) % bs
        w_pad = torch.nn.functional.pad(w_flat, (0, pad)) if pad > 0 else w_flat
        w_blk = w_pad.view(-1, bs)
        w_rot = w_blk @ H  # Orthogonal block-Hadamard rotation

        alpha = w_rot.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        codes = torch.clamp(torch.round(w_rot / alpha), -1.0, 1.0)
        q_rot = codes * alpha

        flips_applied = 0
        if x_calib is not None and x_calib.numel() > 0:
            x_flat = x_calib.detach().float().reshape(-1).to(w.device)
            if x_flat.numel() < w_pad.numel():
                x_pad = torch.nn.functional.pad(x_flat, (0, w_pad.numel() - x_flat.numel()))
            else:
                x_pad = x_flat[:w_pad.numel()]
            x_rot = x_pad.view(-1, bs) @ H
            # Greedy flip-refinement on top-error coordinates
            for _ in range(max(0, int(max_flips))):
                err = (w_rot - q_rot) * x_rot
                # Find single (row, col) with largest residual energy
                flat_idx = int(torch.argmax(err.abs()).item())
                r_idx, c_idx = flat_idx // bs, flat_idx % bs
                cur_code = float(codes[r_idx, c_idx].item())
                best_code = cur_code
                best_loss = float(((w_rot[r_idx] - q_rot[r_idx]) * x_rot[r_idx]).pow(2).sum().item())
                for cand in (-1.0, 0.0, 1.0):
                    if cand == cur_code:
                        continue
                    q_try = q_rot[r_idx].clone()
                    q_try[c_idx] = cand * float(alpha[r_idx, 0].item())
                    loss_try = float(((w_rot[r_idx] - q_try) * x_rot[r_idx]).pow(2).sum().item())
                    if loss_try + 1e-9 < best_loss:
                        best_loss = loss_try
                        best_code = cand
                if best_code != cur_code:
                    codes[r_idx, c_idx] = best_code
                    q_rot[r_idx, c_idx] = best_code * float(alpha[r_idx, 0].item())
                    flips_applied += 1
                else:
                    break

        w_rec = (q_rot @ H.T).reshape(-1)[:n].view(orig_shape).to(dtype=w.dtype)
        return w_rec, {
            "block_size": int(bs),
            "flips_applied": int(flips_applied),
        }

    def forward(
        self,
        x: torch.Tensor,
        pas_scores: Optional[torch.Tensor] = None,
        trust_scores: Optional[torch.Tensor] = None,
        mischief_entropy: float = 0.0,
        voynich_token: Optional[Any] = None
    ) -> Tuple[torch.Tensor, Optional[BoundaryState]]:
        """
        Apply context-aware quantization.
        
        Args:
            x:            [batch, dim] state vector.
            pas_scores:   Optional [dim] per-axis Phase Alignment Scores in [0,1].
            trust_scores: Optional [dim] per-axis temporal trust scores in [0,1].
            mischief_entropy: float mischief-dependent entropy bias. Dynamically scales the maximum shell depth for entropic states.
            voynich_token: Optional VoynichExemptionToken for opaque signatures. Passed down to the Matrioshka subsystem to soften boundaries.
        """
        device = x.device
        prev_level = self._level
        
        # Adaptive Quantization (Mischief-Dependent)
        # Dynamically scale the max depth if we are in an entropic/mischief state
        dynamic_max_depth = get_mischief_dependent_shell_depth(mischief_entropy, base_depth=self.max_depth, max_depth=self.max_depth + 4)
        
        # Note: self.delta_log is pre-allocated up to self.max_depth + 4 to avoid
        # mid-forward nn.Parameter reassignment which would break optimizer momentum.
        if dynamic_max_depth >= self.delta_log.size(0):
            # Fallback to the maximum available depth if mischief scale exceeds our pre-allocation
            dynamic_max_depth = self.delta_log.size(0) - 1

        # 1. Compute per-axis step sizes
        step = self._compute_step_sizes(pas_scores, trust_scores, device)  # [1, dim]

        # 2. Quantise with per-axis steps
        q = self._quantize(x, step)  # [batch, dim]

        # 3. Hand off to MetaPolytopeMatrioshka for CRT-level shell transition.
        #    MetaPolytopeMatrioshka acts purely as a state machine for shell transition logic here.
        #    It returns (quantized, new_alpha, new_level), but we have already done the
        #    per-axis anisotropic quantization step. We pass q (already quantised) and 
        #    discard its quantisation result.
        with torch.no_grad():
            result = self.matrioshka(
                q, alpha=self._alpha, start_level=self._level,
                voynich_token=voynich_token
            )
            if isinstance(result, tuple):
                _, self._alpha, self._level = result
            else:
                self._alpha = result.alpha
                self._level = result.level

        # 4. Detect shell crossing  emit BoundaryState
        boundary: Optional[BoundaryState] = None
        if self._level != prev_level:
            # Compute dominant error axis proxy: direction of the quantisation error
            error = x - q  # [batch, dim]
            direction = error.mean(dim=0)  # [dim]
            d_norm = direction / (torch.norm(direction) + 1e-8)
            # Basis vector in the dimension of maximal error
            dominant_error_axis = torch.zeros_like(d_norm)
            dominant_error_axis[torch.argmax(torch.abs(d_norm))] = 1.0
            boundary = BoundaryState.from_crossing(
                state_direction=d_norm,
                facet_normal=dominant_error_axis,
                alpha=self._alpha,
                level=self._level,
                max_level=dynamic_max_depth,
            )

        # 5. Update diagnostics
        self._last_diag = {
            "level": self._level,
            "alpha": self._alpha,
            "step_mean": step.mean().item(),
            "step_min": step.min().item(),
            "step_max": step.max().item(),
            "shell_crossed": boundary is not None,
            "quant_error_rms": (x - q).pow(2).mean().sqrt().item(),
        }

        return q, boundary

    def step_outward(self) -> int:
        """Pops outward to a coarser Matrioshka shell (level -> level - 1) on contradiction or NaN."""
        self._level = max(0, self._level - 1)
        return self._level

    def reset_shell_state(self) -> None:
        """Reset to outermost shell. Call at session start or after critical veto."""
        self._alpha = 0
        self._level = 0

    def audit_novikov_double_descent(
        self,
        step_t: int = 1,
        active_cells_k: Optional[int] = None,
        total_budget_c: float = 2.0
    ) -> Dict[str, Any]:
        """
        Audits quantization cell partition count K against Novikov's double-descent
        error peak K*(t) = t + 1 (Novikov, docs/2611.05224v1.pdf).
        """
        from src.core.invariants import compute_novikov_optimal_training_allocation
        lvl = min(self._level, self.max_depth)
        k_cells = max(2, int(active_cells_k) if active_cells_k is not None else int(2 ** (lvl + 1)))
        env_probs = [1.0 / float(k_cells)] * k_cells
        novikov_diag = compute_novikov_optimal_training_allocation(
            env_probs=env_probs,
            budget_d=max(1.1, float(total_budget_c)),
            current_step_t=max(1, int(step_t))
        )
        peak_k = novikov_diag["double_descent_peak_k_star"]
        is_at_peak = (k_cells == peak_k)
        novikov_diag["active_quantization_cells_k"] = k_cells
        novikov_diag["is_at_double_descent_peak"] = bool(is_at_peak)
        novikov_diag["recommended_safe_cells_k"] = (k_cells + 1) if is_at_peak else k_cells
        return novikov_diag

    def get_diagnostics(self) -> Dict:
        """Return diagnostics from the most recent forward() call."""
        return dict(self._last_diag)

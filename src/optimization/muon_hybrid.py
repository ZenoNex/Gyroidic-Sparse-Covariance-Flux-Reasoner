"""
Muon (Momentum Orthogonalized by Newton-Schulz) & Ricci Flow Hybrid Optimization.

Implements matrix-aware optimization that respects the structural geometry of 2D weight
matrices via quintic Newton-Schulz polar decomposition, equalizing singular values to 1.0.
Hybridizes with Ricci Flow (Chern-Simons gasket tension) for non-commutative topological
chiral dynamics and 1D parameter stabilization.

References:
- Keller Jordan et al. (Muon Optimizer: Zeropower via Newton-Schulz quintic iteration)
- Parallax Architecture: Non-standard attention & higher effective rank representations
- Chern-Simons Gasket & Split-Beam Interfactorization (Non-teleological invariant optimization)
"""

import math
from typing import Dict, List, Optional, Tuple, Union, Iterable, Any
import torch
import torch.nn as nn
from torch.optim import Optimizer

from src.core.invariants import PHI, PHI_RECIPROCAL, compute_wheel_algebra_division
from src.core.hardware_monitor import (
    has_headroom,
    has_compute_affordance,
    ComputeAffordanceType,
    enforce_500ms_restless_thermal_guard,
)
from src.optimization.ricci_flow_optimizer import SplitBeamInterfactorization, RicciFlowOptimizer


def _apply_boundary_sentinel(x: torch.Tensor) -> torch.Tensor:
    """
    MATHEMATICAL_DETAILS.md Section 48 + Wheel Algebra:
    Intercepts NaN/Inf singularities via Hyperspherical Inversion x -> x / (||x||^2 + eps)
    or Wheel Hub zero fallback so singular updates invert geometry rather than collapsing.
    """
    if x.numel() == 0:
        return x
    if torch.isfinite(x).all():
        return x
    finite_mask = torch.isfinite(x)
    x_safe = torch.where(finite_mask, x, torch.zeros_like(x))
    sq_norm = torch.sum(x_safe * x_safe, dim=-1, keepdim=True)
    wheel = compute_wheel_algebra_division(x_safe, sq_norm + 1e-6)
    inverted = wheel["regularized_quotient"].to(dtype=x.dtype, device=x.device)
    return torch.where(finite_mask, inverted, torch.zeros_like(x))


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: Optional[int] = None,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Newton-Schulz quintic iteration to compute the zeroth power (polar factor) of matrix G.
    Equalizes all non-zero singular values to approximately 1.0 without costly SVD,
    yielding an isometric matrix update that spreads information across internal dimensions.

    Coefficients (a=3.4445, b=-4.7750, c=2.0315) are optimized to maximize derivative at 0.

    Dynamically gates iteration count (5 steps under full headroom, 3 under constrained affordance).
    """
    if G.dim() != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 requires a 2D matrix, got shape {tuple(G.shape)}")
    if G.numel() == 0:
        return G.clone()

    # Affordance-aware step adaptation
    if steps is None:
        if has_compute_affordance(ComputeAffordanceType.COMPUTE_BATCH) and has_headroom():
            steps = 5
        else:
            steps = 3

    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype

    # Float32 or BFloat16 precision for stable quintic polynomials
    if G.is_cuda and orig_dtype in (torch.float16, torch.bfloat16):
        X = G.to(torch.bfloat16)
    else:
        X = G.float()

    X = _apply_boundary_sentinel(X)
    norm = torch.norm(X)
    if not torch.isfinite(norm) or float(norm.item()) <= eps:
        wheel = compute_wheel_algebra_division(X, norm)
        # Preserve zero tensor on identically zero input (no phantom weight drift)
        if float(X.abs().max().item()) == 0.0:
            return torch.zeros_like(G)
        X = wheel["regularized_quotient"].to(dtype=X.dtype, device=X.device)
    else:
        X = X / norm

    # Transpose so that inner dimension is minimal for cheaper Gram matrix (X @ X.T)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True

    used_opencl = False
    if not G.is_cuda and not G.requires_grad and min(X.size(0), X.size(1)) >= 8:
        try:
            from src.core.hardware_monitor import should_offload_gpu_sovereign
            gpu_ok, _ = should_offload_gpu_sovereign(dim=min(X.size(0), X.size(1)), min_dim=8)
            if gpu_ok:
                from src.core.pyopencl_sovereignty import get_sovereignty_engine
                engine = get_sovereignty_engine()
                if engine is not None and engine.is_initialized:
                    X = engine.compute_newton_schulz5(X, steps=steps, a=a, b=b, c=c)
                    used_opencl = True
        except Exception:
            used_opencl = False

    if not used_opencl:
        for _ in range(steps):
            A = torch.matmul(X, X.T)
            AA = torch.matmul(A, A)
            B = b * A + c * AA
            X = a * X + torch.matmul(B, X)

    if transposed:
        X = X.T

    return X.to(dtype=orig_dtype)


def sinkhorn_balanced_update(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    tau: float = 0.05,
) -> torch.Tensor:
    """
    DeepSeek-V4.1 Algorithm 1: Sinkhorn-Balanced Update for Engram, Embedding,
    and Prediction-Head matrices.

    Given Nesterov momentum matrix G in R^{m x n}:
      1. Compute row norms rho_i = ||G[i, :]||_2 and mean rho_bar.
      2. Mask near-zero rows: U^{(0)}[i, :] = 0 if rho_i <= tau * rho_bar.
      3. Alternate odd-k row normalization and even-k column normalization
         for K steps (K odd, default 5).
      4. Convert unit row l2 norm to unit row RMS via Delta = sqrt(n) * U^{(K)}.
    """
    if G.dim() != 2:
        raise ValueError(f"sinkhorn_balanced_update requires a 2D matrix, got shape {tuple(G.shape)}")
    if G.numel() == 0:
        return G.clone()

    orig_dtype = G.dtype
    U = _apply_boundary_sentinel(G.float())
    if float(U.abs().max().item()) == 0.0:
        return torch.zeros_like(G)

    m, n = U.shape
    num_steps = max(1, int(steps))
    if num_steps % 2 == 0:
        num_steps += 1

    row_norms = torch.linalg.norm(U, ord=2, dim=1, keepdim=True)
    rho_bar = row_norms.mean()
    active_rows = row_norms > (float(tau) * rho_bar)
    U = torch.where(active_rows, U, torch.zeros_like(U))

    for k in range(1, num_steps + 1):
        if k % 2 == 1:
            r_norm = torch.linalg.norm(U, ord=2, dim=1, keepdim=True)
            U = torch.where(r_norm > 0.0, U / (r_norm + float(eps)), torch.zeros_like(U))
        else:
            c_norm = torch.linalg.norm(U, ord=2, dim=0, keepdim=True)
            U = torch.where(c_norm > 0.0, U / (c_norm + float(eps)), torch.zeros_like(U))

    delta = math.sqrt(float(n)) * U
    return delta.to(dtype=orig_dtype)


def head_wise_muon(
    G: torch.Tensor,
    num_heads: int = 1,
    steps: Optional[int] = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    DeepSeek-V4.1 Head-Wise Muon:
    Splits Q/K weight matrices into per-head blocks and applies independent
    Newton-Schulz quintic polar orthogonalization to each head preconditioner.
    """
    if G.dim() != 2:
        raise ValueError(f"head_wise_muon requires a 2D matrix, got shape {tuple(G.shape)}")
    h = max(1, int(num_heads))
    if h == 1:
        return zeropower_via_newtonschulz5(G, steps=steps, eps=eps)

    rows, cols = G.shape
    if rows % h == 0 and (rows // h) >= 2:
        chunks = torch.chunk(G, h, dim=0)
        return torch.cat([zeropower_via_newtonschulz5(c, steps=steps, eps=eps) for c in chunks], dim=0)
    if cols % h == 0 and (cols // h) >= 2:
        chunks = torch.chunk(G, h, dim=1)
        return torch.cat([zeropower_via_newtonschulz5(c, steps=steps, eps=eps) for c in chunks], dim=1)
    return zeropower_via_newtonschulz5(G, steps=steps, eps=eps)


class MuonOptimizer(Optimizer):
    """
    Momentum Orthogonalized by Newton-Schulz (Muon) Optimizer.

    Specialized matrix-aware optimizer for 2D weight matrices (linear layers, projections).
    Maintains first-moment momentum buffers, orthogonalizes momentum updates via Newton-Schulz,
    and applies spectral scaling max(1, sqrt(rows / cols)).
    """
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: Optional[int] = None,
        weight_decay: float = 0.0,
        scale_mode: str = "spectral",
        use_sinkhorn: bool = False,
        sinkhorn_steps: int = 5,
        sinkhorn_tau: float = 0.05,
        sinkhorn_gamma: float = 0.18,
        head_wise: bool = False,
        num_heads: int = 1,
        head_wise_muon: Optional[bool] = None,
    ):
        if head_wise_muon is not None:
            head_wise = bool(head_wise_muon)
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            scale_mode=scale_mode,
            use_sinkhorn=use_sinkhorn,
            sinkhorn_steps=sinkhorn_steps,
            sinkhorn_tau=sinkhorn_tau,
            sinkhorn_gamma=sinkhorn_gamma,
            head_wise=head_wise,
            num_heads=num_heads,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        import time
        t_start = time.perf_counter()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            weight_decay = group['weight_decay']
            scale_mode = group['scale_mode']
            use_sinkhorn = group.get('use_sinkhorn', False)
            sinkhorn_steps = group.get('sinkhorn_steps', 5)
            sinkhorn_tau = group.get('sinkhorn_tau', 0.05)
            sinkhorn_gamma = group.get('sinkhorn_gamma', 0.18)
            head_wise = group.get('head_wise_muon') if group.get('head_wise_muon') is not None else group.get('head_wise', False)
            num_heads = group.get('num_heads', 1)

            for p in group['params']:
                if p.grad is None or p.numel() == 0:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MuonOptimizer does not support sparse gradients.")
                grad = _apply_boundary_sentinel(grad)

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(p)

                state['step'] += 1
                buf = state['momentum_buffer']

                # Decoupled weight decay (skipped for Sinkhorn-balanced embedding updates per DeepSeek-V4.1)
                if weight_decay != 0.0 and not use_sinkhorn:
                    p.mul_(1.0 - lr * weight_decay)

                # First moment update
                buf.mul_(momentum).add_(grad)

                if nesterov:
                    update_matrix = grad.add(buf, alpha=momentum)
                else:
                    update_matrix = buf

                # Polar decomposition via Newton-Schulz or Sinkhorn-balanced embedding update
                if p.dim() == 2:
                    if use_sinkhorn:
                        delta = sinkhorn_balanced_update(
                            update_matrix,
                            steps=sinkhorn_steps,
                            tau=sinkhorn_tau,
                        )
                        p.add_(delta, alpha=-lr * float(sinkhorn_gamma))
                    else:
                        if head_wise and int(num_heads) > 1:
                            ortho_update = head_wise_muon(update_matrix, num_heads=int(num_heads), steps=ns_steps)
                        else:
                            ortho_update = zeropower_via_newtonschulz5(update_matrix, steps=ns_steps)
                        if scale_mode == "spectral":
                            # Standard Muon spectral norm calibration
                            scale = max(1.0, math.sqrt(p.size(0) / max(1, p.size(1))))
                        elif scale_mode == "frobenius":
                            scale = math.sqrt(max(p.size(0), p.size(1)))
                        else:
                            scale = 1.0
                        p.add_(ortho_update, alpha=-lr * scale)
                else:
                    # Fallback for non-2D tensors if accidentally included
                    p.add_(update_matrix, alpha=-lr)

        enforce_500ms_restless_thermal_guard((time.perf_counter() - t_start) * 1000.0)
        return loss


class MuonRicciHybridOptimizer(Optimizer):
    """
    Unifying Hybrid Optimizer: Muon + Ricci Flow.

    Architecture:
    1. 2D Weight Matrices (min_dim >= 8): Optimized via Muon (Newton-Schulz polar updates).
       Optionally coupled with Chern-Simons Gasket tension to preserve non-commutative
       chiral orientation alongside singular-value equalization.
    2. 1D Parameters / Biases / Small Weights: Optimized via Ricci Flow (Split-Beam Interfactorization)
       or Adam-style second-moment stabilization.
    """
    def __init__(
        self,
        params: Iterable[Union[torch.nn.Parameter, Dict[str, Any]]],
        lr: float = 0.02,
        lr_1d: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: Optional[int] = None,
        weight_decay: float = 0.0,
        seam_width: float = 0.1,
        fuse_chern_simons: bool = True,
        engine: Optional[Any] = None,
        min_2d_dim: int = 8,
        enable_mdl_gate: bool = False,
        mdl_beta: float = 1.0,
        head_wise_muon_flag: bool = False,
        num_heads: int = 1,
        use_sinkhorn_embeddings: bool = False,
        sinkhorn_gamma: float = 0.18,
    ):
        self.fuse_chern_simons = fuse_chern_simons
        # Only bind engines that actually implement hardware Chern-Simons kernels
        hw_engine = engine if (engine is not None and hasattr(engine, 'evaluate_chern_simons_gasket')) else None
        self.split_beam = SplitBeamInterfactorization(engine=hw_engine)
        self.min_2d_dim = min_2d_dim
        self.enable_mdl_gate = enable_mdl_gate
        self.mdl_beta = mdl_beta
        self.head_wise_muon_flag = head_wise_muon_flag
        self.num_heads = max(1, int(num_heads))
        self.use_sinkhorn_embeddings = use_sinkhorn_embeddings
        self.sinkhorn_gamma = float(sinkhorn_gamma)
        self.last_mdl_metrics: Dict[str, Any] = {}

        # Categorize parameters into Muon 2D group, optional Sinkhorn group, and Ricci 1D group
        param_list = list(params)
        muon_params = []
        sinkhorn_params = []
        ricci_params = []

        for item in param_list:
            if isinstance(item, dict):
                p_items = item.get('params', [])
                item_sinkhorn = bool(item.get('use_sinkhorn', False))
            else:
                p_items = [item]
                item_sinkhorn = False

            for p in p_items:
                if not isinstance(p, torch.Tensor) or not p.requires_grad:
                    continue
                if p.dim() == 2 and item_sinkhorn:
                    sinkhorn_params.append(p)
                elif p.dim() == 2 and min(p.shape) >= self.min_2d_dim:
                    muon_params.append(p)
                else:
                    ricci_params.append(p)

        groups = [
            {
                'name': 'muon_2d',
                'params': muon_params,
                'lr': lr,
                'momentum': momentum,
                'nesterov': nesterov,
                'ns_steps': ns_steps,
                'weight_decay': weight_decay,
                'seam_width': seam_width,
                'is_muon': True,
                'use_sinkhorn': False,
                'head_wise': self.head_wise_muon_flag,
                'num_heads': self.num_heads,
            },
        ]
        if len(sinkhorn_params) > 0:
            groups.append({
                'name': 'sinkhorn_2d',
                'params': sinkhorn_params,
                'lr': lr,
                'momentum': momentum,
                'nesterov': nesterov,
                'ns_steps': ns_steps,
                'weight_decay': 0.0,
                'seam_width': seam_width,
                'is_muon': True,
                'use_sinkhorn': True,
                'sinkhorn_gamma': self.sinkhorn_gamma,
            })
        groups.append({
            'name': 'ricci_1d',
            'params': ricci_params,
            'lr': lr_1d,
            'momentum': 0.9,
            'beta2': 0.999,
            'eps': 1e-8,
            'weight_decay': weight_decay * 0.1,
            'seam_width': seam_width,
            'is_muon': False
        })

        defaults = dict(
            lr=lr,
            lr_1d=lr_1d,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            seam_width=seam_width
        )
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        import time
        t_start = time.perf_counter()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_algo_cov = has_compute_affordance(ComputeAffordanceType.ALGORITHMIC) and has_headroom()

        for group in self.param_groups:
            is_muon = group.get('is_muon', False)
            lr = group['lr']
            weight_decay = group.get('weight_decay', 0.0)
            seam_width = group.get('seam_width', 0.1)

            if is_muon:
                momentum = group['momentum']
                nesterov = group['nesterov']
                ns_steps = group['ns_steps']

                for p in group['params']:
                    if p.grad is None or p.numel() == 0:
                        continue

                    grad = _apply_boundary_sentinel(p.grad)
                    state = self.state[p]
                    if len(state) == 0:
                        state['step'] = 0
                        state['momentum_buffer'] = torch.zeros_like(p)

                    state['step'] += 1
                    buf = state['momentum_buffer']

                    if weight_decay != 0.0:
                        p.mul_(1.0 - lr * weight_decay)

                    # Non-Commutative Chern-Simons Tension fusion (affordance & dim gated)
                    if self.fuse_chern_simons:
                        if p.shape[-1] == p.shape[-2] and max(p.shape) <= 256 and use_algo_cov:
                            seam_tension = self.split_beam.compute_chern_simons_tension(p, seam_width)
                        elif p.shape[-1] != p.shape[-2] and max(p.shape) <= 256 and use_algo_cov and getattr(self.split_beam, 'engine', None) is not None:
                            flux_cov = torch.matmul(p, p.transpose(-1, -2))
                            seam_tension = self.split_beam.compute_chern_simons_tension(flux_cov, seam_width)
                        else:
                            # O(D) exact diagonal Chern-Simons proxy (matches diag(p @ p.T))
                            a_diag = torch.diagonal(p, dim1=-2, dim2=-1) if p.shape[-1] == p.shape[-2] else torch.sum(p * p, dim=-1)
                            da = torch.zeros_like(a_diag)
                            if a_diag.shape[-1] > 1:
                                da[..., :-1] = a_diag[..., 1:] - a_diag[..., :-1]
                            seam_tension = (a_diag * da + a_diag ** 3) * seam_width

                        if p.shape[-1] == p.shape[-2]:
                            twist = torch.diag_embed(seam_tension)
                        else:
                            twist = seam_tension.unsqueeze(-1).expand_as(p)
                        # Add topological twist to raw gradient pressure
                        effective_grad = _apply_boundary_sentinel(grad + twist)
                    else:
                        effective_grad = grad

                    # First moment accumulation
                    buf.mul_(momentum).add_(effective_grad)

                    if nesterov:
                        u = effective_grad.add(buf, alpha=momentum)
                    else:
                        u = buf

                    # Newton-Schulz polar update or Sinkhorn-balanced update
                    use_group_sinkhorn = group.get('use_sinkhorn', False) or self.use_sinkhorn_embeddings
                    if use_group_sinkhorn:
                        ortho_update = sinkhorn_balanced_update(u)
                        scale = float(group.get('sinkhorn_gamma', self.sinkhorn_gamma))
                    elif group.get('head_wise', self.head_wise_muon_flag) and int(group.get('num_heads', self.num_heads)) > 1:
                        ortho_update = head_wise_muon(
                            u,
                            num_heads=int(group.get('num_heads', self.num_heads)),
                            steps=ns_steps,
                        )
                        scale = max(1.0, math.sqrt(p.size(0) / max(1, p.size(1))))
                    else:
                        ortho_update = zeropower_via_newtonschulz5(u, steps=ns_steps)
                        scale = max(1.0, math.sqrt(p.size(0) / max(1, p.size(1))))
                    eff_lr = lr
                    if self.enable_mdl_gate:
                        mdl_info = RicciFlowOptimizer.compute_prequential_mdl_step_scale(
                            ortho_update, beta=self.mdl_beta
                        )
                        self.last_mdl_metrics = mdl_info
                        eff_lr = lr * mdl_info['step_scale']
                    p.add_(ortho_update, alpha=-eff_lr * scale)

            else:
                # Ricci 1D / Fallback AdamW branch for biases and normalization layers
                beta1 = group.get('momentum', 0.9)
                beta2 = group.get('beta2', 0.999)
                eps = group.get('eps', 1e-8)

                for p in group['params']:
                    if p.grad is None or p.numel() == 0:
                        continue

                    grad = _apply_boundary_sentinel(p.grad)
                    state = self.state[p]
                    if len(state) == 0:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)

                    state['step'] += 1
                    exp_avg = state['exp_avg']
                    exp_avg_sq = state['exp_avg_sq']
                    step = state['step']

                    if weight_decay != 0.0:
                        p.mul_(1.0 - lr * weight_decay)

                    # Topological 1D tension (O(D) exact diagonal when constrained or D > 256)
                    if p.dim() == 1:
                        if p.numel() <= 256 and use_algo_cov and getattr(self.split_beam, 'engine', None) is not None:
                            flux_cov = torch.outer(p, p)
                            tension = self.split_beam.compute_chern_simons_tension(flux_cov, seam_width)
                        else:
                            a_diag = p * p
                            da = torch.zeros_like(a_diag)
                            if a_diag.numel() > 1:
                                da[:-1] = a_diag[1:] - a_diag[:-1]
                            tension = (a_diag * da + a_diag ** 3) * seam_width
                        effective_grad = _apply_boundary_sentinel(grad + tension)
                    else:
                        effective_grad = grad

                    exp_avg.mul_(beta1).add_(effective_grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(effective_grad, effective_grad, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1 ** step
                    bias_correction2 = 1.0 - beta2 ** step

                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    step_size = lr / bias_correction1
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        enforce_500ms_restless_thermal_guard((time.perf_counter() - t_start) * 1000.0)
        return loss

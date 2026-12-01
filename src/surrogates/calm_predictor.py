"""
CALM: Context-Adaptive Latent Momentum Veto.

Monitors the stabilizing flow trajectory to detect entropic collapse or stagnation.
Acts as a Trajectory Veto meta-control mechanism for System 2.

**Note on True Nature**: The predicted CALM vector represents a
gyroid braid group chiral groupoid anisotropy, connecting to the
system's topological "larynx".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, List, Dict, Optional, Union
from src.core.honest_jitter import fractal_pad

class CALM(nn.Module):
    """
    Context-Adaptive Latent Momentum Veto (Meta-Control).
    """
    def __init__(self, dim: int, history_len: int = 8, hidden_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.dim = dim
        self.history_len = history_len
        
        if dim % nhead != 0:
            # Find a suitable nhead that divides dim
            for h in range(nhead, 0, -1):
                if dim % h == 0:
                    nhead = h
                    break
            else:
                nhead = 1
        
        # Transformer-based sequencemodel for trajectory monitoring
        # Input: [batch, history_len, dim]
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, 
            nhead=nhead, 
            dim_feedforward=hidden_dim, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        
        # Heads (Meta-Control Only)
        self.veto_head = nn.Linear(dim, 1)             # Predict Abort/Veto score
        self.rho_head = nn.Linear(dim, 1)              # Predict rho adjustment factor
        self.step_head = nn.Linear(dim, 1)             # Predict step size adjustment
        
        # Agentic Heads (Phase 3 Upgrade) as requested by user ("selective forcing gauge metric")
        self.forcing_head = nn.Linear(dim, dim)        # Predict correction vector F
        self.gauge_head = nn.Linear(dim, 1)            # Predict scalar gauge pressure P
        self.constraint_head = nn.Linear(dim, 5)       # Attention weights over 5 primary constraints
        
    def forward(self, history: torch.Tensor, h_mischief: Optional[float] = None, dt: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            history: [batch, history_len, dim]
            
        Returns:
            abort_score: [batch, 1]
            rho_factor: [batch, 1]
            step_factor: [batch, 1]
            forcing: [batch, dim] (Correction vector)
            gauge: [batch, 1] (Scalar pressure/confidence to apply forcing)
            constraints: [batch, 5] (Attention weights)
        """
        # Adapt dimensionality for older fossils and shadow tokens
        current_dim = history.shape[-1]
        if current_dim != self.dim:
            # Fractal expansion or Matryoshka-aware truncation
            history = fractal_pad(history, self.dim)

        # Encode trajectory
        latent = self.transformer(history)
        
        # Use last state for meta-control
        last_latent = latent[:, -1, :]
        
        # Veto Score
        abort_score = torch.sigmoid(self.veto_head(last_latent))
        
        # --- Ouroboros Meditation State ---
        # Decouple paradox from panic. When H_mischief is high and dt is dilated ('Play' state),
        # lower the abort_score so the shadow log routes directly into ResonanceCavity D_dark
        # without triggering the ADMM repair loop.
        if h_mischief is not None and h_mischief > 0.8 and dt > 1.5:
            abort_score = abort_score * 0.1
            self.meditation_active = True
        else:
            self.meditation_active = False

        # --- Hardware Affordance / Thermal Veto Coupling ---
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType, has_compute_affordance
            hm = HardwareMonitor.get_instance()
            # If thermodynamic waste heat exceeds cooling capacity (P_waste > P_cool_max / thermal runaway),
            # elevate abort score to signal urgent thermal veto to System 2
            if hm.thermal_runaway or not has_compute_affordance(ComputeAffordanceType.THERMAL):
                abort_score = torch.clamp(abort_score + 0.35, max=1.0)
            # Continuously update HardwareMonitor topological gauge from CALM
            gauge_est = torch.sigmoid(self.gauge_head(last_latent))
            hm.update_topology(float(abort_score.mean().item()), float(gauge_est.mean().item()))
        except Exception:
            pass
        
        # Rho Adjustment Factor
        rho_factor = torch.exp(torch.tanh(self.rho_head(last_latent))) 
        
        # Step Size Adjustment
        step_factor = torch.exp(torch.tanh(self.step_head(last_latent)))
        
        # Agentic Forcing (New)
        forcing = torch.tanh(self.forcing_head(last_latent)) # Bounded correction [-1, 1]
        
        # Adapt forcing vector back to original dimension to avoid tensor mismatches downstream
        if current_dim != self.dim:
            if current_dim < self.dim:
                # Matryoshka-aware truncation back to smaller original size
                forcing = forcing[:, :current_dim]
            else:
                # Fractal expansion back to larger original size (recovering lost momentum)
                forcing = fractal_pad(forcing.unsqueeze(1), current_dim).squeeze(1)
                
        gauge = torch.sigmoid(self.gauge_head(last_latent))  # Pressure [0, 1]
        constraints = torch.softmax(self.constraint_head(last_latent), dim=-1) # Distribution
        
        return abort_score, rho_factor, step_factor, forcing, gauge, constraints

    def update_buffer(self, buffer: torch.Tensor, new_state: torch.Tensor) -> torch.Tensor:
        """
        Update the history buffer (FIFO).
        buffer: [batch, history_len, dim]
        new_state: [batch, dim]
        """
        # Adapt new_state to the buffer's dimensionality via fractal padding/truncation
        buf_dim = buffer.shape[-1]
        state_dim = new_state.shape[-1]
        
        if state_dim != buf_dim:
            new_state = fractal_pad(new_state.unsqueeze(1), buf_dim).squeeze(1)
                
        # Shift left
        buffer = torch.roll(buffer, shifts=-1, dims=1)
        # Update last
        buffer[:, -1, :] = new_state
        return buffer

    def functional_forward(self, history: torch.Tensor, params: Optional[Dict[str, torch.Tensor]] = None, h_mischief: Optional[float] = None, dt: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Execute forward pass. If params is provided, temporarily load them to perform
        the forward pass, then restore the original parameters.
        """
        if params is None:
            return self.forward(history, h_mischief, dt)
            
        orig_params = {k: v.data.clone() for k, v in self.named_parameters()}
        try:
            for name, param in self.named_parameters():
                if name in params:
                    param.data.copy_(params[name].data)
            return self.forward(history, h_mischief, dt)
        finally:
            for name, param in self.named_parameters():
                if name in orig_params:
                    param.data.copy_(orig_params[name])

    def adapt(
        self,
        support_history: torch.Tensor,
        support_targets: Union[torch.Tensor, Dict[str, torch.Tensor]],
        steps: int = 1,
        lr: float = 0.01,
        entropy: Optional[torch.Tensor] = None,
        psh_delta: Optional[Union[float, torch.Tensor]] = None,
        ley_line_tracker: Optional[object] = None,
        modular_rns: Optional[object] = None,
    ) -> 'CALM':
        """
        Perform online inner-loop adaptation (MAML step) on support data.
        Returns an adapted instance of CALM.
        
        Dynamic LR: scaled by (1.0 + entropy.mean()) if entropy is provided.
        PSH Proximity Modulation: If psh_delta is provided, scaled by exp(-abs(psh_delta)),
        strictly bounded between [0.1, 1.0] to avoid freezing gradient adaptation.
        LeyLine / RNS Modulation: Optionally couples local trajectory adaptation to
        canonical LeyLineTracker streamlines and ModularVirtualizationLayer Repunit-CRT parity.
        """
        def clone_module(module):
            import copy
            clone = copy.copy(module)
            clone._parameters = {}
            for k, v in module._parameters.items():
                if v is not None:
                    clone._parameters[k] = nn.Parameter(v.clone(), requires_grad=v.requires_grad)
                else:
                    clone._parameters[k] = None
            clone._buffers = {k: v.clone() if v is not None else None for k, v in module._buffers.items()}
            clone._modules = {}
            for k, v in module._modules.items():
                if v is not None:
                    clone._modules[k] = clone_module(v)
                else:
                    clone._modules[k] = None
            return clone

        adapted_model = clone_module(self)
        
        effective_lr = lr
        if entropy is not None:
            entropy_val = entropy.mean().item()
            effective_lr = lr * (1.0 + abs(entropy_val))

        if psh_delta is not None:
            if isinstance(psh_delta, torch.Tensor):
                delta_val = psh_delta.mean().item()
            else:
                delta_val = float(psh_delta)
            # Modulate by PSH proximity scalar exp(-|alpha^2 - beta^2|), bounded in [0.1, 1.0]
            psh_scale = max(0.1, min(1.0, math.exp(-abs(delta_val))))
            effective_lr = effective_lr * psh_scale

        # Local Parameter Neighborhood <-> LeyLineTracker & ModularVirtualizationLayer coupling
        if ley_line_tracker is not None and hasattr(ley_line_tracker, 'compute_local_neighborhood_signal'):
            try:
                latest_state = support_history[:, -1, :] if support_history.dim() == 3 else support_history
                ref_t = support_targets if isinstance(support_targets, torch.Tensor) else None
                ley_sig = ley_line_tracker.compute_local_neighborhood_signal(
                    latest_state, reference_state=ref_t
                )
                effective_lr = effective_lr * float(ley_sig.get('ley_gain', 1.0))
            except Exception:
                pass
        if modular_rns is not None and hasattr(modular_rns, 'repunit_crt_sparse_probe') and isinstance(support_targets, torch.Tensor):
            try:
                scale = float(getattr(modular_rns, 'scale_factor', 1e4))
                latest_state = support_history[:, -1, :] if support_history.dim() == 3 else support_history
                c_int = (latest_state.detach().float().reshape(-1) * scale).long()
                t_int = (support_targets.detach().float().reshape(-1) * scale).long()
                n_p = min(c_int.numel(), t_int.numel())
                if n_p > 0:
                    parity_ok = modular_rns.repunit_crt_sparse_probe(c_int[:n_p], t_int[:n_p]).float().mean().item()
                    if parity_ok < 0.25:
                        effective_lr = effective_lr * 0.5
            except Exception:
                pass

        # --- Compute Affordance & Thermodynamic Governance ---
        # When thermal budget is exhausted (P_waste > P_cool_max), throttle MAML gradient steps
        # and learning rate to avoid thermal runaway on local silicon.
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType, has_compute_affordance
            hm = HardwareMonitor.get_instance()
            feelers = hm.probe_compute_feelers()
            feeler_throttle = (
                feelers.get('t_rfc_stall_detected', False)
                or feelers.get('memory_pressure_detected', False)
                or feelers.get('thermal_spike_detected', False)
            )
            if hm.thermal_runaway or feeler_throttle or not has_compute_affordance(ComputeAffordanceType.THERMAL):
                steps = min(steps, 1)
                effective_lr = effective_lr * 0.10
            elif not has_compute_affordance(ComputeAffordanceType.SILICON):
                effective_lr = effective_lr * 0.50
        except Exception:
            pass
            
        optimizer = torch.optim.SGD(adapted_model.parameters(), lr=effective_lr)
        
        for p in adapted_model.parameters():
            p.requires_grad_(True)
            
        adapted_model.train()
        for step in range(steps):
            optimizer.zero_grad()
            abort_score, rho_factor, step_factor, forcing, gauge, constraints = adapted_model(support_history)
            
            loss = torch.tensor(0.0, device=support_history.device)
            if isinstance(support_targets, dict):
                if 'forcing' in support_targets:
                    t_forcing = support_targets['forcing']
                    if t_forcing.shape != forcing.shape:
                        t_forcing = t_forcing.view(forcing.shape)
                    loss = loss + F.mse_loss(forcing, t_forcing)
                if 'abort_score' in support_targets:
                    t_abort = support_targets['abort_score']
                    if t_abort.shape != abort_score.shape:
                        t_abort = t_abort.view(abort_score.shape)
                    loss = loss + F.mse_loss(abort_score, t_abort)
                if 'rho_factor' in support_targets:
                    t_rho = support_targets['rho_factor']
                    if t_rho.shape != rho_factor.shape:
                        t_rho = t_rho.view(rho_factor.shape)
                    loss = loss + F.mse_loss(rho_factor, t_rho)
                if 'step_factor' in support_targets:
                    t_step = support_targets['step_factor']
                    if t_step.shape != step_factor.shape:
                        t_step = t_step.view(step_factor.shape)
                    loss = loss + F.mse_loss(step_factor, t_step)
                if 'gauge' in support_targets:
                    t_gauge = support_targets['gauge']
                    if t_gauge.shape != gauge.shape:
                        t_gauge = t_gauge.view(gauge.shape)
                    loss = loss + F.mse_loss(gauge, t_gauge)
                if 'constraints' in support_targets:
                    t_constraints = support_targets['constraints']
                    if t_constraints.shape != constraints.shape:
                        t_constraints = t_constraints.view(constraints.shape)
                    loss = loss + F.mse_loss(constraints, t_constraints)
            else:
                t_forcing = support_targets
                if t_forcing.shape != forcing.shape:
                    try:
                        t_forcing = t_forcing.view(forcing.shape)
                    except Exception:
                        pass
                if t_forcing.shape[-1] == forcing.shape[-1]:
                    loss = loss + F.mse_loss(forcing, t_forcing)
                else:
                    loss = loss + F.mse_loss(forcing[:, :t_forcing.shape[-1]], t_forcing)
            
            if loss.requires_grad:
                loss.backward()
                optimizer.step()
                
        adapted_model.eval()
        return adapted_model

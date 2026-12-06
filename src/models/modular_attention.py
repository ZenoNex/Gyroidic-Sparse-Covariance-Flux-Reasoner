"""
Modular attention with Birkhoff projection and CRT fusion.

Computes attention separately in each functional field, then fuses via Saturated CRT.

Author: William Matthew Bryant
Created: January 2026
"""

import logging
import torch
import logging
import torch.nn as nn
from typing import List, Optional, Union, Dict, Any, Tuple
import math

from src.core.birkhoff_projection import BirkhoffProjection
from src.core.primitive_ops import FixedPointField
from src.core.honest_jitter import fractal_pad
from src.core.gdpo_normalization import GDPONormalization
from src.core.chern_simons_gasket import ChernSimonsGasket
from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.models.resonance_cavity import BreatherMode
from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
from src.topology.gyroid_covariance import SparseGyroidCovarianceProbe
from src.core.invariants import PHI, get_ihc_ladder_scale


# Fix import paths
import sys
import os
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") not in sys.path:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))



class ModularAttention(nn.Module):
    """
    Multi-field modular attention.
    
    For each functional phi_k:
        A_k = Birkhoff(Q_k K_k^T / d)  V_k
        
    Then fuse via Saturated CRT: L' = SaturatedCRT_Fuse({A_k, r_k})
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        poly_config: PolynomialCoprimeConfig,
        num_functionals: int = 5,
        dropout: float = 0.1,
        use_birkhoff: bool = True,
        gyroid_probe: Optional[SparseGyroidCovarianceProbe] = None
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads per field
            num_functionals: Number of polynomial functionals (K)
            dropout: Dropout probability
            use_birkhoff: Whether to apply Birkhoff projection
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.K = num_functionals
        self.poly_config = poly_config
        self.use_birkhoff = use_birkhoff
        self.gasket = ChernSimonsGasket(manifold_dim=hidden_dim)
        
        assert hidden_dim % num_heads == 0
        self.head_dim = hidden_dim // num_heads
        
        # Per-field Q, K, V projections
        self.field_projections = nn.ModuleList([
            nn.ModuleDict({
                'Q': nn.Linear(hidden_dim, hidden_dim),
                'K': nn.Linear(hidden_dim, hidden_dim),
                'V': nn.Linear(hidden_dim, hidden_dim),
            })
            for _ in range(self.K)
        ])
        
        # Birkhoff projector
        if use_birkhoff:
            self.birkhoff = BirkhoffProjection()
            from src.core.honest_jitter import harvest_honest_jitter
            self.register_buffer(
                'bimodal_genome',
                (harvest_honest_jitter((self.K,), scaled=False) > 0.0).long()
            )
            self.last_bimodal_hard_count: int = 0
        else:
            # Phase 3: Garden Statistical Attractor fallback (replaces dense softmax)
            from src.core.garden_statistical_attractors import GardenOrchestrator
            self.garden = GardenOrchestrator(num_attractors=8, feature_dim=self.head_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim * self.K, hidden_dim)
        # [ARCHITECTURAL REMEDIATION] Replace crude dropout with Nostalgic Leak
        from src.topology.unknowledge_domain import NostalgicLeakFunctional
        self.dropout = NostalgicLeakFunctional(fossil_dim=hidden_dim)
        
        self.scale = math.sqrt(self.head_dim)
        
        # O(K) Breather Memory Hybridization
        self.num_breathers = self.K * self.num_heads
        self.breather_cache = BreatherMode(num_breathers=self.num_breathers, dim=hidden_dim)
        self.opencl_engine = SiliconSovereigntyEngine(use_gpu=True)
        self.warmstart_mix = nn.Parameter(torch.tensor(0.0))
        
        # Structural Integrity Buffer
        self.register_buffer('last_integrity_mask', torch.ones(1, dtype=torch.bool))

        # Rehybridized Gyroidic Covariance Violation Probe (GCVE)
        if gyroid_probe is not None:
            self.gyroid_probe = gyroid_probe
        else:
            self.gyroid_probe = SparseGyroidCovarianceProbe(
                hidden_dim=hidden_dim,
                window_size=min(32, hidden_dim),
                k_hop=2,
                num_eigenvalues=min(8, hidden_dim),
                violation_threshold=0.5,
                use_saturation_detection=True,
                adaptive_threshold=True
            )
        self.last_gyroid_violation: Optional[Dict[str, torch.Tensor]] = None
    
    @staticmethod
    def construct_dynamic_attention_mask(
        violations: Union[torch.Tensor, float],
        seq_len: int,
        threshold: float = 0.5,
        local_window: int = 2,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Construct a Dynamic Attention Mask guided by topological violations.
        
        High violation (> threshold) -> Dense attention (allows long-range defect resolution).
        Low violation (<= threshold) -> Band-sparse attention (local window).
        
        Args:
            violations: Scalar or [batch] tensor of GCVE/topological violation scores.
            seq_len: Sequence length for the [seq_len, seq_len] attention mask.
            threshold: Violation threshold above which dense attention is triggered.
            local_window: Half-window size for band-diagonal sparse attention.
            device: Optional torch.device for mask tensor.
            
        Returns:
            mask: [batch, 1, seq_len, seq_len] or [seq_len, seq_len] attention bias mask (0.0 allowed, -1e4 masked).
        """
        if isinstance(violations, (int, float)):
            v_val = float(violations)
            v_tensor = torch.tensor([v_val])
        else:
            v_val = violations.mean().item()
            v_tensor = violations
            
        dev = device if device is not None else (v_tensor.device if isinstance(v_tensor, torch.Tensor) else torch.device('cpu'))
        
        if v_tensor.dim() == 0 or v_tensor.numel() == 1:
            if v_val > threshold:
                return torch.zeros((1, 1, seq_len, seq_len), device=dev)
            else:
                mask = torch.full((seq_len, seq_len), -1e4, device=dev)
                for i in range(seq_len):
                    low = max(0, i - local_window)
                    high = min(seq_len, i + local_window + 1)
                    mask[i, low:high] = 0.0
                return mask.unsqueeze(0).unsqueeze(0)
        else:
            batch_sz = v_tensor.shape[0]
            masks = []
            for b in range(batch_sz):
                vb = v_tensor[b].item()
                if vb > threshold:
                    m = torch.zeros((seq_len, seq_len), device=dev)
                else:
                    m = torch.full((seq_len, seq_len), -1e4, device=dev)
                    for i in range(seq_len):
                        low = max(0, i - local_window)
                        high = min(seq_len, i + local_window + 1)
                        m[i, low:high] = 0.0
                masks.append(m)
            return torch.stack(masks, dim=0).unsqueeze(1)

    def validate_structural_integrity(self) -> torch.Tensor:
        """
        Structural Validation: Are attention matrices on the Birkhoff Polytope?
        """
        return self.last_integrity_mask

    def compute_gyroid_violation(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute local covariance spectral signature and violation scores using SparseGyroidCovarianceProbe.
        
        Args:
            x: [batch, seq_len, hidden_dim] state representations
            
        Returns:
            Dictionary with gcve_pressures, total_pressure, eigenvalues, violations
        """
        gyroid_eval = self.gyroid_probe(x)
        self.last_gyroid_violation = gyroid_eval
        return gyroid_eval
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        trust_scalars: Optional[torch.Tensor] = None,
        return_field_outputs: bool = False,
        load: float = 0.0,
        **kwargs
    ) -> torch.Tensor:
        """
        Compute modular multi-field attention.
        
        Args:
            x: [batch, seq_len, hidden_dim] input
            mask: Optional [batch, seq_len, seq_len] attention mask
            trust_scalars: Optional [K] trust weights for fields
            path_topology_vectors: Optional [batch, seq_len, seq_len] geometric path distances for S-Path RAG
            return_field_outputs: If True, return per-field outputs
            
        Returns:
            output: [batch, seq_len, hidden_dim] attended representation
        """
        # Dimensional Reconciliation via Fractal Padding
        if x.shape[-1] != self.hidden_dim:
            x = fractal_pad(x, self.hidden_dim)
            
        batch_size, seq_len, _ = x.shape

        # Dynamically sense hardware flux if load is not explicitly provided
        effective_load = float(load)
        hw_flux_factor = 1.0
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            hw = HardwareMonitor.get_instance()
            silicon_aff = hw.get_typed_affordance(ComputeAffordanceType.SILICON)
            thermal_aff = hw.get_typed_affordance(ComputeAffordanceType.THERMAL)
            sensed_load = max(0.0, min(1.0, max(1.0 - silicon_aff.gauge, 1.0 - thermal_aff.gauge)))
            if getattr(hw, 'thermal_runaway', False):
                sensed_load = max(sensed_load, 0.85)
            effective_load = max(effective_load, sensed_load)
            hw_flux_factor = max(0.2, 1.0 - 0.7 * effective_load)
        except Exception as e:
            logging.getLogger(__name__).debug("[ModularAttention] HardwareMonitor sense fallback: %s", e)

        # Dynamic Gyroid Attention Masking:
        # If mask is omitted and dynamic gating or high load is triggered, gate sparse/dense via gyroid probe
        if mask is None and (kwargs.get('use_dynamic_mask', False) or effective_load > 0.6) and seq_len > 1:
            gyroid_eval = self.compute_gyroid_violation(x)
            press = gyroid_eval.get('total_pressure', gyroid_eval.get('gcve_pressures', torch.tensor([0.0]))).mean()
            mask_threshold = 0.5 if effective_load <= 0.6 else 0.8
            mask = self.construct_dynamic_attention_mask(
                violations=press,
                seq_len=seq_len,
                threshold=mask_threshold,
                device=x.device
            )
        
        # Operational Integration: Dequantize if primitive
        if hasattr(x, 'backing_store') or isinstance(x, FixedPointField):
             # "Dequantize for interaction with legacy float32 layers"
             # Ideally we'd have a FixedPointAttention, but for integration we unpack here
             x = x.forward()
        
        # Adaptive Functional Sparsification: Drop outer shells under high load
        # Matryoshka nesting: k=0 (inner/stable), k=K-1 (outer/complex)
        active_k = self.K
        if effective_load > 0.0:
            # Linear reduction of functionals based on load
            # Ensures at least 1 functional (the inner shell) remains active
            active_k = max(1, int(self.K * (1.0 - torch.clamp(torch.tensor(effective_load), 0.0, 0.9).item())))
            
        # Process each active field separately
        field_outputs = []
        for k in range(active_k):
            proj = self.field_projections[k]
            # Compute Q, K, V for this field
            Q_k = proj['Q'](x)  # [batch, seq_len, hidden_dim]
            K_k = proj['K'](x)
            V_k = proj['V'](x)
            
            # Reshape for multi-head attention
            Q_k = Q_k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            K_k = K_k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            V_k = V_k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            # Now: [batch, num_heads, seq_len, head_dim]
            
            # Compute attention scores with Kahler Hermitian J-pairing (g + i*omega)
            scores = torch.matmul(Q_k, K_k.transpose(-2, -1)) / self.scale
            if self.head_dim >= 2 and self.head_dim % 2 == 0:
                q_even, q_odd = Q_k[..., 0::2], Q_k[..., 1::2]
                J_Q = torch.stack((-q_odd, q_even), dim=-1).reshape_as(Q_k)
                symplectic_omega = torch.matmul(J_Q, K_k.transpose(-2, -1)) / self.scale
                # Ricci-flat Calabi-Yau volume stabilization: |Omega|^2 ~ det(g) balancing
                omega_norm = symplectic_omega.abs().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
                scores = scores + 0.12 * torch.tanh(symplectic_omega / omega_norm)
            # [batch, num_heads, seq_len, seq_len]
            
            # Inverted Hypersphere Cosmology (IHC) RP4 Projective Attention in VOID regime:
            # Identifies antipodal concepts (-x ~ x) via squared similarity to tunnel across paradoxes
            if kwargs.get('use_rp4_projective', False) or kwargs.get('regime') == 'VOID':
                scores = torch.sign(scores) * (scores ** 2) / (self.scale + 1e-8)
            
            # Phase 6: S-Path RAG Injection (Non-Tokenizing Geometry)
            # Add structural path topology directly to the alignment scores.
            # This allows the model to "feel" geometric distances instead of processing sequential history.
            if kwargs.get('path_topology_vectors') is not None:
                topology_bias = kwargs['path_topology_vectors'].unsqueeze(1) # Broadcast over heads
                scores = scores + topology_bias

            # Dynamic Attention Mask Injection
            if mask is not None:
                if mask.dim() == 2:
                    scores = scores + mask.unsqueeze(0).unsqueeze(0)
                elif mask.dim() == 3:
                    scores = scores + mask.unsqueeze(1)
                else:
                    scores = scores + mask
            # Masking and crude dropout lobotomize the "Dream State" of the attention map.
            # Instead of masking to -1e9, we apply the Unknowledge Domain's computable flux shield later
            # and use Nostalgic Leak on the final states.
            
            # Apply Birkhoff projection if enabled
            if self.use_birkhoff:
                # Project each head's attention matrix to doubly-stochastic
                # Use training mode for annealing schedule
                genome_hard = bool(hasattr(self, 'bimodal_genome') and int(self.bimodal_genome[k].item()) == 1)
                explicit_hard = kwargs.get('bimodal_hard', None)
                eff_hard = bool(explicit_hard) if explicit_hard is not None else (genome_hard and not self.training)
                eff_scores = scores / 0.5 if (self.training and eff_hard) else scores
                attn_weights, used_hard = self.birkhoff.project_bimodal(
                    eff_scores,
                    hard_mode=eff_hard,
                    pas_h=kwargs.get('pas_h'),
                    pas_zeta=kwargs.get('pas_zeta'),
                    kappa_curv=float(kwargs.get('kappa_curv', 0.0)),
                    straight_through=True,
                )
                if k == 0:
                    self.last_bimodal_hard_count = int(used_hard)
                elif used_hard:
                    self.last_bimodal_hard_count += 1
                A_k = torch.matmul(attn_weights, V_k)  # [batch, num_heads, seq_len, head_dim]
            else:
                # [PHASE 3] Replace dense softmax with topological attractor evolution
                raw_attn = torch.matmul(scores, V_k)  # [batch, num_heads, seq_len, head_dim]
                raw_flat = raw_attn.reshape(-1, self.head_dim)
                
                self.garden.to(raw_flat.device)
                garden_out = self.garden.evolve_garden(raw_flat, dt=0.1)['evolved_concepts']
                A_k = garden_out.view(batch_size, self.num_heads, seq_len, self.head_dim)
            
            # --- HYBRID O(K) BREATHER CACHE ---
            if self.warmstart_mix > 0.0:
                # Flatten seq_len into batch for spatial evaluation
                Q_k_flat = Q_k.transpose(1, 2).contiguous().view(batch_size * seq_len, self.hidden_dim)
                V_k_flat = V_k.transpose(1, 2).contiguous().view(batch_size * seq_len, self.hidden_dim)
                
                # O(1) Parity Filter evaluated natively to prevent CPU/GPU pipeline stalling
                q_int = (Q_k_flat.mean(dim=-1) * 1000).to(torch.int64)
                v_int = (V_k_flat.mean(dim=-1) * 1000).to(torch.int64)
                
                # Native PyTorch bitwise evaluation replacing PyOpenCL overhead
                valid_mask_tensor = ((q_int ^ v_int) & 1).float().unsqueeze(-1)
                
                # Excitation is only permitted if logic is not dead
                safe_excitation = V_k_flat * valid_mask_tensor
                
                # Evaluate Breather Modes
                breather_out = self.breather_cache(Q_k_flat, excitation=safe_excitation)
                
                # Reshape to match A_k: [batch, num_heads, seq_len, head_dim]
                A_k_breather = breather_out.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                
                smooth_warmstart = self.warmstart_mix * hw_flux_factor
                A_k = (1.0 - smooth_warmstart) * A_k + smooth_warmstart * A_k_breather
            
            # Update Structural Integrity tracker
            if self.use_birkhoff:
                integrity = (
                    (attn_weights.sum(dim=-1) - (1.0 - self.birkhoff.delta_o)).abs().max(dim=-1)[0] < 1e-3
                    if locals().get('used_hard', False)
                    else self.birkhoff.validate_stochasticity(attn_weights)
                )
                if k == 0:
                    self.last_integrity_mask = integrity
                else:
                    self.last_integrity_mask = self.last_integrity_mask & integrity

            # Reshape back
            A_k = A_k.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
            
            # Weighted by trust if provided
            if trust_scalars is not None and k < len(trust_scalars):
                A_k = A_k * trust_scalars[k]
                
            # Inverted Hypersphere Cosmology (IHC): 33-shell golden ratio ladder scaling
            ihc_scale = get_ihc_ladder_scale(k, num_shells=33)
            A_k = A_k * ihc_scale
                
            field_outputs.append(A_k)

            
        # --- AFFORDANCE-RESET DWELL-TIME GIBBS FIELD ROUTING (docs/2611.02220v1.pdf) ---
        if len(field_outputs) > 0:
            from src.core.invariants import compute_affordance_reset_gibbs_occupation
            field_norms = [float(torch.norm(f.detach().float()).item()) / max(1.0, float(f.numel()) ** 0.5) for f in field_outputs]
            exit_barriers = [-fn for fn in field_norms]
            if trust_scalars is not None and len(trust_scalars) >= len(field_outputs):
                if isinstance(trust_scalars, torch.Tensor):
                    prop_w = [float(v) for v in trust_scalars[:len(field_outputs)].detach().cpu().tolist()]
                else:
                    prop_w = [float(v) for v in list(trust_scalars)[:len(field_outputs)]]
            else:
                prop_w = [1.0 / float(len(field_outputs)) for _ in field_outputs]
            reward_psi = [float(get_ihc_ladder_scale(idx, num_shells=33)) for idx in range(len(field_outputs))]
            dwell_gibbs = compute_affordance_reset_gibbs_occupation(
                exit_barriers=exit_barriers,
                proposal_weights=prop_w,
                reward_potentials=reward_psi,
                temperature=max(0.15, 1.0 - 0.5 * float(effective_load)),
                beta_reward=1.0 + float(hw_flux_factor),
            )
            self.last_dwell_gibbs_stats = dwell_gibbs
            occ_probs = dwell_gibbs.get("occupation_probs", [])
            n_active = float(len(field_outputs))
            if len(occ_probs) == len(field_outputs):
                field_outputs = [
                    f_out * (0.5 + 0.5 * float(occ_probs[idx]) * n_active)
                    for idx, f_out in enumerate(field_outputs)
                ]

        # --- DOWNSTREAM CHERN-SIMONS GASKET ---
        # Data arrives at symbolic-geometric boundaries as CRT residues [Batch, K, Dim//K]
        if len(field_outputs) > 0:
            stacked_residues = torch.stack(field_outputs, dim=2) # [batch_size, seq_len, K, hidden_dim]
            # Reshape for gasket [batch * seq_len, K, hidden_dim]
            flat_residues = stacked_residues.view(batch_size * seq_len, len(field_outputs), self.hidden_dim)
            
            # Pull dynamic polynomial coefficients from live config
            coeffs = self.poly_config.get_coefficients_tensor().to(x.device)
            # Ensure coeffs matches the active K (number of field outputs)
            if coeffs.shape[0] > len(field_outputs):
                coeffs = coeffs[:len(field_outputs)]
                
            # Plug the logic leak
            self.gasket.to(x.device)
            repaired_flat = self.gasket.plug_logic_leak(flat_residues, coeffs)
            
            # Reshape back to field_outputs format
            repaired_stacked = repaired_flat.view(batch_size, seq_len, len(field_outputs), self.hidden_dim)
            field_outputs = [repaired_stacked[:, :, k, :] for k in range(len(field_outputs))]
        
        # Fuse field outputs (simple concatenation + projection)
        # Pad with zeros if some functionals were sparsified to maintain output_proj shape
        if len(field_outputs) < self.K:
            # "Backwards compatibility: Pad sparse channels to maintain projection geometry"
            dummy = torch.zeros_like(field_outputs[0])
            while len(field_outputs) < self.K:
                field_outputs.append(dummy)
                
        fused = torch.cat(field_outputs, dim=-1)
        # [ARCHITECTURAL REMEDIATION] Apply Nostalgic Leak to the output state
        # instead of dropping out the attention weights.
        output = self.output_proj(fused)  # [batch, seq_len, hidden_dim]
        
        # Apply Nostalgic Leak smoothed by hardware flux
        batch_size_out, seq_len_out, dim_out = output.shape
        output_flat = output.view(batch_size_out * seq_len_out, dim_out)
        self.dropout.to(output.device)
        output_leaked = self.dropout(output_flat)
        leak_weight = 0.1 * hw_flux_factor
        output_flat = output_flat + leak_weight * output_leaked
        output = output_flat.view(batch_size_out, seq_len_out, dim_out)
        
        if return_field_outputs:
            return output, field_outputs
        return output


class ModularTransformerLayer(nn.Module):
    """
    Transformer layer with modular attention.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        poly_config: PolynomialCoprimeConfig,
        num_functionals: int = 5,
        ff_dim: Optional[int] = None,
        dropout: float = 0.1,
        gyroid_probe: Optional[SparseGyroidCovarianceProbe] = None
    ):
        super().__init__()
        
        if ff_dim is None:
            ff_dim = hidden_dim * 4
        
        self.attention = ModularAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            poly_config=poly_config,
            num_functionals=num_functionals,
            dropout=dropout,
            gyroid_probe=gyroid_probe
        )
        
        self.norm1 = GDPONormalization(hidden_dim)
        self.norm2 = GDPONormalization(hidden_dim)
        
        # [ARCHITECTURAL REMEDIATION] Remove crude nn.Dropout from the feed-forward network
        # The NostalgicLeakFunctional in ModularAttention manages the structural preservation.
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        trust_scalars: Optional[torch.Tensor] = None,
        load: float = 0.0,
        **kwargs
    ) -> torch.Tensor:
        # Attention with residual (passes S-Path topology vectors if present via kwargs)
        attn_out = self.attention(x, mask, trust_scalars=trust_scalars, load=load, **kwargs)
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x

    def validate_structural_integrity(self) -> torch.Tensor:
        """Propagate integrity check from attention block."""
        return self.attention.validate_structural_integrity()

    def compute_gyroid_violation(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Propagate gyroidic covariance violation computation from attention block."""
        return self.attention.compute_gyroid_violation(x)

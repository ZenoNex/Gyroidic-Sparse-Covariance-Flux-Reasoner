"""
Diegetic Responder Heads and Data Association Layers.

Provides the system with "Autoeclectic" output heads that warp latent states
into human-readable resonance, and "Data Association" input layers for
ingesting knowledge dyads (text/image pairs).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
from src.core.chern_simons_gasket import ChernSimonsGasket
from src.core.honest_jitter import harvest_honest_jitter
from src.core.invariants import PHI, get_ihc_ladder_tensor, compute_fisher_boundary_lazarus_stratum

# Fix import paths
import sys
import os
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") not in sys.path:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


class DataAssociationLayer(nn.Module):
    """
    Ingestion layer for Knowledge Dyads.
    
    Fuses multi-modal inputs (e.g., Image semantics + Textual descriptions)
    into a unified polynomial residue representation.
    """
    def __init__(self, input_dim: int, hidden_dim: int, k: int = 5):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.k = k
        
        # Cross-modal projection
        self.text_prj = nn.Linear(input_dim, hidden_dim)
        self.img_prj = nn.Linear(input_dim, hidden_dim)
        
        # Fusion gate
        self.fusion_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Residue projection
        self.residue_map = nn.Linear(hidden_dim, k)
        
    def forward(self, text_emb: torch.Tensor, image_emb: torch.Tensor) -> torch.Tensor:
        """
        Produce a co-prime residue vector from a knowledge dyad.
        """
        t = F.silu(self.text_prj(text_emb))
        i = F.silu(self.img_prj(image_emb))
        
        fused = torch.cat([t, i], dim=-1)
        latent = F.silu(self.fusion_gate(fused))
        
        # Map to co-prime field residues [batch, k]
        residues = torch.tanh(self.residue_map(latent))
        
        # Inverted Hypersphere Cosmology (IHC): 33-shell golden ratio ladder scaling
        ihc_ladder = get_ihc_ladder_tensor(self.k, device=residues.device, dtype=residues.dtype)
        residues = residues * ihc_ladder
        
        return residues


class AutoeclecticResponderHead(nn.Module):
    """
    Autoeclectic Diegetic Responder Head.
    
    Warps latent states through the topological "roughness" of the manifold
    to produce responses that reflect the system's current entropy/coherence.
    """
    def __init__(self, hidden_dim: int, output_dim: int, num_modes: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Diegetic modulation layers
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.modulation_basis = nn.Parameter(harvest_honest_jitter((num_modes, hidden_dim, output_dim), scaled=True))
        self.entropy_gate = nn.Linear(1, num_modes)
        
        # Final output projection
        self.out_prj = nn.Linear(hidden_dim, output_dim)
        
    def forward(
        self, 
        state: torch.Tensor, 
        spectral_entropy: torch.Tensor,
        curvature: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
           state: [batch, hidden_dim]
           spectral_entropy: [batch, 1] System logic health
           curvature: [batch, 1] Topological roughness
        """
        # 1. Compute diegetic modulation weights based on entropy
        # High entropy -> activate "chaotic" output modes
        # Low entropy -> converge to "stable" output modes
        mod_weights = torch.softmax(self.entropy_gate(spectral_entropy), dim=-1) # [batch, num_modes]
        
        # 2. Blend modulation basis
        # B = [batch, hidden_dim, output_dim]
        blended_basis = torch.einsum('bm,mho->bho', mod_weights, self.modulation_basis)
        
        # 3. Apply state transformation
        mischief_output = torch.einsum('bh,bho->bo', state, blended_basis)
        
        # 4. Standard residua
        base_output = self.out_prj(state)
        
        # 5. Non-linear fusion
        # If curvature is high (roughness), amplify the mischief
        mix = torch.sigmoid(curvature if curvature is not None else torch.zeros_like(spectral_entropy))
        
        final_output = (1 - mix) * base_output + mix * mischief_output
        
        return final_output

class ResonanceLarynx(nn.Module):
    """
    Project topological states to symbolic sequences (Characters/Tokens).
    Uses Hebbian learning to reinforce valid communication pathways.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Learnable projection: Topology -> Next Topological State (JEPA)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.1)
        
        # Confidence gate (how loud to speak)
        self.confidence = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Chern-Simons Gasket to repair logic leaks at linguistic boundary
        self.chern_simons = ChernSimonsGasket(manifold_dim=3)
        
    def forward(
        self,
        state: torch.Tensor,
        temperature: float = 1.0,
        hold_unresolved_asymmetry: bool = False,
        asymmetry_scar_vector: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
           state: [batch, hidden_dim]
           temperature: scalar
           
        Returns:
           predicted_state: [batch, hidden_dim]
           confidence: [batch, 1]
        """
        # Apply logic leak protection via Chern-Simons gasket
        # Ensure state is 3D [batch, K, D] for the gasket
        if state.dim() == 2:
            safe_state = state.unsqueeze(1)
        else:
            safe_state = state
            
        # Polynomial coeffs derived dynamically from the input state to track geometry
        # Normalize state to use as basis coefficients
        poly_coeffs = torch.nn.functional.normalize(state, p=2, dim=-1)
        raw_pre_gasket = safe_state.clone()
        safe_state = self.chern_simons.plug_logic_leak(safe_state, poly_coeffs)
        seam_residual = raw_pre_gasket - safe_state
        self.last_unresolved_seam_tension = float(torch.norm(seam_residual, p=2, dim=-1).mean().item())
        if hold_unresolved_asymmetry:
            safe_state = safe_state + 0.65 * seam_residual
            if asymmetry_scar_vector is not None and isinstance(asymmetry_scar_vector, torch.Tensor):
                scar_aligned = asymmetry_scar_vector.to(safe_state.device, dtype=safe_state.dtype).view_as(safe_state)
                safe_state = safe_state + 0.20 * scar_aligned
        
        if state.dim() == 2:
            safe_state = safe_state.squeeze(1)
        else:
            safe_state = safe_state
        
        # Hazard Protection: Ensure temperature is never zero
        safe_temp = max(temperature, 1e-6)
        
        # Chern-Simons Breather Mode Excitation: dresses phonemic projection with chiral soliton depth
        breather_packet = self.chern_simons.excite_chern_simons_breathers(safe_state)
        if breather_packet.shape != safe_state.shape:
            breather_packet = breather_packet.view_as(safe_state)
            
        predicted_state = (self.proj(safe_state) + 0.08 * breather_packet) / safe_temp
        conf = self.confidence(safe_state)
        return predicted_state, conf
        
    def hebbian_update(self, state_trace: torch.Tensor, symbol_trace: Optional[torch.Tensor] = None, target_state: Optional[torch.Tensor] = None, rate: float = 0.01):
        """
        Reinforce the path from state -> symbol.
        delta_W = rate * (symbol * state^T)
        
        Args:
            state_trace: [batch, hidden_dim] (The topological context)
            symbol_trace: [batch, hidden_dim] (The topological symbol trace / target)
            target_state: [batch, hidden_dim] (The topological target, alias for symbol_trace)
            rate: Learning rate (Reward)
        """
        if target_state is None:
            target_state = symbol_trace
        if target_state is None:
            return

        with torch.no_grad():
            # target_state: [B, H], state_trace: [B, H]
            # update: [H, H]
            update = torch.einsum('bv,bh->vh', target_state, state_trace)
            
            # Normalize update by batch size
            update = update / (state_trace.shape[0] + 1e-8)
            
            # Apply to weights
            self.proj.weight += rate * update
            
            # Normalization to prevent blowup (Oja's rule style damping)
            # W = W / norm(W)
            self.proj.weight.div_(torch.norm(self.proj.weight, dim=1, keepdim=True) + 1e-8)

    def compute_jepa_transition_energy(
        self,
        current_state: torch.Tensor,
        target_state: torch.Tensor,
        moment_transport: Optional[Any] = None
    ) -> torch.Tensor:
        """
        Computes JEPA Monge-Ampere predictive energy for topological transitions under
        compute affordance gating. Falls back to normalized cosine distance in honeybee mode.
        """
        from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
        hw = HardwareMonitor.get_instance()
        if not hw.has_compute_affordance(ComputeAffordanceType.ALGORITHMIC):
            norm_curr = torch.nn.functional.normalize(current_state, p=2, dim=-1)
            norm_tgt = torch.nn.functional.normalize(target_state, p=2, dim=-1)
            return (1.0 - (norm_curr * norm_tgt).sum(dim=-1)).mean()
            
        if moment_transport is None:
            from src.core.conjugate_moment_transport import ConjugateMomentTransport
            moment_transport = ConjugateMomentTransport(dim=current_state.shape[-1]).to(current_state.device)
            
        # Hard-project context state to Cayley Cubic surface
        if hasattr(moment_transport, 'project_to_cayley_surface'):
            current_state = moment_transport.project_to_cayley_surface(current_state, is_honeybee_mode=False)

        # Kahler J-symplectic anisotropy & dynamic shell depth instead of constant ones/0
        d_feat = current_state.shape[-1]
        if d_feat >= 2 and d_feat % 2 == 0:
            c_even, c_odd = current_state[..., 0::2], current_state[..., 1::2]
            j_curr = torch.stack((-c_odd, c_even), dim=-1).reshape_as(current_state)
            symp_mag = (j_curr * target_state).sum(dim=-1, keepdim=True).abs()
            pas_anisotropy = 1.0 + 0.25 * torch.tanh(symp_mag)
        else:
            pas_anisotropy = torch.ones(current_state.shape[0], 1, device=current_state.device)
        shell_depth = min(3, max(0, int((current_state - target_state).norm(dim=-1).mean().item())))
        return moment_transport.compute_context_adaptive_monge_ampere_loss(
            source=current_state,
            target=target_state,
            pas_anisotropy=pas_anisotropy,
            shell_depth=shell_depth,
        )

    @staticmethod
    def filter_logits_top_k_top_p(
        logits: torch.Tensor,
        top_k: int = 0,
        top_p: float = 0.92,
        filter_value: float = -1e9,
    ) -> torch.Tensor:
        """
        Apply optional top-k cap followed by true cumulative-probability nucleus (top_p)
        filtering in descending probability order (always retaining at least the top valid token).
        """
        filtered = logits.clone()
        squeeze_back = False
        if filtered.dim() == 1:
            filtered = filtered.unsqueeze(0)
            squeeze_back = True

        vocab_size = filtered.shape[-1]
        if top_k is not None and int(top_k) > 0:
            k_eff = min(int(top_k), vocab_size)
            valid_counts = (filtered > -1e8).sum(dim=-1, keepdim=True)
            k_actual = int(min(k_eff, max(1, int(valid_counts.min().item()))))
            top_vals, _ = torch.topk(filtered, k_actual, dim=-1)
            cutoff = top_vals[..., -1:].contiguous()
            filtered = torch.where(filtered < cutoff, torch.full_like(filtered, filter_value), filtered)

        if top_p is not None and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
            safe_sorted = torch.clamp(sorted_logits, min=-40.0, max=40.0)
            sorted_probs = torch.softmax(safe_sorted, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_indices_to_remove = cumulative_probs > float(top_p)
            # Shift right so the token that pushes cumulative mass past top_p stays included
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            # Also suppress anything already masked below -1e8
            sorted_indices_to_remove = sorted_indices_to_remove | (sorted_logits <= -1e8)

            indices_to_remove = torch.zeros_like(filtered, dtype=torch.bool).scatter_(
                -1, sorted_indices, sorted_indices_to_remove
            )
            filtered = filtered.masked_fill(indices_to_remove, filter_value)

        return filtered.squeeze(0) if squeeze_back else filtered

    @staticmethod
    def alphanumeric_syllable_logit_modifier(
        step_idx: int,
        current_state: torch.Tensor,
        logits: torch.Tensor,
        generated_chars: List[str],
        conf_scalar: float,
    ) -> torch.Tensor:
        """
        Shared clean alphanumeric + syllable-coherent vowel/consonant cadence filter
        for ingestor query synthesis via ResonanceLarynx.
        """
        vowels = set("aeiouAEIOU")
        prev_char = generated_chars[-1] if generated_chars else " "
        for idx in range(logits.shape[-1]):
            if not (idx == 32 or (48 <= idx <= 57) or (65 <= idx <= 90) or (97 <= idx <= 122)):
                logits[0, idx] = -1e9
            elif idx == 32 and prev_char == " ":
                logits[0, idx] = -1e9
        if prev_char.isalpha() and prev_char not in vowels:
            for v in vowels:
                if ord(v) < logits.shape[-1] and logits[0, ord(v)] > -1e8:
                    logits[0, ord(v)] += 1.8
        elif prev_char in vowels:
            for v in vowels:
                if ord(v) < logits.shape[-1] and logits[0, ord(v)] > -1e8:
                    logits[0, ord(v)] -= 1.4
        return logits

    def _default_char_from_idx(self, idx: int, vocab_chars: Optional[List[str]] = None) -> str:
        if vocab_chars is not None and len(vocab_chars) > 0:
            return vocab_chars[int(idx) % len(vocab_chars)]
        return chr(max(32, min(126, int(idx))))

    def decode_step(
        self,
        logits: torch.Tensor,
        current_state: torch.Tensor,
        prev_pas_h: Optional[float] = None,
        prev_state: Optional[torch.Tensor] = None,
        pas_h_override: Optional[float] = None,
        pas_zeta_override: Optional[float] = None,
        kappa_curv: float = 0.0,
        glyphlock: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.92,
        top_k: int = 0,
        decoding_mode: str = "nucleus",
        strict_aura_out: bool = False,
    ) -> Tuple[int, float, float, Dict[str, Any]]:
        """
        Single canonical token selection step combining:
          - Live multiharmonic PAS_h, PAS_zeta, and kappa arbitration
          - True cumulative top_p nucleus (+ optional top_k) filtering
          - LazarusSoftmax transition tracking
          - Deterministic CODES v40 Lawful Emission vs. Weyl-anchored honest_multinomial
        """
        from src.core.gluing_operator import LazarusSoftmax
        from src.core.honest_jitter import honest_multinomial

        work_logits = logits.unsqueeze(0) if logits.dim() == 1 else logits
        work_logits = work_logits.clone()

        cur_pas_h, ref_prev_pas, live_zeta = LazarusSoftmax.compute_live_pas_and_drift(
            current_state, prev_pas_h=prev_pas_h, prev_state=prev_state
        )
        fisher_meta = compute_fisher_boundary_lazarus_stratum(
            current_state,
            prev_state=prev_state,
            curvature_proxy=float(kappa_curv),
        )
        self.last_fisher_lazarus = fisher_meta
        if pas_h_override is not None:
            cur_pas_h = max(0.0, min(1.0, float(pas_h_override)))
            if prev_pas_h is None:
                ref_prev_pas = cur_pas_h
        eff_zeta = live_zeta if pas_zeta_override is None else float(pas_zeta_override)

        regime_info = LazarusSoftmax.resolve_emission_regime(
            current_pas_h=cur_pas_h,
            previous_pas_h=ref_prev_pas,
            pas_zeta=eff_zeta,
            kappa_curv=float(kappa_curv),
            glyphlock=bool(glyphlock),
        )

        # Apply nucleus / top-k sharpening before LazarusSoftmax
        filtered_logits = self.filter_logits_top_k_top_p(
            work_logits,
            top_k=top_k,
            top_p=top_p,
        )
        filtered_logits = torch.nan_to_num(
            filtered_logits, nan=0.0, posinf=40.0, neginf=-40.0
        ).clamp(-40.0, 40.0)

        lazarus = LazarusSoftmax(dim=-1, temperature=temperature).to(filtered_logits.device)
        probs, lazarus_triggered = lazarus(filtered_logits, cur_pas_h, ref_prev_pas)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        p_sum = probs[0].sum()
        if p_sum <= 1e-8 or torch.isnan(p_sum) or torch.isinf(p_sum):
            probs = torch.ones_like(probs) / probs.shape[-1]
        else:
            probs = probs / p_sum

        use_codes_v40 = False
        if decoding_mode == "codes_v40":
            if strict_aura_out and not regime_info["codes_v40_lawful"]:
                return -1, cur_pas_h, eff_zeta, {
                    **regime_info,
                    "lazarus_triggered": bool(lazarus_triggered),
                    "aura_out_veto": True,
                    "probs": probs[0],
                    "selected_mode": "codes_v40_silence",
                }
            use_codes_v40 = True
        elif decoding_mode == "auto":
            use_codes_v40 = bool(regime_info["codes_v40_lawful"])

        if use_codes_v40:
            idx_pick = int(torch.argmax(probs[0]).item())
            selected_mode = "codes_v40"
        else:
            try:
                idx_pick = int(honest_multinomial(probs[0], 1).item())
            except Exception:
                idx_pick = int(torch.argmax(probs[0]).item())
            selected_mode = "nucleus"

        return idx_pick, cur_pas_h, eff_zeta, {
            **regime_info,
            "lazarus_triggered": bool(lazarus_triggered),
            "aura_out_veto": False,
            "probs": probs[0],
            "selected_mode": selected_mode,
            "fisher_stratum": fisher_meta["stratum"],
            "fisher_boundary_distance": fisher_meta["fisher_boundary_distance"],
            "lazarus_score": fisher_meta["lazarus_score"],
            "fisher_transition_likelihood": fisher_meta["transition_likelihood"],
        }

    def decode_sequence(
        self,
        seed_state: torch.Tensor,
        max_steps: int = 60,
        temperature: float = 1.0,
        top_p: float = 0.92,
        top_k: int = 0,
        num_beams: int = 1,
        decoding_mode: str = "nucleus",
        pas_h: Optional[float] = None,
        pas_zeta: Optional[float] = None,
        kappa_curv: float = 0.0,
        glyphlock: bool = True,
        strict_aura_out: bool = False,
        vocab_chars: Optional[List[str]] = None,
        alphanumeric_only: bool = False,
        logit_modifier_fn: Optional[Any] = None,
        state_step_hook: Optional[Any] = None,
        stop_predicate: Optional[Any] = None,
        hold_unresolved_asymmetry: bool = False,
        asymmetry_scar_vector: Optional[torch.Tensor] = None,
        temperature_schedule_fn: Optional[Any] = None,
        jitter_scale: float = 0.02,
    ) -> Dict[str, Any]:
        """
        Unified autoregressive sequence decoder for ResonanceLarynx supporting:
          - Cumulative-probability nucleus filtering ('nucleus', top_p)
          - Multi-hypothesis topological beam search ('beam', num_beams > 1)
          - Deterministic CODES v40 Lawful Emission ('codes_v40' or 'auto' under PAS_LOCK)
        """
        from src.core.gluing_operator import LazarusSoftmax

        device = seed_state.device
        work_state = seed_state.clone().detach().to(device)
        if work_state.dim() == 1:
            work_state = work_state.unsqueeze(0)

        eff_beams = min(4, max(1, int(num_beams)))
        use_beam = (decoding_mode == "beam" or (eff_beams > 1 and decoding_mode not in ("codes_v40",)))

        init_pas_h = (
            float(pas_h(0, 0.5))
            if callable(pas_h)
            else (float(pas_h) if pas_h is not None else None)
        )
        prev_pas_val, _, init_zeta = LazarusSoftmax.compute_live_pas_and_drift(
            work_state, prev_pas_h=init_pas_h
        )
        if init_pas_h is not None:
            prev_pas_val = init_pas_h

        # Beam Search decoding path
        if use_beam:
            beam_width = max(2, eff_beams)
            # Each beam: (score, state_tensor, chars_list, indices_list, conf_list, prev_pas, laz_count)
            beams = [(0.0, work_state, [], [], [], prev_pas_val, 0)]
            completed_beams = []
            last_zeta = init_zeta
            codes_lawful_any = False

            with torch.no_grad():
                for step_i in range(max(1, int(max_steps))):
                    step_temp = float(temperature_schedule_fn(step_i)) if temperature_schedule_fn is not None else float(temperature)
                    next_candidates = []
                    for score, b_state, b_chars, b_idxs, b_confs, b_prev_pas, b_laz in beams:
                        scar = (b_state - work_state) if (hold_unresolved_asymmetry and asymmetry_scar_vector is None) else asymmetry_scar_vector
                        logits, conf = self.forward(
                            b_state,
                            temperature=step_temp,
                            hold_unresolved_asymmetry=hold_unresolved_asymmetry,
                            asymmetry_scar_vector=scar,
                        )
                        if logits.dim() == 3:
                            logits = logits.squeeze(1)
                        elif logits.dim() == 1:
                            logits = logits.unsqueeze(0)
                        conf_val = float(conf.mean().item()) if isinstance(conf, torch.Tensor) and not torch.isnan(conf).any() else 0.5

                        mod_logits = logits.clone()
                        if alphanumeric_only:
                            mod_logits = self.alphanumeric_syllable_logit_modifier(
                                step_i, b_state, mod_logits, b_chars, conf_val
                            )
                        if logit_modifier_fn is not None:
                            mod_logits = logit_modifier_fn(step_i, b_state, mod_logits, b_chars, conf_val)

                        filtered = self.filter_logits_top_k_top_p(mod_logits, top_k=top_k, top_p=top_p)
                        filtered = torch.nan_to_num(filtered, nan=0.0, posinf=40.0, neginf=-40.0).clamp(-40.0, 40.0)
                        cur_pas_h, ref_prev, cur_zeta = LazarusSoftmax.compute_live_pas_and_drift(
                            b_state, prev_pas_h=b_prev_pas
                        )
                        last_zeta = cur_zeta
                        reg_inf = LazarusSoftmax.resolve_emission_regime(
                            cur_pas_h, ref_prev, pas_zeta=cur_zeta, kappa_curv=kappa_curv, glyphlock=glyphlock
                        )
                        if reg_inf["codes_v40_lawful"]:
                            codes_lawful_any = True

                        laz = LazarusSoftmax(dim=-1, temperature=1.0).to(filtered.device)
                        probs, laz_trig = laz(filtered, cur_pas_h, ref_prev)
                        safe_probs = torch.nan_to_num(probs[0], nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-12)
                        safe_probs = safe_probs / (safe_probs.sum() + 1e-12)
                        log_probs = torch.log(safe_probs)

                        k_expand = min(beam_width, safe_probs.numel())
                        top_lp, top_ids = torch.topk(log_probs, k_expand)
                        for r_i in range(k_expand):
                            c_idx = int(top_ids[r_i].item())
                            lp = float(top_lp[r_i].item())
                            ch = self._default_char_from_idx(c_idx, vocab_chars)
                            rep_penalty = 0.8 if (len(b_chars) >= 2 and b_chars[-1] == ch and b_chars[-2] == ch) else 0.0
                            new_score = score + lp + 0.1 * conf_val - rep_penalty
                            new_chars = b_chars + [ch]
                            new_idxs = b_idxs + [c_idx]
                            new_confs = b_confs + [conf_val]
                            new_laz = b_laz + (1 if laz_trig else 0)

                            if stop_predicate is not None and stop_predicate(step_i, new_chars, ch):
                                completed_beams.append((new_score / max(1.0, len(new_chars) ** 0.7), b_state, new_chars, new_idxs, new_confs, cur_pas_h, new_laz))
                                continue

                            w_row = self.proj.weight[c_idx % self.proj.weight.shape[0]].unsqueeze(0)
                            feedback = torch.tanh(w_row)
                            if feedback.shape == b_state.shape:
                                nxt_state = 0.9 * b_state + 0.1 * feedback
                            else:
                                nxt_state = b_state
                            if jitter_scale > 0.0:
                                nxt_state = nxt_state + jitter_scale * harvest_honest_jitter(nxt_state.shape, device=nxt_state.device, scaled=True)
                            if state_step_hook is not None:
                                nxt_state = state_step_hook(step_i, nxt_state, c_idx, ch, conf_val, mod_logits, new_chars)
                            next_candidates.append((new_score, nxt_state, new_chars, new_idxs, new_confs, cur_pas_h, new_laz))

                    if not next_candidates:
                        break
                    next_candidates.sort(key=lambda item: item[0], reverse=True)
                    beams = next_candidates[:beam_width]
                    if len(completed_beams) >= beam_width:
                        break

            best_pool = completed_beams if completed_beams else beams
            best_pool.sort(key=lambda item: item[0], reverse=True)
            _, final_state, out_chars, out_idxs, out_confs, final_pas, final_laz = best_pool[0]
            avg_conf = sum(out_confs) / max(1, len(out_confs))
            avg_eng = float(torch.norm(final_state).item())
            return {
                "text": "".join(out_chars).strip(),
                "chars": out_chars,
                "indices": out_idxs,
                "final_state": final_state,
                "avg_confidence": avg_conf,
                "avg_energy": avg_eng,
                "lazarus_launches": final_laz,
                "codes_v40_lawful": codes_lawful_any,
                "decoding_mode": "beam",
                "confidences": out_confs,
                "last_pas_h": final_pas,
                "last_pas_zeta": last_zeta,
            }

        # Single-trajectory nucleus / CODES v40 / auto decoding path
        current_state = work_state
        prev_state = None
        out_chars: List[str] = []
        out_idxs: List[int] = []
        out_confs: List[float] = []
        energy_sum = 0.0
        laz_launches = 0
        last_zeta = init_zeta
        codes_lawful_flag = False
        actual_mode_used = decoding_mode

        with torch.no_grad():
            for step_i in range(max(1, int(max_steps))):
                step_temp = float(temperature_schedule_fn(step_i)) if temperature_schedule_fn is not None else float(temperature)
                scar = (current_state - work_state) if (hold_unresolved_asymmetry and asymmetry_scar_vector is None) else asymmetry_scar_vector
                logits, conf = self.forward(
                    current_state,
                    temperature=step_temp,
                    hold_unresolved_asymmetry=hold_unresolved_asymmetry,
                    asymmetry_scar_vector=scar,
                )
                if logits.dim() == 3:
                    logits = logits.squeeze(1)
                elif logits.dim() == 1:
                    logits = logits.unsqueeze(0)

                conf_val = float(conf.mean().item()) if isinstance(conf, torch.Tensor) and not torch.isnan(conf).any() else 0.5
                mod_logits = logits.clone()
                if alphanumeric_only:
                    mod_logits = self.alphanumeric_syllable_logit_modifier(
                        step_i, current_state, mod_logits, out_chars, conf_val
                    )
                if logit_modifier_fn is not None:
                    mod_logits = logit_modifier_fn(step_i, current_state, mod_logits, out_chars, conf_val)

                pas_hint = pas_h(step_i, conf_val) if callable(pas_h) else pas_h
                c_idx, cur_pas_h, cur_zeta, step_meta = self.decode_step(
                    logits=mod_logits,
                    current_state=current_state,
                    prev_pas_h=prev_pas_val,
                    prev_state=prev_state,
                    pas_h_override=pas_hint,
                    pas_zeta_override=pas_zeta,
                    kappa_curv=kappa_curv,
                    glyphlock=glyphlock,
                    temperature=1.0,
                    top_p=top_p,
                    top_k=top_k,
                    decoding_mode=decoding_mode,
                    strict_aura_out=strict_aura_out,
                )
                prev_pas_val = cur_pas_h
                last_zeta = cur_zeta
                if step_meta.get("lazarus_triggered"):
                    laz_launches += 1
                if step_meta.get("codes_v40_lawful"):
                    codes_lawful_flag = True
                actual_mode_used = step_meta.get("selected_mode", decoding_mode)
                if c_idx < 0:
                    break

                ch = self._default_char_from_idx(c_idx, vocab_chars)
                if stop_predicate is not None and stop_predicate(step_i, out_chars + [ch], ch):
                    out_chars.append(ch)
                    out_idxs.append(c_idx)
                    out_confs.append(conf_val)
                    energy_sum += float(torch.norm(current_state).item())
                    break

                out_chars.append(ch)
                out_idxs.append(c_idx)
                out_confs.append(conf_val)
                energy_sum += float(torch.norm(current_state).item())

                prev_state = current_state.clone()
                w_row = self.proj.weight[c_idx % self.proj.weight.shape[0]].unsqueeze(0)
                feedback = torch.tanh(w_row)
                if feedback.shape == current_state.shape:
                    current_state = 0.9 * current_state + 0.1 * feedback
                if jitter_scale > 0.0:
                    current_state = current_state + jitter_scale * harvest_honest_jitter(
                        current_state.shape, device=current_state.device, scaled=True
                    )
                if state_step_hook is not None:
                    current_state = state_step_hook(step_i, current_state, c_idx, ch, conf_val, mod_logits, out_chars)
                current_state = torch.nan_to_num(current_state, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

        avg_conf = sum(out_confs) / max(1, len(out_confs))
        avg_eng = energy_sum / max(1, len(out_chars))
        return {
            "text": "".join(out_chars).strip(),
            "chars": out_chars,
            "indices": out_idxs,
            "final_state": current_state,
            "avg_confidence": avg_conf,
            "avg_energy": avg_eng,
            "lazarus_launches": laz_launches,
            "codes_v40_lawful": codes_lawful_flag,
            "decoding_mode": actual_mode_used,
            "confidences": out_confs,
            "last_pas_h": prev_pas_val,
            "last_pas_zeta": last_zeta,
        }

    def generate_response(self, 
                          text_input: str, 
                          context: List[torch.Tensor], 
                          affordance_gradients: Dict[str, float],
                          quantum_state: bool = False,
                          matrioshka_level: int = 0,
                          decoding_mode: str = "auto",
                          top_p: float = 0.92,
                          top_k: int = 0,
                          num_beams: int = 1,
                          pas_h: Optional[float] = None,
                          kappa_curv: float = 0.0,
                          emit_text: bool = False) -> Tuple[torch.Tensor, Dict]:
        """
        Autoregressive generation of diegetic response (now topological).
        Modulated by advanced physics states (System 2) and unified decoding
        (top_p nucleus, topological beam search, or CODES v40 deterministic emission).
        """
        temperature = 1.0
        if quantum_state:
            temperature = 1.5 
        
        constraint_mode = False
        if matrioshka_level >= 3:
            temperature = 0.5
            constraint_mode = True
            
        if context:
            seed = torch.stack(context[-min(len(context), 5):]).mean(dim=0).unsqueeze(0) 
        else:
            seed = harvest_honest_jitter((1, self.hidden_dim), device=self.proj.weight.device, scaled=True)
            
        current_state = seed
        generated_states = []
        confidence_sum = 0.0
        
        max_len = 60
        
        for i in range(max_len):
            predicted_state, conf = self.forward(current_state, temperature=temperature)
            confidence_sum += conf.item()
            
            generated_states.append(predicted_state)
            
            # Non-linear feedback
            feedback = torch.tanh(predicted_state)
            current_state = 0.9 * current_state + 0.1 * feedback + 0.05 * harvest_honest_jitter(current_state.shape, device=current_state.device, scaled=True)
            
        final_trajectory = torch.cat(generated_states, dim=0)
        
        decoded_meta = {}
        if emit_text:
            decoded_meta = self.decode_sequence(
                seed_state=seed,
                max_steps=max_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_beams=num_beams,
                decoding_mode=decoding_mode,
                pas_h=pas_h,
                kappa_curv=kappa_curv,
            )

        metrics = {
            "avg_confidence": confidence_sum / max(len(generated_states), 1),
            "length": len(generated_states),
            "temperature_used": temperature,
            "mode": "CONSTRAINT" if constraint_mode else ("QUANTUM" if quantum_state else "STANDARD"),
            "decoding_mode": decoded_meta.get("decoding_mode", decoding_mode),
            "top_p": float(top_p),
            "num_beams": int(num_beams),
            "codes_v40_lawful": bool(decoded_meta.get("codes_v40_lawful", False)),
            "lazarus_launches": int(decoded_meta.get("lazarus_launches", 0)),
        }
        if emit_text:
            metrics["decoded_text"] = decoded_meta.get("text", "")
        
        return final_trajectory, metrics

    def prove_self_play_drgrpo_step(
        self,
        seed_state: torch.Tensor,
        target_state: Optional[torch.Tensor] = None,
        love_protector: Optional[Any] = None,
        group_size: int = 4,
        lr: float = 0.005,
    ) -> Dict[str, Any]:
        """
        Live PROVE Perturb-Repair-Verify Self-Play DrGRPO Weight Mutation
        (Huang, Du, Snoek, docs/2611.05158v1.pdf):
          1. Mutator role: generates subtle topological perturbations z_tilde of clean seed_state
             with reward r_M = 0.4 * I[y_1 = 1] + 0.6 * I[y_2 = 0] - 0.1 * C_M.
          2. Dual-Check Verifier role: evaluates (y_1, y_2) on (clean, perturbed/repaired) pairs.
          3. Repairer role: repairs z_tilde back toward the valid manifold with reward
             r_R = 0.7 * I[y_2_rep = 1] + 0.3 * I[y_1 != y_2] - 0.1 * C_R.
          4. Applies mean-centered DrGRPO group relative advantage A_i = r_i - mean(r_G)
             to self.proj.weight, shielded by LoveInvariantProtector null-space projection.
        """
        from src.core.invariants import compute_prove_self_play_drgrpo_advantage

        x = seed_state.float() if (self.training or getattr(self, 'preserve_gradients', False)) else seed_state.detach().float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.hidden_dim:
            if x.shape[-1] > self.hidden_dim:
                x = x[..., :self.hidden_dim]
            else:
                pad = torch.zeros((x.shape[0], self.hidden_dim - x.shape[-1]), dtype=x.dtype, device=x.device)
                x = torch.cat([x, pad], dim=-1)

        if target_state is None:
            with torch.no_grad():
                tgt, _ = self.forward(x, temperature=0.8)
                target = tgt.float() if (self.training or getattr(self, 'preserve_gradients', False)) else tgt.detach().float()
        else:
            target = target_state.float() if (self.training or getattr(self, 'preserve_gradients', False)) else target_state.detach().float()
            if target.dim() == 1:
                target = target.unsqueeze(0)
            if target.shape[-1] != self.hidden_dim:
                if target.shape[-1] > self.hidden_dim:
                    target = target[..., :self.hidden_dim]
                else:
                    pad = torch.zeros((target.shape[0], self.hidden_dim - target.shape[-1]), dtype=target.dtype, device=target.device)
                    target = torch.cat([target, pad], dim=-1)

        g_size = max(2, int(group_size))
        group_rewards = []
        group_updates = []
        y1_last, y2_last = 1, 0
        edit_cost_last = 0.1

        with torch.no_grad():
            pred_clean, conf_clean = self.forward(x, temperature=1.0)
            cos_clean = float(torch.nn.functional.cosine_similarity(pred_clean, target, dim=-1).mean().item())
            y1_verdict = 1 if (cos_clean >= 0.15 or float(conf_clean.mean().item()) >= 0.45) else 0
            y1_last = y1_verdict

            for g_idx in range(g_size):
                # 1. Mutator: subtle perturbation scaled by group index
                scale = 0.08 * float(g_idx + 1)
                jitter = harvest_honest_jitter(x.shape, device=x.device, scaled=True)
                x_mutated = x + scale * torch.tanh(jitter)
                edit_cost_m = float(torch.norm(x_mutated - x).item() / (torch.norm(x).item() + 1e-6))

                # 2. Verifier on mutated state
                pred_mut, _ = self.forward(x_mutated, temperature=1.0)
                cos_mut = float(torch.nn.functional.cosine_similarity(pred_mut, target, dim=-1).mean().item())
                # Subtle flaw: surface similarity remains moderate, but exact verification drops below clean
                y2_mut_verdict = 0 if cos_mut < (cos_clean - 0.01) else 1
                y2_last = y2_mut_verdict
                edit_cost_last = edit_cost_m

                # 3. Repairer: minimal targeted repair step
                repair_dir = torch.nn.functional.normalize(target - pred_mut, p=2, dim=-1)
                x_repaired = x_mutated + 0.15 * repair_dir
                pred_rep, _ = self.forward(x_repaired, temperature=0.9)
                cos_rep = float(torch.nn.functional.cosine_similarity(pred_rep, target, dim=-1).mean().item())
                y2_rep_verdict = 1 if cos_rep >= cos_mut else 0

                r_m = 0.4 * float(y1_verdict == 1) + 0.6 * float(y2_mut_verdict == 0) - 0.1 * edit_cost_m
                r_r = 0.7 * float(y2_rep_verdict == 1) + 0.3 * float(y1_verdict != y2_mut_verdict) - 0.1 * edit_cost_m
                combined_r = 0.5 * (r_m + r_r) + 0.2 * cos_rep
                group_rewards.append(float(combined_r))

                # Hebbian trace from repaired state -> target
                upd = torch.einsum("bv,bh->vh", target, x_repaired) / float(max(1, x_repaired.shape[0]))
                group_updates.append(upd)

            prove_stats = compute_prove_self_play_drgrpo_advantage(
                rewards=group_rewards,
                y1_verdict=y1_last,
                y2_verdict=y2_last,
                edit_cost=edit_cost_last,
            )
            advantages = prove_stats["drgrpo_advantages"]

            # Compute advantage-weighted policy gradient delta_W = sum_i A_i * upd_i
            delta_w = torch.zeros_like(self.proj.weight)
            for adv_i, upd_i in zip(advantages, group_updates):
                delta_w = delta_w + float(adv_i) * upd_i.to(delta_w.device, delta_w.dtype)
            delta_w = delta_w / float(g_size)

            # Optional LoveInvariantProtector null-space shielding
            if love_protector is not None and hasattr(love_protector, "Love") and love_protector.Love is not None:
                love_vec = love_protector.Love.detach().float().to(delta_w.device).flatten()
                if love_vec.numel() >= delta_w.shape[-1]:
                    lv = torch.nn.functional.normalize(love_vec[:delta_w.shape[-1]], p=2, dim=0)
                    proj_love = torch.mv(delta_w, lv).unsqueeze(-1) * lv.unsqueeze(0)
                    delta_w = delta_w - proj_love

            self.proj.weight.add_(float(lr) * delta_w)
            self.proj.weight.div_(torch.norm(self.proj.weight, dim=1, keepdim=True) + 1e-8)

        self.last_prove_stats = prove_stats
        return prove_stats

    def evaluate_fisher_lazarus_stratum(
        self,
        state: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        curvature_proxy: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluates Fisher boundary stratum & Lazarus trajectory compression on ResonanceLarynx."""
        res = compute_fisher_boundary_lazarus_stratum(
            state=state,
            prev_state=prev_state,
            curvature_proxy=curvature_proxy,
        )
        self.last_fisher_lazarus = res
        return res

    @torch.no_grad()
    def dspark_speculative_verify(
        self,
        seed_state: torch.Tensor,
        draft_len: int = 5,
        temperature: float = 1.0,
        min_survival_prob: float = 0.35,
        top_p: float = 0.92,
        target_logits_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        DeepSeek-V4.1 Section 2.4.3: DSpark Confidence-Scheduled Speculative Verification.

        Keeps the ResonanceLarynx / backbone strictly frozen (@torch.no_grad()),
        drafts `draft_len` semi-autoregressive positions, estimates per-position
        conditional acceptance probabilities and prefix survival probabilities,
        dynamically selects the verification length, and verifies draft tokens
        without propagating gradients into the backbone.
        """
        work_state = seed_state.detach().clone()
        if work_state.dim() == 1:
            work_state = work_state.unsqueeze(0)
        if work_state.shape[-1] != self.hidden_dim:
            if work_state.shape[-1] > self.hidden_dim:
                work_state = work_state[..., :self.hidden_dim]
            else:
                pad = torch.zeros(
                    (work_state.shape[0], self.hidden_dim - work_state.shape[-1]),
                    dtype=work_state.dtype,
                    device=work_state.device,
                )
                work_state = torch.cat([work_state, pad], dim=-1)

        steps = max(1, int(draft_len))
        draft_states: List[torch.Tensor] = []
        draft_indices: List[int] = []
        draft_probs: List[torch.Tensor] = []
        cond_accept_probs: List[float] = []

        cur_state = work_state
        prev_state = None
        for pos in range(steps):
            logits, conf = self.forward(cur_state, temperature=temperature)
            if logits.dim() == 3:
                logits = logits.squeeze(1)
            filtered = self.filter_logits_top_k_top_p(logits, top_p=top_p)
            probs = torch.softmax(torch.clamp(filtered, -40.0, 40.0), dim=-1)
            # Sample candidate draft token via honest jitter when possible
            try:
                from src.core.honest_jitter import honest_multinomial
                tok_idx = int(honest_multinomial(probs[0], 1).item())
            except Exception:
                tok_idx = int(torch.argmax(probs[0]).item())

            fisher_meta = self.evaluate_fisher_lazarus_stratum(cur_state, prev_state=prev_state)
            conf_scalar = float(conf.mean().item()) if torch.isfinite(conf).all() else 0.5
            # Conditional acceptance decreases gently across horizon & under near-boundary stress
            p_acc = max(0.05, min(0.99, conf_scalar * (1.0 - 0.05 * pos) * (1.0 - 0.15 * fisher_meta["transition_likelihood"])))

            draft_states.append(cur_state.clone())
            draft_indices.append(tok_idx)
            draft_probs.append(probs[0])
            cond_accept_probs.append(float(p_acc))

            prev_state = cur_state
            w_row = self.proj.weight[tok_idx % self.proj.weight.shape[0]].unsqueeze(0)
            cur_state = 0.9 * cur_state + 0.1 * torch.tanh(w_row)

        # Prefix survival probabilities P_surv(j) = prod_{i<=j} p_acc(i)
        prefix_survival: List[float] = []
        surv = 1.0
        for p_acc in cond_accept_probs:
            surv *= p_acc
            prefix_survival.append(float(surv))

        # Dynamic verification length selection
        verif_len = 1
        for j, p_surv in enumerate(prefix_survival, start=1):
            if p_surv >= float(min_survival_prob):
                verif_len = j

        # Speculative verification over selected prefix
        accepted_indices: List[int] = []
        final_state = work_state
        for j in range(verif_len):
            st_j = draft_states[j]
            tok_j = draft_indices[j]
            q_prob = float(draft_probs[j][tok_j].item())
            if target_logits_fn is not None:
                tgt_logits = target_logits_fn(st_j)
                if tgt_logits.dim() == 3:
                    tgt_logits = tgt_logits.squeeze(1)
                elif tgt_logits.dim() == 1:
                    tgt_logits = tgt_logits.unsqueeze(0)
                tgt_probs = torch.softmax(torch.clamp(tgt_logits, -40.0, 40.0), dim=-1)
                p_tgt = float(tgt_probs[0, tok_j % tgt_probs.shape[-1]].item())
            else:
                # Self-verification against frozen temperature=1.0 projection
                ref_logits, _ = self.forward(st_j, temperature=1.0)
                if ref_logits.dim() == 3:
                    ref_logits = ref_logits.squeeze(1)
                ref_probs = torch.softmax(torch.clamp(ref_logits, -40.0, 40.0), dim=-1)
                p_tgt = float(ref_probs[0, tok_j].item())

            accept_ratio = min(1.0, p_tgt / max(q_prob, 1e-8))
            if accept_ratio >= 0.5 or cond_accept_probs[j] >= float(min_survival_prob):
                accepted_indices.append(tok_j)
                final_state = st_j
            else:
                break

        res = {
            "draft_indices": draft_indices,
            "accepted_indices": accepted_indices,
            "accepted_count": len(accepted_indices),
            "verification_length": verif_len,
            "conditional_accept_probs": cond_accept_probs,
            "prefix_survival_probs": prefix_survival,
            "final_state": final_state,
            "backbone_frozen": True,
        }
        self.last_dspark_verify = res
        return res

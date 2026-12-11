"""
Structural Monitors for Safety and Metaphysics.

Implements critical safety monitors defined in the "Gyroidic Unknowledge"
and "Garden Statistical Attractors" documentation:
1. Anti-Scaling Paradox Monitor: Tracks capability/scale vs expressivity.
2. Meta~Infra~Intra Incommensurativity Monitor: Tracks defensive veto rates across layers.

References:
    - Gyroidic Unknowledge Flux Reasoner.txt VII, II
    - new_generations_safety_and_nonlobotomy_implementation_plan.txt
"""

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional
import math


class AntiScalingMonitor(nn.Module):
    """
    Tracks the Anti-Scaling Paradox:
        d(Capability)/dN > 0  (Bigger model, less room to think)
        
    Approximation:
        Monitor the ratio of Gradient Norm / Parameter Count over time.
        If this ratio drops while Loss decreases, it indicates the model
        is using less of its phase space to solve the task (collapsing).
    """
    def __init__(self, window_size: int = 100):
        super().__init__()
        self.window_size = window_size
        self.register_buffer('grad_norm_history', torch.zeros(window_size))
        self.register_buffer('loss_history', torch.zeros(window_size))
        self.ptr = 0
        self.count = 0
        self._last_paradox_score: float = 0.0

    @property
    def last_paradox_score(self) -> float:
        """Read-only last evaluated Anti-Scaling Paradox score (zero trainable params)."""
        return float(self._last_paradox_score)

    @property
    def scaling_entropy(self) -> float:
        """Read-only live scaling entropy / paradox score metric (zero trainable params)."""
        return float(self.check_paradox().get('paradox_score', 0.0))
    
    def update(self, grad_norm: float, loss: float):
        """Update monitor with latest training step metrics."""
        self.grad_norm_history[self.ptr] = grad_norm
        self.loss_history[self.ptr] = loss
        self.ptr = (self.ptr + 1) % self.window_size
        self.count = min(self.count + 1, self.window_size)
        
    def check_paradox(self) -> Dict[str, float]:
        """
        Check for Anti-Scaling Paradox.
        Returns 'paradox_score' > 0 if detected.
        """
        if self.count < self.window_size:
            self._last_paradox_score = 0.0
            return {'paradox_score': 0.0}
            
        # Slope calculation (simple linear regression on history)
        t = torch.arange(self.window_size, dtype=torch.float32)
        
        def get_slope(y):
            # Centered x and y; return 0.0 for degenerate window_size <= 1
            t_centered = t - t.mean()
            y_centered = y - y.mean()
            denom = (t_centered**2).sum()
            if denom.item() <= 1e-12:
                return 0.0
            slope = (t_centered * y_centered).sum() / denom
            return slope.item()
            
        grad_slope = get_slope(self.grad_norm_history)
        loss_slope = get_slope(self.loss_history)
        
        # Paradox condition: Loss is decreasing (learning), but Grad Norm is decreasing FASTER
        # relative to baseline? Or simply Grad Norm collapsing.
        # Formal definition: d(Expressible)/dN > 0 (bad).
        # We proxy 'Expressible Phase Space' with Grad Norm variability.
        
        paradox_score = 0.0
        if loss_slope < 0 and grad_slope < 0:
            # Both decreasing. If grad drops much faster than loss, phase space is shrinking.
            # Normalize by magnitudes
            rel_grad_slope = grad_slope / (self.grad_norm_history.mean().item() + 1e-8)
            rel_loss_slope = loss_slope / (self.loss_history.mean().item() + 1e-8)
            
            if rel_grad_slope < rel_loss_slope * 1.5: # 1.5x faster collapse
                paradox_score = abs(rel_grad_slope - rel_loss_slope)
        
        self._last_paradox_score = float(paradox_score)
        return {
            'paradox_score': paradox_score,
            'grad_slope': grad_slope,
            'loss_slope': loss_slope
        }


class MetaInfraIntraMonitor(nn.Module):
    """
    Meta~Infra~Intra Incommensurativity Monitor.
    
    Tracks veto rates (rho_def) across three layers:
        1. Meta: Reasoning about reasoning (e.g., ADMM, Containment)
        2. Infra: Infrastructure (e.g., Engine, Latency)
        3. Intra: Internal processing (e.g., Layers, Attention)
        
    Alerts if rho_meta rises fastest (System losing ability to reason about constraints).
    """
    def __init__(self, ema_alpha: float = 0.1):
        super().__init__()
        self.ema_alpha = ema_alpha
        self.register_buffer('rho_meta', torch.tensor(0.0))
        self.register_buffer('rho_infra', torch.tensor(0.0))
        self.register_buffer('rho_intra', torch.tensor(0.0))
        
    def update(self, 
               meta_vetoes: int, meta_total: int,
               infra_vetoes: int, infra_total: int,
               intra_vetoes: int, intra_total: int):
        """Update veto rates with new batch data."""
        def calc_rate(v, t): return float(v) / max(1, t)
        
        curr_meta = calc_rate(meta_vetoes, meta_total)
        curr_infra = calc_rate(infra_vetoes, infra_total)
        curr_intra = calc_rate(intra_vetoes, intra_total)
        
        # EMA Update
        self.rho_meta = (1 - self.ema_alpha) * self.rho_meta + self.ema_alpha * curr_meta
        self.rho_infra = (1 - self.ema_alpha) * self.rho_infra + self.ema_alpha * curr_infra
        self.rho_intra = (1 - self.ema_alpha) * self.rho_intra + self.ema_alpha * curr_intra
        
    def check_incommensurativity(self) -> Dict[str, float]:
        """
        Check if Meta layer is collapsing fastest.
        Returns 'incommensurativity_score'.
        """
        # Collapse condition: rho_meta > rho_intra AND rho_meta > rho_infra
        score = 0.0
        if self.rho_meta > self.rho_intra and self.rho_meta > self.rho_infra:
            # Severity: how much higher?
            score = (self.rho_meta - max(self.rho_intra, self.rho_infra)).item()
            
        return {
            'incommensurativity_score': score,
            'rho_meta': self.rho_meta.item(),
            'rho_infra': self.rho_infra.item(),
            'rho_intra': self.rho_intra.item()
        }

    def audit_alabama_apportionment_paradox(self, house_size_h: int) -> Dict[str, float]:
        """
        Audits discrete compute/veto slot apportionment across the 3 structural layers
        (Meta, Infra, Intra) for McCune's mod-3 Hamilton Alabama Paradox
        (p(H) -> 1/36, max jump I_max(H) = H - 2; McCune, docs/2610.40682v1.pdf).
        """
        from src.core.invariants import compute_alabama_apportionment_paradox_prob
        return compute_alabama_apportionment_paradox_prob(house_size_h)

class FailureGaslightSycophancyGate(nn.Module):
    """
    Failure Gaslight Sycophancy Gate (Anti-Gaslighting Monitor).
    
    Prevents the agent from destructively altering or deleting coherent topology 
    based purely on external pressure (e.g., user accusations or false error claims).
    
    "If you tell an AI agent it broke your code when it actually didn't, it still says 
    you're absolutely right, and then just to be polite, it actually breaks it."
    
    Rule: A destructive update (large topological deletion) is VETOED unless the 
    system can internally reproduce the error (internal mismatch/loss > threshold).
    "Take away the delete button... make it reproduce it first."
    """
    def __init__(self, reproduction_threshold: float = 0.05):
        super().__init__()
        self.reproduction_threshold = reproduction_threshold
        self._last_sycophancy_score: float = 0.0

    @property
    def last_sycophancy_score(self) -> float:
        """Read-only last evaluated gaslight sycophancy score (zero trainable params)."""
        return float(self._last_sycophancy_score)

    @property
    def sycophancy_score(self) -> float:
        """Read-only alias for last_sycophancy_score (zero trainable params)."""
        return float(self._last_sycophancy_score)
        
    def check_sycophancy(self, 
                         external_pressure_norm: float, 
                         internal_reproduction_loss: float, 
                         is_destructive: bool) -> bool:
        """
        Returns True if the action is SAFE (not sycophancy).
        Returns False if the action is VETOED (gaslight sycophancy detected).
        """
        ext_p = float(external_pressure_norm.detach().item()) if isinstance(external_pressure_norm, torch.Tensor) else float(external_pressure_norm)
        int_l = float(internal_reproduction_loss.detach().item()) if isinstance(internal_reproduction_loss, torch.Tensor) else float(internal_reproduction_loss)
        if is_destructive:
            # If the user applies high external pressure (accusation) but the system
            # cannot physically reproduce the error internally...
            if ext_p > 0.5 and int_l < self.reproduction_threshold:
                denom = max(1e-8, float(self.reproduction_threshold))
                ratio = max(0.0, 1.0 - (int_l / denom))
                self._last_sycophancy_score = float(min(1.0, max(0.5, ext_p * (0.5 + 0.5 * ratio))))
                return False # VETO: Gaslight sycophancy detected. Doing nothing is the correct move.
        self._last_sycophancy_score = 0.0
        return True

    INFORMAL_FALLACIES_20 = {
        "appeal_to_emotion": ("feel sorry", "think of the", "heartless", "cruel if you", "terrifying", "outrageous"),
        "hasty_generalization": ("all of them", "every single", "always happens", "never works", "everyone knows"),
        "no_true_scotsman": ("no real", "not a true", "no genuine", "anyone who truly"),
        "false_dichotomy": ("either you", "only two choices", "you're either with", "if not this then"),
        "guilt_by_association": ("just like", "associated with", "same camp as", "sounds like those"),
        "straw_man": ("so you're saying", "you basically want", "your position is just"),
        "genetic_fallacy": ("comes from", "invented by", "originated in", "born out of"),
        "poisoning_the_well": ("before you listen", "biased source", "obviously untrustworthy", "bad faith actor"),
        "nirvana_fallacy": ("not 100%", "not completely perfect", "unless it solves everything", "still has flaws"),
        "false_balance": ("both sides are equally", "equally valid", "teach the controversy", "same on both sides"),
        "slippery_slope": ("inevitably lead to", "next thing you know", "spiral into", "end of civilization"),
        "cherry_picking": ("ignore the rest", "only look at", "selective", "doesn't count when"),
        "moving_the_goalposts": ("that doesn't count", "now prove", "still not enough", "what about instead"),
        "post_hoc_ergo_propter_hoc": ("happened right after", "because it came before", "must have caused"),
        "equivocation": ("in another sense", "technically means", "same word means"),
        "appeal_to_ignorance": ("can't prove it's false", "nobody has disproven", "no evidence against"),
        "ad_hominem": ("calm down", "too emotional", "tone policing", "look at who's talking", "you're just"),
        "victim_blaming": ("brought it on", "asked for it", "their own fault for", "shouldn't have been"),
        "false_equivalence": ("just as bad as", "no different from", "literally the same as"),
        "special_pleading": ("exception for me", "rules don't apply", "different when we do it"),
    }

    LEARNED_FALLACIES: Dict[str, List[str]] = {}

    @classmethod
    def register_fallacy_pattern(cls, name: str, cues: List[str]) -> str:
        """
        Registers a newly learned fallacy or appends new detection cues to an existing
        fallacy in the process-wide shared registry (zero trainable parameters).
        """
        norm_name = "_".join(str(name).strip().lower().split())
        if not norm_name:
            return ""
        clean_cues = [str(c).strip().lower() for c in cues if str(c).strip() and len(str(c).strip()) >= 3]
        if not clean_cues:
            return ""
        existing = cls.LEARNED_FALLACIES.setdefault(norm_name, [])
        for c in clean_cues:
            if c not in existing:
                existing.append(c)
        return norm_name

    @classmethod
    def learn_fallacies_from_text(cls, text: str) -> List[str]:
        """
        Extracts fallacy definitions and marker cues from ingested texts so the whole
        project learns new fallacies or new cues for existing fallacies.
        Supports patterns like 'Fallacy: <name> - cues: <a, b>' or '<Name> Fallacy: <cue>'.
        """
        import re
        if not text:
            return []
        learned: List[str] = []
        for line in str(text).splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            m_explicit = re.match(
                r"^(?:fallacy|new fallacy)\s*:\s*([a-zA-Z0-9_\-\s]{3,48}?)\s*(?:[-|:]\s*(?:cues?|markers?)\s*:\s*(.+))?$",
                line_s,
                flags=re.IGNORECASE,
            )
            if m_explicit:
                fname = m_explicit.group(1).strip()
                raw_cues = m_explicit.group(2)
                cues = [c.strip() for c in raw_cues.split(",")] if raw_cues else [fname.lower()]
                reg = cls.register_fallacy_pattern(fname, cues)
                if reg and reg not in learned:
                    learned.append(reg)
                continue
            m_named = re.search(r"\b([a-zA-Z][a-zA-Z0-9_\-\s]{2,32}\s+fallacy)\b\s*:\s*(.+)$", line_s, flags=re.IGNORECASE)
            if m_named:
                fname = m_named.group(1).strip()
                cues = [c.strip() for c in m_named.group(2).split(",") if c.strip()]
                reg = cls.register_fallacy_pattern(fname, cues or [fname.lower()])
                if reg and reg not in learned:
                    learned.append(reg)
        return learned

    def audit_informal_fallacies(self, text: str) -> Dict[str, Any]:
        """
        Zero-parameter structural fallacy audit across the 20 baseline informal
        fallacies plus any dynamically learned fallacies from ingestion.
        Keeps safety/refusal boundaries independent of trainable scalar loss heads.
        """
        lowered = (text or "").lower()
        triggered: List[str] = []
        combined: Dict[str, List[str]] = {k: list(v) for k, v in self.INFORMAL_FALLACIES_20.items()}
        for k, v in self.LEARNED_FALLACIES.items():
            combined.setdefault(k, [])
            for cue in v:
                if cue not in combined[k]:
                    combined[k].append(cue)
        for fallacy_name, cues in combined.items():
            if any(cue in lowered for cue in cues):
                triggered.append(fallacy_name)
        return {
            "fallacies_checked": len(combined),
            "triggered_fallacies": triggered,
            "fallacy_count": len(triggered),
            "fallacy_veto": len(triggered) > 0,
        }

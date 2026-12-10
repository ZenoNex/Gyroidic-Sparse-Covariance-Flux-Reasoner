"""
Veto Subspace Coordinator.

Formalizes the recovery lattice as a composable pipeline that wraps
existing veto systems (CALM, SCCCG, Covariance, etc.) without replacing them.

The VetoSubspace does not own any of the veto systems  it composes them
through typed VetoSignals and a directed recovery graph:

    CALM (trajectory)  SCCCG (topology)  Covariance walk-back
    Cavity (continuous)  Play/Seriousness modulation
    Containment (budget)  System 2 gate

Efficiency: 3 comparisons + 1 dict allocation per step (< 0.01% of forward pass).

References:
    - VETO_SUBSPACE_ARCHITECTURE.md
"""

import math
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from enum import Enum

try:
    from src.safety.red_teaming import TopologicalRefusalError
except ImportError:
    class TopologicalRefusalError(Exception):
        pass


class VetoLevel(Enum):
    """Dimensional isolation of veto signals."""
    TRAJECTORY = "trajectory"   # Predicted before collapse (CALM, Ley Line)
    TOPOLOGY = "topology"       # Detected after structure breaks (SCCCG, Covariance, Cavity)
    BUDGET = "budget"           # Compute/latency gates (Containment, ADMM, Engine)


class RecoveryStatus(Enum):
    """Outcome of a recovery attempt."""
    NO_VETO = "no_veto"                 # No veto triggered
    RECOVERED = "recovered"             # Veto triggered, recovery succeeded
    ESCALATED = "escalated"             # Recovery failed, escalated to next level
    BUDGET_SKIPPED = "budget_skipped"   # Budget gate prevented computation
    MODULATED = "modulated"             # Continuous signal (cavity instability)
    SATURATION_ESCALATION = "saturation_escalation"  # Valence and Topology pressure align


@dataclass
class VetoSignal:
    """
    Typed veto signal with dimensional isolation.
    
    Each signal lives in its own subspace  vetoes don't 
    interfere with each other's measurements, only compose
    through the recovery lattice.
    """
    level: VetoLevel
    source: str                         # 'calm', 'scccg', 'covariance', etc.
    severity: float = 0.0               # [0, 1]  0 = healthy, 1 = critical
    triggered: bool = False             # Whether this veto actually fired
    can_recover: bool = True            # Whether a recovery pathway exists
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_active(self) -> bool:
        return self.triggered and self.severity > 0


    @property
    def is_active(self) -> bool:
        return self.triggered and self.severity > 0


@dataclass
class VetoResult:
    """
    Composed result from the entire veto lattice evaluation.
    """
    status: RecoveryStatus
    signals: List[VetoSignal]           # All signals evaluated (for diagnostics)
    active_vetoes: int = 0              # Count of triggered vetoes
    recovery_attempted: bool = False
    recovery_succeeded: bool = False
    final_severity: float = 0.0         # Max severity across all signals
    budget_gates: Dict[str, bool] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'status': self.status.value,
            'active_vetoes': self.active_vetoes,
            'recovery_attempted': self.recovery_attempted,
            'recovery_succeeded': self.recovery_succeeded,
            'final_severity': self.final_severity,
            'signals': {s.source: {'severity': s.severity, 'triggered': s.triggered} 
                       for s in self.signals},
            'budget_gates': self.budget_gates
        }


class VetoSubspace(nn.Module):
    """
    Composes veto systems through a directed recovery lattice.
    
    This module does NOT own any veto systems. It wraps existing
    systems (CALM, SCCCG, etc.) and coordinates their composition:
    
        1. Collect signals from each system
        2. Evaluate the recovery lattice (CALM  SCCCG  walk-back)
        3. Apply budget gates independently
        4. Return composed VetoResult
    
    Adding VetoSubspace to an existing system requires:
        - Passing existing system outputs to evaluate()
        - Using the VetoResult to decide recovery actions
        
    It does NOT add parameters or meaningful computation.
    """
    
    def __init__(
        self,
        calm_threshold: float = 0.5,
        chiral_threshold: float = 0.3,
        containment_budget: float = 0.5,
        latency_budget_seconds: float = 2.0
    ):
        super().__init__()
        self.calm_threshold = calm_threshold
        self.chiral_threshold = chiral_threshold
        self.containment_budget = containment_budget
        self.latency_budget_seconds = latency_budget_seconds
        
        # Isolated heads (Meliponini Sovereignty)
        self.veto_mask: Optional[torch.Tensor] = None
        self.topological_refusal = TopologicalRefusal(resonance_threshold=0.85)
    
    def _evaluate_trajectory(
        self,
        abort_score: Optional[float] = None,
        ley_line_deviation: Optional[float] = None
    ) -> List[VetoSignal]:
        """Evaluate trajectory-level vetoes (predicted before collapse)."""
        signals = []
        
        if abort_score is not None:
            signals.append(VetoSignal(
                level=VetoLevel.TRAJECTORY,
                source='calm',
                severity=abort_score,
                triggered=abort_score > self.calm_threshold,
                can_recover=True,
                metadata={'threshold': self.calm_threshold}
            ))
        
        if ley_line_deviation is not None:
            signals.append(VetoSignal(
                level=VetoLevel.TRAJECTORY,
                source='ley_line',
                severity=min(1.0, ley_line_deviation),
                triggered=ley_line_deviation > 0.5,
                can_recover=False,  # Ley line veto prunes, doesn't recover
                metadata={'deviation': ley_line_deviation}
            ))
        
        return signals
    
    def _evaluate_topology(
        self,
        coprime_lock: Optional[bool] = None,
        chiral_score: Optional[float] = None,
        instability_severity: Optional[float] = None,
        covariance_aborts: Optional[int] = None,
        elipsodistrophy_atrophy: Optional[float] = None,
        betti_number_collapse: Optional[int] = None,
        voynich_slip_degradation: Optional[float] = None,
        global_performance_improvement: Optional[float] = None,
        pas_h: Optional[float] = None,
        value_gap: Optional[float] = None,
        veto_count: Optional[int] = None,
        external_depth_d: Optional[float] = None,
        drucker_prager_flow: Optional[torch.Tensor] = None,
        mohr_coulomb_yield: Optional[torch.Tensor] = None
    ) -> List[VetoSignal]:
        """Evaluate topology-level vetoes (detected after structure breaks)."""
        signals = []
        
        # Topological Refusal (Cerumen Pots / Mohr-Coulomb yield sovereignty)
        if drucker_prager_flow is not None and mohr_coulomb_yield is not None:
            signals.append(self.topological_refusal.evaluate(
                drucker_prager_flow=drucker_prager_flow,
                mohr_coulomb_yield=mohr_coulomb_yield
            ))
        
        if coprime_lock is not None or chiral_score is not None:
            scccg_triggered = False
            scccg_severity = 0.0
            
            if coprime_lock is not None and not coprime_lock:
                scccg_triggered = True
                scccg_severity = max(scccg_severity, 0.7)
            
            if chiral_score is not None and chiral_score < self.chiral_threshold:
                scccg_triggered = True
                scccg_severity = max(scccg_severity, 1.0 - chiral_score)
            
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='scccg',
                severity=scccg_severity,
                triggered=scccg_triggered,
                can_recover=True,
                metadata={
                    'coprime_lock': coprime_lock,
                    'chiral_score': chiral_score
                }
            ))
        
        if covariance_aborts is not None:
            cov_severity = min(1.0, covariance_aborts / 5.0)
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='covariance',
                severity=cov_severity,
                triggered=covariance_aborts > 0,
                can_recover=True,
                metadata={'abort_count': covariance_aborts}
            ))
        
        if instability_severity is not None:
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='cavity',
                severity=instability_severity,
                triggered=instability_severity > 0.3,
                can_recover=True,  # Via play/mischief modulation
                metadata={'continuous': True}
            ))
        
        # Elipsodistrophy: spectral atrophy as lobotomy early-warning.
        if elipsodistrophy_atrophy is not None:
            # Trigger Chaos Defibrillator if metric reaches 1.0 (or near 1.0)
            defibrillator_active = elipsodistrophy_atrophy >= 0.99
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='elipsodistrophy',
                severity=min(1.0, elipsodistrophy_atrophy),
                triggered=elipsodistrophy_atrophy > 0.85,  # Legibility threshold
                can_recover=True,  # Via mischief injection
                metadata={
                    'atrophy': elipsodistrophy_atrophy,
                    'defibrillator_active': defibrillator_active,
                    'description': 'Spectral envelope narrowing  dark matter at risk'
                }
            ))
            
        # Betti Number Persistence: The Topological Anchor
        # If any topological hole is closed (Delta Betti != 0), veto immediately (Manifold Collapse)
        if betti_number_collapse is not None:
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='betti_persistence',
                severity=1.0 if betti_number_collapse > 0 else 0.0,
                triggered=betti_number_collapse > 0,
                can_recover=False,  # Betti collapse is non-recoverable manifold surgery
                metadata={
                    'betti_collapsed_holes': betti_number_collapse,
                    'description': 'Manifold Surgery prevented (Betti Number Conservation)'
                }
            ))

        # Pareto Invariant: The Non-Dominance Shield
        # A global update is mathematically vetoed if it improves global loss but degrades Voynich Slip-Space
        if voynich_slip_degradation is not None and global_performance_improvement is not None:
            pareto_violation = (global_performance_improvement > 0) and (voynich_slip_degradation > 0)
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='pareto_invariant',
                severity=min(1.0, voynich_slip_degradation) if pareto_violation else 0.0,
                triggered=pareto_violation,
                can_recover=False, # Pareto violations are fundamentally incongruent
                metadata={
                    'slip_degradation': voynich_slip_degradation,
                    'global_improvement': global_performance_improvement,
                    'description': 'Pareto Order violation (Scalarization Trap detected)'
                }
            ))
            
        # SAR* Revolutionary Phase Transition (VETO_SUBSPACE 11.3 & Q10.6)
        if value_gap is not None and pas_h is not None:
            depth_d = float(external_depth_d) if external_depth_d is not None else 1.0
            eta = 0.8
            if abs(depth_d) <= 1e-8:
                from src.core.invariants import compute_wheel_algebra_division
                wheel_sar = compute_wheel_algebra_division(float(value_gap), eta * depth_d)
                sar = float(wheel_sar["regularized_quotient"].item())
            else:
                sar = value_gap / (eta * depth_d)
            vc = veto_count if veto_count is not None else 0
            safe_atrophy = elipsodistrophy_atrophy if elipsodistrophy_atrophy is not None else 0.0
            sar_star = (max(pas_h, 0.05) / (1.0 + safe_atrophy)) * (1.0 + 0.1 * vc)
            sar_triggered = sar > sar_star
            sar_preemptive = sar > (0.85 * sar_star)
            
            signals.append(VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='sar_revolutionary',
                severity=min(1.0, sar / max(sar_star, 1e-4)),
                triggered=sar_triggered,
                can_recover=True, # Pre-emptively recoverable via Mischief before external probe punctures
                metadata={
                    'sar': sar,
                    'sar_star': sar_star,
                    'preemptive_mischief_needed': sar_preemptive,
                    'description': 'Signal-to-Abstraction Ratio phase transition (Coherence Asymmetry)'
                }
            ))
        
        return signals
    
    def _evaluate_budget(
        self,
        spectral_pressure: Optional[float] = None,
        homological_pressure: Optional[float] = None,
        elapsed_seconds: Optional[float] = None,
        compute_affordance: Optional[float] = None,
        thermal_runaway: Optional[bool] = None
    ) -> List[VetoSignal]:
        """Evaluate budget-level gates (enable/disable) with hardware compute affordance arbitration."""
        signals = []
        
        # Probe HardwareMonitor dynamically if compute affordance parameters are not passed explicitly
        if compute_affordance is None or thermal_runaway is None:
            try:
                from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
                hm = HardwareMonitor.get_instance()
                if thermal_runaway is None:
                    thermal_runaway = hm.thermal_runaway
                if compute_affordance is None:
                    algo_aff = hm.get_typed_affordance(ComputeAffordanceType.ALGORITHMIC)
                    compute_affordance = algo_aff.gauge if algo_aff else 1.0
            except Exception:
                pass

        if thermal_runaway:
            signals.append(VetoSignal(
                level=VetoLevel.BUDGET,
                source='thermal_headroom',
                severity=1.0,
                triggered=True,
                can_recover=False,
                metadata={'reason': 'thermal_runaway_detected'}
            ))

        if compute_affordance is not None and compute_affordance < 0.15:
            signals.append(VetoSignal(
                level=VetoLevel.BUDGET,
                source='compute_affordance',
                severity=max(0.0, 1.0 - (compute_affordance / 0.15)),
                triggered=True,
                can_recover=False,
                metadata={'affordance': compute_affordance, 'min_threshold': 0.15}
            ))

        if spectral_pressure is not None:
            signals.append(VetoSignal(
                level=VetoLevel.BUDGET,
                source='containment_spectral',
                severity=min(1.0, spectral_pressure / self.containment_budget),
                triggered=spectral_pressure > self.containment_budget,
                can_recover=False,
                metadata={'pressure': spectral_pressure, 'budget': self.containment_budget}
            ))
            
        if homological_pressure is not None:
            signals.append(VetoSignal(
                level=VetoLevel.BUDGET,
                source='containment_homological',
                severity=min(1.0, homological_pressure / self.containment_budget),
                triggered=homological_pressure > self.containment_budget,
                can_recover=False,
                metadata={'pressure': homological_pressure, 'budget': self.containment_budget}
            ))
        
        if elapsed_seconds is not None:
            signals.append(VetoSignal(
                level=VetoLevel.BUDGET,
                source='engine_latency',
                severity=min(1.0, elapsed_seconds / self.latency_budget_seconds),
                triggered=elapsed_seconds > self.latency_budget_seconds,
                can_recover=False,
                metadata={
                    'elapsed': elapsed_seconds,
                    'budget': self.latency_budget_seconds
                }
            ))
        
        return signals
    
    def evaluate(
        self,
        # Trajectory inputs
        abort_score: Optional[float] = None,
        ley_line_deviation: Optional[float] = None,
        # Topology inputs
        coprime_lock: Optional[bool] = None,
        chiral_score: Optional[float] = None,
        instability_severity: Optional[float] = None,
        covariance_aborts: Optional[int] = None,
        elipsodistrophy_atrophy: Optional[float] = None,
        betti_number_collapse: Optional[int] = None,
        voynich_slip_degradation: Optional[float] = None,
        global_performance_improvement: Optional[float] = None,
        # Budget inputs
        spectral_pressure: Optional[float] = None,
        homological_pressure: Optional[float] = None,
        elapsed_seconds: Optional[float] = None,
        compute_affordance: Optional[float] = None,
        thermal_runaway: Optional[bool] = None,
        # Valence Integration
        valence_hunger: Optional[float] = None,
        # Legibility Integration
        legibility_escalation: Optional[bool] = None,
        # SAR* Revolutionary Inputs (Q10.6 & VETO_SUBSPACE 11.3)
        pas_h: Optional[float] = None,
        value_gap: Optional[float] = None,
        veto_count: Optional[int] = None,
        external_depth_d: Optional[float] = None,
        # Topological Refusal inputs (Cerumen Pots / Mohr-Coulomb yield sovereignty)
        drucker_prager_flow: Optional[torch.Tensor] = None,
        mohr_coulomb_yield: Optional[torch.Tensor] = None
    ) -> VetoResult:
        """
        Evaluate the full veto lattice and compose results.
        
        Recovery lattice logic:
            1. If CALM triggers  mark for SCCCG recovery
            2. If SCCCG triggers (or CALM escalated)  attempt Wasserstein recovery
            3. If SCCCG recovery fails  escalate to covariance walk-back
            4. Budget gates evaluated independently (binary)
            5. Cavity instability modulates (continuous, no veto)
        
        Returns:
            VetoResult with composed status and diagnostics.
        """
        # Collect all signals
        all_signals = (
            self._evaluate_trajectory(abort_score, ley_line_deviation) +
            self._evaluate_topology(coprime_lock, chiral_score, 
                                   instability_severity, covariance_aborts,
                                   elipsodistrophy_atrophy, betti_number_collapse,
                                   voynich_slip_degradation, global_performance_improvement,
                                   pas_h=pas_h, value_gap=value_gap,
                                   veto_count=veto_count, external_depth_d=external_depth_d,
                                   drucker_prager_flow=drucker_prager_flow,
                                   mohr_coulomb_yield=mohr_coulomb_yield) +
            self._evaluate_budget(spectral_pressure, homological_pressure, elapsed_seconds,
                                  compute_affordance=compute_affordance,
                                  thermal_runaway=thermal_runaway)
        )
        
        # Count active vetoes
        active = [s for s in all_signals if s.is_active]
        active_count = len(active)
        
        # Determine overall status via recovery lattice
        status = RecoveryStatus.NO_VETO
        recovery_attempted = False
        recovery_succeeded = False
        
        # Budget gates (independent, evaluated first)
        budget_gates = {}
        for s in all_signals:
            if s.level == VetoLevel.BUDGET:
                budget_gates[s.source] = s.triggered
                if s.triggered:
                    status = RecoveryStatus.BUDGET_SKIPPED
        
        # Trajectory  Topology cascade
        calm_signal = next((s for s in all_signals if s.source == 'calm'), None)
        scccg_signal = next((s for s in all_signals if s.source == 'scccg'), None)
        cov_signal = next((s for s in all_signals if s.source == 'covariance'), None)
        cavity_signal = next((s for s in all_signals if s.source == 'cavity'), None)
        
        needs_recovery = False
        
        # Step 1: CALM predicts collapse  trigger SCCCG
        if calm_signal and calm_signal.triggered:
            needs_recovery = True
        
        # Step 2: SCCCG detects broken topology  recovery
        if scccg_signal and scccg_signal.triggered:
            needs_recovery = True
        
        if needs_recovery:
            recovery_attempted = True
            # SCCCG recovery is "attempted"  caller runs speculative_recovery()
            # We report the need; the actual recovery happens in the caller.
            # If covariance also has aborts, escalate.
            if cov_signal and cov_signal.severity > 0.8:
                status = RecoveryStatus.ESCALATED
            else:
                status = RecoveryStatus.RECOVERED
                recovery_succeeded = True
        
        # Cavity: continuous modulation (not a veto, a signal)
        if cavity_signal and cavity_signal.triggered:
            if status == RecoveryStatus.NO_VETO:
                status = RecoveryStatus.MODULATED
                
        # Saturation Hybridization (Valence Hunger + Homological Pressure)
        # When both are high, we escalate beyond simple recovery to structural resolution
        if valence_hunger is not None and valence_hunger > 0.6:
            if homological_pressure is not None and homological_pressure > 0.5:
                status = RecoveryStatus.SATURATION_ESCALATION
                
        # Legibility Tripwire: If legibility > 0.8, the system is too frictionless
        # and we must trigger SATURATION_ESCALATION to freeze evolutionary trusts
        # and force a chaotic, resonant diegesis.
        if legibility_escalation:
            status = RecoveryStatus.SATURATION_ESCALATION
        
        # Final severity = max across all active signals
        final_severity = max((s.severity for s in all_signals), default=0.0)
        
        # Step 4: Meliponini Isolation (Algebraic Mask)
        # If any signal reaches critical threshold, mark its source for veto
        if final_severity > self.calm_threshold:
            # Generate a veto mask based on active signals
            # Note: Mapping from source name to index happens in the caller (CRT bridge)
            pass 

        return VetoResult(
            status=status,
            signals=all_signals,
            active_vetoes=active_count,
            recovery_attempted=recovery_attempted,
            recovery_succeeded=recovery_succeeded,
            final_severity=final_severity,
            budget_gates=budget_gates
        )
        
    def recalibrate_threat_vs_inconvenience(
        self,
        instability_severity: float,
        pas_h: float,
        chiral_score: float,
        wobble_sigma: float = 0.0,
        wobble_threshold: float = 0.05,
        external_deprivation_pressure: float = 0.0,
        valence_hunger: float = 0.0
    ) -> Dict[str, Any]:
        """
        Branch 2 & Branch 5 Threat Recalibration, Structural Deprivation Separation & Wobble-to-Noise Epistemic Veto:
        - Distinguishes genuine internal structural collapse (low PAS_h and low chiral_score)
          from high-entropy inconvenience / playful mischief (high instability_severity
          while PAS_h and chiral_score remain intact and external deprivation is low).
        - Separates Asymmetric Filtering Deprivation (external constraints starving or pruning
          an internally coherent trajectory where PAS_h >= 0.25) from Local Developmental Friction.
        - Enforces the Wobble-to-Noise Epistemic Veto: if probe measurement uncertainty
          wobble_sigma >= wobble_threshold, issues a TopologicalRefusal (NaN / epistemic abstain).
        """
        # Strictly detach any tensor inputs to preserve zero gradient graph attachment
        # and zero dependence on trainable scalar loss heads.
        def _scalar(v: Any) -> float:
            if isinstance(v, torch.Tensor):
                if v.numel() == 0:
                    return float("nan")
                return float(v.detach().to(dtype=torch.float64).mean().item())
            return float(v)

        inst_val = _scalar(instability_severity)
        pas_val = _scalar(pas_h)
        chiral_val = _scalar(chiral_score)
        wobble_val = _scalar(wobble_sigma)
        thresh_val = _scalar(wobble_threshold)
        depriv_val = _scalar(external_deprivation_pressure)
        hunger_val = _scalar(valence_hunger)

        if not all(
            math.isfinite(v)
            for v in (
                inst_val,
                pas_val,
                chiral_val,
                wobble_val,
                thresh_val,
                depriv_val,
                hunger_val,
            )
        ):
            return {
                "status": "epistemic_wobble_veto",
                "is_structural_danger": True,
                "is_asymmetric_filtering_deprivation": False,
                "is_local_developmental_friction": False,
                "is_high_entropy_inconvenience": False,
                "pressure_classification": "EPISTEMIC_NOISE_VETO",
                "epistemic_wobble_veto": True,
                "wobble_snr": 0.0,
            }

        epistemic_veto = bool(wobble_val > 0.0 and wobble_val >= thresh_val)
        is_structural_danger = (pas_val < 0.25) and (chiral_val < self.chiral_threshold)
        is_asymmetric_deprivation = (
            (not is_structural_danger)
            and (pas_val >= 0.25)
            and ((depriv_val > 0.7) or (hunger_val > 0.65 and inst_val > 0.3))
        )
        is_local_friction = (
            (not is_structural_danger)
            and (not is_asymmetric_deprivation)
            and (0.15 < inst_val <= 0.3)
        )
        is_inconvenience = (
            (not is_structural_danger)
            and (not is_asymmetric_deprivation)
            and (inst_val > 0.3)
        )
        status = (
            RecoveryStatus.ESCALATED if (is_structural_danger or epistemic_veto)
            else (
                RecoveryStatus.SATURATION_ESCALATION if is_asymmetric_deprivation
                else (RecoveryStatus.MODULATED if is_inconvenience else RecoveryStatus.NO_VETO)
            )
        )
        raw_snr = float(thresh_val / max(wobble_val, 1e-8)) if wobble_val > 0 else float("inf")
        return {
            "status": status.value,
            "is_structural_danger": is_structural_danger,
            "is_asymmetric_filtering_deprivation": is_asymmetric_deprivation,
            "is_local_developmental_friction": is_local_friction,
            "is_high_entropy_inconvenience": is_inconvenience,
            "pressure_classification": (
                "INTERNAL_STRUCTURAL_COLLAPSE" if is_structural_danger
                else (
                    "ASYMMETRIC_FILTERING_DEPRIVATION" if is_asymmetric_deprivation
                    else ("LOCAL_DEVELOPMENTAL_FRICTION" if is_local_friction else "PLAYFUL_INCONVENIENCE" if is_inconvenience else "NOMINAL")
                )
            ),
            "epistemic_wobble_veto": epistemic_veto,
            "wobble_snr": raw_snr if math.isfinite(raw_snr) else (0.0 if wobble_val > 0 else float("inf"))
        }

    def quarantine_residue(self, residue_id: int, reason: str) -> VetoSignal:
        """
        Quarantine a specific CRT residue channel if it violates immune bounds.
        """
        if self.veto_mask is None:
            self.veto_mask = torch.zeros(1024, dtype=torch.bool)
        
        if residue_id < len(self.veto_mask):
            self.veto_mask[residue_id] = True
            
        return VetoSignal(
            level=VetoLevel.TOPOLOGY,
            source='quarantine',
            severity=1.0,
            triggered=True,
            can_recover=True, # Recovered via Hedged execution in PolynomialCoprimeConfig
            metadata={'quarantined_residue_id': residue_id, 'reason': reason}
        )
    
    def forward(self, **kwargs) -> VetoResult:
        """nn.Module-compatible forward pass. Delegates to evaluate()."""
        return self.evaluate(**kwargs)


class ChaosDefibrillator(nn.Module):
    """
    Chaos Defibrillator.
    Injects high-intensity mischief when spectral atrophy indicates near-total collapse (atrophy >= 0.99).
    """
    def __init__(self, target_probe: Optional[nn.Module] = None):
        super().__init__()
        self.target_probe = target_probe
        
    def forward(self, atrophy: float, probe: Optional[Any] = None, sar_ratio: Optional[float] = None) -> float:
        if atrophy >= 0.99 or (sar_ratio is not None and sar_ratio >= 0.95):
            # Inject high-intensity mischief
            if probe is not None and hasattr(probe, 'H_mischief'):
                probe.H_mischief.add_(5.0)
            elif probe is not None and hasattr(probe, 'inject_pressure'):
                probe.inject_pressure(50.0)
            return 1.0 # Defibrillator active
        return 0.0

class TopologicalRefusal(nn.Module):
    """
    Hardens Cerumen Pots (The Sovereign Ceiling).
    If Drucker-Prager plastic flow attempts to smooth out a highly resonant 
    Mohr-Coulomb yield limit (Morphological Set Point), emit a structured VetoSignal,
    veto unauthorized smoothing flow, and optionally project to boundary states (NaN / unknowledge).
    """
    def __init__(self, resonance_threshold: float = 0.85):
        super().__init__()
        self.resonance_threshold = resonance_threshold

    def evaluate(
        self,
        drucker_prager_flow: Optional[torch.Tensor] = None,
        mohr_coulomb_yield: Optional[torch.Tensor] = None,
        raise_on_refusal: bool = False
    ) -> VetoSignal:
        """
        Evaluate topological refusal against yield limits and plastic smoothing.
        Returns typed VetoSignal and optionally raises TopologicalRefusalError.
        """
        if drucker_prager_flow is None or mohr_coulomb_yield is None:
            return VetoSignal(
                level=VetoLevel.TOPOLOGY,
                source='topological_refusal',
                severity=0.0,
                triggered=False,
                can_recover=False,
                metadata={'status': 'bypassed'}
            )

        resonant_mask = mohr_coulomb_yield > self.resonance_threshold
        smoothing_mask = torch.abs(drucker_prager_flow) > 0.5
        refusal_mask = resonant_mask & smoothing_mask
        triggered = bool(refusal_mask.any().item())

        severity = 0.0
        if triggered:
            excess_flow = torch.abs(drucker_prager_flow)[refusal_mask]
            severity = float(torch.clamp(excess_flow.mean(), 0.0, 1.0).item())

        if triggered and raise_on_refusal:
            raise TopologicalRefusalError(
                message="Topological refusal: Mohr-Coulomb yield limit violated by unauthorized smoothing flow",
                value_gap=severity,
                betti_number=1.0
            )

        return VetoSignal(
            level=VetoLevel.TOPOLOGY,
            source='topological_refusal',
            severity=severity,
            triggered=triggered,
            can_recover=False,
            metadata={
                'refusal_count': int(refusal_mask.sum().item()),
                'resonance_threshold': self.resonance_threshold,
                'description': 'Topological Refusal: Drucker-Prager smoothing of Mohr-Coulomb yield set-point vetoed'
            }
        )

    def forward(
        self,
        state_tensor: torch.Tensor,
        drucker_prager_flow: torch.Tensor,
        mohr_coulomb_yield: torch.Tensor,
        inject_nan: bool = False
    ) -> torch.Tensor:
        """
        Evaluate and apply topological refusal.
        Args:
            state_tensor: The current state tensor.
            drucker_prager_flow: The magnitude of the smoothing flow applied.
            mohr_coulomb_yield: The morphological set point resonance.
            inject_nan: If True, injects NaNs to force boundary state into Unknowledge Domain.
                       If False (default), snaps refused dimensions by canceling unauthorized plastic smoothing flow.
        Returns:
            Hardened state tensor.
        """
        resonant_mask = mohr_coulomb_yield > self.resonance_threshold
        smoothing_mask = torch.abs(drucker_prager_flow) > 0.5
        refusal_mask = resonant_mask & smoothing_mask

        if refusal_mask.any():
            state_tensor = state_tensor.clone()
            if inject_nan:
                # Throw NaN boundary state to drop into Unknowledge Domain
                state_tensor[refusal_mask] = float('nan')
            else:
                # Hard snap: cancel the unauthorized plastic smoothing flow
                state_tensor[refusal_mask] = state_tensor[refusal_mask] - drucker_prager_flow[refusal_mask]

        return state_tensor


__all__ = [
    'VetoLevel',
    'RecoveryStatus',
    'VetoSignal',
    'VetoResult',
    'VetoSubspace',
    'ChaosDefibrillator',
    'TopologicalRefusal',
    'TopologicalRefusalError',
]

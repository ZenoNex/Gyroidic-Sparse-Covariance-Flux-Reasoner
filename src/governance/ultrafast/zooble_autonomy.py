"""Ultrafast GABAergic body-schema autonomy guard emitting immediate refusal signals."""

import math
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from src.core.neuromodulatory_bus import NeuromodulatoryBus
from src.core.hardware_monitor import ComputeAffordanceType, TypedComputeAffordance

@dataclass
class RefusalSignal:
    is_refused: bool
    reason: str
    retained_state: torch.Tensor

class ZoobleAutonomy(nn.Module):
    """
    Zooble: Deformation Firewall Operator (Ultrafast Timescale).
    
    Implements ultrafast refusal. Zooble rejects severe conformal cartoon compression,
    forced scripted roles, and physical substrate exhaustion (Silicon Affordance Depletion).
    This blunt 'No' acts as an autonomy firewall that protects structural identity and body schema,
    emitting an immediate RefusalSignal (Li-Cri-Anton) without waiting for System 2 ADMM loops.
    Also provides non-linear CRT accountability pacing (2 x 35 = 70), Catalan C_5 nesting caps,
    4-anchor tetra-pinning, unit-separation validation, and random-baseline A/B verification.
    """
    CRT_MOD_MICRO: int = 2
    CRT_MOD_MACRO: int = 35
    CRT_MASTER_CYCLE: int = 70
    CORRIDOR_FLOOR: int = 22
    QUORUM_PAIR: Tuple[int, int] = (34, 35)
    MAX_CATALAN_NESTING_C5: int = 42
    SHARED_DOORWAY_ANCHOR: int = 46
    CORRIDOR_CEILING: int = 48

    def __init__(self, state_dim: int, max_autonomy_limit: float = 0.8):
        super().__init__()
        self.state_dim = state_dim
        self.max_autonomy_limit = max_autonomy_limit
        
    def forward(
        self, 
        raw_unquantized_state: torch.Tensor, 
        warped_state: torch.Tensor,
        bus: NeuromodulatoryBus,
        silicon_affordance: Optional[TypedComputeAffordance] = None,
        valence_hunger: float = 0.0
    ) -> tuple[torch.Tensor, RefusalSignal]:
        """
        Evaluates conformal compression and physical substrate headroom.
        Emits RefusalSignal if deformation is too severe or Silicon compute affordance is exhausted.
        Broadcasts GABA (inhibitory) if autonomy is breached.
        """
        # 1. Physical Substrate Autonomy Check (Silicon Compute Affordance)
        if silicon_affordance is not None:
            if (not silicon_affordance.is_admissible) or (silicon_affordance.gauge < 0.10):
                bus.broadcast('gaba', 1.0)
                signal = RefusalSignal(
                    is_refused=True,
                    reason=f"Autonomy Firewall breach: Silicon affordance exhausted (gauge={silicon_affordance.gauge:.3f}, admissible={silicon_affordance.is_admissible})",
                    retained_state=raw_unquantized_state.clone()
                )
                return raw_unquantized_state, signal

        # 2. Conformal compression ratio (deformation severity)
        deviation_vector = torch.abs(warped_state - raw_unquantized_state)
        # Ratio of deviation to the original state's magnitude
        original_magnitude = torch.abs(raw_unquantized_state) + 1e-6
        compression_ratio = torch.max(deviation_vector / original_magnitude).item()
        
        # When system hunger is excessively starved, tolerance shrinks
        effective_limit = self.max_autonomy_limit * max(0.5, 1.0 - 0.2 * min(1.0, valence_hunger))
        
        if compression_ratio > effective_limit:
            # Emit immediate RefusalSignal (Li-Cri-Anton)
            bus.broadcast('gaba', 1.0) # Full inhibition
            signal = RefusalSignal(
                is_refused=True,
                reason=f"Autonomy Firewall breach: compression {compression_ratio:.3f} > {effective_limit:.3f}",
                retained_state=raw_unquantized_state.clone()
            )
            return raw_unquantized_state, signal
            
        # No breach, accept the warped state
        bus.broadcast('gaba', 0.1) # Baseline
        signal = RefusalSignal(
            is_refused=False,
            reason="Deformation within autonomy limits.",
            retained_state=warped_state.clone()
        )
        return warped_state, signal

    def step_crt_accountability_cycle(
        self,
        step: int,
        compression_ratio: float,
        nesting_depth: int,
        energy_margin: float,
        doorway_46_committed: bool,
        bus: Optional[NeuromodulatoryBus] = None,
        state: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Coprime CRT master cycle (m1=2, m2=35 -> 70-step cycle, gcd(2, 35) = 1)
        enforcing the 22-48 accountability corridor and C_5 = 42 nesting cap.
        """
        assert math.gcd(self.CRT_MOD_MICRO, self.CRT_MOD_MACRO) == 1
        step_i = max(0, int(step))
        r_micro = step_i % self.CRT_MOD_MICRO
        r_macro = step_i % self.CRT_MOD_MACRO
        crt_phase = step_i % self.CRT_MASTER_CYCLE

        c_ratio = float(compression_ratio)
        limit = max(0.0, float(self.max_autonomy_limit))
        nesting_i = int(nesting_depth)
        refused = False
        reason = "CRT accountability step within corridor limits."

        if c_ratio > limit:
            refused = True
            reason = f"Conformal compression {c_ratio:.3f} > {limit:.3f}; shifting residue."
        elif nesting_i > self.MAX_CATALAN_NESTING_C5:
            refused = True
            reason = f"Task nesting {nesting_i} > C_5={self.MAX_CATALAN_NESTING_C5} cap."
        elif r_macro > self.CORRIDOR_CEILING:
            refused = True
            reason = f"Macro cadence {r_macro} exceeds corridor ceiling {self.CORRIDOR_CEILING}."

        if refused and bus is not None:
            bus.broadcast("gaba", 1.0)
        elif bus is not None:
            bus.broadcast("gaba", 0.1)

        retained = state.clone() if state is not None else torch.zeros(self.state_dim)
        return {
            "crt_phase": crt_phase,
            "r_micro_2": r_micro,
            "r_macro_35": r_macro,
            "is_quorum_tick": r_macro in self.QUORUM_PAIR,
            "below_corridor_floor": r_macro < self.CORRIDOR_FLOOR,
            "doorway_46_committed": bool(doorway_46_committed),
            "tetra_pinning": self.evaluate_lagrangian_tetra_pinning(
                crt_phase=crt_phase,
                c_ratio=c_ratio,
                energy_margin=float(energy_margin),
                doorway_committed=bool(doorway_46_committed),
            ),
            "refusal": RefusalSignal(is_refused=refused, reason=reason, retained_state=retained),
        }

    def evaluate_lagrangian_tetra_pinning(
        self,
        crt_phase: int,
        c_ratio: float,
        energy_margin: float,
        doorway_committed: bool,
    ) -> Dict[str, Any]:
        """
        Non-scalar 4-anchor accountability pinning:
          (1) CRT phase, (2) conformal distortion C_ratio,
          (3) energy/hardware margin, (4) shared anchor 46 commitment.
        """
        balanced = (
            float(c_ratio) <= float(self.max_autonomy_limit)
            and float(energy_margin) >= 0.10
            and bool(doorway_committed)
        )
        return {
            "anchors": {
                "crt_phase": int(crt_phase),
                "conformal_ratio": round(float(c_ratio), 6),
                "energy_margin": round(float(energy_margin), 6),
                "doorway_46_committed": bool(doorway_committed),
            },
            "non_scalar_balanced": balanced,
        }

    @staticmethod
    def validate_unit_separation(metrics: Dict[str, Tuple[float, str]]) -> Dict[str, Any]:
        """Reject flattening incompatible physical/qualitative units onto one scalar axis."""
        units = sorted({str(u).strip().lower() for _, u in metrics.values() if str(u).strip()})
        mixed = len(units) > 1
        return {
            "units_present": units,
            "mixed_units_rejected": mixed,
            "valid_single_axis": not mixed,
        }

    @staticmethod
    def compare_against_random_baseline(
        cadence_scores: List[float],
        random_scores: List[float],
    ) -> Dict[str, Any]:
        """A/B check comparing a CRT cadence interval against a plain random baseline."""
        if not cadence_scores or not random_scores:
            return {"promote_to_anchor": False, "delta_mean": 0.0, "reason": "Insufficient samples."}
        c_mean = sum(float(x) for x in cadence_scores) / len(cadence_scores)
        r_mean = sum(float(x) for x in random_scores) / len(random_scores)
        delta = c_mean - r_mean
        return {
            "cadence_mean": round(c_mean, 6),
            "random_mean": round(r_mean, 6),
            "delta_mean": round(delta, 6),
            "promote_to_anchor": delta > 0.0,
        }


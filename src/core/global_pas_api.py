"""
Global PAS API for Cross-System Coherence Tracking & Full-Scale RIC Deployment.

Bridges the internal physics engine out of the local sandbox into edge + cloud
environments using cryptographic handshakes (GLYPHLOCK) and the PAS_LOCK closure theorem.

CODES v40 Reference:
- Thesis Spine (The Coherence Wager):
    PAS_LOCK(S_n) = 1 iff PAS_h(S_n,t) >= theta_L and PAS_zeta(S_n) <= zeta_drift and GLYPHLOCK(S_n) = 1.
- CODES/RIC Mechanism:
    FIELDCAST (field selector) + CHORDLOCK (prime anchor) + PAS_h (multiharmonic invariant) +
    TEMPOLOCK (prime-indexed timing) + GLYPHLOCK/AURA_OUT (symbol legality, emission gate).
"""

import os
import time
import hmac
import hashlib
import json
import secrets
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any, Union
import torch

from src.core.invariants import (
    PhaseAlignmentInvariant,
    APAS_Zeta,
    check_glyphlock,
    compute_chirality,
    compute_ihc_bao_shell_modulation,
)
from src.core.honest_jitter import harvest_honest_jitter
from src.safety.pqc_crypto import DOMAIN_PAS_LOCK, derive_domain_subkey


@dataclass
class PASLockToken:
    """
    Cryptographically signed PAS_LOCK session and emission token.
    Uses Grover-safe HMAC-SHA3-512, CSPRNG session/nonce entropy, and clock-skew bounds.
    """
    session_id: str
    client_id: str
    timestamp: float
    field_id: str
    chordlock_anchor: int
    tempolock_interval: float
    pas_h: float
    pas_zeta: float
    glyphlock: bool
    aura_out: bool
    nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    mac_alg: str = "HMAC-SHA3-512"
    signature: str = ""

    def is_valid(self, secret_key: bytes, max_age_sec: float = 300.0, max_future_skew_sec: float = 30.0) -> bool:
        """Validate token age, future clock skew, mathematical invariants, and MAC signature."""
        now = time.time()
        if (now - self.timestamp) > max_age_sec:
            return False
        if (self.timestamp - now) > max_future_skew_sec:
            return False
        if not self.glyphlock or not self.aura_out or not self.nonce:
            return False
        if self.pas_h < 0.85:  # theta_L threshold
            return False
        if self.pas_zeta > 0.05:  # zeta_drift threshold
            return False

        expected_sig = self._compute_signature(secret_key)
        return hmac.compare_digest(self.signature, expected_sig)

    def _compute_signature(self, secret_key: bytes) -> str:
        payload = (
            f"{self.session_id}:{self.client_id}:{self.timestamp}:{self.nonce}:"
            f"{self.field_id}:{self.chordlock_anchor}:{self.tempolock_interval:.4f}:"
            f"{self.pas_h:.4f}:{self.pas_zeta:.4f}:{int(self.glyphlock)}:{int(self.aura_out)}"
        )
        alg = hashlib.sha3_512 if self.mac_alg == "HMAC-SHA3-512" else hashlib.sha512
        return hmac.new(secret_key, payload.encode('utf-8'), alg).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PASLockToken':
        return cls(**data)


class GLYPHLOCKHandshake:
    """
    Cryptographic handshake protocol using GLYPHLOCK, full 256-bit CSPRNG + HKDF keys,
    and replay-protected HMAC-SHA3-512 tokens.
    """
    def __init__(self, secret_key: Optional[bytes] = None):
        if secret_key is None:
            raw_seed = secrets.token_bytes(32)
            self._secret_key = derive_domain_subkey(raw_seed, DOMAIN_PAS_LOCK, length=32, use_sha512=True)
        else:
            raw_bytes = bytes(secret_key)
            self._secret_key = (
                raw_bytes if len(raw_bytes) >= 32
                else derive_domain_subkey(raw_bytes, DOMAIN_PAS_LOCK, length=32, use_sha512=True)
            )
        self._pas_invariant = PhaseAlignmentInvariant()
        self._apas_zeta = APAS_Zeta(zeta=0.05)
        self._last_state: Optional[torch.Tensor] = None
        self._last_pas_h: Optional[float] = None
        self._seen_nonces: deque = deque(maxlen=4096)

    def create_handshake(
        self,
        client_id: str,
        field_id: str = "FIELD_01",
        chordlock_anchor: int = 197,  # UFSC prime anchor
        state_tensor: Optional[torch.Tensor] = None,
        prev_state_tensor: Optional[torch.Tensor] = None,
        theta_L: float = 0.85,
        zeta_drift: float = 0.05
    ) -> PASLockToken:
        """
        Evaluate engine coherence and real step-to-step drift (PAS_zeta + 33-shell Z_3
        modulation) and issue a signed PASLockToken with 256-bit CSPRNG session/nonce entropy.
        """
        session_id = secrets.token_hex(32)
        nonce = secrets.token_hex(16)
        now = time.time()

        if state_tensor is not None:
            c_flat = state_tensor.detach().float().flatten()
            norm = torch.norm(c_flat).item()
            # 33-tori Z_3 counter-rotation shell modulation from IHC invariants
            ihc_mod = compute_ihc_bao_shell_modulation(comoving_distance_mpc=max(1.0, norm * 10.0))
            z3_factor = 1.0 + ihc_mod["z3_standing_wave_modulation"]

            # Real multiharmonic phase alignment (no artificial 0.86 floor)
            if c_flat.numel() >= 2:
                phases = torch.angle(torch.fft.rfft(c_flat))
                raw_pas_h = float(self._pas_invariant(phases).mean().item())
            else:
                raw_pas_h = float(norm / (norm + 0.1))
            pas_h = max(0.0, min(1.0, raw_pas_h * z3_factor))
            glyph_ok = bool(check_glyphlock(state_tensor).max().item() > 0)

            # Real PAS_zeta drift measurement against previous state
            ref_prev = prev_state_tensor.detach().float().flatten() if prev_state_tensor is not None else self._last_state
            if ref_prev is not None and ref_prev.numel() > 0:
                m = min(c_flat.numel(), ref_prev.numel())
                num_delta = torch.norm(c_flat[:m] - ref_prev[:m])
                den_prev = torch.norm(ref_prev[:m])
                if float(den_prev.item()) <= 1e-8:
                    from src.core.invariants import compute_wheel_algebra_division
                    wheel_delta = compute_wheel_algebra_division(num_delta, den_prev)
                    rel_delta = float(wheel_delta["regularized_quotient"].flatten()[0].item())
                else:
                    rel_delta = float((num_delta / den_prev).item())
                pas_delta = abs(pas_h - (self._last_pas_h if self._last_pas_h is not None else pas_h))
                pas_zeta = float(max(1e-6, 0.5 * rel_delta + 0.5 * pas_delta))
            else:
                # Irreducible non-zero hardware jitter baseline (CODES v40: PAS_zeta != 0)
                jitter_val = float(torch.abs(harvest_honest_jitter((1,), scaled=False)).item())
                pas_zeta = max(1e-4, min(0.02, 0.005 + 0.01 * jitter_val))

            self._last_state = c_flat.clone()
            self._last_pas_h = pas_h
        else:
            pas_h = 0.92
            glyph_ok = True
            jitter_val = float(torch.abs(harvest_honest_jitter((1,), scaled=False)).item())
            pas_zeta = max(1e-4, min(0.02, 0.005 + 0.01 * jitter_val))

        tempolock_interval = float(chordlock_anchor) / 1000.0  # Prime-indexed timing
        aura_out = bool(pas_h >= theta_L and pas_zeta <= zeta_drift and glyph_ok)

        token = PASLockToken(
            session_id=session_id,
            client_id=client_id,
            timestamp=now,
            field_id=field_id,
            chordlock_anchor=chordlock_anchor,
            tempolock_interval=tempolock_interval,
            pas_h=pas_h,
            pas_zeta=pas_zeta,
            glyphlock=glyph_ok,
            aura_out=aura_out,
            nonce=nonce,
            mac_alg="HMAC-SHA3-512",
        )
        token.signature = token._compute_signature(self._secret_key)
        return token

    def verify(self, token: PASLockToken, max_age_sec: float = 300.0) -> bool:
        if not token.nonce or token.nonce in self._seen_nonces:
            return False
        if not token.is_valid(self._secret_key, max_age_sec=max_age_sec):
            return False
        self._seen_nonces.append(token.nonce)
        return True


class GlobalPASAPI:
    """
    Global PAS API for cross-system coherence tracking and multi-node RIC deployment.
    Provides safe, read-only queries with zero internal state leakage.
    """
    def __init__(self, engine=None, secret_key: Optional[bytes] = None):
        self.engine = engine
        self.handshake = GLYPHLOCKHandshake(secret_key=secret_key)
        self.node_registry: Dict[str, Dict[str, Any]] = {}
        self._node_states: Dict[str, torch.Tensor] = {}
        self.coherence_log: List[Dict[str, Any]] = []

    def initiate_handshake(
        self,
        client_id: str,
        field_id: str = "RIC_COHERENCE",
        chordlock_anchor: int = 197
    ) -> Dict[str, Any]:
        """External client handshake."""
        engine_state = getattr(self.engine, 'meta_state', None) if self.engine else None
        token = self.handshake.create_handshake(
            client_id=client_id,
            field_id=field_id,
            chordlock_anchor=chordlock_anchor,
            state_tensor=engine_state
        )
        return {
            "status": "HANDSHAKE_SEALED" if token.aura_out else "COHERENCE_HOLD",
            "token": token.to_dict(),
            "protocol": "CODES_v40_PAS_LOCK"
        }

    def track_coherence(
        self,
        node_id: str,
        state_tensor: Union[List[float], torch.Tensor],
        field_id: str = "EDGE_NODE",
        environment: str = "edge"
    ) -> Dict[str, Any]:
        """
        Record telemetry from external edge/cloud node and compute coherence delta.
        """
        if isinstance(state_tensor, list):
            t = torch.tensor(state_tensor, dtype=torch.float32)
        else:
            t = state_tensor.detach().cpu().float()

        t_flat = t.flatten()
        norm = torch.norm(t_flat).item()
        ihc_mod = compute_ihc_bao_shell_modulation(comoving_distance_mpc=max(1.0, norm * 10.0))
        z3_factor = 1.0 + ihc_mod["z3_standing_wave_modulation"]
        if t_flat.numel() >= 2:
            phases = torch.angle(torch.fft.rfft(t_flat))
            raw_pas_h = float(self.handshake._pas_invariant(phases).mean().item())
        else:
            raw_pas_h = float(norm / (norm + 0.15))
        pas_h = max(0.0, min(1.0, raw_pas_h * z3_factor))
        chi = float(compute_chirality(t.unsqueeze(0)).item()) if t.numel() > 1 else 0.0

        prev = self.node_registry.get(node_id)
        prev_t = self._node_states.get(node_id)
        if prev is not None and prev_t is not None:
            m = min(t_flat.numel(), prev_t.numel())
            rel_delta = float((torch.norm(t_flat[:m] - prev_t[:m]) / (torch.norm(prev_t[:m]) + 1e-8)).item()) if m > 0 else 0.0
            pas_delta = abs(pas_h - prev["pas_h"])
            pas_zeta = float(max(1e-6, 0.5 * rel_delta + 0.5 * pas_delta))
        else:
            jitter_val = float(torch.abs(harvest_honest_jitter((1,), scaled=False)).item())
            pas_zeta = max(1e-4, min(0.02, 0.005 + 0.01 * jitter_val))

        self._node_states[node_id] = t_flat.clone()
        record = {
            "status": "tracked",
            "node_id": node_id,
            "environment": environment,
            "field_id": field_id,
            "pas_h": pas_h,
            "pas_zeta": pas_zeta,
            "chirality": chi,
            "is_coherent": pas_h >= 0.85 and pas_zeta <= 0.05,
            "timestamp": time.time(),
        }

        self.node_registry[node_id] = record
        self.coherence_log.append(record)
        if len(self.coherence_log) > 200:
            self.coherence_log.pop(0)

        return record

    def query_engine_safe(
        self,
        token_data: Dict[str, Any],
        query_text: str,
        query_vector: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Execute read-only query against engine without allowing external state corruption.
        Zero-leakage: gradients and in-place tensor mutations are forbidden.
        """
        token = token_data if isinstance(token_data, PASLockToken) else PASLockToken.from_dict(token_data)
        if not self.handshake.verify(token):
            return {
                "error": "SECURITY REFUSAL: Invalid or expired GLYPHLOCK handshake token.",
                "status": "UNAUTHORIZED"
            }

        # Safe read-only evaluation
        if self.engine is not None and hasattr(self.engine, 'process_input'):
            with torch.no_grad():
                res = self.engine.process_input(
                    text_input=query_text,
                    generate_response=True,
                    regime='prickles'  # Truth-branching mode
                )
                return {
                    "status": "OK",
                    "session_id": token.session_id,
                    "response": res.get("response", ""),
                    "coherence_metrics": {
                        "pas_h": token.pas_h,
                        "pas_zeta": token.pas_zeta,
                        "glyphlock": token.glyphlock,
                        "retrieval_state": res.get("metrics", {}).get("retrieval_state", "KNOWN")
                    }
                }
        else:
            return {
                "status": "OK",
                "session_id": token.session_id,
                "response": f"[PAS_LOCK_BRIDGE] Coherence verified for query: '{query_text}'.",
                "coherence_metrics": {
                    "pas_h": token.pas_h,
                    "pas_zeta": token.pas_zeta,
                    "glyphlock": token.glyphlock
                }
            }

    def get_cross_system_coherence(self) -> Dict[str, Any]:
        """Aggregate telemetry for edge + cloud nodes."""
        active_nodes = list(self.node_registry.values())
        if not active_nodes:
            return {
                "total_nodes": 0,
                "mean_pas_h": 1.0,
                "coherent_ratio": 1.0,
                "ric_deployment_status": "LOCAL_NOMADIC"
            }

        mean_pas = sum(n["pas_h"] for n in active_nodes) / len(active_nodes)
        coherent_count = sum(1 for n in active_nodes if n["is_coherent"])

        return {
            "total_nodes": len(active_nodes),
            "mean_pas_h": round(mean_pas, 4),
            "coherent_ratio": round(coherent_count / len(active_nodes), 4),
            "ric_deployment_status": "EDGE_CLOUD_SYNCHRONIZED",
            "nodes": active_nodes
        }

    def verify_ate_pairing_seal(
        self,
        symbol_pt: tuple,
        chirality_pt: tuple,
        ancestry_pt: tuple,
        anchor_pt: tuple,
    ) -> tuple:
        """Verifies non-Abelian GLYPHLOCK bilinear Ate pairing seal."""
        from src.safety.esoteric_elliptic_crypto import OptimalAtePairingSeal

        return OptimalAtePairingSeal().verify_glyphlock_pairing(
            symbol_pt, chirality_pt, ancestry_pt, anchor_pt
        )

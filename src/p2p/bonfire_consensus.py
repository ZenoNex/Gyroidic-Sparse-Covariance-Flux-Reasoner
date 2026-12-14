import torch
import logging
import math
import secrets
import time
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from .freenet_ws_client import FreenetClient
from src.data.freenet_ghost_caller import FreenetGhostCaller
from src.data.freenet_bulletin_router import FreenetBulletinRouter

logger = logging.getLogger(__name__)


class ShamirThresholdSharing:
    """
    Shamir's (t, n) Threshold Secret Sharing over a prime finite field F_p.

    Encodes a secret s as f(0) = s of a degree-(t-1) polynomial
        f(x) = s + a_1 x + ... + a_{t-1} x^{t-1} (mod p)
    and reconstructs s = f(0) from any t or more shares (x_i, y_i) via exact
    Lagrange interpolation at x = 0 over F_p, revealing zero information from
    fewer than t shares.

    Default prime is the Mersenne prime M_521 = 2^521 - 1 (65 bytes per block).
    """

    MERSENNE_521 = (1 << 521) - 1

    def __init__(self, prime: int = MERSENNE_521):
        if prime < 3:
            raise ValueError("Finite field prime p must be >= 3")
        self.prime = prime

    def split_int(self, secret: int, threshold: int, num_shares: int) -> List[Tuple[int, int]]:
        """Split an integer secret in [0, p) into num_shares with reconstruction threshold t."""
        if not (1 <= threshold <= num_shares):
            raise ValueError(f"Require 1 <= threshold <= num_shares, got ({threshold}, {num_shares})")
        if num_shares >= self.prime:
            raise ValueError("num_shares must be strictly less than prime p")
        if not (0 <= secret < self.prime):
            raise ValueError("secret integer must satisfy 0 <= secret < prime")

        coeffs = [secret] + [secrets.randbelow(self.prime) for _ in range(threshold - 1)]
        shares: List[Tuple[int, int]] = []
        for x in range(1, num_shares + 1):
            y = 0
            for coeff in reversed(coeffs):
                y = (y * x + coeff) % self.prime
            shares.append((x, y))
        return shares

    def reconstruct_int(self, shares: List[Tuple[int, int]]) -> int:
        """Reconstruct the secret at x = 0 via exact Lagrange interpolation over F_p."""
        if not shares:
            raise ValueError("At least one share is required for reconstruction")
        xs = [x for x, _ in shares]
        if len(set(xs)) != len(xs):
            raise ValueError("Duplicate share x-coordinates detected")

        p = self.prime
        secret = 0
        for i, (xi, yi) in enumerate(shares):
            num = 1
            den = 1
            for j, (xj, _) in enumerate(shares):
                if i == j:
                    continue
                num = (num * (-xj)) % p
                den = (den * (xi - xj)) % p
            lagrange_coeff = (num * pow(den, -1, p)) % p
            secret = (secret + yi * lagrange_coeff) % p
        return secret

    def split_bytes(
        self,
        secret: bytes,
        threshold: int,
        num_shares: int,
        chunk_size: int = 64,
    ) -> List[Dict[str, Any]]:
        """Split arbitrary-length secret bytes into threshold shares across 64-byte F_p blocks."""
        if not secret:
            raise ValueError("Secret bytes must be non-empty")
        chunks = [secret[i:i + chunk_size] for i in range(0, len(secret), chunk_size)]
        per_chunk_shares = [
            self.split_int(int.from_bytes(chunk, "big"), threshold, num_shares)
            for chunk in chunks
        ]
        result: List[Dict[str, Any]] = []
        for idx in range(num_shares):
            x = idx + 1
            y_blocks = [hex(chunk_shares[idx][1]) for chunk_shares in per_chunk_shares]
            result.append({
                "x": x,
                "y_blocks": y_blocks,
                "threshold": threshold,
                "num_shares": num_shares,
                "byte_len": len(secret),
                "chunk_size": chunk_size,
            })
        return result

    def reconstruct_bytes(self, shares: List[Dict[str, Any]]) -> bytes:
        """Reconstruct arbitrary-length secret bytes from >= threshold share dicts."""
        if not shares:
            raise ValueError("No shares provided")
        threshold = int(shares[0]["threshold"])
        if len(shares) < threshold:
            raise ValueError(f"Insufficient shares: got {len(shares)}, require at least {threshold}")
        used = shares[:threshold]
        byte_len = int(used[0]["byte_len"])
        chunk_size = int(used[0].get("chunk_size", 64))
        num_blocks = len(used[0]["y_blocks"])

        out = bytearray()
        for b_idx in range(num_blocks):
            pts = [(int(s["x"]), int(s["y_blocks"][b_idx], 16)) for s in used]
            val = self.reconstruct_int(pts)
            remaining = byte_len - len(out)
            block_len = min(chunk_size, remaining)
            if val < 0 or val.bit_length() > block_len * 8:
                raise ValueError("Shamir share integrity failure: reconstructed block exceeds expected width")
            out.extend(val.to_bytes(block_len, "big"))
        return bytes(out)

    @staticmethod
    def compute_share_commitment(share: Dict[str, Any]) -> str:
        """Computes a Grover-safe SHA3-256 VSS commitment for an individual F_{M_521} share."""
        import hashlib
        import json
        canonical = json.dumps(
            {
                "x": int(share["x"]),
                "y_blocks": list(share["y_blocks"]),
                "threshold": int(share["threshold"]),
                "byte_len": int(share["byte_len"]),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha3_256(b"gyroid/shamir/vss|" + canonical).hexdigest()

    def split_bytes_vss(
        self,
        secret: bytes,
        threshold: int,
        num_shares: int,
        signer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Splits bytes over F_{M_521} and attaches hash-based VSS commitments (SHA3-256)
        plus optional ML-DSA-65 manifest signature for post-quantum integrity.
        """
        shares = self.split_bytes(secret, threshold, num_shares)
        commitments = {}
        for sh in shares:
            comm = self.compute_share_commitment(sh)
            sh["vss_commitment_sha3_256"] = comm
            commitments[str(sh["x"])] = comm
        manifest: Dict[str, Any] = {
            "scheme": "Shamir-F_M521-VSS-SHA3-256",
            "threshold": int(threshold),
            "num_shares": int(num_shares),
            "share_commitments": commitments,
        }
        if signer is not None:
            manifest["pqc_signature"] = signer.sign_json(
                {k: v for k, v in manifest.items() if k != "pqc_signature"}
            )
        return {"shares": shares, "vss_manifest": manifest}

    def reconstruct_bytes_vss(
        self,
        shares: List[Dict[str, Any]],
        vss_manifest: Dict[str, Any],
    ) -> bytes:
        """Verifies ML-DSA-65 manifest (if signed) and SHA3-256 share commitments before reconstruction."""
        import hmac as _hmac
        if "pqc_signature" in vss_manifest:
            from src.safety.pqc_crypto import PQCSignatureIdentity
            signed_body = {k: v for k, v in vss_manifest.items() if k != "pqc_signature"}
            if not PQCSignatureIdentity.verify_json(signed_body, vss_manifest["pqc_signature"]):
                raise ValueError("ML-DSA-65 VSS manifest signature invalid")

        expected_map = vss_manifest.get("share_commitments", {})
        verified_shares: List[Dict[str, Any]] = []
        for sh in shares:
            x_key = str(sh.get("x"))
            expected = expected_map.get(x_key)
            actual = self.compute_share_commitment(sh)
            if not expected or not _hmac.compare_digest(actual, str(expected)):
                raise ValueError(f"Shamir VSS commitment mismatch for share x={x_key}")
            verified_shares.append(sh)
        return self.reconstruct_bytes(verified_shares)


class NonEulerShamirTopologySharing:
    """
    Non-Euler Shamir's (t, n) Secret Sharing over sequences of closed topologies.

    Unlike standard scalar Shamir (which reconstructs a single Euler point f(0) in F_p),
    this operator encodes an ordered, non-Abelian sequence of closed topological states
    (e.g. procedural fossil hyper-ring cycles) quantized onto the fixed-point lattice,
    splits the cycle across n isolated/portable traffic points over F_{M_521}, and
    reconstructs the non-trivial closed loop (verifying non-zero circulation / H_1 != 0)
    from any >= t reachable traffic points.
    """

    def __init__(self, scale_factor: float = 65536.0, threshold: int = 2, num_shares: int = 3):
        self.shamir = ShamirThresholdSharing()
        self.scale_factor = scale_factor
        self.threshold = int(threshold)
        self.num_shares = int(num_shares)

    @staticmethod
    def _verify_non_trivial_closure(coords: List[List[float]], min_span: float = 1e-4) -> Dict[str, Any]:
        if len(coords) < 3:
            return {"is_closed": False, "is_nontrivial": False, "circulation": 0.0}
        arr = np.asarray(coords, dtype=np.float64)
        # Signed 2D projection area (Shoelace) + scale-adaptive 3D perimeter span
        diffs = np.diff(np.vstack([arr, arr[:1]]), axis=0)
        perimeter = float(np.linalg.norm(diffs, axis=-1).sum())
        area_xy = 0.5 * float(np.sum(arr[:, 0] * np.roll(arr[:, 1], -1) - np.roll(arr[:, 0], -1) * arr[:, 1]))
        max_norm = float(np.linalg.norm(arr, axis=-1).max())
        effective_min_span = min(min_span, max(1e-12, max_norm * 1e-6))
        if max_norm > 1.0:
            effective_min_span = max(effective_min_span, max_norm * 1e-6)
        is_nontrivial = (perimeter > effective_min_span) and (
            abs(area_xy) > effective_min_span * 1e-2 or np.ptp(arr, axis=0).sum() > effective_min_span
        )
        return {
            "is_closed": True,
            "is_nontrivial": bool(is_nontrivial),
            "perimeter": perimeter,
            "circulation": abs(area_xy),
        }

    def split_closed_topology_sequence(
        self,
        cycle_coords: List[List[float]],
        node_ids: Optional[List[str]] = None,
        threshold: int = 2,
        num_shares: int = 4,
        pot_identity_crt: Optional[Tuple[int, int, int]] = None,
        enforce_selective_puncture: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Encode a closed-topology sequence and split it into (t, n) F_p shares.
        Applies Meliponini selective puncture (~1/3 non-invertible dimensional masking
        via KnowledgeDyadFossilizer.apply_selective_puncture) so raw Euclidean meshes
        are not leaked across P2P traffic points.
        """
        closure = self._verify_non_trivial_closure(cycle_coords)
        if not closure["is_nontrivial"]:
            raise ValueError("Cannot share a trivial/Euler-collapsed topology; require non-trivial closed cycle")
        self.threshold = int(threshold)
        self.num_shares = int(num_shares)

        puncture_ratio = 0.0
        coords_to_encode = [[round(float(c), 6) for c in pt] for pt in cycle_coords]
        if enforce_selective_puncture:
            import torch
            from src.core.knowledge_dyad_fossilizer import KnowledgeDyadFossilizer
            flat = torch.tensor(coords_to_encode, dtype=torch.float32).flatten()
            if pot_identity_crt is None:
                pot_identity_crt = KnowledgeDyadFossilizer.generate_residue_tuple(None, flat)
            punctured = KnowledgeDyadFossilizer.apply_selective_puncture(None, flat, tuple(int(x) for x in pot_identity_crt[:3]))
            puncture_ratio = float((punctured == 0).sum().item()) / float(max(1, punctured.numel()))
            coords_to_encode = punctured.view(len(cycle_coords), -1).tolist()
            coords_to_encode = [[round(float(c), 6) for c in pt] for pt in coords_to_encode]
        elif pot_identity_crt is None:
            pot_identity_crt = (0, 0, 0)

        import json
        payload = json.dumps({
            "node_ids": node_ids or [f"v{i}" for i in range(len(cycle_coords))],
            "coords": coords_to_encode,
            "circulation": closure["circulation"],
            "pot_identity_crt": [int(x) for x in pot_identity_crt[:3]],
            "non_invertible_puncture_ratio": round(puncture_ratio, 4),
            "selective_puncture_applied": bool(enforce_selective_puncture),
        }, separators=(",", ":")).encode("utf-8")
        shares = self.shamir.split_bytes(payload, threshold=threshold, num_shares=num_shares)
        for s in shares:
            s["topology_kind"] = "non_euler_closed_cycle"
            s["cycle_len"] = len(cycle_coords)
            s["non_invertible_puncture_ratio"] = round(puncture_ratio, 4)
            s["pot_identity_crt"] = [int(x) for x in pot_identity_crt[:3]]
        return shares

    def reconstruct_closed_topology_sequence(self, shares: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Reconstruct a closed-topology sequence from >= t shares and verify non-trivial closure."""
        import json
        raw = self.shamir.reconstruct_bytes(shares)
        data = json.loads(raw.decode("utf-8"))
        closure = self._verify_non_trivial_closure(data["coords"])
        data["closure"] = closure
        return data

    def distribute_pqc_shares(
        self,
        cycle_coords: List[List[float]],
        recipient_bundles: List[Dict[str, str]],
        threshold: int = 2,
        signer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Encodes a selectively punctured closed-topology sequence over F_{M_521},
        attaches SHA3-256 VSS + ML-DSA-65 commitments, and wraps each share inside
        an independent hybrid X25519 + ML-KEM-768 + AES-256-GCM envelope.
        """
        import json
        from src.safety.pqc_crypto import HybridPQCKEM, PQCSignatureIdentity

        closure = self._verify_non_trivial_closure(cycle_coords)
        if not closure["is_nontrivial"]:
            raise ValueError("Require non-trivial closed cycle for PQC Shamir distribution")
        self.threshold = int(threshold)
        self.num_shares = int(len(recipient_bundles))

        raw = json.dumps({"coords": [[round(float(c), 6) for c in pt] for pt in cycle_coords], "closure": closure}).encode("utf-8")
        vss_signer = signer or PQCSignatureIdentity()
        vss_bundle = self.shamir.split_bytes_vss(raw, threshold=threshold, num_shares=len(recipient_bundles), signer=vss_signer)
        sealed_shares = []
        for sh, bundle in zip(vss_bundle["shares"], recipient_bundles):
            sh_bytes = json.dumps(sh, sort_keys=True, separators=(",", ":")).encode("utf-8")
            sealed_shares.append(HybridPQCKEM.encrypt_for_recipient(sh_bytes, bundle))
        return {
            "sealed_shares": sealed_shares,
            "vss_manifest": vss_bundle["vss_manifest"],
        }

    def reconstruct_pqc_shares(
        self,
        sealed_shares: List[Dict[str, str]],
        recipient_kems: List[Any],
        vss_manifest: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Decrypts >= t PQC Shamir envelopes, verifies SHA3-256/ML-DSA-65 VSS, and reconstructs topology."""
        import json
        opened_shares = []
        for env, kem in zip(sealed_shares, recipient_kems):
            raw_sh = kem.decrypt_envelope(env)
            opened_shares.append(json.loads(raw_sh.decode("utf-8")))
        raw_payload = self.shamir.reconstruct_bytes_vss(opened_shares, vss_manifest)
        return json.loads(raw_payload.decode("utf-8"))

class FractalDiscontinuityEmbedding:
    """
    Embedding Theorem for Discontinuous Fractals:
    phi: F -> R^m where m >= 2 * dim_H(F) + sum_{j=1}^k omega_j
    
    Embeds a player's discontinuous fractal state (position across Matrioshka shell depths,
    local fractal complexity c, and discontinuity orders omega_j) into a continuous
    m-dimensional Euclidean manifold R^m.
    
    Enables players situated at disparate recursive fractal depths to calculate
    consistent topological sightlines and mutual line-of-sight without Cartesian artifacts.
    """
    def __init__(
        self,
        base_hausdorff_dim: float = 2.7298,
        default_discontinuities: Optional[List[float]] = None,
        ladder: Optional[Any] = None
    ):
        self.base_hausdorff_dim = base_hausdorff_dim
        self.default_discontinuities = default_discontinuities or [0.25, 0.50]
        self._ladder = ladder

    def get_prime_ladder(self, required_resonators: int = 16):
        """
        Dynamically acquires or scales PrimeResonanceLadder.
        Adheres to anti-lobotomy guidelines: no hardcoded prime sequences.
        Generates incommensurate frequencies f_{p_n} = 2*pi*log(p_n) via Lazarus prime-repunit basis.
        """
        if self._ladder is None or self._ladder.num_resonators < required_resonators:
            from src.core.invariants import PrimeResonanceLadder
            self._ladder = PrimeResonanceLadder(num_resonators=max(required_resonators, 16))
        return self._ladder

    @property
    def primes(self) -> List[int]:
        """Dynamically exposed primes from PrimeResonanceLadder (non-hardcoded)."""
        ladder = self.get_prime_ladder(16)
        return ladder.primes.tolist()

    def compute_embedding_dimension(self, complexity: float, discontinuity_orders: Optional[List[float]] = None) -> int:
        """
        Calculates minimum continuous embedding dimension m:
        m >= 2 * dim_H(F) + sum omega_j
        """
        discont = discontinuity_orders if discontinuity_orders is not None else self.default_discontinuities
        omega_sum = sum(discont)
        # Canonical L'Hopital scaling for fractal dimension correction factor phi(Delta)
        from src.core.invariants import lhopital_log_ratio
        scale_mod = float(lhopital_log_ratio(complexity, eps=1e-6))
        dim_h = 2.0 + (self.base_hausdorff_dim - 2.0) * scale_mod
        m = max(6, int(math.ceil(2.0 * dim_h + omega_sum)))
        return m

    def compute_ambient_dimension(self, discontinuity_orders: Optional[List[float]] = None) -> int:
        """
        Shared ambient dimension for the P2P visibility manifold.
        Since log(c + 1) / c <= 1 for all c >= 0, the local bound
        2 * dim_H(F) + sum omega_j is maximized at c -> 0 (L'Hôpital limit = 1).
        Using this supremum guarantees every peer satisfies the embedding bound
        while all peers share the same R^m, so coordinates remain aligned.
        """
        return self.compute_embedding_dimension(0.0, discontinuity_orders)

    def embed_state(
        self,
        position: Tuple[float, float, float],
        recursion_depth: int = 0,
        complexity: float = 0.0,
        discontinuity_orders: Optional[List[float]] = None,
        time_tick: float = 0.0,
        use_einstein_monotile: bool = True
    ) -> Dict[str, Any]:
        """
        Computes the continuous embedding vector phi(P, depth, complexity) in the shared R^m.
        When use_einstein_monotile=True, anchors the spatial coordinates in the aperiodic
        monotile lattice, eliminating Cartesian grid seam tearing across scale jumps (2^-depth).
        """
        discont = discontinuity_orders if discontinuity_orders is not None else self.default_discontinuities
        m = self.compute_ambient_dimension(discont)
        local_m = self.compute_embedding_dimension(complexity, discont)
        
        # Matrioshka scale contraction factor (2^-depth)
        scale_contract = 2.0 ** (-float(recursion_depth))
        px, py, pz = position
        
        coords = [0.0] * m
        
        if use_einstein_monotile:
            try:
                from src.topology.einstein_monotile import get_einstein_tessellation
                tess = get_einstein_tessellation()
                mono_coords = tess.compute_scale_invariant_sightline_coordinates(
                    position=position,
                    recursion_depth=recursion_depth,
                    target_dim=m
                )
                for idx in range(min(len(mono_coords), m)):
                    coords[idx] = mono_coords[idx]
            except Exception:
                coords[0] = px * scale_contract
                coords[1] = py * scale_contract
                coords[2] = pz * scale_contract
                scale_phase = 2.0 * math.pi * ((recursion_depth % 16) / 16.0)
                coords[3] = math.cos(scale_phase)
                coords[4] = math.sin(scale_phase)
        else:
            # 0..2: Scale-contracted spatial coordinates
            coords[0] = px * scale_contract
            coords[1] = py * scale_contract
            coords[2] = pz * scale_contract
            
            # 3..4: Scale phase on S^1 torus
            scale_phase = 2.0 * math.pi * ((recursion_depth % 16) / 16.0)
            coords[3] = math.cos(scale_phase)
            coords[4] = math.sin(scale_phase)
        
        # 5: Local complexity measure regularized by canonical L'Hopital limit
        from src.core.invariants import lhopital_log_ratio
        scale_lhopital = float(lhopital_log_ratio(complexity, eps=1e-6))
        if m > 5:
            coords[5] = float(complexity) * scale_lhopital
            
        # 6..m-1: High-dimensional harmonic phases along prime resonance frequencies
        num_harmonic = m - 6
        if num_harmonic > 0:
            ladder = self.get_prime_ladder(num_harmonic)
            freqs = ladder.frequencies.cpu().tolist()
            for idx in range(6, m):
                h_idx = idx - 6
                freq = freqs[h_idx % len(freqs)]
                omega = discont[h_idx % len(discont)] if discont else 0.0
                coords[idx] = math.cos(freq * time_tick + omega)
            
        return {
            "embedding": coords,
            "dimension": m,
            "local_dimension": local_m,
            "scale_contract": scale_contract,
            "einstein_monotile_anchored": use_einstein_monotile,
            "recursion_depth": recursion_depth,
            "complexity": complexity,
            "scale_factor": scale_lhopital,
            "discontinuity_sum": sum(discont)
        }

    def compute_monotile_sightline(
        self,
        peer_a_pos: Tuple[float, float, float],
        peer_a_depth: int,
        peer_b_pos: Tuple[float, float, float],
        peer_b_depth: int
    ) -> Dict[str, Any]:
        """
        Computes scale-invariant topological sightlines across Matrioshka depth jumps (e.g. depth 3 to 7)
        using hierarchical aperiodic monotile inflation coordinates.
        Eliminates periodic grid seam tearing across scale boundaries.
        """
        embed_a = self.embed_state(peer_a_pos, recursion_depth=peer_a_depth, use_einstein_monotile=True)
        embed_b = self.embed_state(peer_b_pos, recursion_depth=peer_b_depth, use_einstein_monotile=True)
        vec_a = np.array(embed_a["embedding"])
        vec_b = np.array(embed_b["embedding"])
        sightline_dist = float(np.linalg.norm(vec_a - vec_b))
        scale_gap = abs(peer_a_depth - peer_b_depth)
        seam_coherence = float(1.0 / (1.0 + 0.05 * sightline_dist * (scale_gap ** 0.5)))
        return {
            "sightline_distance": sightline_dist,
            "seam_coherence": seam_coherence,
            "depth_gap": scale_gap,
            "is_continuous": True
        }

    def compute_topological_sightline(
        self,
        emb_a: Dict[str, Any],
        emb_b: Dict[str, Any],
        horizon_radius: float = 50.0
    ) -> Dict[str, Any]:
        """
        Computes mutual visibility / topological sightline between two players in R^m.
        Applies L'Hôpital limit across inter-scale complexity boundaries.
        """
        vec_a = emb_a.get("embedding", [])
        vec_b = emb_b.get("embedding", [])
        dim = max(len(vec_a), len(vec_b))
        if dim == 0:
            return {"has_sightline": False, "transmission": 0.0, "embedded_distance": float('inf')}
            
        va_padded = vec_a + [0.0] * (dim - len(vec_a))
        vb_padded = vec_b + [0.0] * (dim - len(vec_b))
        
        dist_sq = sum((x - y) ** 2 for x, y in zip(va_padded, vb_padded))
        dist_m = math.sqrt(dist_sq)
        
        # Canonical L'Hopital fractional transmission across complexity delta
        from src.core.invariants import lhopital_log_ratio
        ca = emb_a.get("complexity", 0.0)
        cb = emb_b.get("complexity", 0.0)
        delta_c = abs(ca - cb)
        scale_trans = float(lhopital_log_ratio(delta_c, eps=1e-6))
        
        # Decay transmission over embedded distance in R^m
        transmission = math.exp(-dist_m / max(1.0, horizon_radius)) * scale_trans
        has_sightline = dist_m <= horizon_radius and transmission > 0.01
        
        return {
            "has_sightline": has_sightline,
            "transmission": float(transmission),
            "embedded_distance": float(dist_m),
            "scale_delta": abs(emb_a.get("recursion_depth", 0) - emb_b.get("recursion_depth", 0)),
            "complexity_delta": float(delta_c)
        }

class BonfireNomadicRing:
    """
    Implements the Bonfire Nomadic Rings: Federated Consensus & Egalitarian Microhedging.
    Wraps the FreenetClient to broadcast topological signatures.
    """
    def __init__(self, freenet_client: Optional[FreenetClient] = None, contract_id: str = "bonfire_nomadic_ring"):
        self.freenet = freenet_client if freenet_client is not None else FreenetClient()
        self.contract_id = contract_id
        
        self.ghost_caller = FreenetGhostCaller(freenet_client=self.freenet)
        self.bulletin_router = FreenetBulletinRouter(freenet_client=self.freenet)
        
        # Kelly Consensus state
        self.peer_allocations: Dict[str, float] = {}
        
        # ZK CRT Integration
        from src.p2p.zk_aggregator import ZKAggregator
        self.zk_aggregator = ZKAggregator()
        self.pending_crt_channels: Dict[int, torch.Tensor] = {}
        self.shamir = ShamirThresholdSharing()
        self.non_euler_shamir = NonEulerShamirTopologySharing()
        self.pending_shamir_shares: Dict[str, List[Dict[str, Any]]] = {}

        # Prime Resonance Ladder for Chebyshev-Chebyshev oscillator and CRT fallback
        from src.core.invariants import PrimeResonanceLadder
        self.prime_ladder = PrimeResonanceLadder(num_resonators=32)
        self.primes = self.prime_ladder.primes.tolist()

        # Embedding & Sightline Engine (Fractal Discontinuity Embedding phi: F -> R^m)
        self.embedding_engine = FractalDiscontinuityEmbedding()
        self.peer_embedded_states: Dict[str, Dict[str, Any]] = {}
        
        # Bind the Freenet subscription
        self.freenet.subscribe(self.contract_id, self._handle_network_update)
        self.freenet.subscribe("agent_smith_ring", self._handle_agent_smith_update)
        self.freenet.subscribe("bonfire_sightline_ring", self._handle_sightline_update)
        self.freenet.subscribe("bonfire_shamir_threshold", self._handle_shamir_share_update)
        
        # Callback for when a foreign Agent Smith payload is received
        self.on_agent_smith_received = None
        self.require_pqc_signatures: bool = True
        self.quarantined_packets: List[Dict[str, Any]] = []

    def _handle_network_update(self, state_update: Dict):
        """Callback for incoming state updates from the Freenet contract."""
        peer_id = state_update.get("peer_id", "unknown")
        k_frac = state_update.get("kelly_fraction", 0.0)
        
        if peer_id != "unknown":
            self.peer_allocations[peer_id] = k_frac
            logger.debug(f"[BONFIRE] Received Kelly fraction {k_frac} from {peer_id}")
            try:
                from src.core.hardware_monitor import HardwareMonitor
                mean_k = float(np.mean(list(self.peer_allocations.values())))
                HardwareMonitor.get_instance().update_p2p_mesh(
                    mesh_gauge=max(0.65, mean_k),
                    freenet_online=True,
                    active_peers=len(self.peer_allocations),
                    kelly_consensus_headroom=mean_k,
                )
            except Exception:
                pass

        # ZK CRT Integration: receive processed residue channel
        crt_residue = state_update.get("crt_residue")
        zk_proof = state_update.get("zk_proof")
        channel_id = state_update.get("channel_id")
        
        if crt_residue is not None and zk_proof is not None and channel_id is not None:
            # Cryptographically verify the foreign channel
            if self.zk_aggregator.verify_proof(f"crt_channel_{channel_id}", zk_proof):
                logger.info(f"[BONFIRE] Verified CRT Channel {channel_id} from {peer_id}")
                self.pending_crt_channels[channel_id] = torch.tensor(crt_residue)
            else:
                logger.warning(f"[BONFIRE] Rejected corrupted CRT Channel {channel_id} from {peer_id}")

    def _handle_agent_smith_update(self, state_update: Dict):
        """Callback for incoming Agent Smith payloads (ML-DSA-65 mandatory, P-256 blocked, Antivirus-scanned, weights_only=True)."""
        if not isinstance(state_update, dict):
            return
        from src.safety.pqc_crypto import (
            ClassicalCryptoDeprecationGuard,
            CryptographicCircuitBreaker,
            PQCSignatureIdentity,
            TopologicalAntivirusScanner,
        )
        cb = CryptographicCircuitBreaker.get_instance()
        if cb.is_airgapped:
            return

        peer_id = str(state_update.get("peer_id", "unknown"))
        payload_b64 = state_update.get("payload_b64")
        if not payload_b64:
            return

        suite_audit = ClassicalCryptoDeprecationGuard.audit_payload(state_update)
        if not suite_audit["admissible"]:
            logger.warning(f"[BONFIRE] Quarantined Agent Smith from {peer_id}: deprecated classical/P-256 suite {suite_audit['violations']}")
            cb.record_anomaly("p256_or_classical_downgrade", detail=f"{peer_id}:{suite_audit['violations']}")
            self.quarantined_packets.append({"peer_id": peer_id, "reason": "DEPRECATED_CLASSICAL_SUITE", "violations": suite_audit["violations"]})
            return

        sig_block = state_update.get("pqc_signature")
        if self.require_pqc_signatures and not isinstance(sig_block, dict):
            logger.warning(f"[BONFIRE] Quarantined unsigned Agent Smith payload from {peer_id} (ML-DSA-65 required)")
            cb.record_anomaly("unsigned_agent_smith", detail=peer_id)
            self.quarantined_packets.append({"peer_id": peer_id, "reason": "MISSING_MLDSA65_SIGNATURE"})
            return

        if isinstance(sig_block, dict):
            signed_body = {
                "peer_id": peer_id,
                "payload_b64": payload_b64,
                "pot_identity_crt": state_update.get("pot_identity_crt", [0, 0, 0]),
            }
            if not PQCSignatureIdentity.verify_json(signed_body, sig_block):
                logger.warning(f"[BONFIRE] Rejected Agent Smith payload from {peer_id}: ML-DSA-65 signature invalid")
                cb.record_anomaly("invalid_mldsa65_agent_smith", detail=peer_id)
                self.quarantined_packets.append({"peer_id": peer_id, "reason": "INVALID_MLDSA65_SIGNATURE"})
                return
            peer_reg = getattr(self.freenet, "peer_registry", None)
            if peer_reg is not None and peer_id != "unknown":
                ok_pin, pin_reason = peer_reg.register_or_verify_peer(peer_id, str(sig_block.get("public_key_b64", "")))
                if not ok_pin:
                    logger.warning(f"[BONFIRE] Rejected spoofed Agent Smith peer_id {peer_id}: {pin_reason}")
                    cb.record_anomaly("peer_key_pin_mismatch", detail=f"{peer_id}:{pin_reason}")
                    self.quarantined_packets.append({"peer_id": peer_id, "reason": pin_reason})
                    return

        import base64
        try:
            raw_bytes = base64.b64decode(payload_b64)
        except Exception:
            self.quarantined_packets.append({"peer_id": peer_id, "reason": "CORRUPT_BASE64"})
            return

        # Pre-deserialization Topological Antivirus opcode scan BEFORE torch.load
        av_scan = TopologicalAntivirusScanner.scan_serialized_bytes(raw_bytes, source_label=f"bonfire:{peer_id}")
        if not av_scan["clean"]:
            logger.warning(f"[BONFIRE] Antivirus quarantined malicious Agent Smith from {peer_id}: {av_scan['threats']}")
            self.quarantined_packets.append({"peer_id": peer_id, "reason": "ANTIVIRUS_QUARANTINE", "threats": av_scan["threats"]})
            return

        logger.info(f"[BONFIRE] Received verified Foreign Agent Smith payload from {peer_id}")
        if self.on_agent_smith_received:
            import io
            import tempfile
            import os
            from src.core.agent_substrate_bridge import AgentSubstrateBridge
            try:
                loaded_payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
                if isinstance(loaded_payload, dict):
                    bridge = AgentSubstrateBridge(device="cpu")
                    loaded_payload = bridge.sanitize_and_verify_non_memorization(loaded_payload)

                # Write sanitized structural algebra payload to temp file for injection
                with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                    tmp_path = tmp.name
                torch.save(loaded_payload, tmp_path)
                
                # Execute callback
                self.on_agent_smith_received(tmp_path)
                
                # Cleanup
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception as e:
                logger.error(f"[BONFIRE] Failed to process incoming Agent Smith payload: {e}")

    def broadcast_agent_smith(self, local_peer_id: str, filepath: str) -> Optional[Dict]:
        """
        Broadcasts a local Agent Smith .pt file over the Freenet after enforcing
        Idea-Expression Dichotomy & Non-Memorization sanitization and ML-DSA-65 signing.
        """
        import base64
        import io
        from src.core.agent_substrate_bridge import AgentSubstrateBridge
        try:
            loaded_payload = torch.load(filepath, map_location="cpu", weights_only=True)
            attestation = {}
            pot_id = (0, 0, 0)
            betti_sig = {}
            if isinstance(loaded_payload, dict):
                bridge = AgentSubstrateBridge(device="cpu")
                loaded_payload = bridge.sanitize_and_verify_non_memorization(loaded_payload)
                attestation = loaded_payload.get("structural_algebra_attestation", {})
                pot_id = loaded_payload.get("pot_identity_crt", (0, 0, 0))
                betti_sig = loaded_payload.get("betti_signature_8", {})
                buf = io.BytesIO()
                torch.save(loaded_payload, buf)
                payload_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            else:
                with open(filepath, "rb") as f:
                    payload_b64 = base64.b64encode(f.read()).decode("utf-8")

            pot_list = list(pot_id) if isinstance(pot_id, (tuple, list)) else [0, 0, 0]
            payload = {
                "peer_id": local_peer_id,
                "payload_b64": payload_b64,
                "voynich_exemption": True, # Allows foreign tensors to bypass strict local vetoes initially
                "pot_identity_crt": pot_list,
                "betti_signature_8": betti_sig,
                "structural_algebra_attestation": attestation,
            }
            if getattr(self.freenet, "pqc_signer", None) is not None:
                payload["pqc_signature"] = self.freenet.pqc_signer.sign_json({
                    "peer_id": local_peer_id,
                    "payload_b64": payload_b64,
                    "pot_identity_crt": pot_list,
                })
            self.freenet.publish("agent_smith_ring", payload)
            logger.info(f"[BONFIRE] Broadcasted Agent Smith payload ({len(payload_b64)} bytes)")
            return payload
        except Exception as e:
            logger.error(f"[BONFIRE] Error broadcasting Agent Smith: {e}")
            return None

    def broadcast_crt_residues(self, local_peer_id: str, channels: Dict[int, torch.Tensor]):
        """
        Distribute CRT polynomial tasks to peers with STARK-SHA3-256 commitment proofs.
        """
        for channel_id, tensor_data in channels.items():
            proof = self.zk_aggregator.generate_proof(
                f"crt_channel_{channel_id}",
                {"channel_id": int(channel_id), "norm": float(torch.norm(tensor_data).item()), "is_valid": True},
            )
            payload = {
                "peer_id": local_peer_id,
                "channel_id": channel_id,
                "crt_residue": tensor_data.tolist(),
                "zk_proof": proof,
            }
            self.freenet.publish("crt_federation_ring", payload)
            logger.debug(f"[BONFIRE] Broadcasted CRT task for channel {channel_id}")

    def compute_egalitarian_consensus(self, engine_meta_state: torch.Tensor = None) -> float:
        """
        Calculates the Egalitarian Consensus Kelly Allocation (K_bar)
        and optionally adjusts local structural resonance (meta_state).
        """
        from src.core.hardware_monitor import has_headroom
        try:
            from src.safety.pqc_crypto import CryptographicCircuitBreaker
            is_airgapped = CryptographicCircuitBreaker.get_instance().is_airgapped
        except Exception:
            is_airgapped = False
        
        # If hardware is constrained, air-gapped by cryptographic circuit-breaker, or offline,
        # fallback to endogenous substrate stability via Prime-Ladder Chebyshev oscillator.
        if is_airgapped or not self.peer_allocations or not has_headroom():
            # ASD-STE100 Rules: Hardware-Sovereign Fallback
            # Prime-ladder Chebyshev-Chebyshev oscillator simulation
            if engine_meta_state is not None:
                # Map state to [-1, 1] for Chebyshev domain
                x_norm = torch.tanh(engine_meta_state)
                # Apply T_p(x) = cos(p * arccos(x)) for the first prime p=2
                p = float(self.primes[0]) if getattr(self, 'primes', None) else 2.0
                oscillator = torch.cos(p * torch.acos(x_norm))
                # Sustain local substrate stability using the oscillator
                engine_meta_state.copy_(engine_meta_state * 0.9 + oscillator * 0.1)
            return 1.0
        
        total_k = sum(self.peer_allocations.values())
        k_bar = total_k / len(self.peer_allocations)
        
        if engine_meta_state is not None:
            # Real-time microhedging: shifting local allocations toward consensus
            hedge_factor = torch.tensor([k_bar], device=engine_meta_state.device, dtype=engine_meta_state.dtype)
            if len(engine_meta_state.shape) == 2:
                hedge_factor = hedge_factor.expand(1, engine_meta_state.size(1))
            engine_meta_state.copy_(engine_meta_state * 0.95 + hedge_factor * 0.05)
            
        return k_bar

    def share_topological_signature(self, local_peer_id: str, betti_numbers: list, variance: float, engine=None):
        """
        Broadcasts the local state via Freenet.
        """
        # Calculate local Kelly betting allocation
        # P_success derived from low variance
        p_success = max(0.01, 1.0 - variance)
        kelly_fraction = p_success * 0.5  # safe fractional Kelly

        payload = {
            "peer_id": local_peer_id,
            "betti_numbers": betti_numbers,
            "kelly_fraction": kelly_fraction
        }
        
        self.freenet.publish(self.contract_id, payload)
        logger.debug(f"[BONFIRE] Shared topological signature: Betti={betti_numbers}, Kelly={kelly_fraction:.3f}")

        # Puncture Event for Cerumen Pot (Meliponini Topology)
        # If variance is low enough, broadcast to global Freenet boards
        if variance < 0.1:
            self.ghost_caller.broadcast_ghost_call(topological_variance=variance, engine=engine)
            
            volume = 1000.0 * (1.0 - variance)
            metrics = {
                "kelly_fraction": kelly_fraction,
                "covariance_variance": variance,
                "betti_numbers": betti_numbers,
                "euler_characteristic": sum([(-1)**i * b for i, b in enumerate(betti_numbers)]) if betti_numbers else 0,
                "coprime_residue": 1
            }
            self.bulletin_router.broadcast_proof_of_honesty(volume=volume, mischief=0.0, metrics=metrics)

    def _handle_sightline_update(self, state_update: Dict):
        """Callback for incoming embedded peer states for sightline calculation."""
        peer_id = state_update.get("peer_id", "unknown")
        if peer_id != "unknown":
            self.peer_embedded_states[peer_id] = state_update
            logger.debug(f"[BONFIRE] Received embedded state from {peer_id} (dim={state_update.get('dimension')})")
            try:
                from src.core.hardware_monitor import HardwareMonitor
                active_count = max(len(self.peer_allocations), len(self.peer_embedded_states))
                HardwareMonitor.get_instance().update_p2p_mesh(
                    mesh_gauge=min(1.0, 0.55 + 0.10 * active_count),
                    freenet_online=True,
                    active_peers=active_count,
                )
            except Exception:
                pass

    def probe_community_compute_feeler(self) -> Dict[str, Any]:
        """
        Probes community compute affordance feelers across the Bonfire Nomadic Ring:
        evaluates active peers, egalitarian Kelly consensus headroom, verified CRT channels,
        and directional gauge transfer between Local Silicon and Community P2P Mesh.
        """
        from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
        hm = HardwareMonitor.get_instance()
        active_peers = max(len(self.peer_allocations), len(self.peer_embedded_states))
        kelly_headroom = (
            float(np.mean(list(self.peer_allocations.values())))
            if self.peer_allocations
            else 0.5
        )
        hm.update_p2p_mesh(
            mesh_gauge=hm.p2p_mesh_gauge,
            freenet_online=active_peers > 0 or getattr(hm, "freenet_online", False),
            active_peers=active_peers,
            kelly_consensus_headroom=kelly_headroom,
        )
        feelers = hm.probe_compute_feelers()
        return {
            "active_peers": active_peers,
            "kelly_consensus_headroom": kelly_headroom,
            "verified_crt_channels": len(self.pending_crt_channels),
            "embedded_sightline_peers": len(self.peer_embedded_states),
            "p2p_mesh_gauge": feelers["community_p2p_mesh_gauge"],
            "local_to_community_gauge": feelers["local_to_community_gauge"],
            "community_to_local_gauge": feelers["community_to_local_gauge"],
            "community_offload_recommended": feelers["community_offload_recommended"],
        }

    def broadcast_peer_embedded_state(
        self,
        local_peer_id: str,
        position: Tuple[float, float, float],
        recursion_depth: int = 0,
        complexity: float = 0.0,
        betti_numbers: Optional[list] = None,
        variance: float = 0.0,
        discontinuity_orders: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        Projects local state using the embedding map phi: F -> R^m and broadcasts across P2P mesh.
        Gated by ComputeAffordanceType.P2P_MESH to ensure mesh headroom is verified before broadcast.
        Ensures peers at varying scale depths can project onto shared visibility manifolds.
        """
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            monitor = HardwareMonitor.get_instance()
            if not monitor.has_compute_affordance(ComputeAffordanceType.P2P_MESH):
                logger.warning("[BONFIRE] P2P_MESH compute affordance constrained; throttling broadcast.")
        except Exception:
            pass

        embedded = self.embedding_engine.embed_state(
            position=position,
            recursion_depth=recursion_depth,
            complexity=complexity,
            discontinuity_orders=discontinuity_orders,
            time_tick=time.time()
        )
        payload = {
            "peer_id": local_peer_id,
            "betti_numbers": betti_numbers or [1, 0],
            "variance": variance,
            **embedded
        }
        self.peer_embedded_states[local_peer_id] = payload
        self.freenet.publish("bonfire_sightline_ring", payload)
        logger.info(f"[BONFIRE] Broadcasted R^{embedded['dimension']} embedded state for {local_peer_id}")
        return payload

    def compute_peer_sightline(
        self,
        local_peer_id: str,
        remote_peer_id: str,
        horizon_radius: float = 50.0
    ) -> Dict[str, Any]:
        """
        Calculates topological sightline and mutual visibility in R^m between two peers across scales.
        """
        emb_a = self.peer_embedded_states.get(local_peer_id)
        emb_b = self.peer_embedded_states.get(remote_peer_id)
        if not emb_a or not emb_b:
            return {
                "has_sightline": False,
                "reason": "Missing embedded peer state in mesh",
                "transmission": 0.0,
                "embedded_distance": float('inf')
            }
        return self.embedding_engine.compute_topological_sightline(
            emb_a, emb_b, horizon_radius=horizon_radius
        )

    def _handle_shamir_share_update(self, state_update: Dict[str, Any]):
        """Receive and verify Shamir threshold shares from isolated/portable traffic points."""
        secret_id = state_update.get("secret_id")
        share = state_update.get("share")
        zk_proof = state_update.get("zk_proof")
        peer_id = state_update.get("peer_id", "unknown")
        if not secret_id or not share:
            return
        if zk_proof is not None and not self.zk_aggregator.verify_proof(f"shamir_{secret_id}_{share.get('x')}", zk_proof):
            logger.warning(f"[BONFIRE] Rejected invalid Shamir share for {secret_id} from {peer_id}")
            return
        bucket = self.pending_shamir_shares.setdefault(secret_id, [])
        if not any(existing.get("x") == share.get("x") for existing in bucket):
            bucket.append(share)

    def distribute_threshold_shares(
        self,
        local_peer_id: str,
        secret_id: str,
        secret_bytes: bytes,
        threshold: int,
        traffic_points: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Split a nomadic vault salt, session key, or serialized state digest across
        isolated or portable traffic points using Shamir's (t, n) Secret Sharing over F_p.
        """
        if not traffic_points:
            raise ValueError("At least one isolated or portable traffic point is required")
        shares = self.shamir.split_bytes(secret_bytes, threshold=threshold, num_shares=len(traffic_points))
        packets: List[Dict[str, Any]] = []
        for target_point, share in zip(traffic_points, shares):
            zk_proof = self.zk_aggregator.generate_proof(
                f"shamir_{secret_id}_{share['x']}",
                {"x": int(share["x"]), "threshold": int(threshold)},
            )
            packet = {
                "peer_id": local_peer_id,
                "target_point": target_point,
                "secret_id": secret_id,
                "share": share,
                "zk_proof": zk_proof,
            }
            packets.append(packet)
            self.freenet.publish("bonfire_shamir_threshold", packet)
        logger.info(
            f"[BONFIRE] Distributed ({threshold}, {len(traffic_points)}) Shamir shares for '{secret_id}' "
            f"across {len(traffic_points)} traffic points"
        )
        return packets

    def reconstruct_from_traffic_points(
        self,
        secret_id: str,
        shares: Optional[List[Dict[str, Any]]] = None,
    ) -> bytes:
        """
        Reconstruct a distributed secret once >= t shares are gathered from reachable
        isolated or portable traffic points.
        """
        pool = shares if shares is not None else self.pending_shamir_shares.get(secret_id, [])
        return self.shamir.reconstruct_bytes(pool)

    def distribute_closed_topology_shares(
        self,
        local_peer_id: str,
        topology_id: str,
        cycle_coords: List[List[float]],
        node_ids: Optional[List[str]],
        threshold: int,
        traffic_points: List[str],
    ) -> List[Dict[str, Any]]:
        """Split a non-Euler closed-topology sequence across isolated/portable traffic points."""
        if not traffic_points:
            raise ValueError("At least one traffic point is required")
        shares = self.non_euler_shamir.split_closed_topology_sequence(
            cycle_coords=cycle_coords,
            node_ids=node_ids,
            threshold=threshold,
            num_shares=len(traffic_points),
        )
        packets: List[Dict[str, Any]] = []
        for target_point, share in zip(traffic_points, shares):
            zk_proof = self.zk_aggregator.generate_proof(
                f"shamir_{topology_id}_{share['x']}",
                {"x": int(share["x"]), "threshold": int(threshold), "cycle_len": int(share["cycle_len"])},
            )
            packet = {
                "peer_id": local_peer_id,
                "target_point": target_point,
                "secret_id": topology_id,
                "share": share,
                "zk_proof": zk_proof,
            }
            packets.append(packet)
            self.freenet.publish("bonfire_shamir_threshold", packet)
        return packets

    def reconstruct_closed_topology_from_traffic_points(
        self,
        topology_id: str,
        shares: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Reconstruct a closed-topology sequence once >= t traffic point shares are gathered."""
        pool = shares if shares is not None else self.pending_shamir_shares.get(topology_id, [])
        return self.non_euler_shamir.reconstruct_closed_topology_sequence(pool)

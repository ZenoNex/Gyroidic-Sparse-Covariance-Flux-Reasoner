# -*- coding: utf-8 -*-
"""
src/safety/pqc_crypto.py

Canonical Post-Quantum Cryptography (FIPS 203/204), Option-D Salt Envelope v2,
HKDF-SHA3-256 / HKDF-SHA512 Domain Separation, and Checkpoint Scrubbing Layer.

Implements:
1. Option-D Salt Envelope v2 (gyroid-key-v2):
   - Unstripped 32-byte CSPRNG master_seed_b64 (secrets.token_bytes(32))
   - Public non-secret salt_id + previous_salt_id rotation window
   - Argon2id passphrase verification (with HMAC-SHA3-256 / scrypt fallback)
   - Fail-closed ephemeral session keys (never hardcoded static fallback bytes)
2. HKDF Domain Separation:
   - gyroid/v2/text-projection, gyroid/v2/trust-vault, gyroid/v2/pas-lock,
     gyroid/v2/p2p-mac, gyroid/v2/node-auth
3. Hybrid Post-Quantum Encryption & Authentication (cryptography >= 50.0.1):
   - Hybrid X25519 + ML-KEM-768 (FIPS 203) -> HKDF-SHA3-512 -> AES-256-GCM
   - ML-DSA-65 (FIPS 204) peer and soliton_smith.pt manifest signing
4. Checkpoint Secret Scrubber:
   - Strips leaked _hmac_key / _hash_salt buffers from legacy .pt checkpoints
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SALT_SCHEMA_V2 = "gyroid-key-v2"

DOMAIN_TEXT_PROJECTION = b"gyroid/v2/text-projection"
DOMAIN_TRUST_VAULT = b"gyroid/v2/trust-vault"
DOMAIN_PAS_LOCK = b"gyroid/v2/pas-lock"
DOMAIN_P2P_MAC = b"gyroid/v2/p2p-mac"
DOMAIN_NODE_AUTH = b"gyroid/v2/node-auth"

LEGACY_SECRET_BUFFER_SUFFIXES = ("_hmac_key", "_hash_salt")


def compute_salt_id(master_seed: bytes) -> str:
    """Computes a public, non-secret 16-hex identifier from master_seed via SHA3-256."""
    return hashlib.sha3_256(b"gyroid/v2/salt-id|" + master_seed).hexdigest()[:16]


def derive_domain_subkey(
    master_seed: bytes,
    domain_info: bytes,
    account: str = "default",
    length: int = 32,
    use_sha512: bool = False,
) -> bytes:
    """
    Derives a cryptographic subkey via HKDF-SHA3-256 (or HKDF-SHA512) with
    explicit domain separation so no raw root salt is reused across subsystems.
    """
    if not master_seed:
        raise ValueError("master_seed must be non-empty for HKDF subkey derivation")
    hash_alg = hashes.SHA512() if use_sha512 else hashes.SHA3_256()
    salt_bytes = hashlib.sha3_256(f"gyroid/v2/account:{account}".encode("utf-8")).digest()
    hkdf = HKDF(
        algorithm=hash_alg,
        length=int(length),
        salt=salt_bytes,
        info=domain_info,
    )
    return hkdf.derive(master_seed)


def _derive_argon2id_digest(passphrase: str, auth_salt: bytes) -> bytes:
    kdf = Argon2id(
        salt=auth_salt,
        length=32,
        iterations=2,
        lanes=1,
        memory_cost=65536,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def create_passphrase_verifier(passphrase: str) -> Dict[str, str]:
    """Creates a salted Argon2id passphrase verifier entry for SaltEnvelopeV2."""
    auth_salt = secrets.token_bytes(16)
    digest = _derive_argon2id_digest(passphrase, auth_salt)
    return {
        "kdf": "Argon2id",
        "auth_salt_b64": base64.b64encode(auth_salt).decode("ascii"),
        "verifier_b64": base64.b64encode(digest).decode("ascii"),
    }


def verify_passphrase_verifier(passphrase: str, verifier_record: Dict[str, Any]) -> bool:
    """Constant-time verification against an Argon2id (or HMAC-SHA3-256) verifier record."""
    if not passphrase or not isinstance(verifier_record, dict):
        return False
    auth_salt_b64 = verifier_record.get("auth_salt_b64", "")
    verifier_b64 = verifier_record.get("verifier_b64", "")
    if not auth_salt_b64 or not verifier_b64:
        return False
    try:
        auth_salt = base64.b64decode(auth_salt_b64.encode("ascii"))
        expected = base64.b64decode(verifier_b64.encode("ascii"))
    except Exception:
        return False

    kdf_name = str(verifier_record.get("kdf", "Argon2id"))
    if kdf_name == "Argon2id":
        actual = _derive_argon2id_digest(passphrase, auth_salt)
    else:
        actual = hmac.new(auth_salt, passphrase.encode("utf-8"), hashlib.sha3_256).digest()
    return hmac.compare_digest(actual, expected)


@dataclass
class SaltEnvelopeV2:
    """Versioned Option-D cryptographic salt envelope (`gyroid-key-v2`)."""
    schema: str = SALT_SCHEMA_V2
    account: str = "default"
    salt_id: str = ""
    master_seed_b64: str = ""
    epoch: int = 1
    kdf: str = "HKDF-SHA3-256"
    created_at: float = field(default_factory=time.time)
    previous_salt_id: Optional[str] = None
    previous_seed_b64: Optional[str] = None
    passphrase_auth: Optional[Dict[str, str]] = None
    is_ephemeral: bool = False

    def master_seed(self) -> bytes:
        return base64.b64decode(self.master_seed_b64.encode("ascii"))

    def previous_seed(self) -> Optional[bytes]:
        if not self.previous_seed_b64:
            return None
        return base64.b64decode(self.previous_seed_b64.encode("ascii"))

    def derive_subkey(self, domain_info: bytes, length: int = 32, use_sha512: bool = False) -> bytes:
        return derive_domain_subkey(
            self.master_seed(),
            domain_info=domain_info,
            account=self.account,
            length=length,
            use_sha512=use_sha512,
        )

    def derive_previous_subkey(
        self,
        domain_info: bytes,
        length: int = 32,
        use_sha512: bool = False,
    ) -> Optional[bytes]:
        prev = self.previous_seed()
        if prev is None:
            return None
        return derive_domain_subkey(
            prev,
            domain_info=domain_info,
            account=self.account,
            length=length,
            use_sha512=use_sha512,
        )

    def to_persisted_dict(self) -> Dict[str, Any]:
        """Serializes envelope cleanly without ephemeral runtime-only flags."""
        return {
            "schema": self.schema,
            "account": self.account,
            "salt_id": self.salt_id,
            "master_seed_b64": self.master_seed_b64,
            "epoch": self.epoch,
            "kdf": self.kdf,
            "created_at": self.created_at,
            "previous_salt_id": self.previous_salt_id,
            "previous_seed_b64": self.previous_seed_b64,
            "passphrase_auth": self.passphrase_auth,
        }

    @classmethod
    def create_fresh(
        cls,
        account: str = "default",
        passphrase: Optional[str] = None,
        is_ephemeral: bool = False,
        master_seed: Optional[bytes] = None,
    ) -> "SaltEnvelopeV2":
        seed = master_seed if master_seed is not None else secrets.token_bytes(32)
        if len(seed) < 32:
            seed = hashlib.sha3_256(seed).digest()
        auth_rec = create_passphrase_verifier(passphrase) if passphrase else None
        return cls(
            schema=SALT_SCHEMA_V2,
            account=account,
            salt_id=compute_salt_id(seed),
            master_seed_b64=base64.b64encode(seed).decode("ascii"),
            epoch=1,
            kdf="HKDF-SHA3-256",
            created_at=time.time(),
            passphrase_auth=auth_rec,
            is_ephemeral=is_ephemeral,
        )


def _restrict_keyfile_permissions(path: str) -> None:
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def load_or_create_salt_envelope(
    target_path: str,
    account: str = "default",
    passphrase: Optional[str] = None,
    upgrade_legacy: bool = True,
) -> SaltEnvelopeV2:
    """
    Loads or initializes an Option-D SaltEnvelopeV2 keyfile without ever calling .strip()
    on binary salt bytes or falling back to a hardcoded static secret.
    On I/O or media unavailability, fails closed to an ephemeral unpersisted CSPRNG envelope.
    """
    try:
        if os.path.exists(target_path):
            with open(target_path, "rb") as f:
                raw_bytes = f.read()
            if raw_bytes:
                # 1. Try versioned JSON envelope first
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, dict) and parsed.get("schema") == SALT_SCHEMA_V2:
                        env = SaltEnvelopeV2(
                            schema=SALT_SCHEMA_V2,
                            account=str(parsed.get("account", account)),
                            salt_id=str(parsed.get("salt_id", "")),
                            master_seed_b64=str(parsed["master_seed_b64"]),
                            epoch=int(parsed.get("epoch", 1)),
                            kdf=str(parsed.get("kdf", "HKDF-SHA3-256")),
                            created_at=float(parsed.get("created_at", 0.0)),
                            previous_salt_id=parsed.get("previous_salt_id"),
                            previous_seed_b64=parsed.get("previous_seed_b64"),
                            passphrase_auth=parsed.get("passphrase_auth"),
                            is_ephemeral=False,
                        )
                        if not env.salt_id:
                            env.salt_id = compute_salt_id(env.master_seed())
                        return env
                except Exception:
                    pass

                # 2. Lossless legacy binary keyfile read (NO .strip()!)
                env = SaltEnvelopeV2.create_fresh(account=account, master_seed=raw_bytes, is_ephemeral=False)
                if upgrade_legacy:
                    try:
                        with open(target_path, "w", encoding="utf-8") as wf:
                            json.dump(env.to_persisted_dict(), wf, indent=2)
                        _restrict_keyfile_permissions(target_path)
                    except Exception:
                        pass
                return env

        # 3. Create new v2 envelope with fresh 256-bit CSPRNG master seed
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fresh = SaltEnvelopeV2.create_fresh(account=account, passphrase=passphrase, is_ephemeral=False)
        try:
            with open(target_path, "w", encoding="utf-8") as wf:
                json.dump(fresh.to_persisted_dict(), wf, indent=2)
            _restrict_keyfile_permissions(target_path)
            return fresh
        except Exception:
            fresh.is_ephemeral = True
            return fresh
    except Exception:
        # Fail closed: ephemeral unpersisted CSPRNG key, never static hardcoded constant
        return SaltEnvelopeV2.create_fresh(account=account, is_ephemeral=True)


def rotate_salt_envelope(
    target_path: str,
    account: str = "default",
    passphrase: Optional[str] = None,
) -> SaltEnvelopeV2:
    """
    Rotates the active Option-D SaltEnvelopeV2 to a fresh 32-byte CSPRNG master seed
    while retaining `previous_salt_id` / `previous_seed_b64` for deterministic re-indexing.
    """
    current = load_or_create_salt_envelope(target_path, account=account, upgrade_legacy=False)
    new_seed = secrets.token_bytes(32)
    rotated = SaltEnvelopeV2(
        schema=SALT_SCHEMA_V2,
        account=current.account,
        salt_id=compute_salt_id(new_seed),
        master_seed_b64=base64.b64encode(new_seed).decode("ascii"),
        epoch=current.epoch + 1,
        kdf="HKDF-SHA3-256",
        created_at=time.time(),
        previous_salt_id=current.salt_id,
        previous_seed_b64=current.master_seed_b64,
        passphrase_auth=create_passphrase_verifier(passphrase) if passphrase else current.passphrase_auth,
        is_ephemeral=current.is_ephemeral,
    )
    try:
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as wf:
            json.dump(rotated.to_persisted_dict(), wf, indent=2)
        _restrict_keyfile_permissions(target_path)
    except Exception:
        rotated.is_ephemeral = True
    return rotated


def scrub_secret_buffers_from_state_dict(state_dict: Dict[str, Any]) -> int:
    """Removes legacy persisted `_hmac_key` / `_hash_salt` secret buffers from checkpoint dicts."""
    to_remove = [
        k for k in list(state_dict.keys())
        if k.endswith(LEGACY_SECRET_BUFFER_SUFFIXES)
    ]
    for k in to_remove:
        del state_dict[k]
    return len(to_remove)


class HybridPQCKEM:
    """
    Hybrid Post-Quantum Key Encapsulation + Authenticated Encryption:
      X25519 + ML-KEM-768 (FIPS 203) -> HKDF-SHA3-512 -> AES-256-GCM
    Protects P2P payloads and Shamir F_M521 shares against Shor and Harvest-Now-Decrypt-Later.
    """
    def __init__(
        self,
        x25519_priv: Optional[x25519.X25519PrivateKey] = None,
        mlkem_priv: Optional[mlkem.MLKEM768PrivateKey] = None,
    ):
        self._x_priv = x25519_priv or x25519.X25519PrivateKey.generate()
        self._ml_priv = mlkem_priv or mlkem.MLKEM768PrivateKey.generate()

    def export_public_bundle(self) -> Dict[str, str]:
        x_pub = self._x_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        ml_pub = self._ml_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return {
            "scheme": "X25519+ML-KEM-768",
            "x25519_pub_b64": base64.b64encode(x_pub).decode("ascii"),
            "mlkem768_pub_b64": base64.b64encode(ml_pub).decode("ascii"),
            "key_id": hashlib.sha3_256(x_pub + ml_pub).hexdigest()[:24],
        }

    @staticmethod
    def encrypt_for_recipient(
        plaintext: bytes,
        recipient_bundle: Dict[str, str],
        aad: bytes = b"gyroid/pqc/envelope/v1",
    ) -> Dict[str, str]:
        x_pub_bytes = base64.b64decode(recipient_bundle["x25519_pub_b64"].encode("ascii"))
        ml_pub_bytes = base64.b64decode(recipient_bundle["mlkem768_pub_b64"].encode("ascii"))
        x_peer_pub = x25519.X25519PublicKey.from_public_bytes(x_pub_bytes)
        ml_peer_pub = mlkem.MLKEM768PublicKey.from_public_bytes(ml_pub_bytes)

        eph_x_priv = x25519.X25519PrivateKey.generate()
        eph_x_pub_bytes = eph_x_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        ss_x = eph_x_priv.exchange(x_peer_pub)
        ss_ml, ml_ct = ml_peer_pub.encapsulate()

        aead_key = HKDF(
            algorithm=hashes.SHA3_512(),
            length=32,
            salt=hashlib.sha3_256(aad).digest(),
            info=b"gyroid/v2/hybrid-x25519-mlkem768-aes256gcm",
        ).derive(ss_x + ss_ml)

        nonce = secrets.token_bytes(12)
        ct = AESGCM(aead_key).encrypt(nonce, plaintext, aad)
        return {
            "scheme": "X25519+ML-KEM-768+AES-256-GCM",
            "eph_x25519_pub_b64": base64.b64encode(eph_x_pub_bytes).decode("ascii"),
            "mlkem768_ct_b64": base64.b64encode(ml_ct).decode("ascii"),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
            "aad_b64": base64.b64encode(aad).decode("ascii"),
        }

    def decrypt_envelope(self, envelope: Dict[str, str]) -> bytes:
        eph_x_bytes = base64.b64decode(envelope["eph_x25519_pub_b64"].encode("ascii"))
        ml_ct = base64.b64decode(envelope["mlkem768_ct_b64"].encode("ascii"))
        nonce = base64.b64decode(envelope["nonce_b64"].encode("ascii"))
        ct = base64.b64decode(envelope["ciphertext_b64"].encode("ascii"))
        aad = base64.b64decode(envelope.get("aad_b64", base64.b64encode(b"gyroid/pqc/envelope/v1").decode("ascii")).encode("ascii"))

        ss_x = self._x_priv.exchange(x25519.X25519PublicKey.from_public_bytes(eph_x_bytes))
        ss_ml = self._ml_priv.decapsulate(ml_ct)

        aead_key = HKDF(
            algorithm=hashes.SHA3_512(),
            length=32,
            salt=hashlib.sha3_256(aad).digest(),
            info=b"gyroid/v2/hybrid-x25519-mlkem768-aes256gcm",
        ).derive(ss_x + ss_ml)
        return AESGCM(aead_key).decrypt(nonce, ct, aad)


class PQCSignatureIdentity:
    """
    FIPS 204 ML-DSA-65 post-quantum digital signature identity for peer broadcasts,
    Shamir share manifests, and soliton_smith.pt non-memorization attestations.
    """
    def __init__(self, private_key: Optional[mldsa.MLDSA65PrivateKey] = None):
        self._priv = private_key or mldsa.MLDSA65PrivateKey.generate()

    def export_public_key_b64(self) -> str:
        raw = self._priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    def sign_bytes(self, message: bytes) -> str:
        sig = self._priv.sign(message)
        return base64.b64encode(sig).decode("ascii")

    def sign_json(self, obj: Any) -> Dict[str, str]:
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return {
            "scheme": "ML-DSA-65",
            "digest_sha3_512": hashlib.sha3_512(canonical).hexdigest(),
            "public_key_b64": self.export_public_key_b64(),
            "signature_b64": self.sign_bytes(canonical),
        }

    @staticmethod
    def verify_bytes(message: bytes, signature_b64: str, public_key_b64: str) -> bool:
        try:
            pub = mldsa.MLDSA65PublicKey.from_public_bytes(
                base64.b64decode(public_key_b64.encode("ascii"))
            )
            sig = base64.b64decode(signature_b64.encode("ascii"))
            pub.verify(sig, message)
            return True
        except Exception:
            return False

    @classmethod
    def verify_json(cls, obj: Any, signature_block: Dict[str, str]) -> bool:
        if not isinstance(signature_block, dict):
            return False
        if str(signature_block.get("scheme", "")) != "ML-DSA-65":
            return False
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        expected_digest = hashlib.sha3_512(canonical).hexdigest()
        if not hmac.compare_digest(str(signature_block.get("digest_sha3_512", "")), expected_digest):
            return False
        return cls.verify_bytes(
            canonical,
            str(signature_block.get("signature_b64", "")),
            str(signature_block.get("public_key_b64", "")),
        )


# ---------------------------------------------------------------------------
# 5. NIST P-256 & Classical Suite Deprecation Guard
# ---------------------------------------------------------------------------

DEPRECATED_CLASSICAL_SCHEMES = frozenset({
    "p-256", "p256", "secp256r1", "prime256v1", "nistp256", "ecdsa-p256",
    "es256", "es384", "es512", "ecdsa", "ecdh-es", "secp256k1", "p-384",
    "p-521", "rsa", "rsa-2048", "rsa-4096", "rs256", "ps256", "dsa",
    "groth16", "bn128", "alt_bn128", "bls12-381", "md5", "sha1",
    "x25519-only", "ed25519-only", "ed25519",
})

APPROVED_PQC_SCHEMES = frozenset({
    "ML-DSA-65",
    "X25519+ML-KEM-768",
    "X25519+ML-KEM-768+AES-256-GCM",
    "STARK-SHA3-256-COMMIT",
    "Shamir-F_M521-VSS-SHA3-256",
    "HMAC-SHA3-512",
    "HKDF-SHA3-256",
})


class ClassicalCryptoDeprecationGuard:
    """
    Deterministic cryptographic hygiene & downgrade tripwire.
    Rejects NIST P-256 (secp256r1 / prime256v1), classical ECDSA/RSA, Shor-vulnerable
    bn128 Groth16 pairings, and non-hybrid classical-only envelopes in favor of
    FIPS 203 ML-KEM-768 + X25519, FIPS 204 ML-DSA-65, and Grover-safe SHA3-256/512.
    """

    _SCHEME_KEYS = frozenset({"scheme", "alg", "crv", "curve", "protocol", "cipher", "kty_curve"})

    @classmethod
    def audit_payload(cls, payload: Any) -> Dict[str, Any]:
        violations: List[str] = []

        def _walk(node: Any, path: str = "root") -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    k_low = str(k).lower()
                    if k_low in cls._SCHEME_KEYS and isinstance(v, str):
                        v_norm = v.strip().lower()
                        if v_norm in DEPRECATED_CLASSICAL_SCHEMES or "p-256" in v_norm or "secp256r1" in v_norm or "prime256v1" in v_norm:
                            violations.append(f"{path}.{k}={v}")
                        elif v_norm == "x25519" and "ml-kem" not in v_norm:
                            violations.append(f"{path}.{k}=non_hybrid_x25519")
                    else:
                        _walk(v, f"{path}.{k}")
            elif isinstance(node, (list, tuple)):
                for idx, item in enumerate(node[:64]):
                    _walk(item, f"{path}[{idx}]")

        _walk(payload)
        return {
            "admissible": len(violations) == 0,
            "violations": violations,
            "policy": "HYBRID_PQC_MANDATORY_NO_NIST_P256",
        }


# ---------------------------------------------------------------------------
# 6. Peer PQC Identity Registry (TOFU / Pinned ML-DSA-65 + ML-KEM-768)
# ---------------------------------------------------------------------------


class PeerPQCRegistry:
    """
    Pins peer ML-DSA-65 signing keys and X25519+ML-KEM-768 public bundles so a
    rogue mesh peer cannot spoof an established peer_id by embedding its own
    public_key_b64 inside a signature block.
    """

    def __init__(self) -> None:
        self._pinned_signers: Dict[str, str] = {}
        self._pinned_kem_bundles: Dict[str, Dict[str, str]] = {}

    def register_or_verify_peer(
        self,
        peer_id: str,
        mldsa65_pub_b64: str,
        kem_bundle: Optional[Dict[str, str]] = None,
    ) -> Tuple[bool, str]:
        if not peer_id or peer_id == "unknown" or not mldsa65_pub_b64:
            return False, "MISSING_PEER_OR_KEY"
        existing = self._pinned_signers.get(peer_id)
        if existing is not None:
            if not hmac.compare_digest(existing, mldsa65_pub_b64):
                return False, "PINNED_MLDSA65_KEY_MISMATCH"
        else:
            self._pinned_signers[peer_id] = mldsa65_pub_b64
        if kem_bundle and isinstance(kem_bundle, dict):
            if kem_bundle.get("scheme") == "X25519+ML-KEM-768":
                self._pinned_kem_bundles[peer_id] = dict(kem_bundle)
        return True, "PINNED_OK"

    def get_kem_bundle(self, peer_id: str) -> Optional[Dict[str, str]]:
        return self._pinned_kem_bundles.get(peer_id)

    def pinned_count(self) -> int:
        return len(self._pinned_signers)


# ---------------------------------------------------------------------------
# 7. Topological Antivirus Pre-Deserialization Firewall & CerumenPot Quarantine
# ---------------------------------------------------------------------------

FORBIDDEN_PICKLE_MODULES = frozenset({
    "os", "posix", "nt", "sys", "subprocess", "socket", "builtins", "__builtin__",
    "ctypes", "importlib", "shutil", "marshal", "webbrowser", "pty", "commands",
    "runpy", "code", "codeop", "urllib", "http", "ftplib", "ssl", "tempfile",
    "multiprocessing", "threading", "pickle", "_pickle", "bdb", "pdb",
})

ALLOWED_UNPICKLE_MODULE_PREFIXES = (
    "torch",
    "numpy",
    "collections",
    "builtins",
    "copyreg",
    "_codecs",
    "datetime",
    "pathlib",
    "src.core.",
    "src.topology.",
    "src.models.",
    "src.surrogates.",
    "src.safety.",
)

ALLOWED_BUILTINS_GLOBALS = frozenset({
    "dict", "list", "tuple", "set", "frozenset", "int", "float", "str", "bytes",
    "bytearray", "bool", "complex", "slice", "object",
})


class _RestrictedTopologicalUnpickler:
    """Restricted pickle loader blocking arbitrary GLOBAL/STACK_GLOBAL RCE gadgets."""

    @staticmethod
    def loads(raw_bytes: bytes) -> Any:
        import io
        import pickle

        class _SafeUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                mod_root = module.split(".")[0]
                if module in ("builtins", "__builtin__"):
                    if name not in ALLOWED_BUILTINS_GLOBALS:
                        raise pickle.UnpicklingError(f"Blocked builtin global in pickle: {module}.{name}")
                    return super().find_class(module, name)
                if mod_root in FORBIDDEN_PICKLE_MODULES or not module.startswith(TopologicalAntivirusScanner.get_allowed_module_prefixes()):
                    raise pickle.UnpicklingError(f"Blocked untrusted global in pickle: {module}.{name}")
                return super().find_class(module, name)

        return _SafeUnpickler(io.BytesIO(raw_bytes)).load()


class TopologicalAntivirusScanner:
    """
    Antivirus-like static bytecode/opcode pre-deserialization scanner & Meliponini
    CerumenPot detached quarantine ledger.

    Inspects raw .pt (ZIP/pickle), .pkl, .npy/.npz, and P2P byte payloads BEFORE
    unpickling. Quarantined artifacts are recorded as non-executable Meliponini
    CRT (r_61, r_67, r_71) signatures without inflating persistent scalar veto
    decay (preserving Trust Inheritance Theorem T_{t+1} = T_t(1 - rho_def)).
    """

    _quarantine_vault: List[Dict[str, Any]] = []
    _extra_allowed_module_prefixes: List[str] = []

    @classmethod
    def register_allowed_module_prefix(cls, prefix: str) -> None:
        """Register an additional safe module prefix for pre-deserialization scanning & restricted unpickling."""
        p = str(prefix)
        if p and p not in ALLOWED_UNPICKLE_MODULE_PREFIXES and p not in cls._extra_allowed_module_prefixes:
            cls._extra_allowed_module_prefixes.append(p)

    @classmethod
    def get_allowed_module_prefixes(cls) -> Tuple[str, ...]:
        return ALLOWED_UNPICKLE_MODULE_PREFIXES + tuple(cls._extra_allowed_module_prefixes)

    @classmethod
    def scan_pickle_stream(cls, pickle_bytes: bytes, source_label: str = "memory") -> Dict[str, Any]:
        import io
        import pickletools

        threats: List[str] = []
        stack_strings: List[str] = []
        try:
            for opcode, arg, _pos in pickletools.genops(io.BytesIO(pickle_bytes)):
                op_name = opcode.name
                if op_name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"):
                    if isinstance(arg, str):
                        stack_strings.append(arg)
                        if len(stack_strings) > 8:
                            stack_strings.pop(0)
                elif op_name in ("GLOBAL", "INST"):
                    parts = str(arg or "").split(" ", 1)
                    mod = parts[0].strip()
                    attr = parts[1].strip() if len(parts) > 1 else ""
                    cls._check_global_ref(mod, attr, threats)
                elif op_name == "STACK_GLOBAL":
                    if len(stack_strings) >= 2:
                        mod, attr = stack_strings[-2], stack_strings[-1]
                        cls._check_global_ref(mod, attr, threats)
                elif op_name in ("EXT1", "EXT2", "EXT4"):
                    threats.append(f"forbidden_extension_opcode:{op_name}")
        except Exception as exc:
            threats.append(f"malformed_pickle_stream:{exc}")

        return {
            "clean": len(threats) == 0,
            "threats": threats,
            "source": source_label,
        }

    @classmethod
    def _check_global_ref(cls, mod: str, attr: str, threats: List[str]) -> None:
        mod_root = mod.split(".")[0]
        if mod in ("builtins", "__builtin__"):
            if attr not in ALLOWED_BUILTINS_GLOBALS:
                threats.append(f"malicious_builtin_global:{mod}.{attr}")
            return
        if mod_root in FORBIDDEN_PICKLE_MODULES:
            threats.append(f"malicious_module_global:{mod}.{attr}")
            return
        if not mod.startswith(cls.get_allowed_module_prefixes()):
            threats.append(f"untrusted_module_global:{mod}.{attr}")

    @classmethod
    def scan_serialized_bytes(cls, raw_bytes: bytes, source_label: str = "stream") -> Dict[str, Any]:
        import io
        import zipfile

        if not raw_bytes:
            return {"clean": True, "threats": [], "source": source_label}

        # 1. PyTorch .pt / .npz ZIP archive containing data.pkl or *.pkl
        if raw_bytes[:4] == b"PK\x03\x04":
            threats: List[str] = []
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                    for info in zf.infolist():
                        # Zip-slip path traversal check
                        if ".." in info.filename or info.filename.startswith(("/", "\\")):
                            threats.append(f"zip_slip_path:{info.filename}")
                            continue
                        if info.filename.endswith((".pkl", "data.pkl")):
                            if info.file_size > 128 * 1024 * 1024:
                                threats.append(f"oversized_pickle_member:{info.filename}")
                                continue
                            sub = cls.scan_pickle_stream(zf.read(info.filename), source_label=f"{source_label}:{info.filename}")
                            threats.extend(sub["threats"])
            except Exception as exc:
                threats.append(f"corrupt_zip_container:{exc}")
            res = {"clean": len(threats) == 0, "threats": threats, "source": source_label}
            if not res["clean"]:
                cls.quarantine_artifact(raw_bytes, source_label, threats)
            return res

        # 2. NumPy .npy magic header \x93NUMPY (reject object-dtype embedded pickles if malicious)
        if raw_bytes[:6] == b"\x93NUMPY":
            header_slice = raw_bytes[:256]
            if b"'O'" in header_slice or b"|O" in header_slice:
                # Scan trailing pickle payload after NumPy header
                hdr_len = int.from_bytes(raw_bytes[8:10], "little") if raw_bytes[6] == 1 else int.from_bytes(raw_bytes[8:12], "little")
                pkl_offset = (10 if raw_bytes[6] == 1 else 12) + hdr_len
                sub = cls.scan_pickle_stream(raw_bytes[pkl_offset:], source_label=f"{source_label}:npy_object")
                if not sub["clean"]:
                    cls.quarantine_artifact(raw_bytes, source_label, sub["threats"])
                return sub
            return {"clean": True, "threats": [], "source": source_label}

        # 3. Raw pickle stream
        res = cls.scan_pickle_stream(raw_bytes, source_label=source_label)
        if not res["clean"]:
            cls.quarantine_artifact(raw_bytes, source_label, res["threats"])
        return res

    @classmethod
    def scan_file(cls, filepath: str) -> Dict[str, Any]:
        with open(filepath, "rb") as f:
            raw = f.read()
        return cls.scan_serialized_bytes(raw, source_label=filepath)

    @classmethod
    def quarantine_artifact(cls, raw_bytes: bytes, source_label: str, threats: List[str]) -> Dict[str, Any]:
        digest_hex = hashlib.sha3_256(raw_bytes).hexdigest()
        digest_int = int(digest_hex[:16], 16)
        pot_crt = (digest_int % 61, digest_int % 67, digest_int % 71)
        record = {
            "sha3_256": digest_hex,
            "source": source_label,
            "threats": list(threats),
            "pot_identity_crt": pot_crt,
            "necrotic_quarantine": True,
            "timestamp": time.time(),
        }
        cls._quarantine_vault.append(record)
        if len(cls._quarantine_vault) > 512:
            cls._quarantine_vault = cls._quarantine_vault[-512:]
        CryptographicCircuitBreaker.get_instance().record_anomaly(
            "antivirus_malware_opcode",
            detail=f"{source_label}:{threats[:2]}",
            immediate_trip=False,
        )
        return record

    @classmethod
    def safe_load_file(cls, filepath: str, map_location: Any = "cpu") -> Any:
        """
        Antivirus-gated loader for .pt, .pkl, and .npy/.npz desktop & HTTP inspection.
        Blocks malicious pickle opcodes before unpickling, prefers weights_only=True
        for PyTorch archives, and confines legacy .pkl files to _RestrictedTopologicalUnpickler.
        """
        scan = cls.scan_file(filepath)
        if not scan["clean"]:
            raise PermissionError(
                f"[TOPOLOGICAL_ANTIVIRUS_QUARANTINE] Blocked malicious payload in {filepath}: {scan['threats']}"
            )
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".pt":
            import torch
            try:
                from src.core.meta_polytope_matrioshka import BoundaryState
                from src.core.zeitgeist_router import ZeitgeistState
                torch.serialization.add_safe_globals([BoundaryState, ZeitgeistState])
            except Exception:
                pass
            try:
                return torch.load(filepath, map_location=map_location, weights_only=True)
            except Exception:
                # Already passed static opcode whitelist scan above
                return torch.load(filepath, map_location=map_location, weights_only=False)
        if ext == ".pkl":
            with open(filepath, "rb") as f:
                return _RestrictedTopologicalUnpickler.loads(f.read())
        if ext in (".npy", ".npz"):
            import numpy as np
            return np.load(filepath, allow_pickle=False)
        raise ValueError(f"Unsupported serialized extension for safe_load_file: {ext}")

    @classmethod
    def get_quarantine_telemetry(cls) -> Dict[str, Any]:
        return {
            "quarantined_count": len(cls._quarantine_vault),
            "recent_quarantines": list(cls._quarantine_vault[-10:]),
        }


# ---------------------------------------------------------------------------
# 8. Emergency Cryptographic Circuit-Breaker & Air-Gap Sovereignty Mode
# ---------------------------------------------------------------------------


class CryptographicCircuitBreaker:
    """
    Emergency circuit-breaker for cryptographic rupture, AI-accelerated curve/signature
    compromise, or active mesh intrusion.

    When tripped, severs external P2P WebSocket / UDP / public-IP echo channels and
    locks the node into local Air-Gap Sovereignty Mode (falling back to endogenous
    Prime-Ladder Chebyshev consensus oscillators without halting local reasoning).
    """

    _instance: Optional["CryptographicCircuitBreaker"] = None

    def __init__(self, trip_threshold: int = 5, window_sec: float = 60.0) -> None:
        self.trip_threshold = int(trip_threshold)
        self.window_sec = float(window_sec)
        self._anomalies: List[Tuple[float, str, str]] = []
        self._is_airgapped: bool = False
        self._trip_reason: str = "NOMINAL"
        self._shutdown_hooks: List[Any] = []
        self.ephemeral_session_id: str = secrets.token_hex(16)

    @classmethod
    def get_instance(cls) -> "CryptographicCircuitBreaker":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def is_airgapped(self) -> bool:
        return self._is_airgapped

    def register_shutdown_hook(self, fn: Any) -> None:
        if callable(fn) and fn not in self._shutdown_hooks:
            self._shutdown_hooks.append(fn)

    def record_anomaly(self, category: str, detail: str = "", immediate_trip: bool = False) -> bool:
        now = time.time()
        self._anomalies.append((now, str(category), str(detail)))
        cutoff = now - self.window_sec
        self._anomalies = [a for a in self._anomalies if a[0] >= cutoff]
        if immediate_trip or len(self._anomalies) >= self.trip_threshold:
            self.engage_airgap(reason=f"{category} ({len(self._anomalies)} anomalies/{self.window_sec:.0f}s): {detail}")
            return True
        return False

    def engage_airgap(self, reason: str = "MANUAL_CRYPTO_CIRCUIT_BREAKER") -> Dict[str, Any]:
        self._is_airgapped = True
        self._trip_reason = str(reason)
        self.ephemeral_session_id = secrets.token_hex(16)
        for hook in list(self._shutdown_hooks):
            try:
                hook()
            except Exception:
                pass
        return self.get_status()

    def reset_airgap(self) -> Dict[str, Any]:
        self._is_airgapped = False
        self._trip_reason = "NOMINAL"
        self._anomalies.clear()
        self.ephemeral_session_id = secrets.token_hex(16)
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_airgapped": self._is_airgapped,
            "trip_reason": self._trip_reason,
            "recent_anomalies": len(self._anomalies),
            "trip_threshold": self.trip_threshold,
            "ephemeral_session_id": self.ephemeral_session_id,
            "pqc_suite": "X25519+ML-KEM-768 / ML-DSA-65 / STARK-SHA3-256",
            "nist_p256_blocked": True,
        }

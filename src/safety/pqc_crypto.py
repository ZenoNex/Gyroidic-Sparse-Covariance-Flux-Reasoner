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
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        expected_digest = hashlib.sha3_512(canonical).hexdigest()
        if not hmac.compare_digest(str(signature_block.get("digest_sha3_512", "")), expected_digest):
            return False
        return cls.verify_bytes(
            canonical,
            str(signature_block.get("signature_b64", "")),
            str(signature_block.get("public_key_b64", "")),
        )

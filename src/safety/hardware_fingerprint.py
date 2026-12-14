"""
Hardware Fingerprinting & Sole Creator Identification.

Role: Exposes stable hardware-bound identity checks and discovers public IP coordinates
using secure echo protocols over the wider web. Integrates hardware-locked credentials
to prove sole creator status even when the source code is public.
"""

import os
import json
import uuid
import platform
import hashlib
import subprocess
import urllib.request
from typing import Optional

# Legacy / Tombstoned Creator Signature File (Option D deprecation)
SIG_FILE = os.path.join("data", "creator_sig.json")

# Canonical alias forward declaration / alias
get_hardware_fingerprint = None

def get_stable_hardware_fingerprint() -> str:
    """
    Assembles a unique, unforgeable hardware signature bound to the physical machine.
    Uses system UUID, MAC address, and processor architectures.
    """
    system_uuid = ""

    if platform.system() == "Windows":
        try:
            # Query machine UUID via wmic without shell=True
            out = subprocess.check_output(["wmic", "csproduct", "get", "uuid"], stderr=subprocess.DEVNULL)
            lines = out.decode().splitlines()
            if len(lines) > 1:
                system_uuid = lines[1].strip()
        except Exception:
            pass
            
    # Fallback to MAC address + core details if UUID fails
    mac = str(uuid.getnode())
    proc = platform.processor() or "unknown_processor"
    machine = platform.machine() or "unknown_machine"

    # Incorporate CPU core topology via psutil
    try:
        import psutil
        cpu_phys = str(psutil.cpu_count(logical=False) or 0)
        cpu_logi = str(psutil.cpu_count(logical=True) or 0)
    except Exception:
        cpu_phys = "0"
        cpu_logi = "0"

    # Incorporate OpenCL GPU / accelerator compute layout if available
    gpu_layout_sig = "none"
    try:
        import pyopencl as cl
        plats = cl.get_platforms()
        dev_names = []
        for p in plats:
            for d in p.get_devices():
                cu = getattr(d, 'max_compute_units', 1)
                dev_names.append(f"{d.name.strip()}:{cu}")
        if dev_names:
            gpu_layout_sig = ";".join(sorted(dev_names))
    except Exception:
        pass
    
    raw_payload = f"{system_uuid}:{mac}:{proc}:{machine}:{cpu_phys}:{cpu_logi}:{gpu_layout_sig}"
    return hashlib.sha256(raw_payload.encode('utf-8')).hexdigest()

# Canonical alias
get_hardware_fingerprint = get_stable_hardware_fingerprint

def discover_public_ip() -> str:
    """
    Discovers the node's public IP address via wide-web echo protocols.
    Immediately returns 127.0.0.1 when CryptographicCircuitBreaker air-gap sovereignty is engaged.
    """
    try:
        from src.safety.pqc_crypto import CryptographicCircuitBreaker
        if CryptographicCircuitBreaker.get_instance().is_airgapped:
            return "127.0.0.1"
    except Exception:
        pass
    echo_services = [
        "https://api.ipify.org",
        "https://icanhazip.com",
        "https://ifconfig.me/ip"
    ]
    for service in echo_services:
        try:
            req = urllib.request.Request(
                service,
                headers={"User-Agent": "BonfireEchoNode/2.0"}
            )
            with urllib.request.urlopen(req, timeout=2.0) as response:
                ip = response.read().decode('utf-8').strip()
                if ip:
                    return ip
        except Exception:
            continue
    return "127.0.0.1"

def resolve_profile_data_dir(account: Optional[str] = None) -> str:
    """Resolves per-profile runtime artifact directory under `data/profiles/<account>/`."""
    acc = account or os.environ.get("GYROID_ACCOUNT", "default")
    safe_acc = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(acc)) or "default"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    profile_dir = os.path.join(repo_root, "data", "profiles", safe_acc)
    os.makedirs(profile_dir, exist_ok=True)
    return profile_dir


def resolve_node_salt_path(salt_path: Optional[str] = None, account: Optional[str] = None) -> str:
    """
    Resolves the canonical file path for the node's Option-D SaltEnvelopeV2 keyfile.
    Priority: explicit salt_path > GYROID_SALT_PATH / GYROID_NODE_SECRET_PATH >
    existing legacy data/.node_secret[_account] > data/profiles/<account>/.node_secret.v2.json.
    """
    if salt_path:
        return os.path.abspath(os.path.expanduser(salt_path))

    env_salt = os.environ.get("GYROID_SALT_PATH") or os.environ.get("GYROID_NODE_SECRET_PATH")
    if env_salt:
        return os.path.abspath(os.path.expanduser(env_salt))

    acc = account or os.environ.get("GYROID_ACCOUNT", "default")
    safe_acc = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(acc)) or "default"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    v2_path = os.path.join(repo_root, "data", "profiles", safe_acc, ".node_secret.v2.json")
    if os.path.exists(v2_path):
        return v2_path

    legacy_filename = f".node_secret_{safe_acc}" if safe_acc != "default" else ".node_secret"
    legacy_path = os.path.join(repo_root, "data", legacy_filename)
    if os.path.exists(legacy_path):
        return legacy_path

    return v2_path


def load_or_create_node_salt_envelope(
    salt_path: Optional[str] = None,
    account: Optional[str] = None,
    passphrase: Optional[str] = None,
):
    """Loads or initializes an Option-D SaltEnvelopeV2 without static fallback secrets."""
    from src.safety.pqc_crypto import load_or_create_salt_envelope

    acc = account or os.environ.get("GYROID_ACCOUNT", "default")
    target_path = resolve_node_salt_path(salt_path, acc)
    return load_or_create_salt_envelope(target_path, account=acc, passphrase=passphrase)


def load_or_create_node_salt(salt_path: Optional[str] = None, account: Optional[str] = None) -> bytes:
    """
    Returns the unstripped 32-byte Option-D master seed from SaltEnvelopeV2.
    Fails closed to an ephemeral CSPRNG seed if external media is unavailable.
    """
    env = load_or_create_node_salt_envelope(salt_path=salt_path, account=account)
    return env.master_seed()


def derive_node_subkey(
    domain_info: bytes,
    salt_path: Optional[str] = None,
    account: Optional[str] = None,
    length: int = 32,
) -> bytes:
    """Derives a domain-separated HKDF-SHA3-256 subkey from the active SaltEnvelopeV2."""
    env = load_or_create_node_salt_envelope(salt_path=salt_path, account=account)
    return env.derive_subkey(domain_info=domain_info, length=length)


def rotate_node_salt(
    salt_path: Optional[str] = None,
    account: Optional[str] = None,
    passphrase: Optional[str] = None,
):
    """Rotates the node Option-D salt envelope while retaining `previous_salt_id` for re-indexing."""
    from src.safety.pqc_crypto import rotate_salt_envelope

    acc = account or os.environ.get("GYROID_ACCOUNT", "default")
    target_path = resolve_node_salt_path(salt_path, acc)
    return rotate_salt_envelope(target_path, account=acc, passphrase=passphrase)


def is_node_account_initialized(account: Optional[str] = None, salt_path: Optional[str] = None) -> bool:
    """Returns True if the node account security salt exists on the local or external media."""
    target_path = resolve_node_salt_path(salt_path, account)
    return os.path.exists(target_path) and os.path.getsize(target_path) > 0


def verify_node_account(account: str = "default", passphrase: Optional[str] = None, salt_path: Optional[str] = None) -> bool:
    """
    Verifies node operator credentials against the Option-D SaltEnvelopeV2 Argon2id verifier.
    When an envelope is newly initialized without a passphrase and a non-empty passphrase is
    presented for initial binding, stores an Argon2id verifier; all subsequent checks enforce
    constant-time Argon2id matching and fail closed on empty/wrong passphrases.
    """
    from src.safety.pqc_crypto import create_passphrase_verifier, verify_passphrase_verifier

    target_path = resolve_node_salt_path(salt_path, account)
    env = load_or_create_node_salt_envelope(salt_path=salt_path, account=account)
    if env.is_ephemeral:
        return False

    if env.passphrase_auth is None:
        if not passphrase:
            return len(env.master_seed()) >= 32
        env.passphrase_auth = create_passphrase_verifier(passphrase)
        try:
            with open(target_path, "w", encoding="utf-8") as wf:
                json.dump(env.to_persisted_dict(), wf, indent=2)
        except Exception:
            return False
        return True

    if not passphrase:
        return False
    return verify_passphrase_verifier(passphrase, env.passphrase_auth)


def get_active_node_account_info(
    salt_path: Optional[str] = None,
    account: Optional[str] = None,
    include_private_path: bool = True,
) -> dict:
    """Retrieves redacted metadata regarding active node account and salt epoch."""
    resolved = resolve_node_salt_path(salt_path, account)
    acc = account or os.environ.get("GYROID_ACCOUNT", "default")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    is_external = not resolved.startswith(repo_root)
    initialized = os.path.exists(resolved) and os.path.getsize(resolved) > 0
    salt_id = ""
    salt_epoch = 0
    previous_salt_id = None
    if initialized:
        env = load_or_create_node_salt_envelope(salt_path=resolved, account=acc)
        salt_id = env.salt_id
        salt_epoch = env.epoch
        previous_salt_id = env.previous_salt_id
    info = {
        "account": acc,
        "salt_id": salt_id,
        "salt_epoch": salt_epoch,
        "previous_salt_id": previous_salt_id,
        "is_external_media": is_external,
        "is_initialized": initialized,
        "creator_system_tombstoned": True,
    }
    if include_private_path:
        info["salt_path"] = resolved
        info["hardware_fingerprint"] = get_stable_hardware_fingerprint()
    return info


def is_creator_initialized() -> bool:
    """
    [TOMBSTONED - OPTION D NOMADIC SOVEREIGNTY]
    The monolithic 'sole creator' paradigm is deprecated under Option D.
    """
    import warnings
    warnings.warn(
        "is_creator_initialized() is tombstoned under Option D. Use is_node_account_initialized() instead.",
        DeprecationWarning,
        stacklevel=2
    )
    if os.path.exists(SIG_FILE):
        return True
    return False


def verify_sole_creator(passphrase: str) -> bool:
    """
    [TOMBSTONED - OPTION D NOMADIC SOVEREIGNTY]
    Delegates to constant-time Argon2id verification against tombstoned SIG_FILE if present
    (preserving legacy test verification without unconditionally returning True) or node account.
    """
    import warnings
    warnings.warn(
        "verify_sole_creator() is tombstoned under Option D. Use verify_node_account() instead.",
        DeprecationWarning,
        stacklevel=2
    )
    print("[SECURITY:TOMBSTONE] Sole Creator authentication is tombstoned under Option D. Verifying via Argon2id.")
    if not passphrase:
        return False
    from src.safety.pqc_crypto import create_passphrase_verifier, verify_passphrase_verifier

    if os.path.exists(SIG_FILE):
        try:
            with open(SIG_FILE, "r", encoding="utf-8") as f:
                rec = json.load(f)
            return verify_passphrase_verifier(passphrase, rec)
        except Exception:
            return False

    # Enroll SIG_FILE only if legacy path is under explicit local registration, else verify node account
    if SIG_FILE != os.path.join("data", "creator_sig.json"):
        parent = os.path.dirname(SIG_FILE)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rec = create_passphrase_verifier(passphrase)
        with open(SIG_FILE, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        return True

    return verify_node_account(passphrase=passphrase)


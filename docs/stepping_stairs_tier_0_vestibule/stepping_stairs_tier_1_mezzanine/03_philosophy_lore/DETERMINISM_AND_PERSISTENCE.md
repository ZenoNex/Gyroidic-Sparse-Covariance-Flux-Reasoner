# Determinism, Hashing, and Persistence Policy

## Scope and Principles
This document defines the strict determinism, cryptographic/high-throughput hashing, state persistence, and interface-boundary policies governing data ingestion, memory retrieval, state loading, and result reporting across the Gyroidic Sparse Covariance Flux Reasoner.

The reasoner enforces **constructive determinism**: stochasticity is never simulated through unseeded pseudo-random number generators (`torch.randn`, Python `random`). Instead, non-ergodic entropy is grounded in physical hardware jitter (nanosecond timer drift, DRAM $t_{\text{RFC}}$ row-refresh stalls), while all internal memory addressing, trust tables, and ingestion identifiers are provably deterministic, cross-platform invariant, and persistent across process boundaries.

---

## 1. Determinism and Hashing Architecture

```mermaid
graph TD
    subgraph EntropySubstrate["Physical Entropy & Jitter Substrate"]
        HW["Hardware Timer / Thermal Nanosecond Drift"]
        DRAM["DRAM t_RFC Refresh Stalls (PyOpenCL Sovereignty)"]
        HJ["harvest_honest_jitter()<br/>Zero Synthetic PRNGs (torch.randn prohibited)"]
        HW --> HJ
        DRAM --> HJ
    end

    subgraph Stabilization["Numerical Stabilization Layer"]
        FP["FixedPointField (int64 scale S = 2^16 or adaptive power-of-2)"]
        Q["Int16 Quantization: (clamp(-3e4, 3e4) * 100).short()"]
        SALT["Persistent Salt Buffer: _hash_salt (state_dict registered)"]
        HJ --> FP
        FP --> Q
    end

    subgraph HashingEngines["Deterministic Hashing Engines"]
        XXH["C++ xxHash (xxh64_intdigest / xxh3_64)<br/>Runtime Trust Vault & Memory Slot Mapping"]
        BLAKE["Blake2s (Digest size 10-16)<br/>Ingestion IDs & Session Fingerprinting"]
        SHA["SHA-256 (Fallback & Paper Signatures)<br/>Fossil Payload Cryptographic Sealing"]
        SALT --> XXH
        Q --> XXH
        Q --> BLAKE
        Q --> SHA
    end

    subgraph StorageBoundary["Persistence & Machine Boundary"]
        SD["PyTorch state_dict (strict=False forward-compatible)"]
        SAN["Boundary Sanitation (NaN/Inf -> 0.0, Numeric First)"]
        XXH --> SD
        BLAKE --> SD
        SHA --> SD
        SD --> SAN
    end
```

---

## 2. Ingestion and Identification Hashing (Blake2s)

### Policy
All ingestion-generated identifiers, dataset partition hashes, and conversation dyad keys must be bitwise reproducible across runs, processes, and different operating systems.

### Method
Identifiers are computed via a Blake2s digest over canonically sorted JSON:
```python
canonical_bytes = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')
hexdigest = hashlib.blake2s(canonical_bytes, digest_size=10).hexdigest()
stable_id = f"{prefix}_{hexdigest}"
```

### Rationale
Python's built-in `hash()` is randomized per process via `PYTHONHASHSEED`. Using Blake2s with canonical serialization guarantees cross-host and cross-run key identity for caching, fossil retrieval, and dataset sharding.

---

## 3. High-Throughput Memory & Trust Vault Hashing (C++ xxHash)

### Policy
Runtime forward passes requiring table lookups, memory slot indexing, and LSB salt extraction (such as in [`HeritableTrustVault`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/models/resonance_cavity.py#L84) and [`UniversalTopologyConverter`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/universal_topology_converter.py#L165)) use C-accelerated hashing (`xxh64` or `xxh3_64`) for **non-cryptographic** slot indexing, while security-critical salts and integrity digests use HKDF-derived 256-bit keys and full `SHA3-256` / `SHA3-512` / `BLAKE2b` (`>= 256`-bit Grover margin).

### Salt Buffer Isolation & `salt_id` Metadata (Option-D Migration v2)
- **Envelope Path & Lossless Legacy Upgrade**: `resolve_node_salt_path` (`src/safety/hardware_fingerprint.py`) resolves `--salt-path` / `GYROID_SALT_PATH` first, then existing `data/.node_secret` or `data/.node_secret_<account>`, and otherwise `data/profiles/<account>/.node_secret.v2.json`. When `load_or_create_salt_envelope` (`src/safety/pqc_crypto.py`) encounters an unmigrated 32-byte legacy binary keyfile (e.g., an unbooted per-account `data/.node_secret_<account>`), it reads the raw bytes verbatim without `.strip()` and upgrades the envelope in-place to `schema: "gyroid-key-v2"` (`salt_id`, `epoch`, `master_seed_b64`, `Argon2id` `passphrase_auth`, and optional `previous_salt_id` rotation window).
- **No Raw Secrets in Checkpoints**: Secret master keys (`_hmac_key`) and private HMAC salts (`_hash_salt`) MUST NOT be exported inside `gyroid_state.pt` `state_dict()`. Only public non-secret key identifiers (`salt_id`, `previous_salt_id`) and non-secret table-indexing metadata persist alongside checkpoints, and checkpoint loaders MUST scrub legacy `_hmac_key` / `_hash_salt` keys on load.
- **Deterministic Re-Indexing Window**: `HeritableTrustVault` derives its subkey via `HKDF-SHA3-256(ikm=master_seed, info=b"gyroid/v2/trust-vault")` and records `previous_salt_id` across key rotation so legacy slots can re-index deterministically without leaking the underlying master key.

### Floating-Point Jitter Quantization
Floating-point arithmetic introduces microscopic coprocessor and compiler non-determinism ($a + (b+c) \neq (a+b) + c$). To eliminate this before hashing:
```python
# Quantise to int16 to stabilise floating-point jitter before hashing
row_ints = (row.float().clamp(-3e4, 3e4) * 100).short().numpy().tobytes()
if _HAS_XXHASH:
    slot = xxhash.xxh64_intdigest(salt_bytes + row_ints) % self.table_size
else:
    digest = hashlib.sha256(salt_bytes + row_ints).digest()
    slot = struct.unpack_from('<Q', digest)[0] % self.table_size
```

---

## 4. Honest Jitter vs Synthetic PRNGs

### Absolute Ban on Unseeded PRNGs
The usage of `torch.randn`, `torch.rand`, and standard pseudo-random functions for non-ergodic perturbation or stochastic rounding is forbidden. Synthetic PRNGs simulate false randomness that decouples the system from physical computation.

### Physical Entropy Harvesting
All stochasticity is derived from physical hardware execution friction:
- **CPU Timer Jitter**: Microsecond and nanosecond jitter in physical execution timing.
- **Thermal Memory Friction**: DRAM $t_{\text{RFC}}$ row-refresh timing variances.
- **PyOpenCL Dual-Queue Hedging**: Measuring queue race latency via `SiliconSovereigntyEngine.get_hardware_latency_anchor()`.

When hardware jitter is unavailable, the fallback must be a deterministic metallic-ratio Weyl sequence ($\phi = \frac{\sqrt{5}-1}{2}$), never an unseeded pseudo-random generator.

---

## 5. Non-Strict State Loading (Forward Compatibility)

### Policy
Engine checkpoints and fossil states are loaded with `strict=False` to preserve forward compatibility as polynomial degrees $K$, residue dimensions, and topological heads evolve.

### Behavior
```python
checkpoint = torch.load(fpath, map_location='cpu')
missing, unexpected = self.load_state_dict(checkpoint, strict=False)
if missing or unexpected:
    logger.info(f"Loaded checkpoint with {len(missing)} missing and {len(unexpected)} unexpected keys.")
```

---

## 6. Deterministic Non-Finite Repair & Boundary Sanitation

### Post-Load Tensor Scan
Immediately following `load_state_dict`, all tensors are scanned. Any NaN or Inf entries are deterministically repaired to `0.0`:
```python
for name, param in self.named_parameters():
    if not torch.isfinite(param).all():
        param.data = torch.nan_to_num(param.data, nan=0.0, posinf=0.0, neginf=0.0)
```

### Boundary Policy
Before returning telemetry, embeddings, or metrics to external UI consumers or disk:
1. Floats: `NaN` / `Inf` are clamped to `0.0`.
2. Tensors: Elementwise non-finite values are zeroed while preserving exact shape and dtype.
3. Booleans: Internal control flows must use continuous numeric metrics (`closure_score`, `margin`), projecting to boolean truth values only at the machine boundary display.

### Verification & Threshold Persistence (`ShamirThresholdSharing` / `GlobalPASAPI`)
- **Mersenne-Prime $(t, n)$ Threshold Sharing**: Cross-node state recovery in [`ShamirThresholdSharing`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/p2p/bonfire_consensus.py) and `NonEulerShamirTopologySharing` operates over the exact integer prime field $\mathbb{F}_{M_{521}}$ ($M_{521} = 2^{521} - 1$), avoiding floating-point Lagrange drift while enforcing Meliponini selective puncture (`~0.3333` masked coordinates) and hash-based VSS (`SHA3-256`) share commitments prior to P2P distribution.
- **Irreducible `PAS_zeta` Drift Floor**: In [`GlobalPASAPI`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/global_pas_api.py), step-to-step `PAS_zeta` is measured from actual state transitions (`0.5 * rel_delta + 0.5 * pas_delta`) with a non-zero hardware-jitter floor ($\text{PAS}_\zeta \neq 0$ per CODES v40).

---

## 7. Honest Cryptographic Boundaries & Post-Quantum Migration Target
- **Non-Cryptographic vs. Cryptographic Separation**: Geometric invariants (`EnhancedBezoutCRT`, `PolynomialCoprimeConfig`, `check_glyphlock`, `TEA-salt`, `xxh64`, and `harvest_honest_jitter`) provide structural stability and physical modeling stochasticity, NOT cryptographic confidentiality or unforgeability. Key generation, session tokens, nonces, and salts MUST use OS CSPRNG entropy (`secrets.token_bytes(32)` / `os.urandom(32)`).
- **Grover-Safe Integrity & Domain Separation**: Security-critical commitments, integrity checks, and tokens MUST use `>= 256`-bit digests (`SHA3-256`, `SHA3-512`, `BLAKE2b`, `HMAC-SHA3-256`, or `HMAC-SHA-512`) and never `md5` or truncated sub-256-bit security IDs (short `blake2s` prefixes are strictly restricted to non-adversarial UI display tags). `PASLockToken` MUST enforce replay nonces and future-timestamp skew bounds.
- **Shor-Resistant P2P & ZK Target (`cryptography >= 50.0.1`)**: Peer transport, Shamir share envelopes, and `soliton_smith.pt` exports use hybrid `X25519 + ML-KEM-768` (FIPS 203) key encapsulation with `AES-256-GCM` and `ML-DSA-65` (FIPS 204) digital signatures. `ZKAggregator` explicitly prohibits pairing-based `bn128` Groth16 in production and targets hash/lattice post-quantum ZK (STARK/FRI over prime fields + Lean 4 certificates). Checkpoint and P2P loading MUST disallow arbitrary unverified `pickle` deserialization (`weights_only=True` or safe structured payloads).

---

## 7. Verification Checklist

1. **State Persistence Test**:
   ```powershell
   .venv\scripts\python.exe -m pytest tests/04_components_and_mechanics/test_deepinfer_biomimetic_rehybridizations.py
   ```
2. **Deterministic Hash Invariance**:
   Verify that repeated calls to `HeritableTrustVault._hash` produce identical slot indices for identical residue tensors.
3. **C++ Acceleration Audit**:
   Confirm that `xxhash`, `pyarrow`, and `pyopencl` load without fallback degradation in `.venv\scripts\python.exe`.

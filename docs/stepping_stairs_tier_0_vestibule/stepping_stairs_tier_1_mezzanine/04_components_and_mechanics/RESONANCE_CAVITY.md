# Resonance Cavity: Dark Matter Memory and Heritable Trust

**Module**: [`src/models/resonance_cavity.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/models/resonance_cavity.py)

The **Resonance Cavity** is the specialized memory module that stores the Self-Model and Dark Matter configurations of the reasoner. Unlike standard Transformer KV-caches which store sequential historical tokens at quadratic $O(N^2)$ memory cost, the Resonance Cavity stores meta-cognition, topological invariants, and heritable residue priors at fixed $O(K)$ complexity across $K$ co-prime functional fields.

---

## 1. Architecture and Dataflow

```mermaid
graph TD
    subgraph Inputs["Inference & Feedback Signals"]
        AS["Attention States<br/>[batch, seq_len, hidden_dim]"]
        ID["Introspection Directions<br/>[batch, hidden_dim]"]
        ER["Expected Residues<br/>[batch, K]"]
        GC["GCVE Violation Pressures<br/>[batch, num_windows]"]
        RR["Refined Residues (System 2 ADMM)<br/>[batch, K]"]
        ME["Multimodal Excitation<br/>[batch, dim]"]
    end

    subgraph Core["Resonance Cavity State Evolution"]
        GFA["Gyroidic Flux Alignment<br/>w_hat = w * exp(-V / Phi)"]
        DIFF["Differential Manifold Update<br/>dM_k/dt = -gamma*M_k + Flux + kappa*I + eta*P + lambda*V"]
        PHF["Prime Harmonic Field Bank<br/>F(t) = sum a_n * sin(2*pi*p_n*t + phi_n)"]
        BM["Breather Mode Excitations<br/>u_n(x, t) localized sine-Gordon solitons"]
    end

    subgraph Trust["Heritable Trust Vault (Determinism Engine)"]
        Q["Int16 Float Quantization<br/>clamp(-3e4, 3e4) * 100"]
        SALT["Non-Persisted HKDF Key<br/>_vault_hmac_key (excluded from state_dict; salt_id metadata only)"]
        XXH["C++ xxHash xxh64_intdigest<br/>Deterministic Slot Indexing"]
        STT["Symbolic Trust Table<br/>Preserves Contradictions & Amplifies Survival"]
    end

    subgraph Outputs["Memory & Steering Outputs"]
        MS["Aggregated Memory State<br/>[batch, K * num_modes, hidden_dim]"]
        RP["Residue Prior & Confidence<br/>[K] and [K]"]
        RS["Resonance Top-K Modes<br/>(Adaptive Pruning under Load)"]
    end

    AS --> GFA
    GC --> GFA
    GFA --> DIFF
    ID --> DIFF
    ME --> DIFF
    DIFF --> PHF
    DIFF --> BM
    
    RR --> Q
    ER --> Q
    SALT --> XXH
    Q --> XXH
    XXH --> STT
    STT --> DIFF
    
    DIFF --> MS
    STT --> RP
    PHF --> RS
    BM --> RS
```

---

## 2. Core Mathematical Formalism

### 2.1 Differential Manifold Evolution
The cavity maintains a persistent memory state $M_k \in \mathbb{R}^{\text{num\_modes} \times \text{hidden\_dim}}$ for each polynomial functional field $k \in \{0, \dots, K-1\}$, evolving via:

$$
\frac{dM_k}{dt} = \underbrace{-\gamma M_k}_{\text{Decay}} + \underbrace{\sum A^H R}_{\text{Symbolic Flux}} + \underbrace{\kappa I}_{\text{Introspection}} + \underbrace{\eta P}_{\text{Heritable Patterns}} + \underbrace{\lambda V}_{\text{Topological Violation}}
$$

Where:
- **Symbolic Flux ($A^H R$)**: Primary reasoning flow from System 1, warped by `GyroidicFluxAlignment`.
- **Introspection ($\kappa I$)**: Validated meta-cognitive steering directions (moral, non-teleological, creative).
- **Heritable Patterns ($\eta P$)**: Surviving residue combinations reinforced through the `HeritableTrustVault`.
- **Topological Violation ($\lambda V$)**: Structural feedback from the GCVE (Gyroid Covariance Volume Element) probe.

### 2.2 Gyroidic Flux Alignment
Warps attention weights away from manifold tears and singular boundaries:

$$
\hat{w} = w \cdot \exp\left( -\frac{V}{\Phi + \epsilon} \right)
$$

Where $V$ is the local Gyroid violation score and $\Phi$ is the integrated manifold flux.

### 2.3 Prime-Anchored Harmonic Field Superposition
The global field is a deterministic superposition of prime-indexed frequencies:

$$
F(t) = \sum_{n=1}^{N} a_n \sin(2\pi p_n t + \phi_n)
$$

Where:
- $p_n$: The $n$-th prime from the canonical prime ladder.
- $a_n$: Resonator amplitude evolved from structural reinforcement.
- $\phi_n$: Non-commutative Berry phase offset accumulated monotonically over time (Arrow of Time).

---

## 3. Determinism and the Heritable Trust Vault

### 3.1 The Determinism Vulnerability in Legacy Hashing
Standard Python hashing relies on `hash()`, which is randomized per process via `PYTHONHASHSEED`. If a model relies on runtime hashing to index memory slots or trust scores:
1. Re-running the same model checkpoint yields completely different slot mappings.
2. Cross-host and distributed workers lose synchronization.
3. Floating-point roundoff differences across BLAS backends (MKL, OpenBLAS, CUDA) cause adjacent floats to jump hash buckets.

### 3.2 The Determinism Architecture in HeritableTrustVault
The [`HeritableTrustVault`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/models/resonance_cavity.py#L76) eliminates non-determinism while preventing secret material from leaking into model checkpoints via a four-tier architecture:

1. **Non-Persisted HKDF Key & Scrubbed Legacy Salt**:
   - `_vault_hmac_key` (and optional `_previous_vault_hmac_key`) is derived via `HKDF` (`DOMAIN_TRUST_VAULT`) from explicit `salt`, `GYROIDIC_HASH_SALT`, `load_or_create_node_salt_envelope()`, or ephemeral CSPRNG (`secrets.token_bytes(32)`).
   - `_vault_hmac_key` is stored strictly as a Python attribute outside `state_dict()` (never registered via `register_buffer` or `nn.Parameter`).
   - Only public `salt_id` and `previous_salt_id` rotation metadata persist, and `_load_from_state_dict()` explicitly scrubs any legacy `_hash_salt` keys on load (`state_dict.pop(prefix + '_hash_salt', None)`).
2. **Float Stabilization via Int16 Quantization**:
   - Continuous residue floats are clamped to $[-30000, 30000]$ and scaled by 100 before conversion to short integers (`.short().numpy().tobytes()`).
   - This eliminates floating-point coprocessor jitter before the byte payload reaches the hash engine.
3. **C++ Accelerated xxHash Engine**:
   - Uses `xxhash.xxh64_intdigest(active_key + row_ints)` directly in C.
   - Operates 10-50x faster than standard Python hashing.
   - Includes automatic transparent fallback to `hashlib.sha3_256` if `xxhash` is unavailable:
   ```python
   if _HAS_XXHASH:
       slot = xxhash.xxh64_intdigest(active_key + row_ints) % self.table_size
   else:
       digest = hashlib.sha3_256(active_key + row_ints).digest()
       slot = struct.unpack_from('<Q', digest)[0] % self.table_size
   ```
4. **Modulo Slot Mapping**:
   - The resulting 64-bit integer digest is reduced modulo `self.table_size`, mapping each residue configuration to an exact table index.

### 3.3 Contradictory Coexistence & Survivorship Amplification
- **Contradiction Preservation**: Competing hypotheses for the same symbolic domain are permitted to coexist in separate slots without premature forced collapse.
- **Survivorship Amplification**: Validated patterns from System 2 ADMM consensus amplify their slot's survivorship score $S \in [0, 1]$.
- **Evolutionary Mutation Bias**: High-trust patterns damp mutation rate during neuro-evolution:
  $$
  \eta = \eta_0 \cdot (1 - \text{Trust})
  $$
  Features with high trust become "fossilized" into the structural memory, guarding against catastrophic forgetting.

---

## 4. Breather Mode Solitons & O(K) Memory Footprint

Concept packets are stored as sine-Gordon breather solitons:

$$
u_n(x, t) = 4 \arctan\left[ \frac{\sqrt{1 - \omega_n^2}}{\omega_n} \cdot \frac{\sin(\omega_n t)}{\cosh\left(\sqrt{1 - \omega_n^2}\,(x - x_n)\right)} \right]
$$

- **Stability Guarantee**: Breather frequencies strictly satisfy $\omega_n = 1 / p_n < 1$, preventing radiation loss.
- **Feature Scar Preservation**: While architectures like Mamba smooth historical context into a single running summary, Breather Modes preserve the topological scar (exact CRT residue tuple and curvature at the time of fossilization) in one of $K$ fixed slots.
- **Adaptive Pruning**: Under system load $\text{load} > 0.5$, candidate retrieval modes are dynamically pruned:
  $$
  \text{top\_k} \leftarrow \max\left(1, \left\lfloor \text{top\_k} \cdot \left(1.0 - (\text{load} - 0.5) \cdot 1.5\right) \right\rfloor\right)
  $$

---

## 5. Verification and Usage

```python
import torch
from src.models.resonance_cavity import ResonanceCavity

# Initialize cavity with 5 prime fields and hidden dimension 256
cavity = ResonanceCavity(dim=256, K=5, num_modes=16)

# Inputs from System 1 and System 2
attention_states = torch.randn(2, 32, 256)
refined_residues = torch.randn(2, 5)

# Forward pass
outputs = cavity(
    attention_states=attention_states,
    refined_residues=refined_residues,
    dt=0.1
)

# Deterministic memory state and residue prior
memory_state = outputs['memory_state']  # [2, 80, 256]
prior = outputs['residue_prior']        # [5]
confidence = outputs['prior_confidence'] # [5]
```

---

## 6. Spatial Non-Mode-Locking via Einstein Monotile Boundary Reflection Operator ($R_{\text{monotile}}$)

While the `PrimeResonanceLadder` prevents harmonic collapse and mode-locking in the *frequency domain* ($f_{p_n} = 2\pi \ln p_n$), standing wave modes (Bessel $J_0$ cylindrical modes) inside the cavity historically faced the risk of locking into rigid, degenerate spatial nodal lines along symmetric Euclidean boundaries, freezing cymatic memory patterns into unreactive traps.

To eliminate spatial mode-locking, `ResonanceCavity` incorporates the **Einstein Monotile Boundary Reflection Operator**:
1. **The Spatial Mirror to the Prime Resonance Ladder**:
   The Hat aperiodic monotile acts as the exact geometric/spatial counterpart to prime frequencies. By structuring cavity reflection walls with aperiodic monotile phases:
   $$R_{\text{monotile}} = \text{diag}(\cos(\Phi_k)) + \Omega_{\text{chiral}}$$
   where $\Phi_k$ are irrational phases generated by Hat substitution tiles.
2. **Dynamic Mode Decoupling (`break_spatial_mode_lock`)**:
   During memory state updates, standing wave modes are perturbed:
   $$C_{\text{new}} = C + \eta_{\text{coupling}} (R_{\text{monotile}} C - C)$$
   Degenerate spatial nodal lines never form periodic standing interference traps, ensuring that memory slots remain dynamic, responsive, and receptive to new evidence.


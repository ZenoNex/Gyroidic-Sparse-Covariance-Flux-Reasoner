# GyroidicFluxReasoner: Main Model

> Complete Gyroidic Sparse Covariance Flux Reasoner integrating all three systems.
> **Source**: [`src/models/gyroid_reasoner.py`](../../../src/models/gyroid_reasoner.py) (1194 lines)

---

## 1. Architecture Overview

The model implements the **Horse/Horn/Magic** triad from [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md):

```mermaid
graph TB
    subgraph "Inputs"
        T["text_emb [B, 768]"]
        G["graph_emb [B, 256]"]
        N["num_features [B, 64]"]
    end

    subgraph "System 1: Horse (Intuition)"
        EMB["PolynomialFunctionalEmbedder<br/> residues [B, K, D]"]
        TF["ModularTransformerLayer 4<br/>+ dynamic attention mask"]
        RC["ResonanceCavity<br/>(memory + residue prior)"]
    end

    subgraph "System 2: Horn (Physics-ADMM)"
        KAGH["KAGHBlock (surrogate)"]
        ADMM["OperationalAdmm<br/>(constraint probes)"]
        CALM["CALM Predictor<br/>(trajectory veto)"]
    end

    subgraph "Magic: Topology & Repair"
        GCVE["SparseGyroidCovarianceProbe"]
        ORCH["UniversalOrchestrator"]
        CS["ChernSimonsGasket"]
        SOL["SolitonStabilityHealer"]
        LOVE["LoveInvariantProtector"]
    end

    T & G & N --> EMB
    EMB --> TF
    TF --> |"failure_mask"| ADMM
    ADMM --> |"refined residues"| CRT["CRT Reconstruction"]
    TF --> CRT
    TF --> HOUT["h_out Structural Tensor<br/>[B, hidden_dim]"]

    GCVE -.-> |"violation pressure"| TF
    GCVE -.-> |"gcve_pressure"| KAGH
    ORCH -.-> |"regime routing"| TF
    RC -.-> |"heritable trust"| CRT
    CS -.-> |"logic leak plugging"| CRT
    LOVE -.-> |"love protection"| HOUT
    SOL -.-> |"soliton healing"| HOUT
```

---

## 2. Constructor Parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `text_dim` | 768 | Text embedding dimension |
| `graph_dim` | 256 | Graph embedding dimension |
| `num_dim` | 64 | Numerical feature dimension |
| `hidden_dim` | 512 | Hidden dimension |
| `num_layers` | 4 | Transformer layers |
| `num_heads` | 8 | Attention heads |
| `num_functionals` | 5 | Polynomial functionals (K) |
| `poly_degree` | 4 | Polynomial degree passed directly to `PolynomialCoprimeConfig` |
| `poly_basis` | `'chebyshev'` | Basis type |
| `dropout` | 0.1 | Dropout rate |
| `use_introspection` | `True` | Geometric self-model probes |
| `use_gyroid_probes` | `True` | GCVE violation detection |
| `use_resonance` | `True` | Resonance cavity memory |
| `use_gdpo` | `True` | Decoupled CRT reconstruction |
| `use_admm` | `True` | Physics-ADMM repair |
| `admm_rho` | 2.0 | ADMM penalty |
| `admm_steps` | 50 | ADMM iterations |
| `use_saturation` | `False` | Symbolic saturated gates |

---

## 3. Submodule Map

### Core Pipeline
| Module | Class | Role |
|--------|-------|------|
| `embedder` | `PolynomialFunctionalEmbedder` | Multi-modal  CRT residue distributions |
| `layers[0..3]` | `ModularTransformerLayer` | Multi-field attention with Birkhoff projection |
| `crt` | `DecoupledPolynomialCRT` | GDPO-enhanced CRT reconstruction |
| `h_out` (Stage 9) | Sequence squeeze / mean pool | Direct structural tensor output `[B, hidden_dim]` |

### System 2 (ADMM)
| Module | Class | Role |
|--------|-------|------|
| `kagh_surrogate` | `KAGHBlock` | Forward physics surrogate |
| `calm_predictor` | `CALM` | Trajectory veto (entropic collapse detection) |
| `admm_primitive` | `OperationalAdmm` | Constraint probe solver |

### Topology & Pressure
| Module | Class | Role |
|--------|-------|------|
| `gyroid_probe` | `SparseGyroidCovarianceProbe` | GCVE violation detection |
| `sparse_explorer` | `SparseExplorerRouting` | Deep topological failure detection |
| `homology_pressure_fn` | `HomologyPressure` | Cycle-based obstruction pressure |
| `orchestrator` | `UniversalOrchestrator` | Play/Seriousness regime routing |

### Repair (Phase 1 Garbled Output)
| Module | Class | Role |
|--------|-------|------|
| `spectral_coherence_corrector` | `SpectralCoherenceCorrector` | Fix consonant clustering |
| `bezout_refresh` | `BezoutCoefficientRefresh` | Fix CRT modulus drift |
| `chern_simons_gasket` | `ChernSimonsGasket` | Plug logic leaks |
| `soliton_healer` | `SolitonStabilityHealer` | Heal fractured solitons |
| `love_protector` | `LoveInvariantProtector` | Prevent love scalarization |
| `soft_gates` | `SoftSaturatedGates` | Prevent binary clipping |

### Introspection
| Module | Class | Role |
|--------|-------|------|
| `introspection` | `AggregateGeometricSelfModel` | Moral/uncertainty/creative/metacognitive probes |
| `resonance_cavity` | `ResonanceCavity` | Episodic memory + heritable residue priors |

---

## 4. Forward Pipeline

The 490-line forward method executes 9 stages:

### Stage 1: Embedding
```
text_emb, graph_emb, num_features  embedder  residue_distributions [B, K, D], h [B, 1, hidden]
```

### Stage 2: Gyroid Probes & Dynamic Attention
- **Probe**: [`SparseGyroidCovarianceProbe`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/topology/gyroid_covariance.py#L17) evaluates local spectral gap and eigenvalue decay:
  $$V = \max\left(0, \frac{\lambda_2 - \lambda_1}{\tau_{\text{decay}}}\right) + \frac{\lambda_{\min}}{\text{tr}(C_{\text{loc}})}$$
- **Dynamic Topological Gating**:
  - High violation ($V > 0.5$): Dense attention across full sequence to heal topological defects and reconnect torn clusters.
  - Low violation ($V \le 0.5$): Band-sparse attention (local half-window $w=2$) preserving linear computational solvency.
  - Over $O(K)$ Sine-Gordon Breather soliton slots ($K \le 8$), covariance eigendecomposition executes in $O(K^3) = O(1)$ (< 512 FLOPs), completely eliminating $O(N^4)$ Birkhoff OOM obstructions.
- **Explorer & Recovery**: `SparseExplorerRouting` monitors trajectory aborts and triggers paraconsistent restarts upon persistent topological deadlock.

### Stage 3a: Transformer Processing
```
h -> ModularTransformerLayer x 4 (with dynamic mask + trust_scalars) -> h
```

### Stage 3b: Phase 1 Repair Pipeline
1. **Spectral Coherence Correction**  adaptive consonant clustering fix
2. **Bzout Coefficient Refresh**  CRT modulus drift correction
3. **Chern-Simons Gasket**  plug logic leaks via polynomial co-prime system
4. **Love Invariant Protection**  prevent scalarization of love vector
5. **Soft Saturated Gates**  prevent binary clipping, PAS_h-adaptive hardening

### Stage 3c: Pressure Measurement & ADMM Repair
- `failure_mask = (reconstruction_pressure > 0.5) | (topological_pressure > budget)`
- In SERIOUSNESS regime: threshold tightens to 0.2
- If failures exist: `admm_primitive(initial_c, kagh_surrogate, gcve_pressure)`  refined residues
- Trust update: survivors freeze, failures mutate

### Stage 3d: Universal Orchestration
```
orchestrator(h, pressure_grad, pas_h, coherence)  h_orchestrated, regime, routing
```

### Stage 4: CRT Reconstruction
```
crt(residue_distributions, group_ids, trust_scalars)  reconstruction
```

### Stages 5-8: Diagnostics & Pressure
- **CRT kernel violations** and cycle detection
- **Introspection** (geometric self-model probes)
- **Resonance cavity** update (memory state, heritable trust)
- **Pressure separation** (selection vs containment  never scalarized):

| Pressure | Components | Purpose |
|----------|-----------|---------|
| **Selection** | CRT + KL + invariant | Symbolic configuration survival |
| **Containment** | Homology + gyroid + drift | Structural repair tension |

### Stage 9: Output
```
h -> squeeze(1) if S == 1 else mean(dim=1) -> h_out -> output.squeeze(-1) in results['output']
```
`GyroidicFluxReasoner` returns the structural tensor `h_out` directly (`output.squeeze(-1)` in `results['output']`), followed by soliton healing on final residues.

---

## 5. Inference Mode

`inference(text_emb, graph_emb, num_features)` wraps `forward()` under `torch.no_grad()`:
- No anchors/group_ids
- Returns `{output, reconstruction, confidence}` where `confidence = exp(-selection_pressure)`

---

## 6. Return Dictionary

| Key | Type | Shape/Value |
|-----|------|-------------|
| `output` | Tensor | `[B, hidden_dim]` |
| `reconstruction` | Tensor | `[B, ...]` |
| `selection_pressure` | `StructuralPressure` | Scalar (domain: selection) |
| `containment_pressure` | `StructuralPressure` | Scalar (domain: containment) |
| `crt_pressure` | `StructuralPressure` | Scalar (domain: symbolic) |
| `homology_pressure` | `StructuralPressure` | Scalar (domain: topological) |
| `gyroid_pressure` | `StructuralPressure` | Scalar (domain: geometric) |
| `h_drift` | Tensor | Homology drift scalar |
| `violations` | Dict | CRT kernel violations |
| `num_cycles` | int | Obstruction cycle count |
| `spectral_diagnostics` | Dict | Repair diagnostics |
| `love_diagnostics` | Dict | Love protection metrics |

When `return_analysis=True`: adds `residue_distributions`, `introspection`, `gyroid_results`, `constraint_graph`, `cycles`, `crt_diagnostics`.

---

## 7. Related Documentation

| Doc | Covers |
|-----|--------|
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | Horse/Horn/Magic triad, system-level design |
| [PHYSICS_ADMM.md](../02_math_physics_topology/PHYSICS_ADMM.md) | System 2 probe formalism, KAGH, CALM, CODES |
| [KAGH_NETWORKS.md](../stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/KAGH_NETWORKS.md) | KAGH-Boltzmann surrogate architecture |
| [MATHEMATICAL_DETAILS.md](../02_math_physics_topology/MATHEMATICAL_DETAILS.md) | CRT, Matrioshka, tensor dynamics, ADMR |
| [FGRT_FORMALIZATION.md](../02_math_physics_topology/FGRT_FORMALIZATION.md) | FGRT Annular (Ring) Pool manifold, chirality, chiral groupoid |
| [INVARIANT_OPTIMIZATION.md](../02_math_physics_topology/INVARIANT_OPTIMIZATION.md) | Four Non-Negotiable Laws, meta-invariants |
| [GARBLED_OUTPUT_REPAIR.md](../stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/GARBLED_OUTPUT_REPAIR.md) | Phase 1 repair pipeline details |
| [TEMPORAL_ASSOCIATION_TRAINING.md](../stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/TEMPORAL_ASSOCIATION_TRAINING.md) | Survivorship pressure, 500ms restless thermal guard, IHC BAO RP^4 shell, Fractal L'Hopital boundary, Enso/Inkblot emergence |
| [NONCOMMUTATIVITY_DYNAMICS.md](../02_math_physics_topology/NONCOMMUTATIVITY_DYNAMICS.md) | Curvature tensor $\Omega_{ij}$, Arrow-of-Time inflection, and `ComputeAffordanceType.ALGORITHMIC` $O(d)$ fallback |
| [TAILSLAYER_PYOPENCL_ARCHITECTURE.md](../../TAILSLAYER_PYOPENCL_ARCHITECTURE.md) | Dual-queue OpenCL execution, $t_{\text{RFC}}$ stall feelers, and 500ms Restless Thermal Latency Guard |

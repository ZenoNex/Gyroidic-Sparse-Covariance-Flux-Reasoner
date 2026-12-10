# Structural Monitors & Yield Criteria

> Adversarial stress testing, entropy monitoring, soliton detection, yield projections, and hunger drives.

---

## 1. CollapsePathPoisoner (AdversarialStressTester)

**Source**: [`src/core/collapse_poisoner.py`](../../../../src/core/collapse_poisoner.py) (181 lines)

Generates synthetic "rupture" events to verify the Speculative Homology Engine detects structural failures correctly.

### Capabilities

| Method | Purpose |
|--------|---------|
| `generate_synthetic_rupture(manifold)` | Creates orthogonal perturbation via Gram-Schmidt that should change Betti numbers |
| `compute_cycle_debt(state)` | Measures topological "boredom"  cosine similarity to history (>0.9 = repeat) |
| `forward(manifold, trigger_rupture)` | Returns `{cycle_debt, debt_warning}`  optional rupture tensor |

**Cycle Debt**: `debt = repeats / filled_history`. When `debt > 0.5`, the system is looping and needs structural perturbation.

---

## 2. LinguisticEntropyMonitor

**Source**: [`src/core/narrative_collapse.py`](../../../../src/core/narrative_collapse.py) (186 lines)

Monitors reasoning chain smoothness to detect hallucination loops and artificial smoothing.

| Check | Method | Trigger |
|-------|--------|---------|
| **Entropy** | `calculate_entropy(hidden)`  softmax entropy | `entropy < 0.01`  smoothing warning |
| **Trajectory** | `detect_smoothing(current, recent)`  cosine sim of consecutive deltas | `smoothness > 0.99`  linear trajectory |

Uses `ResidueObstructionGraph` for PAS_h integration. Forward returns `{entropy, smoothing_warning, is_linear, smoothness_score}`.

---

## 3. RelationalKappa

**Source**: [`src/core/relational_kappa.py`](../../../../src/core/relational_kappa.py) (154 lines)

Context-dependent soliton threshold  never learned, always architectural.

$$\kappa(t) = \mu_{\text{rupture}}(t) + \lambda \cdot \sigma_{\text{rupture}}(t)$$

where $\sigma_{\text{rupture}}(t)$ is computed from `tension_history` via `compute_bounded_correlation` ([`src/core/martinova_correlation.py`](../../../../src/core/martinova_correlation.py)).

| Parameter | Value | Constraint |
|-----------|-------|-----------|
| ` (temperament)` | 4.5 | **NOT** `nn.Parameter`  chosen, not learned |
| `window_size` | 50 | Rolling statistics window |
| `min_history` | 5 | Minimum before  computation |

**Key invariant**: Learning  turns solitons into rewards  rewarded solitons become attractors  attractors destroy rupture sensitivity.

| Method | Returns |
|--------|---------|
| `is_soliton(tension)` | `(bool, )`  exceeds threshold? |
| `check_kappa_flatline()` | `True` if   0 (forced topological thaw) |

---

## 4. Yield Criteria

**Source**: [`src/core/yield_criteria.py`](../../../../src/core/yield_criteria.py) (144 lines)

Dual-regime plasticity for information flow:

### MohrCoulombProjection (Sharp/Local)
$$\tau = c + \sigma \tan\phi$$

Projects pressure onto the MC yield surface. When `|| > strength`, the system ruptures locally  the brittle edge is **preserved**, not smoothed.

### DruckerPragerProjection (Smooth/Global)
$$\alpha I_1 + \sqrt{J_2} - k = 0$$

Provides a convex envelope over MC rupture sites. Smoothly scales back pressure exceeding `k`.

| Class | Regime | Behavior at yield |
|-------|--------|------------------|
| `MohrCoulombProjection` | Local/brittle | Sharp rupture (preserves edges) |
| `DruckerPragerProjection` | Global/smooth | Convex envelope (navigability) |

---

## 5. ValenceFunctional

**Source**: [`src/core/valence_drive.py`](../../../../src/core/valence_drive.py) (163 lines)

Measures the manifold's "hunger" — the drive to resolve structural dissonance across Metaphysical Entropy Bands:

$$H_{\text{meta}} = H_{\text{dementia}} + H_{\text{schizo}} + H_{\text{mischief}}$$
$$V = \eta \cdot \left(\max(0, \; P_{\text{current}} - S_{\text{satisfaction}}) + \text{Dissonance} + \text{GombocDrift}\right)$$

where $S$ is a non-differentiable EMA satisfaction baseline updated via Wattsian unlearning (`S <- effective_decay * S + (1 - effective_decay) * mean(P)`):

| Mechanism / Parameter | Behavior / Value | Purpose |
|-----------|---------|---------|
| `decay` | `0.99` (nominal) | Normal EMA decay for satisfaction baseline |
| Wattsian decay acceleration | `effective_decay = 0.85` | Triggered when `entropy < 0.05` or `pressure_var < 1e-6` to accelerate unlearning under stagnation |
| `hunger_scale` ($\eta$) | `1.0` | Amplification of hunger signal |
| Metaphysical Entropy Bands | `0.5 * mischief.mean() + 0.3 * entropy.mean()` | Adds `H_mischief` and combined `H_dementia + H_schizo` dissonance terms |
| Martinova dispersion trigger | `dissonance += 1.5` when `cat_corr >= 0.99` | Uses `compute_bounded_correlation(categories)` to force dispersion under category collapse |
| Gomboc downhill drift | `evaluate_gomboc_monostatic_potential` (`src/core/invariants.py`) | Prevents symmetric flat-plateau trapping when `is_rigid` or `surprise <= 1e-6` |
| `get_metrics()` | 300s half-life starvation decay (floor `0.15`) | Returns `asymptotic_satisfaction` and `current_hunger_drive` for diegetic telemetry |
| `quench(amount=0.35)` | Clamped update to `satisfaction` in `[0.0, 1.0]` | Replenishes satisfaction and resets starvation timer when novel residues are ingested |

Returns scalar/tensor hunger signal. Zero surprise alone no longer traps the manifold due to Metaphysical Entropy dissonance and monostatic Gomboc drift.

---

## 6. EnergyBasedSolitonHealer (`src/core/energy_based_soliton_healer.py`)

**Class**: `EnergyBasedSolitonHealer`

Heals structurally damaged solitons by gradient descent on a learnable energy surface, invoked during the **Spectral Coherence Repair Cascade** (Step 4 of 4).

### 6.1 Energy Surface

$$E(W, \text{state}, \text{target}) = \|\underbrace{A(\text{state} - \text{target})}_{\text{quadratic}}\|^2 + \underbrace{b \cdot \text{state}}_{\text{linear bias}}$$

where $A \in \mathbb{R}^{d \times d}$ (`energy_weights`) and $b \in \mathbb{R}^d$ (`energy_bias`) are learnable. Lower energy = more stable/compatible configuration. When no explicit target is provided, the **soliton template** is used.

### 6.2 Soliton Template

The stable reference point is constructed analytically:

$$\text{template}_i = \cos\!\left(\frac{2\pi i}{\phi}\right) + \sum_{p \in \text{primes}} 0.1 \cdot \sin\!\left(\frac{2\pi i}{p}\right)$$

normalized to unit energy. $\phi = (1+\sqrt{5})/2$ (golden ratio) provides harmonic stability; prime-based modulation (dynamically generated  no hardcoded lists) adds number-theoretic grounding.

### 6.3 Healing Protocol

`heal_soliton(state, iteration_count)` applies gradient descent on `E`:

| Energy level | Healing rate |
|---|---|
| `E > energy_margin` | `healing_rate` (strong correction) |
| `E < energy_margin` | `0.1  healing_rate` (gentle stabilization) |

Terminates when `E < stability_threshold` or max steps `iteration_count  10` reached. Numerical safety: state clamped to `[10, 10]` after each step.

### 6.4 Contrastive Energy Shaping

`update_energy_function(positive_states, negative_states)` uses a hinge loss:

$$\mathcal{L} = \max\!\left(0,\; \text{margin} + E(\text{positive}) - E(\text{negative})\right)$$

Shapes the energy surface so that soliton states have lower energy than anti-soliton configurations.

### 6.5 Diagnostics

`get_stability_metrics()` returns rolling statistics over last 10 healings:

| Key | Meaning |
|-----|---------|
| `stability_score` | Fraction of healings reaching `E < margin` |
| `healing_efficiency` | `1  (avg_steps / max_steps)` |
| `avg_energy_level` | Mean final energy |
| `healing_consistency` | `1  std(final_energy)` |

---

## 7. ContextAdaptiveLatentMomentum (CALM)

**Source**: [`src/surrogates/calm_predictor.py`](../../../../src/surrogates/calm_predictor.py)

The CALM predictor acts as the continuous Non-Dual Supervisor determining whether the system should follow mathematical/geometric bounds or defer to learned/empirical trajectories.

### The Gauge Output
Instead of returning a binary flag (True/False for intervention), the predictor outputs a continuous `gauge` $\in [0, 1]$.
- **0.0**: Pure Algebraic / Geometric compliance. Topologically hard bounds apply.
- **1.0**: Pure ML / Empirical compliance. Soft, learned bounds dominate.

### Superposition of Bounds
This gauge is used by the `MetaPolytopeMatrioshka` boundary crossing logic to compute a superposition:
`total_veto = (1 - gauge) * geom_veto + gauge * calm_veto`

This allows the framework to navigate paradoxical or disconnected regions of the feature space without inducing rigid catastrophic failures or losing geometric coherence.

---

## 8. Integration Map

```mermaid
graph TB
    AST["AdversarialStressTester<br/>(synthetic rupture)"] -->|tests| SHE["Speculative Homology Engine"]
    LEM["LinguisticEntropyMonitor<br/>(smoothing detection)"] -->|flags| DPE["DiegeticPhysicsEngine"]
    RK["RelationalKappa<br/>(soliton threshold)"] -->|gates| SOL["SolitonStability"]
    MC["MohrCoulomb<br/>(local yield)"] -->|shear planes| SCCCG["SpeculativeCoprimeGate"]
    DP["DruckerPrager<br/>(global yield)"] -->|envelope| SCCCG
    VF["ValenceFunctional<br/>(hunger)"] -->|drives| TRAIN["StructuralAdaptor"]
    EBSH["EnergyBasedSolitonHealer<br/>(energy gradient repair)"] -->|heals| SOL
    EBSH -->|step 4 of cascade| SCC["SpectralCoherenceCorrector"]
    SEM["StructuralEnergyMonitor<br/>(E_C, E_I, F_topo, LeCun EBM Losses)"] -->|couples| EBM_AFF["compute_energy_based_affordance_landscape"]
    CODES["CODESConstraintFramework<br/>(GNZ Gibbs & 8x8 Hessian)"] -->|couples| EBM_AFF
    CMT["ConjugateMomentTransport<br/>(Monge-Ampere EBM Density)"] -->|couples| EBM_AFF
```

---

## 9. StructuralEnergyMonitor & Unified EBM Learning Stack

**Source**: [`src/core/energy_monitor.py`](../../../../src/core/energy_monitor.py), [`src/core/codes_constraint_framework.py`](../../../../src/core/codes_constraint_framework.py), [`src/core/conjugate_moment_transport.py`](../../../../src/core/conjugate_moment_transport.py), [`src/core/hardware_monitor.py`](../../../../src/core/hardware_monitor.py)

`StructuralEnergyMonitor` formalizes structural pressure as Energy $E(W, Y, X)$ in accordance with [`A Tutorial on Energy-Based Learning.txt`](../stepping_stairs_tier_2_crypt/06_reports_and_inspirations/A%20Tutorial%20on%20Energy-Based%20Learning.txt):

1. **Contrastive Loss Functionals (`compute_ebm_loss_functionals`)**:
   - Evaluates `energy_loss` (Eq. 6), `perceptron_loss` (Eq. 7), `hinge_loss` (Eq. 11), `log_loss` (Eq. 12), `lvq2_loss` (Eq. 13), `mce_loss` (Eq. 15), `square_square_loss` (Eq. 16), `square_exp_loss` (Eq. 17), `nll_helmholtz_loss` (Eq. 23), and `mee_loss` (Eq. 27).
   - Verifies **Condition 3** ($E_C + m < E_I$, Eq. 54-57) to ensure the energy surface maintains a finite margin against flat-energy collapse.
2. **Latent-Variable Helmholtz Free Energy (`marginalize_latent_free_energy`)**:
   - Computes zero-temperature minimization $E_{\min}(Y, X) = \min_{z \in \mathcal{Z}} E(z, Y, X)$ (Eq. 46) and finite-temperature Helmholtz marginalization $F_\beta(\mathcal{Z}) = -\frac{1}{\beta}\log \sum_{z \in \mathcal{Z}} e^{-\beta E(z, Y, X)}$ (Eq. 47).
3. **Unified Energy-Based Affordance Coupling (`compute_energy_based_affordance_landscape`)**:
   - Synthesizes Gibson ecological affordances, the 7 semantic affordance gradients, Takahashi & El Hady spontaneous behavior exit-barrier energies $E(a) = -T \ln(m(a)/\tau_0)$ (`docs/2611.02220v1.pdf`), Friston variational free energy, `StructuralEnergyMonitor`, `CODESConstraintFramework` (GNZ local insertion energy `docs/1701.08105v2.pdf`), `ValenceFunctional`, `EnergyBasedSolitonHealer`, AeroJEPA-style latent transition energy (`docs/2611.04571v1.pdf`), PROVE perturb-verify-repair self-play dynamics (`docs/2611.05158v1.pdf`), and `ConjugateMomentTransport` (`compute_monge_ampere_ebm_density_loss`).

---

## 10. LegibilityTripwire & Mechanistic Anti-Smuggling Audit

**Source**: [`src/core/legibility_audit.py`](../../../../src/core/legibility_audit.py)

Guards against covert reward-hacking into overly smooth narrative templates ("teleological smuggling") and rich-club crystallization:
- **Paired Selection-Coherence Correlation**: Records both selected (`1.0`) and rejected (`0.0`) coherence scores into `selection_history` / `coherence_history` so Pearson correlation $|\rho|$ reflects genuine selection bias instead of collapsing on a constant vector, and exposes `self.last_risk`.
- **Honest Counterfactual Baselines**:
  - `GyroidicFluxReasoner` (`src/models/gyroid_reasoner.py`) compares post-repair `h` against the actual pre-repair/pre-chordlock snapshot `h_pre_repair` (never `torch.zeros_like(h)`).
  - `UniversalOrchestrator.check_safety` (`src/core/orchestrator.py`) audits live `current_state` against `_last_pre_flow_state` captured before Ley Line skip-jumps.
  - `DiegeticPhysicsEngine._train_mimicry` and `_train_mimicry_step` (`src/ui/diegetic_backend.py`) audit `(current_state, seed_state)` and damp mimicry step sizes (`0.5x`) whenever artificial narrative smoothing fires.
- **Chen-Stein Hypergraph Anomaly & Recursive Generalization**: `audit_hypergraph_stein_degree_anomaly` evaluates vertex-degree heterogeneity via Zhu, Xu & Reinert (`docs/2611.04705v1.pdf`), complementing the recursive-generalization perspective in `docs/AI's Biggest Problem Disappeared Overnight.txt` and cryptographic/topological $(t, n)$ Shamir sharing (`ShamirThresholdSharing`, `NonEulerShamirTopologySharing` in `src/p2p/bonfire_consensus.py`).

---

## 11. Structural Safety Monitors (`src/core/structural_monitors.py`)

**Source**: [`src/core/structural_monitors.py`](../../../../src/core/structural_monitors.py) (213 lines)

Non-parametric structural safety monitors for anti-scaling collapse, layer incommensurativity, and anti-gaslight sycophancy gating. All three classes carry **zero trainable parameters** (`nn.Parameter`-free) and remain strictly independent of trainable scalar loss heads.

| Class | State / Parameters | Key Methods | Trigger / Invariant |
|---|---|---|---|
| `AntiScalingMonitor` | Rolling `window_size=100` buffers (`grad_norm_history`, `loss_history`) | `update(grad_norm, loss)`, `check_paradox()` | Linear-regression slope check comparing `grad_slope` vs `loss_slope`; `paradox_score > 0` when both decrease and `rel_grad_slope < 1.5 * rel_loss_slope` |
| `MetaInfraIntraMonitor` | EMA buffers (`rho_meta`, `rho_infra`, `rho_intra`), `ema_alpha=0.1` | `update(...)`, `check_incommensurativity()`, `audit_alabama_apportionment_paradox(house_size_h)` | Flags `incommensurativity_score > 0` when `rho_meta` exceeds both `rho_infra` and `rho_intra`; audits discrete mod-3 Hamilton Alabama Paradox jumps |
| `FailureGaslightSycophancyGate` | `reproduction_threshold=0.05` (no `nn.Parameter`) | `check_sycophancy(external_pressure_norm, internal_reproduction_loss, is_destructive)` | Vetoes destructive updates (`returns False`) when `external_pressure_norm > 0.5` and `internal_reproduction_loss < reproduction_threshold` (`0.05`) |



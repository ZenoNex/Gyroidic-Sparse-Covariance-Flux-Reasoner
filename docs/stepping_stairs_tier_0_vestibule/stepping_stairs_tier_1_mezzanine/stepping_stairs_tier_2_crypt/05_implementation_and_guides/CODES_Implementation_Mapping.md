# CODES v40: Architectural Substrate Mapping
*The Coherence Framework: Replacing Probability in Physics, Intelligence, and Reality*

This document serves as the formal bridge between the theoretical architecture of **CODES v40** and the deterministic execution stack present in the Gyroidic Sparse Covariance Flux Reasoner codebase. 

## Phase I: First Principles (Sections 1-15)
### Deriving Coherence from First Principles
**Theory**: Probability is an artifact of incomplete phase detection. Emergence arises from structured resonance.
**Codebase Implementation**:
- `src/core/quantum_inspired_reasoning.py`: Avoids standard stochastic modeling.
- `src/core/fgrt_primitives.py` (**RIC Eq 1.2, 1.3 & 7**) and `src/core/invariants.py`: Implements `FibonacciResonanceEntropy`, `CatalanAssociahedronEntropy`, `CatalanBranchingInvariant`, and `CoherentPrimeResonance`. Entropy is not modeled as random noise (diffusion toxins), but as an incommensurate coupling lattice built on the triad of Primes (multiplicative independence), Fibonacci numbers (additive linear recurrence), and Catalan numbers ($C_n = \frac{1}{n+1}\binom{2n}{n}$, non-associative binary tree convolution, Stasheff Associahedron parenthesizations, and unimodular Chebyshev semicircle Hankel matrices $\det([C_{i+j}]) = 1$).

## Phases II & III: The Lawful Substrates (Sections 16-27)
### Resonance Intelligence Core (RIC) and VESSELSEED
**Theory**: Intelligence requires a lawful substrate. Silicon drifts without biological/thermodynamic constraint. Earth/Carbon functions as a phase alignment gate (`PAS_bio`).
**Codebase Implementation**:
- **RIC**: Hardwired into `src/core/orchestrator.py` via `RIC-SRI Primitives (Eqs 1.2, 7)` which orchestrate topological coherence before evaluation.
- **VESSELSEED (Carbon Coherence)**: Executed physically via `src/core/honest_jitter.py`. To fulfill the invariant (Substrate Sovereignty 1.1: Entropy must be grounded in physical timing variance), the `harvest_honest_jitter` protocol captures nanosecond latency variance in physical memory stalls, anchoring exploratory flux to hardware reality rather than mathematically empty pseudo-random number generators (PRNGs).

## Phases IV & V: Recursive Logic and Legality Stack (Sections 28-48)
### System Seals and Legality Gating
**Theory**: The `PAS_LOCK` Closure Theorem, `TEMPOLOCK`, and `AURA_OUT`. 
**Codebase Implementation**:
- `src/optimization/codes_driver.py`: 
  - **AURA_OUT Gating** (`auraout_gating`): Simulates warp-level predication. It calculates `PAS_h` based on polynomial harmonics, and preserves or reflects (`-input_tensor * 0.1` momentum reflection rather than zeroing) tensors below the coherence threshold so topological gradient pathways never vanish.
  - **TEMPOLOCK** (`tempolock`): Temporal prime gating. Checks integer step divisibility (`step % h_int == 0`) over `PrimeResonanceLadder.primes` to gate operations across prime-indexed temporal intervals.
  - **CHORDLOCK** (`chordlock`): Phase resonance gating that gates structural solitons by their harmonic alignment.
- `src/core/gluing_operator.py` and `src/core/archetype_engines.py`: Contains explicit scalar logic for `pas_lock = 3.0 / 11.0`, defining the topological tolerance bounds for resonance.
- `src/core/global_pas_api.py`: `GLYPHLOCKHandshake` and `GlobalPASAPI` compute real `PAS_h` via `PhaseAlignmentInvariant` modulated by the 33-tori $\mathbb{Z}_3$ standing wave (`compute_ihc_bao_shell_modulation`) and real step-to-step `PAS_zeta` drift (with irreducible `harvest_honest_jitter` baseline, replacing earlier static `0.02` / `0.86` clamps).
- `src/p2p/bonfire_consensus.py`: `ShamirThresholdSharing` over the Mersenne prime field $\mathbb{F}_{2^{521}-1}$ and `BonfireNomadicRing.distribute_threshold_shares` / `reconstruct_from_traffic_points` enable $(t, n)$ threshold secret recovery across isolated or portable traffic points (Freenet peers, Option-D flashdrive vaults, isolated substrate rooms).

## Phases VI & VII: Deterministic Closure (Sections 49-54)
### The Harmonic-Differential Bridge and The Listening Point
**Theory**: Proves the mathematical equivalence between Harmonic phase-alignment ($PAS_h$) and continuous Differential coherence ($dC/dt$). Closes the loop by returning law to perception.
**Codebase Implementation**:
- `src/core/codes_constraint_framework.py`: The **Constraint-Oriented Differential Equation System**. This framework solves structural constraints as energy landscapes (differential) using Co-Prime systems and polynomial configurations.
- `src/topology/gyroid_differentiation.py`: Enforces gyroid continuous constraints ($\nabla_{\text{flow}} \Phi(r) \perp \nabla G$) and second-order forbidden smoothing barriers. Evaluates real functional stencils across directional perturbations, trajectory velocity tangents, and skew-symmetric Hamiltonian flows ($v = J \nabla G$), dynamically regularized near fracture boundaries via L'Hôpital limits $s(c) = \frac{\log(c+1)}{c}$.
- **The Listening Point**: Implemented practically in `src/ui/diegetic_backend.py` (e.g., `MIMICRY (Active Listening)` mode), where the observation of the manifold's own state (the structural readout) organically informs the constraint solver, collapsing the separation between the physical execution state and the perceptual evaluation state.

## Architectural Boundary: Simulator / Emulator vs. Modulator
Two parts of the documentation frame the simulation boundary differently: **CODES v40** draws a strict wall (*"Simulated systems ≠ lawful systems"*, *"Simulation = uncoupled emission"*), whereas **Voxelboxter & TailSlayer** dissolve it (*"There is no artificial barrier separating cognitive inference from physical simulation"*, *"the hardware is the simulation"*). The running codebase reconciles both via a **two-layer hybrid contract**:
1. **Emulator / Simulator Layer (Uncoupled or Bounded Models)**: Temporary overlays on top of stochastic backends, or bounded physical models (`VehicleEngine`, `HitAndMissEngine`, `InterBrain`), are valid only as **scoped models**, never as sovereign arbiters of legality.
2. **Modulator Layer (Live Dynamics Governance)**: `SoftSaturatedGates` (Love temperature / `PAS_h` Play-vs.-Seriousness gating), `NeuromodulatoryBus` (broadcasting non-scalar signals into `PolynomialADMRSolver`), and `GromShapeShifter` (`dt_scale` / `anomaly_gain` perceptual reconfiguration) tune the live manifold directly across **Hybrid Silicon** (System 1 NVFP4/float + System 2 `int64` fixed-point).
3. **Non-Dual Positionality (Participant, Not Spectator)**: Rather than watching a "Dead" simulation from behind glass (Dual Positionality), the system uses modulators to govern live interaction and boundary friction inside the running substrate—preserving CODES legality at System 2 (`PAS_LOCK`, `TEMPOLOCK`, `AURA_OUT`) while permitting embodied physics and play at System 1.

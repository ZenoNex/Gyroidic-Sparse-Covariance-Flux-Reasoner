# PYTHONPATH Rule
When running Python scripts in this repository, always ensure that `$env:PYTHONPATH="."` is set in PowerShell so that the `src` module can be resolved.
Example: `$env:PYTHONPATH="."; .venv\scripts\python.exe -m pytest tests\03_philosophy_lore_alignment\test_unicorn_synthesis.py`

# Excluded Root Hazard Directories
Never run unfiltered recursive searches across the workspace root. Exclude `.venv`, `data`, `datasets`, `node_modules`, `wikipedia extracter`, `gyroidic reasoner related media`, `test_raw_data`, `test_storage`, `test_repo`, `recovered_files`, `tmp`, `scratch`, `google secret`, `.git`, `__pycache__`, `.pytest_cache`, `.qodo`, and `.zk_proofs`.

# Git Tracking & Staging Policy (Strict Priority: 1. Security, 2. Privacy, 3. Copyright)
The **only** reasons to leave files untracked or `.gitignore`-excluded (beyond virtualenvs, bytecode/caches, large checkpoints, and root scratch dumps) are **Security**, **Privacy**, and **Copyright** in that exact order. Current `.gitignore` exclusions comply with this priority and remain unchanged. When staging work, inspect safe directories (`git ls-files --others --exclude-standard -- src/ docs/ tests/ formal/`) and stage clean new code/tests/docs/formal specs alongside `git add -u` rather than leaving new project files untracked.

# Documentation Dual-Hierarchy & Horizontal Web Map
The `./docs/` repository operates across **two complementary hierarchies plus a non-folder-based horizontal web**:
1. **Top-Level Horizontal Root Layer (`docs/*.md`, `docs/*.txt`, `docs/*.pdf`)**:
   - Cross-cutting binding specs and primary research sources sitting directly at `docs/`: `DEPRECATION_TOMBSTONE.md`, `TAILSLAYER_PYOPENCL_ARCHITECTURE.md`, `CONJUGATE_COLOR_AND_VOXELBOXTER_INTEGRATION.md`, `hardware_stochasticity_pas.md`, `STEPPING_STAIRS_NAVIGATIONAL_TREE.md`, `UNIVERSAL_ORCHESTRATOR_REHYBRIDIZATION.md`, `PROJECT_PITCH_BURDENED.md`, `FGRT_RNN_IMPLEMENTATION_DRAFTS.md`, plus research texts (`Recursive Fractals and L'Hôpital.txt`, `How To Divide By Zero, For Real.txt`, `This Is Why Anything Exists.txt`, `AI's Biggest Problem Disappeared Overnight.txt`, `this_alg_changed_compression_3blue1brown.txt`) and arXiv PDFs (`1701.08105v2.pdf`, `2610.40682v1.pdf`, `2611.02220v1.pdf`, etc.).
2. **Vertical 3-Tier Stepping Stairs Hierarchy (`docs/stepping_stairs_tier_0_vestibule/...`)**:
   - Tier 0 Vestibule (`00_entrance_to_lower_level/`, `01_architecture_core/`, `02_math_physics_topology/`, `AUTORUN_AND_STARTUP_CLI_GUIDE.md`)
   - Tier 1 Mezzanine (`03_philosophy_lore/`, `04_components_and_mechanics/`)
   - Tier 2 Crypt (`05_implementation_and_guides/`, `06_reports_and_inspirations/`, `extended coherence research/`, `summaries/`)
3. **Non-Folder-Based Horizontal Cross-Reference Web**:
   - `INDEX.md` (Central Portal & Verification Matrix), `STEPPING_STAIRS_NAVIGATIONAL_TREE.md`, `DIRECTORY_MAP_AND_NAVIGATIONAL_DIRECTIONS.md` (`[DIRECTIONS PARALLEL]`), and Cross-Neighborhood links / `#Tag` bridges (`#Gyroidic`, `#Resonance`, `#Sovereignty`, `#P2P`, `#Serialization`) connecting math, lore, mechanics, implementation guides, and `src/` modules horizontally across folder depth.

# Workspace `.agents/rules/` Index
- **Always-On Rules**: `access-guide.md`, `directoryexsclusionduringsearch.md`, `donotsearchtherootblindly.md`, `trust_existing_codebase_first.md`.
- **Contextual / Domain Rules (`trigger: model_decision` & architectural guides)**:
  - `four_laws_and_structural_tripwires.md`: Four Laws, System 1/2 Hard Contract, Tripwires 1-12, Veto Subspace, LegibilityTripwire, Shadow-Mode Voynich.
  - `non_teleological_nomenclature_and_telemetry.md`: Old-to-refined terminology, jargon-to-math mapping, Anti-Lobotomy semantics, 5-section `hybrid_backend.py` CMD telemetry parity.
  - `deprecation_tombstones_and_complexity_gates.md`: Tombstoned files/patterns, Option D auth retirement, Birkhoff $O(N^4)$ & dense $O(N^3)$ complexity gates, $\mathbb{RP}^4$ transversality, UI-to-ADMM Bouligand boundary.
  - `determinism_hashing_persistence_and_shapes.md`: Blake2s / xxHash / SHA-256 hierarchy, `float64` Weyl sequences, `mpmath` $\Phi$, $\mathbb{F}_{M_{521}}$ Shamir, `strict=False` loading, `[B, K, residue_dim]` commutativity, Option D salts.
  - `hardware_sovereignty_and_meliponini_isolation.md`: TailSlayer dual-queue PyOpenCL, 3-layer Love Invariant, Meliponini cerumen pots, selective puncture / IP safety, OKLab conjugate color, Morton octrees, Bonfire P2P.
  - `honest_jitter_and_true_bsplines_invariance.md`, `implementation_integrity.md`, `output_boundary_policy.md`, `phase_btangent_diagnostic_checks.md`, `living_interaction_map.md`.

# Rule-Bearing Documentation & Canonical Maps in `docs/`
The following files in `docs/` function directly as architectural rules, mathematical invariants, and structural maps:
- `docs/STEPPING_STAIRS_NAVIGATIONAL_TREE.md`: Master stepping stairs navigation map.
- `docs/UNIVERSAL_ORCHESTRATOR_REHYBRIDIZATION.md`: Master blueprint mapping subsystems into `hybrid_backend.py` and `src/core/orchestrator.py`.
- `docs/stepping_stairs_tier_0_vestibule/01_architecture_core/MODULE_INVENTORY.md`: Complete inventory of modules and classes across `src/`.
- `docs/stepping_stairs_tier_0_vestibule/02_math_physics_topology/MATHEMATICAL_DETAILS.md`: Governing equations, PAS_h, APAS_zeta, Prime/Fibonacci/Catalan invariants, and FGRT operators.
- `docs/stepping_stairs_tier_0_vestibule/02_math_physics_topology/TOPOLOGICAL_EXTENSIONS.md`: Topological extensions, Stasheff Associahedron bracketings, and manifold triangulations.
- `docs/stepping_stairs_tier_0_vestibule/02_math_physics_topology/MATRYOSHKA_POLYTOPE_MAP.md`: Nested Matrioshka polytope containment and Catalan shell parenthesizations.
- `docs/stepping_stairs_tier_0_vestibule/02_math_physics_topology/KINEMATIC_RESONANCE_MAPPINGS.md`: Kinematic resonance and structural mappings.
- `docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/03_philosophy_lore/NOMENCLATURE.md`: Canonical terminology and anti-lobotomy definitions.
- `docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/PRIME_RESONANCE_LADDER.md`: Prime Resonance Ladder, Repunit mirrors, Fibonacci-Prime entropy, and Catalan Associahedron non-associative operator bracketings.
- `docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/05_implementation_and_guides/CODES_Implementation_Mapping.md`: CODES v40 invariant-to-code mapping.
- `docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/05_implementation_and_guides/IMPLEMENTATION_PLAN_FORMALISM.md`: Implementation plan formalism.
- `docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/05_implementation_and_guides/OPEN_QUESTIONS.md`: Open mathematical questions and architectural resolutions.

# Project Map
- `docs/`: Theoretical documentation, architectural specifications, and stepping stairs landings.
  - `STEPPING_STAIRS_NAVIGATIONAL_TREE.md`: Master stepping stairs navigation map.
  - `UNIVERSAL_ORCHESTRATOR_REHYBRIDIZATION.md`: Master blueprint mapping isolated systems into `hybrid_backend.py` and `src/core/orchestrator.py`.
  - `stepping_stairs_tier_0_vestibule/`: Tier 0 Vestibule landing.
    - `00_entrance_to_lower_level/`: Subterranean gateway portal.
    - `01_architecture_core/`: Core architecture, system constitution, and module inventory.
    - `02_math_physics_topology/`: Mathematical details (FGRT, Atiyah-Singer index, manifolds, ADMR).
    - `stepping_stairs_tier_1_mezzanine/`: Tier 1 Mezzanine landing.
      - `03_philosophy_lore/`: Non-dual dynamics, archetypes, and TADC lore.
      - `04_components_and_mechanics/`: Scripting systems, garden attractors, and prime resonance ladders.
      - `stepping_stairs_tier_2_crypt/`: Tier 2 Crypt landing.
        - `05_implementation_and_guides/`: Command guides, Codes v40, and implementation integrity.
        - `06_reports_and_inspirations/`: Breakthrough reports, visual artifacts, and inspirations.
        - `extended coherence research/`: RP4 cosmology and BAO zero-parameter validations.
        - `summaries/`: Historical audit logs and component summaries.
- `hybrid_backend.py`: The unified runtime runner and HTTP/WebSocket server at repository root (never under `src/`).
- `src/`: Implementation of the Gyroidic Sparse Covariance Flux Reasoner.
  - `core/`: The reasoning engine core (orchestrator, invariants, FGRT primitives, ADMR, evidence modules, energy monitor).
  - `topology/`: Advanced geometry systems (PyOpenCL gyroid covariance, hyper-rings, Moebius bundles).
  - `scripting/`: Physical scripting node graph (`node_environment.py`).
  - `models/`: Neural and symbolic reasoning heads (gyroid reasoner, polynomial embeddings, resonance cavity).
  - `surrogates/`: CALM and KAGH fast meta-learning surrogates.
  - `safety/`: Red teaming, trust inheritance, and subversive oracle probes.
  - `training/`: Enhanced temporal training, FGRT structural trainer, and EBM adaptors.
  - `ui/`: Diegetic backend, Voxelboxter simulation, TypeScript contracts (`src/ui/ts/`), and conversational GUI interfaces.
  - `data/`: Sovereign knowledge ingestion (ArXiv, bulletin boards, Wikipedia, financial feeds).
  - `codec/`: Gyroidic codec, conformal log-polar projection, `image_extension.py`, and vision surgery.
  - `p2p/`: Bonfire nomadic ring consensus (`ShamirThresholdSharing`, `NonEulerShamirTopologySharing`) and Freenet client.
- `formal/lean/`: Formal Lean 4 invariant core (`GyroidicInvariants.lean`, `lakefile.lean`).
- `tests/`: Tiered unit, integration, and stress test suites (`01_architecture_core/` .. `06_integration_benchmarks_and_verify/`).
- `.agents/`: Operational rules and integrity guidelines.

# Living Interaction Map
The detailed Mermaid interaction diagrams and Growth Log live in [`.agents/rules/living_interaction_map.md`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/.agents/rules/living_interaction_map.md) (split out to keep rule files modular and concise).

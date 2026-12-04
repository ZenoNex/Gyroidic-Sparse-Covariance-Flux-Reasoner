# Launch, Grants, and Plain-English Pitch Guide

> **Purpose**: A single practical launchpad so you never have to dig through 40+ mathematical docs to explain what this repository does, record a 30-second proof clip, or apply for solo-developer grants and bounties without institutional backing or an influencer persona.

---

## 1. What to Tell People (Copy-Pasteable Pitches)

### One-Sentence Pitch (Casual / Discord / Itch.io)
> I built a local-first, 4GB-VRAM deterministic physics and voxel-world engine in Python/PyOpenCL with post-quantum peer-to-peer state sync—it runs sub-voxel carving, B-spline terrain deformation, and fracture physics smoothly on a 2017 laptop GPU (GTX 1050 Ti) with zero cloud API bills.

### Technical / Grant Reviewer Pitch (30 Seconds)
> The **Gyroidic Sparse Covariance Flux Reasoner** (paired with the **Voxelboxter** spatial sandbox) combines:
> 1. **4GB-VRAM Deterministic Spatial Computing**: A pointerless Morton Z-order octree (`PointerlessOctree`), Cox-de Boor B-spline terrain/chassis compiler, dual-scale Mohr-Coulomb / Drucker-Prager fracture physics, and PyOpenCL sparse kernels tuned for consumer GPUs like the GTX 1050 Ti.
> 2. **Post-Quantum & Local-First P2P Sync**: Hybrid `X25519 + ML-KEM-768` (FIPS 203) key establishment, `ML-DSA-65` (FIPS 204) artifact signing, `Argon2id` + `HKDF-SHA3-256` portable key envelopes (`gyroid-key-v2`), and exact $\mathbb{F}_{M_{521}}$ Shamir hash-VSS threshold sharing over Freenet WebSocket contracts.
> 3. **Working Verification Suite**: 65/65 automated benchmark checks and tiered pytest suites runnable offline on consumer hardware.

---

## 2. Track A: Non-Institutional Grants & Micro-Bounties

These ecosystems evaluate **working public repositories**, not degrees, university affiliations, or social-media following:

| Program | Fit in This Repo | Evidence Files to Link in Application |
|---|---|---|
| **NLnet Foundation (NGI0 Entrust / Commons)** (`nlnet.nl/propose`) | Local-first P2P state sync, post-quantum `ML-KEM-768` + `ML-DSA-65` transport, `gyroid-key-v2` portable key envelopes, zero-knowledge/CRT arithmetic | [`src/safety/pqc_crypto.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/safety/pqc_crypto.py), [`src/p2p/bonfire_consensus.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/p2p/bonfire_consensus.py), [`src/p2p/zk_aggregator.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/p2p/zk_aggregator.py), [`src/safety/esoteric_elliptic_crypto.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/safety/esoteric_elliptic_crypto.py) |
| **Freenet / Locutus & Protocol Labs Ecosystem Grants** | Decentralized WASM contract sync, Shamir $\mathbb{F}_{M_{521}}$ closed-topology sharing, timing-jitter defense (`RoguePredictorDefense`) | [`src/p2p/freenet_ws_client.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/p2p/freenet_ws_client.py), [`src/data/freenet_ghost_caller.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/freenet_ghost_caller.py), [`src/data/freenet_bulletin_router.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/freenet_bulletin_router.py) |
| **Rust / wgpu / GPU Compute Bounties** | Pointerless Morton octree, `576=64x9` dual-real FFT + Bluestein Chirp-Z, 53-bit Fenwick arithmetic coder, `K`-lane interleaved rANS | [`src/core/huffman_entropy.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/huffman_entropy.py), [`src/core/pyopencl_sovereignty.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/pyopencl_sovereignty.py), [`src/ui/voxelboxter_simulation.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/ui/voxelboxter_simulation.py) |

### Important Note for SSI / Benefits Protection
Before accepting any lump-sum grant, bounty, or sales payout while on SSI:
- Check **SSA Plan to Achieve Self-Support (PASS)** or an **ABLE account** (which shields qualified savings from the \$2,000 SSI resource limit), or route project development expenses through a **fiscal sponsor** (e.g., Open Collective) on milestone invoices so personal countable income/resources are never accidentally tripped.

---

## 3. Track B: Direct Player, Modder & Indie-Dev Tooling (Itch.io / Gumroad / GitHub Sponsors)

1. **Keep the Core Playable Sandbox Free/Open**:
   - Players and modders hook onto raw physical systems: sub-voxel carving, B-spline terrain warping, delta-v vehicle shearing, and stateful block pickup (`CarryOnOperator` + `CarryMeConsentGovernor`).
2. **Package Self-Contained Drop-In Tooling**:
   - Pointerless Morton Octree + B-Spline Terrain/Physics Compiler + PyOpenCL Sparse Kernels marketed directly as **4GB-VRAM / GTX 1050 Ti deterministic spatial tooling** (no cloud API fees).
   - Gate optional commercial extras: dedicated multiplayer/patch-hosting tools, custom server tooling, or standalone world-export compilers.
3. **Prove It in 30 Seconds (Zero Whitepaper Required)**:
   - Record a raw 30-second screen capture (OBS or Windows `Win+G`) running the showcase runner below.

---

## 4. Run the 30-Second Showcase & Verification Commands Today

Run the 30-second interactive/headless Voxelboxter + PQC showcase:
```powershell
$env:PYTHONPATH="."; $env:Sovereign_Disable_Background="1"
.venv\scripts\python.exe src\benchmarks\demo_30s_showcase.py
```

Run the full 65-test benchmark suite (`65/65` PASS):
```powershell
$env:PYTHONPATH="."; $env:Sovereign_Disable_Background="1"
.venv\scripts\python.exe src\benchmarks\run_all_benchmarks.py
```

Start the local diegetic server + terminal UI (`http://127.0.0.1:8000`):
```powershell
$env:PYTHONPATH="."
.venv\scripts\python.exe hybrid_backend.py
```

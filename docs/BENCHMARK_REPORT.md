# Engineering Benchmark Report: Gyroidic Sparse Covariance Flux Reasoner

**Date:** 2026-12-27  
**Repository:** `https://github.com/ZenoNex/Gyroidic-Sparse-Covariance-Flux-Reasoner`  
**HEAD Commit:** `60aef4e`

This report documents reproducible runtime benchmarks, numerical invariant checks, and regression-suite results executed on a constrained consumer laptop. All numbers below come directly from live command execution with no simulated or extrapolated entries.

---

## 1. Test Environment

| Property | Value |
| --- | --- |
| OS | Windows 10 (`Windows-10-10.0.19045-SP0`) |
| Python | `3.12.2` |
| PyTorch | `2.5.1+cu121` |
| Logical CPUs | `8` |
| System RAM | `15.89 GB` total |
| OpenCL Device A | `NVIDIA GeForce GTX 1050 Ti` (`4095 MB`) |
| OpenCL Device B | `Intel(R) HD Graphics 630` (`6507 MB`) |

---

## 2. Full Sovereign Benchmark Suite (`src/benchmarks/run_all_benchmarks.py`)

Command:

```powershell
.venv\Scripts\python.exe src/benchmarks/run_all_benchmarks.py
```

| Suite | Passed | Total | Status |
| --- | ---: | ---: | --- |
| `TopoBenchEvaluator` | 13 | 13 | PASS |
| `ReactBenchEvaluator` | 12 | 12 | PASS |
| `NarrativeYieldEvaluator` | 7 | 7 | PASS |
| `AIReasonerEvaluator` | 7 | 7 | PASS |
| `ChordlockEvaluator` | 5 | 5 | PASS |
| `MemoryPalaceEvaluator` | 7 | 7 | PASS |
| `TopologicalSingularityEvaluator` | 6 | 6 | PASS |
| `IHCAndComputeAffordanceEvaluator` | 8 | 8 | PASS |
| **TOTAL** | **65** | **65** | **PASS (100.0%)** |

- **Total wall-clock duration:** `51.49 s`
- **Selected quantitative metrics recorded during the run:**
  - Chern-Simons loop-closure twist energy: `0.085000`
  - Wiener noise penetration: `0.000000`
  - Gyroid flow orthogonality violation: `6.880239e-05`
  - Folium transversal slope: `-1.0000`
  - Birkhoff doubly-stochastic max error: `1.79e-07`
  - Continuous coprimality covariance: `0.000000e+00`
  - Dynamic Bezout refresh condition number: `1.000`
  - Muon quintic polar decomposition mean ortho error: `0.0864`
  - Carnot-Mobius efficiency: `0.800` (waste: `400.1 W`)
  - Bouligand subdifferential kink intensity: `5.6569`

---

## 3. Local Invariant Baseline Comparison

Command:

```powershell
.venv\Scripts\python.exe -m src.benchmarks.local_invariant_baseline_benchmark
```

| Metric | Value |
| --- | --- |
| Seed | `1337` |
| Baseline latency (`baseline_ms`) | `338.506 ms` |
| Baseline OOD false confidence | `0.4339` |
| Invariant-gated latency (`gyroid_ms`) | `519.577 ms` |
| Peak memory (`peak_kb`) | `161.21 KB` |
| Positive input regime | `INTERIOR_POSITIVE` |
| Negative / OOD input regime | `BOUNDARY_REFUSAL` |
| Sociahedron tube count | `92` |
| Fallacies detected | `['false_dichotomy', 'ad_hominem']` |
| Reward awarded (clean vs. vetoed) | `1.164` vs. `0.0` |

Tradeoff summary: invariant gating adds `~181 ms` of CPU overhead (`1.53x` latency) at `161.21 KB` peak allocation while converting OOD inputs from false confidence (`0.4339`) to explicit `BOUNDARY_REFUSAL`.

---

## 4. Matrix Multiplication Routing (Before vs. After CPU Crossover Fix)

`hardware_sovereign_matmul` previously dispatched small-to-medium matrices through OpenCL on the GTX 1050 Ti, incurring H2D/D2H PCIe roundtrip overhead that made GPU execution slower than CPU `torch.matmul` at `N <= 512`. Routing `M * K * N <= 512**3` directly to CPU eliminates that overhead.

| Matrix Size (`N x N`) | Prior OpenCL Median (`ms`) | Prior CPU Baseline (`ms`) | Fresh `torch.matmul` CPU (`ms`) | Fresh Routed `hardware_sovereign_matmul` (`ms`) | Speedup vs. Prior OpenCL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `1.467` | `0.026` | `0.007` | `0.034` | `43.1x` |
| `128` | `1.258` | `0.026` | `0.017` | `0.040` | `31.5x` |
| `256` | `3.541` | `0.203` | `0.102` | `0.160` | `22.1x` |
| `512` | `19.399` | `1.527` | `0.726` | `0.784` | `24.7x` |

---

## 5. Doubly-Stochastic Birkhoff Projection (`DirectBirkhoffProjection`)

Affine projection previously produced negative entries (`min_val` between `-2.29` and `-3.83`). Switching to log-domain Sinkhorn-Knopp when entries go negative or `n > 32` restores non-negativity and tight marginal errors across all tested sizes.

| Matrix Size (`n`) | Median Latency (`ms`) | `min_val` | Max Row Error | Max Col Error | Pass (`min >= 0, err < 1e-4`) |
| ---: | ---: | ---: | ---: | ---: | --- |
| `16` | `5.125` | `0.002661` | `1.19e-07` | `1.19e-07` | `True` |
| `32` | `7.045` | `0.000774` | `1.19e-07` | `1.79e-07` | `True` |
| `33` | `6.837` | `0.000540` | `2.38e-07` | `2.38e-07` | `True` |
| `64` | `8.234` | `0.000396` | `2.38e-07` | `2.38e-07` | `True` |

---

## 6. Euler Tour + Method-of-Four-Russians LCA (`EulerTourSparseTableLCA`)

Verified on balanced binary trees (`1,000` pseudo-random `(u, v)` LCA queries per tree size):

| Nodes (`N`) | Build Time (`ms`) | Avg Query Time (`us`) | Block Size (`b`) | Num Blocks |
| ---: | ---: | ---: | ---: | ---: |
| `256` | `1.649` | `2.74` | `4` | `128` |
| `1024` | `2.061` | `1.46` | `5` | `410` |
| `4096` | `8.283` | `1.70` | `6` | `1366` |

Query latency stays flat (`1.46-2.74 us`) as `N` scales `16x` (`256 -> 4096`), matching `O(1)` RMQ lookup behavior.

---

## 7. Compact Probabilistic Filter Gatekeepers (`src/core/probabilistic_filters.py`)

Measured with `N = 5,000` unique keys and `5,000` unseen negative probes (deterministic Blake2s hashing, zero external dependencies):

| Filter | Config | False Negatives | Empirical FPR | Packed Memory | Insert (`ms`) | Lookup (`ms`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `CuckooFilter` | `cap=5000, bucket=4, fp=16b` | `0` | `0.0000` | `16,384 B` | `19.76` | `20.01` |
| `BloomFilter` | `cap=5000, target_fpr=0.01` | `0` | `0.0092` | `5,991 B` | `24.42` | `25.38` |
| `RotatingBloomFilter` | `slice_cap=2000 x 2` (`2` rotations) | `0` (active window) | bounded | `4,794 B` | `24.07` | n/a |

---

## 8. Targeted Pytest Verification Suites

Command:

```powershell
.venv\Scripts\python.exe -m pytest `
  tests/02_math_physics_topology/test_docs_theories_karatsuba_lca_vanellope.py `
  tests/02_math_physics_topology/test_visual_mgdas_codec_wiring.py `
  tests/04_components_and_mechanics/test_fzero_supermarket_mars_loop.py `
  tests/01_architecture_core/test_probabilistic_filters.py `
  --noconftest -q
```

- **Result:** `18 passed, 1 warning in 53.00s`
- **Warnings:** Only an upstream `torchvision` / Pillow `mode` `DeprecationWarning`. The previous `PytestConfigWarning: Unknown config option: env` warning is eliminated.

---

## 9. Known Limitations & Scope Notes

- All timings above reflect a single-host consumer laptop (GTX 1050 Ti / 16 GB DDR4) with CPU-side PyTorch `2.5.1+cu121`; no multi-GPU or cluster throughput claims are made.
- `run_all_benchmarks.py` runs `FreenetClient` in offline simulation mode when no local Locutus TCP port is running.
- `DirectBirkhoffProjection` (`5.1-8.2 ms` for `n=16..64`) is dominated by Python/PyTorch kernel-launch overhead at small `n`; further vectorization could reduce latency if needed in tight inner loops.

"""
Local Structural Invariant & Baseline Comparison Benchmark.
Compares Gyroidic / Unicorn Synthesis invariant enforcement (Cosmological-Polytope
Facet Forms, Graph-Associahedron Sociahedron, 20-Fallacy Gate, ResonantSVNNOracle,
and TripsodicLedger bounty) against a lightweight local PyTorch/NumPy baseline
on identical seeded inputs, measuring wall-clock latency, peak memory, and
out-of-manifold / fallacy refusal fidelity.
"""

import time
import tracemalloc
from typing import Dict, Any
import torch
import torch.nn as nn

from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.admr_solver import PolynomialADMRSolver
from src.core.structural_monitors import FailureGaslightSycophancyGate
from src.core.non_dual_coin import TripsodicLedger
from src.safety.subversive_oracle import ResonantSVNNOracle


def run_local_invariant_benchmark(seed: int = 1337, batch_size: int = 4, dim: int = 16) -> Dict[str, Any]:
    torch.manual_seed(seed)
    tracemalloc.start()

    # 1. Lightweight local PyTorch baseline (dense linear + softmax confidence)
    t0 = time.perf_counter()
    baseline = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 4))
    x_in = torch.randn(batch_size, 6, dim)
    x_ood = torch.randn(batch_size, 6, dim) * 50.0
    with torch.no_grad():
        base_probs_ood = torch.softmax(baseline(x_ood.mean(dim=1)), dim=-1)
        base_false_confidence = float(base_probs_ood.max(dim=-1)[0].mean().item())
    baseline_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Gyroidic / Unicorn Synthesis invariant pipeline
    t1 = time.perf_counter()
    cfg = PolynomialCoprimeConfig(k=5, degree=4, device="cpu")
    admr = PolynomialADMRSolver(poly_config=cfg, state_dim=dim)
    oracle = ResonantSVNNOracle(hidden_dim=dim)
    gate = FailureGaslightSycophancyGate()
    ledger = TripsodicLedger()

    adj_pos = torch.eye(8) * 0.5 + 0.1
    cosmo_pos = admr.evaluate_cosmological_polytope_facet_form(adj_pos)
    adj_neg = -torch.eye(8) * 2.0
    cosmo_neg = admr.evaluate_cosmological_polytope_facet_form(adj_neg)
    socia = admr.evaluate_graph_associahedron_sociahedron(adj_pos)

    fallacy_res = gate.audit_informal_fallacies("Either you agree or you're just too emotional and biased.")
    unicorn_res = oracle.audit_philosophical_and_fallacy_pressure(
        "Sovereign agency requires structural consistency across geological timescales.",
        x_in,
        pas_h=0.97,
    )
    bounty_ok = ledger.award_structural_honesty_bounty(
        pas_h=0.97, dissonance=0.4, fallacy_count=0, boundary_regime=cosmo_pos["boundary_regime"]
    )
    bounty_veto = ledger.award_structural_honesty_bounty(
        pas_h=0.97, dissonance=0.4, fallacy_count=fallacy_res["fallacy_count"], boundary_regime="BOUNDARY_REFUSAL"
    )
    gyroid_ms = (time.perf_counter() - t1) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "seed": seed,
        "baseline_ms": round(baseline_ms, 3),
        "baseline_ood_false_confidence": round(base_false_confidence, 4),
        "gyroid_ms": round(gyroid_ms, 3),
        "peak_kb": round(peak_bytes / 1024.0, 2),
        "positive_regime": cosmo_pos["boundary_regime"],
        "negative_regime": cosmo_neg["boundary_regime"],
        "sociahedron_tubes": socia["num_active_tubes"],
        "fallacies_detected": fallacy_res["triggered_fallacies"],
        "unicorn_exemption_issued": unicorn_res["voynich_exemption_issued"],
        "bounty_awarded_clean": round(bounty_ok["bounty_awarded"], 4),
        "bounty_awarded_vetoed": round(bounty_veto["bounty_awarded"], 4),
    }


if __name__ == "__main__":
    print(run_local_invariant_benchmark())

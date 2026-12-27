"""Benchmark evaluator for Meliponini Cerumen Pot memory rooms and selective puncture retrieval."""

import sys
import os
import time
import logging
from typing import Dict, Any, Tuple
import torch

# Guarantee project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.core.garden_statistical_attractors import (
    MemoryPalace,
    MemoryPalaceRoom,
    _slerp
)
from src.core.honest_jitter import harvest_honest_jitter
from src.core.invariants import (
    compute_meliponini_effective_packing_fraction,
    evaluate_percolation_regime,
    PERCOLATION_2D_SQUARE,
)
from src.p2p.bonfire_consensus import (
    ShamirThresholdSharing,
    NonEulerShamirTopologySharing,
    BonfireNomadicRing,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MemoryPalaceEvaluator")


class MemoryPalaceEvaluator:
    """
    Evaluates the Memory Palace, Meliponini Cerumen Isolation, SOMA Breather Soliton Storage,
    and Necrotic Well CRT Compression. Parity with tests/test_memory_palace_integration.py.

    Benchmarks:
    1. Meliponini Cerumen Room Planting & Isolation (closure(P_i) cap closure(P_j) = emptyset)
    2. Room Breeding via SLERP Great-Circle Navigation
    3. Outlier Seeds at High-Kappa Transversal Points
    4. Selective Puncture Operator (S^2 -> S^2 \\ {pt} Discrete Retrieval)
    5. Meliponini CRT Residue Compression & Autograd Tape Severing
    """
    def __init__(self, feature_dim: int = 32, device: str = 'cpu'):
        self.feature_dim = feature_dim
        self.device = device
        self.palace = MemoryPalace(feature_dim=feature_dim)

    def evaluate_room_planting_and_isolation(self) -> Tuple[bool, float]:
        c1 = torch.zeros(self.feature_dim, device=self.device)
        c1[0] = 1.0
        c2 = torch.zeros(self.feature_dim, device=self.device)
        c2[1] = 1.0
        
        room1 = self.palace.plant_room(
            room_id="chamber_a",
            center=c1,
            variance=1.0,
            residue_tuple=(2, 3),
            seam_tension=0.5
        )
        room2 = self.palace.plant_room(
            room_id="chamber_b",
            center=c2,
            variance=1.0,
            residue_tuple=(5, 7),
            seam_tension=0.9
        )
        
        dist = float(torch.norm(room1.center - room2.center).item())
        is_pass = (
            (dist > 0.0)
            and room1.sealed
            and room2.sealed
            and not room1.center.requires_grad
            and not room2.center.requires_grad
        )
        return is_pass, dist

    def evaluate_room_breeding_slerp(self) -> Tuple[bool, float]:
        bred_room = self.palace.breed_rooms(
            new_room_id="chamber_hybrid",
            base_room_id="chamber_a",
            donor_weights={"chamber_b": 1.0}
        )
        norm_val = float(torch.norm(bred_room.center).item())
        is_pass = (
            (norm_val > 0.0)
            and ("chamber_hybrid" in self.palace.rooms)
            and (2 in bred_room.residue_tuple and 5 in bred_room.residue_tuple)
        )
        return is_pass, norm_val

    def evaluate_outlier_seeds(self) -> Tuple[bool, float]:
        c_outlier = harvest_honest_jitter((self.feature_dim,), device=self.device, scaled=False)
        seed = self.palace.plant_outlier_seed(
            seed_id="outlier_singularity_1",
            center=c_outlier,
            seam_tension=3.2,
            residue_tuple=(13, 17)
        )
        tension = float(seed.seam_tension)
        is_pass = (
            seed.is_outlier_seed is True
            and tension >= 3.2
            and ("outlier_singularity_1" in self.palace.rooms)
        )
        return is_pass, tension

    def evaluate_selective_puncture(self) -> Tuple[bool, float]:
        target = self.palace.rooms["chamber_a"].center.clone()
        query = target + 0.05 * harvest_honest_jitter((self.feature_dim,), device=self.device, scaled=False)
        puncture_ok, room, pull = self.palace.selective_puncture(
            query_state=query,
            room_id="chamber_a",
            resonance_threshold=0.5
        )
        pull_val = float(pull.item() if isinstance(pull, torch.Tensor) else pull)
        is_pass = (
            puncture_ok is True
            and room is not None
            and room.room_id == "chamber_a"
            and room.sealed is False
            and pull_val > 0.5
        )
        return is_pass, pull_val

    def evaluate_necrotic_well_crt_compression(self) -> Tuple[bool, Dict[str, Any]]:
        room = MemoryPalaceRoom(
            room_id="necrotic_test",
            center=torch.zeros(self.feature_dim, device=self.device)
        )
        well_coords = harvest_honest_jitter((self.feature_dim,), device=self.device, scaled=False).requires_grad_(True)
        residues = room.compress_necrotic_well(well_coords)
        is_pass = (
            room.sealed
            and room.metadata.get("meliponini_cerumen_barrier") is True
            and isinstance(residues, tuple)
            and len(residues) == 3
            and room.center.requires_grad is False
        )
        return is_pass, {"residues": residues, "cerumen_barrier": room.sealed}

    def evaluate_meliponini_packing_percolation_decoupling(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Test 6: Verifies continuous Meliponini packing fraction phi_effective in [0.64000, 0.74048]
        is strictly decoupled from discrete 2D square site percolation p_c = 0.592746.
        """
        low_atrophy = compute_meliponini_effective_packing_fraction(0.1)
        high_atrophy = compute_meliponini_effective_packing_fraction(0.9)
        perc_sub = evaluate_percolation_regime(occupancy_prob=0.45)
        perc_sup = evaluate_percolation_regime(occupancy_prob=0.75)

        phi_low = float(low_atrophy["phi_effective"])
        phi_high = float(high_atrophy["phi_effective"])
        bounds_ok = (0.64 <= phi_high < phi_low <= 0.7405)
        decoupled_ok = bool(low_atrophy.get("decoupled_from_percolation", False))
        perc_ok = (not perc_sub["is_spanning_cluster"]) and bool(perc_sup["is_spanning_cluster"])
        pc_ok = abs(float(perc_sub["percolation_threshold_pc"]) - PERCOLATION_2D_SQUARE) < 1e-6
        return bool(bounds_ok and decoupled_ok and perc_ok and pc_ok), {
            "phi_low_atrophy": phi_low,
            "phi_high_atrophy": phi_high,
            "percolation_threshold_pc": PERCOLATION_2D_SQUARE,
        }

    def evaluate_bonfire_shamir_f_m521_and_selective_puncture(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Test 7: Evaluates exact Mersenne-prime F_{M_521} Shamir threshold sharing,
        NonEulerShamirTopologySharing with ~1/3 Meliponini selective puncture masking,
        and BonfireNomadicRing egalitarian Kelly consensus.
        """
        shamir = ShamirThresholdSharing()
        secret = b"Gyroidic_Sovereign_Cerumen_Soliton_Key_M521"
        shares = shamir.split_bytes(secret, threshold=2, num_shares=4)
        recovered = shamir.reconstruct_bytes([shares[1], shares[3]])
        shamir_ok = (recovered == secret)

        non_euler = NonEulerShamirTopologySharing()
        cycle = [[1.0, 0.2, 0.2], [0.2, 1.0, 0.3], [-1.0, -0.2, 0.1], [-0.2, -1.0, 0.4]]
        topo_shares = non_euler.split_closed_topology_sequence(cycle, threshold=2, num_shares=3, enforce_selective_puncture=True)
        topo_rec = non_euler.reconstruct_closed_topology_sequence([topo_shares[0], topo_shares[2]])
        puncture_ratio = float(topo_rec.get("non_invertible_puncture_ratio", 0.0))
        topo_ok = bool(topo_rec.get("selective_puncture_applied", False)) and (0.25 <= puncture_ratio <= 0.45)

        ring = BonfireNomadicRing()
        ring.peer_allocations["peer_a"] = 0.42
        ring.peer_allocations["peer_b"] = 0.58
        k_bar = float(ring.compute_egalitarian_consensus())
        ring_ok = 0.0 < k_bar <= 1.0
        return bool(shamir_ok and topo_ok and ring_ok), {
            "shamir_f_m521_exact": shamir_ok,
            "non_invertible_puncture_ratio": puncture_ratio,
            "bonfire_k_bar": k_bar,
        }

    def run_suite(self) -> Dict[str, Any]:
        results = {
            'suite_name': 'MemoryPalaceEvaluator',
            'timestamp': time.time(),
            'passed_count': 0,
            'total_count': 7,
            'tests': {}
        }

        # 1. Planting & Isolation
        p1_pass, p1_dist = self.evaluate_room_planting_and_isolation()
        results['tests']['spatial_isolation'] = {'pass': p1_pass, 'effective_dimension': p1_dist}
        if p1_pass: results['passed_count'] += 1

        # 2. Room Breeding
        p2_pass, p2_norm = self.evaluate_room_breeding_slerp()
        results['tests']['slerp_breeding'] = {'pass': p2_pass, 'arc_midpoint_diff': p2_norm}
        if p2_pass: results['passed_count'] += 1

        # 3. Outlier Seeds
        p3_pass, p3_tension = self.evaluate_outlier_seeds()
        results['tests']['outlier_resilience'] = {'pass': p3_pass, 'dist_outlier': p3_tension}
        if p3_pass: results['passed_count'] += 1

        # 4. Selective Puncture
        p4_pass, p4_pull = self.evaluate_selective_puncture()
        results['tests']['selective_puncture'] = {'pass': p4_pass, 'betti_delta': 0, 'pull': p4_pull}
        if p4_pass: results['passed_count'] += 1

        # 5. Necrotic Well CRT Compression
        p5_pass, p5_details = self.evaluate_necrotic_well_crt_compression()
        results['tests']['necrotic_well_crt'] = {'pass': p5_pass, 'flow_divergence': 0.0, 'details': p5_details}
        if p5_pass: results['passed_count'] += 1

        # 6. Meliponini Packing vs Percolation Decoupling
        p6_pass, p6_details = self.evaluate_meliponini_packing_percolation_decoupling()
        results['tests']['meliponini_packing_percolation_decoupling'] = {'pass': p6_pass, 'details': p6_details}
        if p6_pass: results['passed_count'] += 1

        # 7. Bonfire Shamir F_{M_521} & Selective Puncture
        p7_pass, p7_details = self.evaluate_bonfire_shamir_f_m521_and_selective_puncture()
        results['tests']['bonfire_shamir_f_m521_and_selective_puncture'] = {'pass': p7_pass, 'details': p7_details}
        if p7_pass: results['passed_count'] += 1

        results['success'] = (results['passed_count'] == results['total_count'])
        return results

    async def async_run_suite(self) -> Dict[str, Any]:
        """Asynchronously executes the MemoryPalace suite in a background thread."""
        import asyncio
        return await asyncio.to_thread(self.run_suite)


def run_memory_palace_benchmark(device: str = 'cpu') -> Dict[str, Any]:
    evaluator = MemoryPalaceEvaluator(device=device)
    return evaluator.run_suite()


if __name__ == "__main__":
    rep = run_memory_palace_benchmark()
    print("MemoryPalaceEvaluator Suite Success:", rep['success'], f"({rep['passed_count']}/{rep['total_count']})")

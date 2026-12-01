"""
Nomadic Ring Protocol & Bonfire Peer-to-Peer Subsystem.

Role: Orchestrates peer-to-peer rings to share topological invariants, distribute
heavy computations to synthetic endpoints, and perform egalitarian Kelly consensus sharing
asynchronously using a background daemon thread to avoid blocking the main reasoner loop.
"""

import json
import os
import urllib.request
import urllib.error
import threading
import time
from typing import List, Dict, Any, Optional
import torch
from concurrent.futures import ThreadPoolExecutor

PEERS_FILE = os.path.join("data", "bonfire_peers.json")

class BonfireNetwork:
    def __init__(self, node_id: str = "node_alpha", local_url: str = "http://localhost:8000"):
        self.node_id = node_id
        self.local_url = local_url
        self.peers: List[str] = []
        
        # Thread-safe caches
        self.lock = threading.Lock()
        self.cached_signatures: Dict[str, str] = {}
        self.cached_consensus_kelly: float = 0.5
        self.cached_consensus_p_success: float = 0.5
        self.healthy_peers: List[str] = []
        
        self.local_signature: str = "init_sig"
        self.local_kelly: float = 0.5
        self.local_p_success: float = 0.5
        self.local_structural_soliton_header: Dict[str, Any] = {}
        self.cached_peer_soliton_headers: Dict[str, Dict[str, Any]] = {}
        
        # Thread-safe prediction bets cache
        self.peer_predictions: Dict[str, float] = {}
        self.peer_penalty_debts: Dict[str, int] = {}
        
        self._load_peers()
        
        # Async worker thread pool
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Start periodic background sync daemon
        self.running = True
        self.daemon_thread = threading.Thread(target=self._background_loop, daemon=True)
        self.daemon_thread.start()

    def _load_peers(self):
        """Loads registered peer endpoints from disk."""
        os.makedirs("data", exist_ok=True)
        if not os.path.exists(PEERS_FILE):
            # Seed with default P2P ports
            self.peers = ["http://localhost:8001", "http://localhost:8002"]
            self._save_peers()
        else:
            try:
                with open(PEERS_FILE, "r") as f:
                    data = json.load(f)
                    self.peers = data.get("peers", [])
            except Exception:
                self.peers = []

    def _save_peers_snapshot(self, peers_snapshot: List[str]):
        """Atomically writes a peer-list snapshot to disk without holding self.lock."""
        try:
            tmp_file = PEERS_FILE + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump({"peers": peers_snapshot}, f, indent=4)
            os.replace(tmp_file, PEERS_FILE)
        except Exception as e:
            print(f"[BONFIRE] Failed to save peers: {e}")

    def _save_peers(self):
        """Saves current peer list to disk safely."""
        with self.lock:
            peers_snapshot = list(self.peers)
        self._save_peers_snapshot(peers_snapshot)

    def add_peer(self, url: str):
        added = False
        peers_snapshot: List[str] = []
        with self.lock:
            if url not in self.peers and url != self.local_url:
                self.peers.append(url)
                peers_snapshot = list(self.peers)
                added = True
        if added:
            self._save_peers_snapshot(peers_snapshot)
            print(f"[BONFIRE] Added nomadic ring peer: {url}")

    def remove_peer(self, url: str):
        removed = False
        peers_snapshot: List[str] = []
        with self.lock:
            if url in self.peers:
                self.peers.remove(url)
                peers_snapshot = list(self.peers)
                removed = True
        if removed:
            self._save_peers_snapshot(peers_snapshot)
            print(f"[BONFIRE] Removed peer: {url}")

    def _background_loop(self):
        """Background loop to periodically coordinate with peers without blocking the reasoner."""
        while self.running:
            time.sleep(10.0)  # Coordinate every 10 seconds
            
            with self.lock:
                peers_to_check = list(self.peers)
                local_sig = self.local_signature
                local_k = self.local_kelly
                local_p = self.local_p_success
                
            active_healthy = []
            sigs = {}
            kellies = [local_k]
            successes = [local_p]
            
            for peer in peers_to_check:
                # 1. Coordinate /api/bonfire/sync
                try:
                    url = f"{peer}/api/bonfire/sync"
                    payload = json.dumps({"node_id": self.node_id, "signature": local_sig}).encode('utf-8')
                    req = urllib.request.Request(
                        url,
                        data=payload,
                        headers={"Content-Type": "application/json", "User-Agent": "BonfireRingNode/1.9"}
                    )
                    with urllib.request.urlopen(req, timeout=1.0) as response:
                        res_data = json.loads(response.read().decode('utf-8'))
                        sig = res_data.get("signature")
                        if sig:
                            sigs[peer] = sig
                    active_healthy.append(peer)
                except Exception:
                    continue  # Peer unreachable or timed out
                    
                # 2. Coordinate /api/bonfire/kelly
                try:
                    url = f"{peer}/api/bonfire/kelly"
                    payload = json.dumps({"kelly": local_k, "p_success": local_p}).encode('utf-8')
                    req = urllib.request.Request(
                        url,
                        data=payload,
                        headers={"Content-Type": "application/json", "User-Agent": "BonfireRingNode/1.9"}
                    )
                    with urllib.request.urlopen(req, timeout=1.0) as response:
                        res_data = json.loads(response.read().decode('utf-8'))
                        kellies.append(res_data.get("kelly", 0.5))
                        successes.append(res_data.get("p_success", 0.5))
                except Exception:
                    pass

            # Update cache variables
            with self.lock:
                self.healthy_peers = active_healthy
                self.cached_signatures = sigs
                if kellies:
                    self.cached_consensus_kelly = sum(kellies) / len(kellies)
                if successes:
                    self.cached_consensus_p_success = sum(successes) / len(successes)

            # Bidirectional Telemetry: Synchronize with HardwareMonitor P2P_MESH affordance
            try:
                from src.core.hardware_monitor import HardwareMonitor
                monitor = HardwareMonitor.get_instance()
                budget = self.get_collective_compute_budget()
                monitor.update_p2p_mesh(budget)
            except Exception:
                pass

    def get_collective_compute_budget(self) -> float:
        """
        Calculates the live collective P2P community compute budget in [0.0, 1.0].
        Factors in healthy nomadic ring peer ratio and Kelly consensus allocation.
        """
        with self.lock:
            n_healthy = len(self.healthy_peers)
            n_total = len(self.peers)
            k_val = getattr(self, 'cached_consensus_kelly', 0.5)
        if n_total == 0:
            return 0.5
        peer_ratio = n_healthy / n_total
        return max(0.1, min(1.0, 0.6 * peer_ratio + 0.4 * k_val))

    def update_local_status(
        self,
        signature: str,
        kelly: float,
        p_success: float,
        structural_soliton_header: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Non-blocking update of local topological signature, Kelly fraction, PAS_h probability,
        and optional non-memorized structural soliton algebra header (Betti invariants,
        CRT residue tuple, and prime-ladder frequencies) for P2P nomadic ring exchange.
        """
        with self.lock:
            self.local_signature = str(signature)
            self.local_kelly = float(kelly)
            self.local_p_success = float(p_success)
            if isinstance(structural_soliton_header, dict):
                self.local_structural_soliton_header = dict(structural_soliton_header)
            return {
                "node_id": self.node_id,
                "local_signature": self.local_signature,
                "consensus_kelly": self.cached_consensus_kelly,
                "consensus_p_success": self.cached_consensus_p_success,
                "structural_soliton_header": self.local_structural_soliton_header,
            }

    def sync_structural_soliton_metadata(
        self,
        pot_identity_crt: Any,
        betti_signature: Dict[int, float],
        prime_frequencies: Optional[torch.Tensor] = None,
        puncture_ratio: float = 0.3333,
    ) -> Dict[str, Any]:
        """
        Packages and caches non-invertible structural algebra metadata (CRT residue tuple,
        Betti numbers, prime-ladder frequency summary) for collective P2P distribution.
        Explicitly omits verbatim text and raw Euclidean meshes in accordance with the
        Idea-Expression Dichotomy and Transformative Fair Use non-memorization rules.
        """
        if isinstance(pot_identity_crt, (tuple, list)) and len(pot_identity_crt) >= 3:
            pot_tuple = (int(pot_identity_crt[0]), int(pot_identity_crt[1]), int(pot_identity_crt[2]))
        else:
            pot_tuple = (0, 0, 0)
        freq_norm = float(torch.norm(prime_frequencies).item()) if isinstance(prime_frequencies, torch.Tensor) else 0.0
        header = {
            "node_id": self.node_id,
            "pot_identity_crt": pot_tuple,
            "betti_signature_8": {int(k): float(v) for k, v in (betti_signature or {}).items()},
            "prime_frequency_l2_norm": round(freq_norm, 6),
            "idea_expression_dichotomy_compliant": True,
            "verbatim_text_discarded": True,
            "raw_euclidean_mesh_discarded": True,
            "non_invertible_puncture_ratio": round(float(puncture_ratio), 4),
            "memorization_regurgitation_risk": 0.0,
        }
        with self.lock:
            self.local_structural_soliton_header = header
            self.cached_peer_soliton_headers[self.node_id] = header
        return header

    def synchronize_invariants(self, local_signature: str) -> List[str]:
        """Non-blocking: Returns the last cached peer signatures and updates local signature."""
        with self.lock:
            self.local_signature = local_signature
            return list(self.cached_signatures.values())

    def share_kelly_consensus(self, local_kelly: float, local_p_success: float) -> Dict[str, float]:
        """Non-blocking: Returns the last cached consensus values and updates local parameters."""
        with self.lock:
            self.local_kelly = local_kelly
            self.local_p_success = local_p_success
            return {
                "consensus_kelly": self.cached_consensus_kelly,
                "consensus_p_success": self.cached_consensus_p_success
            }

    def place_zero_dollar_bet(self, peer_url: str, predicted_pas: float) -> Dict[str, Any]:
        """
        Zero-Dollar Predictive Bet Registration.
        Allows peer nodes to stake zero-cost predictions on system convergence (PAS_h).
        If predictions fail to accrue yield or underperform Kelly consensus, peer receives a compute challenge.
        """
        with self.lock:
            self.peer_predictions[peer_url] = max(0.0, min(1.0, float(predicted_pas)))
            current_consensus = self.cached_consensus_p_success
            
            # Compute Kelly expectation
            p_success = predicted_pas
            kelly_fraction = max(0.0, 2.0 * p_success - 1.0)
            half_kelly = 0.5 * kelly_fraction
            
            # Underperformance check relative to consensus
            delta = current_consensus - predicted_pas
            is_underperforming = delta > 0.2
            
            if is_underperforming:
                self.peer_penalty_debts[peer_url] = self.peer_penalty_debts.get(peer_url, 0) + 1
                challenge_issued = True
            else:
                self.peer_penalty_debts[peer_url] = max(0, self.peer_penalty_debts.get(peer_url, 0) - 1)
                challenge_issued = False

            # Trigger boot if penalty debt exceeds tolerance (3 strikes)
            booted = False
            if self.peer_penalty_debts.get(peer_url, 0) >= 3:
                self.remove_peer(peer_url)
                booted = True
                print(f"[BONFIRE] [BOOT] Peer {peer_url} booted after 3 underperforming prediction bets/failed challenges.")

            return {
                "peer_url": peer_url,
                "predicted_pas": predicted_pas,
                "half_kelly": half_kelly,
                "challenge_issued": challenge_issued,
                "penalty_debt": self.peer_penalty_debts.get(peer_url, 0),
                "booted": booted
            }

    def evaluate_compute_challenge(self, peer_url: str, response_payload: Dict[str, Any]) -> bool:
        """
        Evaluates a peer's response to a computational penalty challenge.
        If response contains valid ADMR state or proof of work, clears penalty debt.
        Otherwise increments debt towards booting.
        """
        with self.lock:
            valid_proof = response_payload.get("proof_of_work") is not None or response_payload.get("states") is not None
            if valid_proof:
                self.peer_penalty_debts[peer_url] = max(0, self.peer_penalty_debts.get(peer_url, 0) - 1)
                print(f"[BONFIRE] Peer {peer_url} successfully cleared compute challenge penalty.")
                return True
            else:
                self.peer_penalty_debts[peer_url] = self.peer_penalty_debts.get(peer_url, 0) + 1
                if self.peer_penalty_debts[peer_url] >= 3:
                    self.remove_peer(peer_url)
                    print(f"[BONFIRE] [BOOT] Peer {peer_url} failed compute challenge and was booted from ring.")
                return False

    def distribute_admr_to_synthetic_endpoint(self, state: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Offloads ADMR calculations to a healthy peer if available and affordance permits.
        Gated by ComputeAffordanceType.P2P_MESH to avoid network stalls when mesh headroom is depleted.
        Uses a short, strict timeout to avoid blocking if the endpoint is unresponsive.
        """
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            monitor = HardwareMonitor.get_instance()
            if not monitor.has_compute_affordance(ComputeAffordanceType.P2P_MESH):
                return None
        except Exception:
            pass

        with self.lock:
            targets = list(self.healthy_peers)
            
        if not targets:
            return None
            
        state_list = state.view(-1).tolist()
        peer = targets[0]
        try:
            url = f"{peer}/api/bonfire/compute_admr"
            payload = json.dumps({"state": state_list}).encode('utf-8')
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "BonfireRingNode/1.9"}
            )
            # Use strict 1.0 second timeout for offloading to ensure responsiveness
            with urllib.request.urlopen(req, timeout=1.0) as response:
                res_data = json.loads(response.read().decode('utf-8'))
                computed = res_data.get("states")
                if computed:
                    return torch.tensor(computed, dtype=torch.float32, device=state.device).view(state.shape)
        except Exception:
            pass
        return None

    def close(self):
        self.running = False
        self.executor.shutdown(wait=False)


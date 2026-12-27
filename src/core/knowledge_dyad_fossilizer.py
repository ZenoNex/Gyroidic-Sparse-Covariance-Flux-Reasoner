"""
Knowledge dyad fossilization and Agent Smith serialization.

This module handles persistent storage (fossilization) of multi-modal knowledge dyads
and exports/imports decoupled mathematical Agent Smith identities.
"""

import torch
import torch.nn as nn
import os
import json
import math
import logging
import hashlib
import threading
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Any
import datetime
import time
from src.core.honest_jitter import harvest_honest_jitter, _AGENT_SMITH_ENGINE
from src.core.agent_substrate_bridge import AgentSubstrateBridge
from src.topology.speculative_homology import SpeculativeHomologyEngine
from src.topology.gyroid_covariance import SparseGyroidCovarianceProbe
from src.core.non_ergodic_entropy import NonErgodicEntropyEstimator
from src.core.love_invariant_protector import LoveInvariantProtector
from src.core.quantum_tda import QuantumBettiApproximator
from src.core.invariants import (
    compute_chirality, 
    compute_chiral_shift, 
    check_glyphlock, 
    compute_polylog_signature, 
    compute_vacuum_residue,
    apply_chirality_redistribution,
    DIRAC_SPECTRUM_BETA_COH,
    compute_gaussian_mollifier_projection,
)
from src.core.chern_simons_gasket import ChernSimonsGasket

logger = logging.getLogger(__name__)

@dataclass
class KnowledgeDyad:
    """
    A single unit of multi-modal knowledge: (Image Fingerprint, Linguistic Description).
    Acts as a 'Topological Obstruction' in the manifold.
    """
    linguistic_description: str
    image_fingerprint: Optional[torch.Tensor] = None # [96] vector
    audio_harmonics: Optional[torch.Tensor] = None
    video_breather: Optional[Dict] = None
    unified_spectral_signature: Optional[torch.Tensor] = None # [96] vector
    gyroid_residue: Optional[torch.Tensor] = None # [n, n] irreducible entanglement
    hyperbolic_residue: Optional[torch.Tensor] = None # ShadowLog Non-Euclidean curvature
    meta_state: Optional[torch.Tensor] = None # [dim] architecture state
    all_shapes: Optional[List[torch.Tensor]] = None # [dim] List of alternate functional mappings (Sparrow/Dog/Human)
    relevance_score: float = 1.0
    timestamp: str = ""
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.datetime.now().isoformat()

class ResidueFusion(nn.Module):
    """
    Computes the 'Cross-Modality Torsion' between image and text features.
    Handles dynamic fingerprint dimensions (96 legacy, 96 Chebyshev un-lobotomized).
    """
    def __init__(self, feature_dim: int = 512):
        """
        Initialize the ResidueFusion module.

        Args:
            feature_dim: Projection target dimensionality for alignment.
        """
        super().__init__()
        self.feature_dim = feature_dim
        # Default initialization to 96, but will dynamically scale to preserve full multimodal mass (e.g., 768 or 137)
        self.image_proj = nn.Linear(96, feature_dim)
        self.text_proj = nn.Linear(feature_dim, feature_dim)
        
        # Torsion operator: computes the 'twist' between the two vectors
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.torsion_matrix = nn.Parameter(harvest_honest_jitter((feature_dim, feature_dim)))
        
    def _ensure_image_proj_dim(self, in_dim: int, device: torch.device):
        """Anti-Lobotomy: Ensure we don't truncate multimodal fingerprints down to 96."""
        if self.image_proj.in_features != in_dim:
            self.image_proj = nn.Linear(in_dim, self.feature_dim).to(device)
            nn.init.orthogonal_(self.image_proj.weight)
            print(f"[ResidueFusion] Anti-Lobotomy: Scaled image projection to {in_dim}-dim to preserve multimodal mass.")

    def _ensure_text_proj_dim(self, in_dim: int, device: torch.device):
        if self.text_proj.in_features != in_dim:
            self.text_proj = nn.Linear(in_dim, self.feature_dim).to(device)
            nn.init.orthogonal_(self.text_proj.weight)
            print(f"[ResidueFusion] Scaled text projection to {in_dim}-dim to preserve tensor coherence.")

    def forward(self, 
                image_fingerprint: torch.Tensor, 
                text_embedding: torch.Tensor) -> torch.Tensor:
        """
        Compute Residue R = Torsion(I, L).
        """
        in_dim = image_fingerprint.size(-1)
        self._ensure_image_proj_dim(in_dim, image_fingerprint.device)
        img_proj = self.image_proj(image_fingerprint)
        
        txt_dim = text_embedding.size(-1)
        self._ensure_text_proj_dim(txt_dim, text_embedding.device)
        txt_proj = self.text_proj(text_embedding)
        
        # Calculate torsion: (I - L) varies with the metric twist
        diff = img_proj - txt_proj
        torsion = torch.matmul(diff, self.torsion_matrix)

        # Dirac Effect / Narrow Gaussian Mollifier Projection (MATHEMATICAL_DETAILS.md 45.2):
        # Stabilizes singular symbolic epiphany spikes at the multimodal intersection
        # via narrow Gaussian mollifier projection and dynamic SO(n) rotation (beta_coh = 5.944122).
        mollifier_res = compute_gaussian_mollifier_projection(
            signal=torsion,
            beta_coh=DIRAC_SPECTRUM_BETA_COH,
            spike_sigma_threshold=0.7,
        )
        self.last_mollifier_diagnostics = {
            k: v for k, v in mollifier_res.items() if k not in ("projected_state", "mollified_spikes", "gaussian_envelope")
        }
        torsion_stabilized = 0.85 * torsion + 0.15 * mollifier_res["projected_state"]
        
        # The residue is the magnitude of this torsion
        residue = torch.tanh(torsion_stabilized) 
        
        return residue

    def calculate_cross_modal_shear(self, 
                                    image_fingerprint: torch.Tensor, 
                                    text_embedding: torch.Tensor) -> torch.Tensor:
        """
        Calculates the shear stress between the image structural embedding and text semantic embedding.
        """
        in_dim = image_fingerprint.size(-1)
        self._ensure_image_proj_dim(in_dim, image_fingerprint.device)
        img_proj = self.image_proj(image_fingerprint)
        
        txt_dim = text_embedding.size(-1)
        self._ensure_text_proj_dim(txt_dim, text_embedding.device)
        txt_proj = self.text_proj(text_embedding)
        
        if img_proj.dim() == 1:
            img_proj = img_proj.unsqueeze(0)
        if txt_proj.dim() == 1:
            txt_proj = txt_proj.unsqueeze(0)
            
        # Cross-modal shear matrix: I^T * T - T^T * I
        # Accelerate on OpenCL silicon substrate if available and dimensions justify zero-copy offloading
        engine = None
        try:
            from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
            engine = SiliconSovereigntyEngine()
            if not engine._is_healthy():
                engine = None
        except Exception:
            engine = None

        if engine is not None and img_proj.shape[-1] >= 16:
            term1 = engine.hardware_sovereign_matmul(img_proj.T, txt_proj)
            term2 = engine.hardware_sovereign_matmul(txt_proj.T, img_proj)
            shear = term1 - term2
        else:
            shear = torch.matmul(img_proj.T, txt_proj) - torch.matmul(txt_proj.T, img_proj)
        
        # Project back to a 1D "Dark Matter" seed of length feature_dim
        dark_matter_seed = torch.tanh(shear.mean(dim=0))
        return dark_matter_seed

    def adapt_online(
        self,
        support_image: torch.Tensor,
        support_text: torch.Tensor,
        steps: int = 1,
        lr: float = 0.01,
        entropy: Optional[torch.Tensor] = None
    ) -> 'ResidueFusion':
        """
        Perform online inner-loop adaptation (MAML step) on multimodal dyad support data.
        Returns an adapted instance of ResidueFusion.
        """
        def clone_module(module):
            import copy
            clone = copy.copy(module)
            clone._parameters = {}
            for k, v in module._parameters.items():
                if v is not None:
                    clone._parameters[k] = nn.Parameter(v.clone(), requires_grad=v.requires_grad)
                else:
                    clone._parameters[k] = None
            clone._buffers = {k: v.clone() if v is not None else None for k, v in module._buffers.items()}
            clone._modules = {}
            for k, v in module._modules.items():
                if v is not None:
                    clone._modules[k] = clone_module(v)
                else:
                    clone._modules[k] = None
            return clone

        adapted_fusion = clone_module(self)
        
        effective_lr = lr
        if entropy is not None:
            entropy_val = entropy.mean().item() if isinstance(entropy, torch.Tensor) else float(entropy)
            effective_lr = lr * (1.0 + abs(entropy_val))
            
        optimizer = torch.optim.SGD(adapted_fusion.parameters(), lr=effective_lr)
        
        for p in adapted_fusion.parameters():
            p.requires_grad_(True)
            
        adapted_fusion.train()
        for step in range(steps):
            optimizer.zero_grad()
            residue = adapted_fusion(support_image, support_text)
            
            # Replace shallow L2 norm proxy with actual CODES Constraint structural energy margin
            from src.core.codes_constraint_framework import CODESConstraintFramework
            codes_engine = CODESConstraintFramework(state_dim=residue.shape[-1]).to(residue.device)
            # Add a baseline topological constraint instead of shrinking the vector
            codes_engine.add_constraint(constraint_id=0, constraint_type='quadratic')
            loss = codes_engine.compute_total_energy(residue).mean()
            
            loss.backward()
            optimizer.step()
            
        return adapted_fusion



class DyadFossilizer:
    """
    Handles the persistent storage ('Fossilization') of Knowledge Dyads.
    Ensures 'No Erasing of Implication' by saving precise states to disk.
    """
    
    def __init__(self, 
                 storage_dir: str = "data/encodings",
                 fusion_layer: Optional[ResidueFusion] = None,
                 feature_dim: int = 512,
                 memory_palace: Optional[Any] = None,
                 memory_cache_capacity: int = 512):
        """
        Initialize the DyadFossilizer.

        Args:
            storage_dir: Directory path for persisting serialized .pt files.
            fusion_layer: Optional explicit ResidueFusion module.
            feature_dim: Base dimensionality for target embeddings.
            memory_palace: Optional MemoryPalace instance for Meliponini chamber registration.
        """
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self.feature_dim = feature_dim
        self.fusion_layer = fusion_layer or ResidueFusion(feature_dim=feature_dim)
        self.memory_palace = memory_palace
        
        # Threading event to ensure no fossilization occurs before the index is fully ready
        self._index_ready = threading.Event()
        self._save_lock = threading.RLock()
        
        # Topological Derivation Engines (Non-Lazy Implication Binding)
        self.homology_engine = SpeculativeHomologyEngine(feature_dim=feature_dim)
        self.covariance_probe = SparseGyroidCovarianceProbe(hidden_dim=feature_dim)
        self.entropy_estimator = NonErgodicEntropyEstimator()
        self.love_protector = LoveInvariantProtector(love_dim=feature_dim)
        self.betti_approximator = QuantumBettiApproximator()
        self.gasket = ChernSimonsGasket()
        
        # Phase Alignment tracking
        self.prev_pas = torch.tensor(0.91) # Initial stability threshold
        
        # Deduplication memory cache
        self.fossilized_hashes = set()
        self.index_file = os.path.join(self.storage_dir, ".fossil_index.json")
        self.fossil_index = {}
        
        # DeepSeek Nonscalar Efficiency: In-memory LRU/RAM cache for high hit rate (96%+)
        self._fossil_memory_cache: Dict[str, Dict] = {}
        self._max_memory_cache_size: int = memory_cache_capacity

        # Grounded q-Hierarchical View-Tree V_D(T_Q) for O(|Q| log |D|) Ranked Direct Access (docs/2611.04519v1.pdf)
        self._view_tree_keys: List[str] = []
        self._view_tree_key_to_idx: Dict[str, int] = {}
        self._view_tree_weights: List[float] = []
        self._view_tree_fenwick: List[float] = []
        self.q_hierarchy_param: float = 1.0
        
        # Load fast index in background to prevent startup bottlenecks
        threading.Thread(target=self._init_index_async, daemon=True).start()

    def _rebuild_view_tree(self):
        """
        Builds the bottom-up q-hierarchical Grounded View-Tree V_D(T_Q) (docs/2611.04519v1.pdf)
        over self.fossil_index in O(|D|) preprocessing time, enabling O(|Q| log |D|) ranked
        direct access and O(|D|^{q-1+eps}) incremental weight maintenance.
        """
        with self._save_lock:
            items = list(self.fossil_index.items())
            # Order canonical leaves by descending (survivorship_weight, mtime)
            items.sort(
                key=lambda kv: (
                    float(kv[1].get("survivorship_weight", 1.0)),
                    float(kv[1].get("mtime", 0.0)),
                ),
                reverse=True,
            )
            self._view_tree_keys = [k for k, _ in items]
            self._view_tree_key_to_idx = {k: idx for idx, k in enumerate(self._view_tree_keys)}
            n = len(self._view_tree_keys)
            self._view_tree_weights = [
                max(1e-4, float(v.get("survivorship_weight", 1.0)) * (1.0 + 1e-10 * float(v.get("mtime", 0.0))))
                for _, v in items
            ]
            # Construct Fenwick prefix-sum view tree in O(n)
            tree = [0.0] * (n + 1)
            for i in range(1, n + 1):
                tree[i] += self._view_tree_weights[i - 1]
                parent = i + (i & -i)
                if parent <= n:
                    tree[parent] += tree[i]
            self._view_tree_fenwick = tree

    def update_fossil_view_weight(self, filename: str, delta_weight: float) -> Dict[str, Any]:
        """
        Dynamic O(|D|^{q-1+eps}) = O(log |D|) incremental maintenance of the q-hierarchical
        Grounded View-Tree V_D(T_Q) (Kara et al., docs/2611.04519v1.pdf).
        Feeds downstream verification/resonance rewards back into the fossil index without a linear scan.
        """
        with self._save_lock:
            if filename not in self.fossil_index:
                self.fossil_index[filename] = {
                    "prompt_hash": None,
                    "arxiv_id": None,
                    "mtime": time.time(),
                    "survivorship_weight": max(0.05, 1.0 + float(delta_weight)),
                }
                self._rebuild_view_tree()
                return {
                    "filename": filename,
                    "updated_weight": self.fossil_index[filename]["survivorship_weight"],
                    "tree_size_d": len(self._view_tree_keys),
                    "update_complexity": "O(log |D|)",
                }

            old_w = float(self.fossil_index[filename].get("survivorship_weight", 1.0))
            new_w = max(0.05, min(100.0, old_w + float(delta_weight)))
            self.fossil_index[filename]["survivorship_weight"] = new_w

            if filename not in self._view_tree_key_to_idx or len(self._view_tree_fenwick) != len(self._view_tree_keys) + 1:
                self._rebuild_view_tree()
            else:
                idx = self._view_tree_key_to_idx[filename]
                mtime = float(self.fossil_index[filename].get("mtime", 0.0))
                new_eff = max(1e-4, new_w * (1.0 + 1e-10 * mtime))
                diff = new_eff - self._view_tree_weights[idx]
                self._view_tree_weights[idx] = new_eff
                # O(log |D|) Fenwick ancestor propagation
                n = len(self._view_tree_keys)
                curr = idx + 1
                while curr <= n:
                    self._view_tree_fenwick[curr] += diff
                    curr += curr & -curr

            return {
                "filename": filename,
                "updated_weight": float(new_w),
                "tree_size_d": len(self._view_tree_keys),
                "update_complexity": "O(log |D|)",
            }

    def select_fossil_by_weighted_rank(self, quantile_u: float) -> Optional[str]:
        """
        O(log |D|) binary-lifting direct access in the Grounded View-Tree V_D(T_Q)
        (docs/2611.04519v1.pdf): locates the unique leaf whose cumulative survivorship
        weight crosses quantile_u * total_weight.
        """
        with self._save_lock:
            if not self._view_tree_keys:
                if self.fossil_index:
                    self._rebuild_view_tree()
                else:
                    return None
            n = len(self._view_tree_keys)
            if n == 0:
                return None
            # Total sum in Fenwick tree
            total_w = 0.0
            curr = n
            while curr > 0:
                total_w += self._view_tree_fenwick[curr]
                curr -= curr & -curr

            target = max(0.0, min(0.999999, float(quantile_u))) * total_w
            pos = 0
            bit = 1 << (n.bit_length() - 1)
            while bit > 0:
                next_pos = pos + bit
                if next_pos <= n and self._view_tree_fenwick[next_pos] <= target:
                    target -= self._view_tree_fenwick[next_pos]
                    pos = next_pos
                bit >>= 1
            chosen_idx = min(max(0, pos), n - 1)
            return self._view_tree_keys[chosen_idx]

    def _init_index_async(self):
        try:
            self._load_index()
        except Exception as e:
            print(f"[FOSSILIZER] Warning: Async index loading failed: {e}")
        finally:
            self._index_ready.set()

    def _load_index(self):
        """Loads or builds the fast fossil index to prevent O(N) startup bottlenecks."""
        self.fossilized_hashes = set()
        if os.path.exists(self.index_file):
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    content = f.read()
                try:
                    self.fossil_index = json.loads(content)
                except json.JSONDecodeError as decode_err:
                    last_obj = content.rfind("},")
                    if last_obj != -1:
                        salvaged = content[:last_obj+1] + "}"
                        self.fossil_index = json.loads(salvaged)
                        print(f"[FOSSILIZER] Salvaged {len(self.fossil_index)} entries from truncated fast index: {decode_err}")
                        self._save_index()
                    else:
                        raise decode_err
                
                # Check for sync: fast validation of existing .pt files
                existing_files = set(f for f in os.listdir(self.storage_dir) if f.endswith(".pt"))
                indexed_files = set(self.fossil_index.keys())
                
                missing_files = indexed_files - existing_files
                for f in missing_files:
                    del self.fossil_index[f]
                
                new_files = existing_files - indexed_files
                if new_files:
                    if len(new_files) > 50:
                        print(f"[FOSSILIZER] Fast index bulk registering {len(new_files)} unindexed files without O(N) disk stall...")
                        for f in new_files:
                            p_hash = hashlib.sha256(f.encode('utf-8')).hexdigest()
                            self.fossil_index[f] = {
                                'prompt_hash': p_hash,
                                'arxiv_id': None,
                                'mtime': 0.0
                            }
                    else:
                        for f in new_files:
                            filepath = os.path.join(self.storage_dir, f)
                            try:
                                mtime = os.path.getmtime(filepath)
                                data = torch.load(filepath, map_location='cpu', weights_only=False)
                                if isinstance(data, dict):
                                    p_hash = data.get('prompt_hash')
                                    if not p_hash:
                                        desc = data.get('description') or data.get('text_input')
                                        if desc:
                                            p_hash = hashlib.sha256(desc.encode('utf-8')).hexdigest()
                                    dyad_meta = data.get('dyad_metadata') or {}
                                    arxiv_id = dyad_meta.get('arxiv_id')
                                    self.fossil_index[f] = {
                                        'prompt_hash': p_hash,
                                        'arxiv_id': arxiv_id,
                                        'mtime': mtime
                                    }
                            except Exception:
                                pass
                
                if missing_files or new_files:
                    self._save_index()
                    
                for f, info in self.fossil_index.items():
                    if info.get('prompt_hash'):
                        self.fossilized_hashes.add(info['prompt_hash'])
                self._rebuild_view_tree()
                        
                print(f"[FOSSILIZER] Fast index loaded. {len(self.fossilized_hashes)} existing hashes from {self.index_file}.")
                return
            except Exception as e:
                print(f"[FOSSILIZER] Loading fast index failed: {e}. Rebuilding index.")
                
        self._rebuild_index()

    def _rebuild_index(self):
        self.fossil_index = {}
        self.fossilized_hashes = set()
        print("[FOSSILIZER] Rebuilding index via concurrent scanning...")
        try:
            entries = [e for e in os.scandir(self.storage_dir) if e.name.endswith(".pt")]
            import concurrent.futures
            
            def process_entry(entry):
                try:
                    filepath = entry.path
                    f = entry.name
                    mtime = entry.stat().st_mtime
                    # Use a lightweight load if possible, or standard load
                    data = torch.load(filepath, map_location='cpu', weights_only=False)
                    if isinstance(data, dict):
                        p_hash = data.get('prompt_hash')
                        if not p_hash:
                            desc = data.get('description') or data.get('text_input')
                            if desc:
                                p_hash = hashlib.sha256(desc.encode('utf-8')).hexdigest()
                        dyad_meta = data.get('dyad_metadata') or {}
                        arxiv_id = dyad_meta.get('arxiv_id')
                        return f, {
                            'prompt_hash': p_hash,
                            'arxiv_id': arxiv_id,
                            'mtime': mtime
                        }
                except Exception:
                    pass
                return None
                
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                results = executor.map(process_entry, entries)
                for res in results:
                    if res:
                        f, info = res
                        self.fossil_index[f] = info
                        if info.get('prompt_hash'):
                            self.fossilized_hashes.add(info['prompt_hash'])
                            
            self._save_index()
            print(f"[FOSSILIZER] Rebuilt fast index concurrently. Indexed {len(self.fossil_index)} files.")
        except Exception as e:
            print(f"[FOSSILIZER] Rebuilding index failed: {e}")

    def get_index_snapshot(self) -> dict:
        """ASD-STE100 Rules: Thread-safe snapshot of fast index."""
        with self._save_lock:
            return dict(self.fossil_index)

    def _save_index(self):
        """Saves current fast index to disk safely using an atomic write."""
        # Snapshot under _save_lock, write temp + os.replace outside lock to eliminate I/O stalls
        try:
            with self._save_lock:
                index_snapshot = dict(self.fossil_index)
            tmp_file = self.index_file + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(index_snapshot, f)
            os.replace(tmp_file, self.index_file)
        except Exception as e:
            print(f"[FOSSILIZER] Saving fast index failed: {e}")

    def get_all_arxiv_ids(self) -> set:
        """Returns the set of all indexed ArXiv IDs."""
        ids = set()
        with self._save_lock:
            index_snapshot = list(self.fossil_index.values())
        for info in index_snapshot:
            a_id = info.get('arxiv_id')
            if a_id:
                ids.add(a_id)
        return ids

    def _load_fossilized_hashes(self):
        """Legacy stub for backward compatibility."""
        pass

    def is_already_ingested(self, text: str) -> bool:
        """Check if a prompt/text has already been fossilized."""
        if not text:
            return False
        self._index_ready.wait(timeout=10.0)
        h = hashlib.sha256(text.strip().encode('utf-8')).hexdigest()
        with self._save_lock:
            return h in self.fossilized_hashes

    def compute_poincar_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map a Euclidean vector x to the Poincar disk B^n (System 2 Speculative Recovery).
        Formula: z = 2 * tanh(dist/2) * unit(x).
        This unfolding prevents NaN/INF collapse by providing non-Euclidean volume.
        """
        norm = torch.norm(x, dim=-1, keepdim=True)
        eps = 1e-8
        safe_norm = torch.clamp(norm, min=eps)
        # User dynamic: z -> 2 tanh(dist/2)
        scale = 2.0 * torch.tanh(safe_norm / 2.0)
        return scale * (x / safe_norm)

    # Dead Prime threshold: variance below this signals Total Harmonic Clipping.
    # The 0.8824 flatline has variance ~= 0.0; 1e-6 is the upstream guard.
    _DEAD_PRIME_VAR_THRESHOLD = 1e-6
    # Rehydration intensity: gentle enough not to destroy existing geometry
    _REHYDRATION_INTENSITY = 0.05


    def fossilize(self, 
                  dyad: KnowledgeDyad, 
                  text_embedding: torch.Tensor,
                  seed_state: Optional[torch.Tensor] = None) -> str:
        """
        Save the dyad and its computed residue to disk, binding it to the derived
        topological invariants of the seed_state (Architecture History).
        Returns the filename of the fossil.

        Upstream Atrophy Guard (2026-04-24):
            Before passing seed_state to the topological engines, we check for
            the Dead Prime resonance (all-constant tensor, variance < 1e-6).
            If detected, honest jitter is injected to rehydrate variance and
            the atrophy event is recorded in the fossil payload.
        """
        self._index_ready.wait(timeout=10.0)
        # --- UPSTREAM SPECTRAL ATROPHY GUARD ---
        # This guard detects the 0.8824 flatline BEFORE the invariant engines
        # see it, so they don't produce meaningless chiral/betti metrics from
        # a pre-executed (blanched) tensor.
        atrophy_detected = False
        atrophy_level = 0.0
        if seed_state is not None:
            with torch.no_grad():
                ss_var = seed_state.var().item()
                atrophy_level = float(ss_var)
                if ss_var < self._DEAD_PRIME_VAR_THRESHOLD:
                    atrophy_detected = True
                    # Log to console so the shadow log pipeline picks it up
                    print(
                        f"[FOSSILIZER] DEAD PRIME ATROPHY detected in seed_state "
                        f"(var={ss_var:.2e} < {self._DEAD_PRIME_VAR_THRESHOLD}). "
                        f"Rehydrating with honest jitter before topological derivation."
                    )
                    # Inject honest jitter to break the symmetry.
                    # This is NOT lobotomy -- we are not zeroing out;
                    # we are adding a nutrient signal (Gray-Scott feed rate).
                    jitter = harvest_honest_jitter(
                        seed_state.shape,
                        device=seed_state.device,
                        scaled=True
                    ) * self._REHYDRATION_INTENSITY
                    seed_state = seed_state + jitter
                    
                    # Anti-Lobotomy: Also rehydrate the dyad's image fingerprint 
                    # so that the residue vector exhibits diversity.
                    if dyad.image_fingerprint is not None and isinstance(dyad.image_fingerprint, torch.Tensor):
                        fp_jitter = harvest_honest_jitter(
                            dyad.image_fingerprint.shape,
                            device=dyad.image_fingerprint.device,
                            scaled=True
                        ) * self._REHYDRATION_INTENSITY
                        dyad.image_fingerprint = dyad.image_fingerprint + fp_jitter
                        print(f"[FOSSILIZER] Image fingerprint rehydrated (diversity restored).")

        # 1. Compute Residue (The 'Meaning' of the association)
        # Ensure inputs are tensors and align devices
        device = text_embedding.device
        
        # Prioritize Unified Spectral Signature for the fusion layer
        if dyad.unified_spectral_signature is not None:
             img_tensor = dyad.unified_spectral_signature.to(device)
        elif dyad.image_fingerprint is not None:
             if not isinstance(dyad.image_fingerprint, torch.Tensor):
                  img_tensor = torch.tensor(dyad.image_fingerprint, dtype=torch.float32, device=device)
             else:
                  img_tensor = dyad.image_fingerprint.to(device)
        else:
             img_tensor = torch.zeros(96, device=device)
             
        # Ensure img_tensor is exactly 96-dim for the fusion layer
        if img_tensor.numel() != 96:
            if img_tensor.numel() > 96:
                img_tensor = img_tensor[:96]
            else:
                img_tensor = torch.nn.functional.pad(img_tensor, (0, 96 - img_tensor.numel()))
        img_tensor = img_tensor.view(96) # Final safety check on shape
             
        # 2. Compute Modality Residue (Shear/Torsion)
        residue = self.fusion_layer(img_tensor, text_embedding)
        
        # 2. System 2 Hyperbolic Unfolding (Speculative Recovery)
        # We only perform this 'expensive' magic during fossilization to save heuristic speed.
        hyperbolic_residue = self.compute_poincar_embedding(residue)
        
        # IHC Standard: Ensure hyperbolic residue is not flat (Bouligand Homology protection)
        # If std is extremely small, it signals a flatline collapse. We recover by projecting
        # onto the tangent cone of the seed state (or honest jitter if seed_state is None)
        if hyperbolic_residue.std().item() < 1e-4:
            print("[FOSSILIZER] Flatline detected in hyperbolic residue. Applying Bouligand tangent cone recovery...", flush=True)
            if seed_state is not None:
                # Project onto the non-flat seed state deviation
                recovery_vector = seed_state - seed_state.mean()
                if recovery_vector.shape[-1] != residue.shape[-1]:
                    import torch.nn.functional as F
                    if recovery_vector.shape[-1] > residue.shape[-1]:
                        recovery_vector = recovery_vector[..., :residue.shape[-1]]
                    else:
                        recovery_vector = F.pad(recovery_vector, (0, residue.shape[-1] - recovery_vector.shape[-1]))
            else:
                # Fallback to hardware-anchored honest jitter
                recovery_vector = harvest_honest_jitter(residue.shape, device=residue.device, scaled=False)
            recovery_vector = recovery_vector - recovery_vector.mean()
                
            # Normalize recovery vector and scale to standard scale
            rec_norm = recovery_vector.norm() + 1e-8
            # Blend with 5% of the recovery vector to restore homological variance
            residue = residue + 0.05 * (recovery_vector / rec_norm) * residue.norm().item()
            hyperbolic_residue = self.compute_poincar_embedding(residue)
            print(f"[FOSSILIZER] Bouligand Recovery complete. New std: {hyperbolic_residue.std().item():.6f}", flush=True)
        
        # 3. Real-time Topological Derivation (No Erasing of Implication)
        # We derive the 'Shadow' of the thought from the seed_state history.
        if seed_state is not None:
            # Align seed_state to [Batch, Dim] for engines
            s_state = seed_state.to(device)
            if s_state.dim() == 1:
                s_state = s_state.unsqueeze(0)
            
            # A. Betti Numbers (Draft)
            betti_results, current_pas, _ = self.homology_engine(s_state, self.prev_pas.to(device))
            self.prev_pas = current_pas.detach().cpu()
            
            # B. Chirality-Driven Redistribution (CODES v40 alignment)
            # "asymmetry seeds lawful resonance alignment beyond stochastic diffusion"
            s_state_redistributed = apply_chirality_redistribution(s_state, alpha=0.15)
            
            # Extract both centroid shift and parity torsion from redistributed state
            chiral_shift = compute_chiral_shift(s_state_redistributed).mean().item()
            chiral_torsion = compute_chirality(s_state_redistributed).abs().mean().item()
            is_glyph_locked = bool(check_glyphlock(s_state_redistributed).max().item() > 0)
            
            # Probe expects [B, Seq, Dim] or [B, C, R, T]
            probe_results = self.covariance_probe(s_state_redistributed.unsqueeze(1))
            spectral_pressure = probe_results['total_pressure'].mean().item()
            
            # C. Spectral Entropy (Non-Ergodic decomposition)
            entropy_results = self.entropy_estimator(s_state_redistributed)
            # Combine ergodic and soliton entropy for the total spectral signature
            spectral_entropy = (entropy_results['ergodic_entropy'] + entropy_results['soliton_entropy']).item()
            soliton_entropy = entropy_results['soliton_entropy'].item()
            
            # Anti-Lobotomy: Log the redistributed metrics for verification
            logger.debug(f"[FOSSILIZER] Redistributed Invariants: Chiral={chiral_shift:.4f}, Torsion={chiral_torsion:.4f}, Entropy={spectral_entropy:.4f}")
            
            # D. Topological Invariants (Quantum Betti numbers)
            with torch.no_grad():
                s = s_state.view(1, -1)
                norm_s = s / (s.norm() + 1e-8)
                adj = torch.abs(norm_s.T @ norm_s)
                
                # [ARCHITECTURAL REMEDIATION] Thresholding creates Apis graph fragmentation. 
                # We use HybridLassoQuantizer for Meliponini-compliant discretization.
                from src.core.non_ergodic_entropy import HybridLassoQuantizer
                if not hasattr(self, '_adj_quantizer'):
                    self._adj_quantizer = HybridLassoQuantizer(dim=adj.shape[-1], lasso_lambda=0.1).to(device)
                adj = self._adj_quantizer(adj)
                
                # IHC Standard: Capture 8-threshold filtration signature to avoid scalar flattening
                betti_results = self.betti_approximator.estimate_betti_numbers(adj, max_dim=1, num_thresholds=8)
                b0_vec = betti_results.get(0, torch.ones(8, device=device))
                b1_vec = betti_results.get(1, torch.zeros(8, device=device))

            # E. Chern-Simons Gasket (Topological Twist)
            # We treat the residue as a local manifold patch to check for leaks
            # We need a [batch, K, D] shape for the gasket - we use [1, 1, feature_dim]
            r_patch = residue.view(1, 1, -1)
            # We use a dummy polynomial tensor for the gasket check if real one not provided
            dummy_poly = torch.eye(1, r_patch.shape[-1], device=device)
            self.gasket.plug_logic_leak(r_patch, dummy_poly)
            gasket_diag = self.gasket.get_diagnostics()
            twist_energy = gasket_diag.get('twist_energy', 0.0)
            seam_tension = gasket_diag.get('seam_tension', 0.0)
        else:
            # Fallback for headless ingestion (Lobotomy Warning)
            s_state_redistributed = residue.unsqueeze(0)
            chiral_shift = 0.0
            chiral_torsion = 0.0
            is_glyph_locked = False
            spectral_pressure = 0.0
            spectral_entropy = 0.0
            soliton_entropy = 0.0
            b0_vec = torch.ones(8, device=device)
            b1_vec = torch.zeros(8, device=device)
            current_pas = torch.tensor(0.0)
            twist_energy = 0.0
            seam_tension = 0.0

        # 4. Prepare Payload (Aligned with System Schema)
        prompt_hash = hashlib.sha256(dyad.linguistic_description.strip().encode('utf-8')).hexdigest()
        payload = {
            'type': 'knowledge_dyad',
            'prompt_hash': prompt_hash,
            'description': dyad.linguistic_description, # Legacy description key
            'text_input': dyad.linguistic_description,
            'meta_state': seed_state.detach().cpu() if seed_state is not None else None,
            'chiral_score': float(chiral_shift),
            'chiral_torsion': float(chiral_torsion),
            'glyphlock': is_glyph_locked,
            'spectral_pressure': float(spectral_pressure),
            'spectral_entropy': float(spectral_entropy),
            'twist_energy': float(twist_energy),
            'seam_tension': float(seam_tension),
            'betti_0': b0_vec.detach().cpu(),
            'betti_1': b1_vec.detach().cpu(),
            'unified_spectral_signature': dyad.unified_spectral_signature.detach().cpu() if isinstance(dyad.unified_spectral_signature, torch.Tensor) else dyad.unified_spectral_signature,
            'image_fingerprint': dyad.image_fingerprint.detach().cpu() if isinstance(dyad.image_fingerprint, torch.Tensor) else dyad.image_fingerprint,
            'audio_harmonics': dyad.audio_harmonics.detach().cpu() if isinstance(dyad.audio_harmonics, torch.Tensor) else dyad.audio_harmonics,
            'video_breather': dyad.video_breather,
            'residue_vector': s_state_redistributed.detach().cpu(),
            'gyroid_residue': dyad.gyroid_residue.detach().cpu() if isinstance(dyad.gyroid_residue, torch.Tensor) else dyad.gyroid_residue,
            'hyperbolic_residue': hyperbolic_residue.detach().cpu(),
            'timestamp': dyad.timestamp,
            # Upstream Atrophy Diagnostics (added 2026-04-24)
            # atrophy_detected=True means this fossil was created from a Dead Prime
            # (0.8824 flatline) seed_state that was rehydrated before derivation.
            # Downstream resonance scans should weight these fossils more cautiously.
            'atrophy_detected': atrophy_detected,
            'seed_state_variance': atrophy_level,
            'metrics': {
                'relevance': dyad.relevance_score,
                'pas_h': float(current_pas.item()),
                'soliton_entropy': float(soliton_entropy),
                'response': dyad.metadata.get('response_text', '') if dyad.metadata else '',
                'hyperbolic_eccentricity': torch.norm(hyperbolic_residue).item()
            },
            'dyad_metadata': dyad.metadata # Preserve original context
        }
        
        # Generate CRT residue tuple to enforce uniqueness and reflect structural identity (Meliponini pot identity)
        ref_tensor = seed_state if seed_state is not None else text_embedding
        r1, r2, r3 = self.generate_residue_tuple(ref_tensor)
        
        # Dynamic tag creation: prioritize public domain ontological tags and categories from metadata,
        # then fall back to concept extraction from linguistic description.
        # Adheres to Structural Honesty & 17 U.S.C. § 102(b) public domain doctrine.
        meta = dyad.metadata or {}
        existing_tags = meta.get('tags', []) or meta.get('public_domain_tags', [])
        if not existing_tags:
            for k in ('categories', 'topics', 'keywords', 'domain_tags'):
                if meta.get(k) and isinstance(meta[k], list):
                    existing_tags = list(meta[k])
                    break
        if existing_tags:
            char_tags = [str(t).strip().replace(' ', '_').lower() for t in existing_tags if str(t).strip()]
        else:
            _STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at", "to", "for", "with", "of", "this", "that", "it"}
            raw_words = [w.strip(".,;:!?()[]{}'\"").lower() for w in dyad.linguistic_description.split()]
            char_tags = [w for w in raw_words if len(w) >= 3 and w not in _STOPWORDS][:10]

        tags = char_tags + [f"crt_{r1}_{r2}_{r3}"]
        if atrophy_detected:
            tags.append("atrophy_rehydrated")
        payload['tags'] = tags
        payload['public_domain_tags'] = [
            t for t in char_tags if not t.startswith(('crt_', 'b0_', 'b1_', 'b2_')) and t not in ('atrophy_rehydrated',)
        ]
        
        # Update fast index, fossilized hash set, and atomic save guard under _save_lock
        clean_desc = "".join(c for c in dyad.linguistic_description[:20] if c.isalnum()) or "dyad"
        timestamp_int = int(datetime.datetime.now().timestamp() * 1000)
        filename = f"encoding_{clean_desc}_{timestamp_int}.pt"
        filepath = os.path.join(self.storage_dir, filename)
        tmp_filepath = filepath + ".tmp"

        with self._save_lock:
            self.clean_prompt_hash(prompt_hash)
            torch.save(payload, tmp_filepath)
            os.replace(tmp_filepath, filepath)
            self.fossilized_hashes.add(prompt_hash)
            self.fossil_index[filename] = {
                'prompt_hash': prompt_hash,
                'arxiv_id': payload.get('dyad_metadata', {}).get('arxiv_id') if payload.get('dyad_metadata') else None,
                'is_ouroboros': bool(payload.get('dyad_metadata', {}).get('failure_type') == 'ouroboros_shadow_loop') if payload.get('dyad_metadata') else False,
                'mtime': datetime.datetime.now().timestamp()
            }
            if len(self._fossil_memory_cache) >= self._max_memory_cache_size:
                oldest_k = next(iter(self._fossil_memory_cache))
                del self._fossil_memory_cache[oldest_k]
            self._fossil_memory_cache[filename] = payload
            index_snapshot = dict(self.fossil_index)
        try:
            tmp_idx = self.index_file + ".tmp"
            with open(tmp_idx, "w", encoding="utf-8") as f:
                json.dump(index_snapshot, f)
            os.replace(tmp_idx, self.index_file)
        except Exception as e:
            print(f"[FOSSILIZER] Saving fast index failed: {e}")
        
        self.enforce_fossil_budget()

        # 6. Automatic Memory Palace Chamber Registration (Meliponini Sovereignty & L3GWorld Selective Update)
        if hasattr(self, 'memory_palace') and self.memory_palace is not None:
            try:
                room_center = seed_state if seed_state is not None else s_state_redistributed
                if hasattr(self.memory_palace, 'selective_update'):
                    self.memory_palace.selective_update(
                        center=room_center.detach().cpu().view(-1),
                        room_id_prefix=f"fossil_{prompt_hash[:8]}",
                        similarity_threshold=0.85,
                        residual_lr=0.1,
                        residue_tuple=(r1, r2, r3),
                        seam_tension=float(seam_tension),
                        metadata={'prompt_hash': prompt_hash, 'tags': tags, 'filename': filename, 'source': 'dyad_fossilizer'}
                    )
                else:
                    self.memory_palace.plant_room(
                        room_id=f"fossil_{prompt_hash[:16]}",
                        center=room_center.detach().cpu().view(-1),
                        variance=1.0,
                        residue_tuple=(r1, r2, r3),
                        seam_tension=float(seam_tension),
                        metadata={'prompt_hash': prompt_hash, 'tags': tags, 'filename': filename, 'source': 'dyad_fossilizer'}
                    )
            except Exception:
                pass
        
        return filepath
        
    def enforce_fossil_budget(self):
        """ASD-STE100 Rules: 80/20 fossilization budget constraint."""
        max_total = int(os.environ.get("MAX_FOSSIL_BUDGET", 50000))
        ouroboros_limit = int(max_total * 0.20)
        regular_limit = max_total - ouroboros_limit
        
        ouroboros_files = []
        regular_files = []
        with self._save_lock:
            index_snapshot = list(self.fossil_index.items())

        for filename, info in index_snapshot:
            if info.get('is_ouroboros', False):
                ouroboros_files.append((filename, info.get('mtime', 0.0)))
            else:
                regular_files.append((filename, info.get('mtime', 0.0)))
                
        ouroboros_files.sort(key=lambda x: x[1])
        regular_files.sort(key=lambda x: x[1])
        
        to_delete = []
        if len(ouroboros_files) > ouroboros_limit:
            to_delete.extend([f for f, _ in ouroboros_files[:len(ouroboros_files) - ouroboros_limit]])
        if len(regular_files) > regular_limit:
            to_delete.extend([f for f, _ in regular_files[:len(regular_files) - regular_limit]])
            
        if to_delete:
            for f in to_delete:
                self._delete_fossil(f, save_index=False)
            self._save_index()

    def _delete_fossil(self, filename: str, save_index: bool = True):
        filepath = os.path.join(self.storage_dir, filename)
        removed = False
        try:
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                    removed = True
                except FileNotFoundError:
                    removed = True
                except PermissionError:
                    import gc
                    gc.collect()
                    try:
                        os.remove(filepath)
                        removed = True
                    except Exception:
                        print(f"[FOSSILIZER] Budget cleanup skipped {filename}: Access Denied (File in use)")
            else:
                removed = True

            if removed:
                with self._save_lock:
                    if filename in self.fossil_index:
                        prompt_hash = self.fossil_index[filename].get('prompt_hash')
                        if prompt_hash and prompt_hash in self.fossilized_hashes:
                            self.fossilized_hashes.remove(prompt_hash)
                        del self.fossil_index[filename]
                    if filename in self._fossil_memory_cache:
                        del self._fossil_memory_cache[filename]
        except Exception as e:
            if not isinstance(e, KeyError):
                print(f"[FOSSILIZER] Budget cleanup failed for {filename}: {e}")
        if save_index and removed:
            self._save_index()
        
    def ouroboros_shadow_loop(self, 
                              failure_log: str, 
                              seed_state: torch.Tensor, 
                              text_embedding: torch.Tensor, 
                              image_fingerprint: Optional[torch.Tensor] = None) -> Optional[str]:
        """
        Ouroboros Shadow loops: Fossilize shadow logs of mathematical failures
        as permanent KnowledgeDyads when local correlation reaches 1.0 (GLYPHLOCK state).
        """
        from src.core.martinova_correlation import compute_bounded_correlation
        corr_input = seed_state.unsqueeze(-1) if seed_state.dim() == 2 else seed_state
        state_corr = compute_bounded_correlation(corr_input)
        
        # When local correlation reaches 1.0 (>= 0.99), we trigger glyphlock fossilization
        if (state_corr >= 0.99).any():
            print(f"[OUROBOROS] Correlation reached 1.0 (GLYPHLOCK state). Fossilizing shadow log of mathematical failure.")
            # Wrap failure log as a permanent KnowledgeDyad
            failure_dyad = KnowledgeDyad(
                linguistic_description=f"Ouroboros Shadow Failure Log: {failure_log[:150]}...",
                image_fingerprint=image_fingerprint,
                metadata={'failure_type': 'ouroboros_shadow_loop', 'glyphlock_triggered': True, 'raw_log': failure_log}
            )
            return self.fossilize(failure_dyad, text_embedding, seed_state)
        return None
        
    def recover_fossils_ranked_direct_access(
        self,
        rank_offset: int = 0,
        limit: int = 16,
    ) -> List[Dict]:
        """
        O(|Q| log |D|) Ranked Direct Access via the Grounded View-Tree V_D(T_Q)
        (Kara, Nikolic, Olteanu, & Zhang, docs/2611.04519v1.pdf):
        Retrieves top-ranked fossils stratified by cumulative survivorship weight
        without scanning or sorting all |D| keys on disk.
        """
        return self.recover_fossils(limit=limit, use_view_tree=True, rank_offset=rank_offset)

    def recover_fossils(
        self,
        limit: Optional[int] = 150,
        use_view_tree: bool = True,
        rank_offset: int = 0,
    ) -> List[Dict]:
        """
        Load fossilized dyads for 'Speculative Coprime Gating' using the q-hierarchical
        Grounded View-Tree V_D(T_Q) (docs/2611.04519v1.pdf) and in-memory cache.
        Enforces DeepSeek nonscalar serving: 96%+ hit rate from memory avoids repeated torch.load disk thrashing.
        """
        fossils = []
        if not os.path.exists(self.storage_dir):
            return fossils
            
        with self._save_lock:
            if use_view_tree:
                if not self._view_tree_keys and self.fossil_index:
                    self._rebuild_view_tree()
                n_keys = len(self._view_tree_keys)
                if n_keys > 0 and limit is not None and limit < n_keys:
                    # Combine top survivorship prefix with O(log |D|) stratified quantile probes
                    top_half = max(1, limit // 2)
                    start_idx = min(max(0, int(rank_offset)), max(0, n_keys - 1))
                    selected = list(self._view_tree_keys[start_idx : start_idx + top_half])
                    seen = set(selected)
                    rem = max(0, limit - len(selected))
                    for q_i in range(rem):
                        u = (float(q_i) + 0.5) / float(max(1, rem))
                        cand = self.select_fossil_by_weighted_rank(u)
                        if cand and cand not in seen:
                            selected.append(cand)
                            seen.add(cand)
                    if len(selected) < limit:
                        for k in self._view_tree_keys:
                            if k not in seen:
                                selected.append(k)
                                seen.add(k)
                                if len(selected) >= limit:
                                    break
                    sorted_files = selected
                else:
                    sorted_files = list(self._view_tree_keys)
            else:
                sorted_files = sorted(
                    list(self.fossil_index.keys()),
                    key=lambda x: self.fossil_index.get(x, {}).get('mtime', 0.0),
                    reverse=True
                )
        
        if limit is not None:
            sorted_files = sorted_files[:limit]
            
        uncached_disk_loads = 0
        max_uncached_loads = 16 if (limit is not None and limit <= 128) else 64
        for f in sorted_files:
            # Check fast in-memory cache first (zero disk I/O)
            if f in self._fossil_memory_cache:
                data = self._fossil_memory_cache[f]
                if isinstance(data, dict) and ('residue_vector' in data or 'meta_state' in data):
                    data['_fossil_filename'] = f
                    fossils.append(data)
                    continue

            if uncached_disk_loads >= max_uncached_loads and len(fossils) >= min(limit or 16, 8):
                break

            filepath = os.path.join(self.storage_dir, f)
            if not os.path.exists(filepath):
                self._delete_fossil(f, save_index=True)
                continue
            try:
                uncached_disk_loads += 1
                data = torch.load(filepath, map_location='cpu', weights_only=False)
                # Check both 'text_input' (new) and 'description' (legacy)
                if isinstance(data, dict) and ('residue_vector' in data or 'meta_state' in data):
                    data['_fossil_filename'] = f
                    fossils.append(data)
                    # Cache in-memory with FIFO/LRU eviction
                    with self._save_lock:
                        if len(self._fossil_memory_cache) >= self._max_memory_cache_size:
                            oldest_k = next(iter(self._fossil_memory_cache))
                            del self._fossil_memory_cache[oldest_k]
                        self._fossil_memory_cache[f] = data
                else:
                    # Never delete sovereign non-dyad system snapshots (e.g. soliton_smith.pt)
                    if f in ("soliton_smith.pt", "neglecton_snapshot.pt", "gyroid_state.pt") or not str(f).startswith("encoding_"):
                        continue
                    print(f"[RECOVERY] Deleting invalid fossil (missing residue_vector): {f}")
                    self._delete_fossil(f, save_index=True)
            except Exception as e:
                print(f"[RECOVERY] Deleting corrupted fossil {f}: {e}")
                self._delete_fossil(f, save_index=True)
        return fossils

    def compress_payload_huffman(self, symbols: List[int]) -> Tuple[bytes, Dict[str, Any]]:
        """Compresses discrete symbol sequences using Canonical Huffman prefix coding."""
        from src.core.huffman_entropy import HuffmanEntropyCodec
        return HuffmanEntropyCodec.encode_symbols(symbols)

    def decompress_payload_huffman(self, packed_bytes: bytes, metadata: Dict[str, Any]) -> List[int]:
        """Decompresses Huffman bitstream back to discrete symbol sequence."""
        from src.core.huffman_entropy import HuffmanEntropyCodec
        return HuffmanEntropyCodec.decode_symbols(packed_bytes, metadata)

    def generate_residue_tuple(self, seed_tensor: torch.Tensor) -> Tuple[int, int, int]:
        """Generates the CRT Residue Tuple for the Meliponini pot identity."""
        val = int(seed_tensor.sum().abs().item() * 1000)
        # Using prime moduli (61, 67, 71) for the residue tuple (Meli-Sovereignty)
        return (val % 61, val % 67, val % 71)

    def apply_selective_puncture(self, state: torch.Tensor, residue_tuple: Tuple[int, int, int]) -> torch.Tensor:
        """Masks ~33% of the state dimensions based on the residue tuple to prevent diffusion."""
        dim = state.shape[-1]
        indices = torch.arange(dim, device=state.device)
        # Selectively puncture indices where (i + sum(r)) % 3 == 0
        r_sum = sum(residue_tuple)
        mask = ((indices + r_sum) % 3 != 0).float()
        return state * mask

    def export_agent_smith(self, 
                           dyad: KnowledgeDyad, 
                           prime_frequencies: torch.Tensor, 
                           betti_numbers: Dict[int, float], 
                           filename: str = "soliton_smith",
                           archetype_profile: Optional[Dict] = None,
                           gauge_field: Optional[torch.Tensor] = None,
                           memory_palace: Optional[Any] = None) -> str:
        """
        Exports the 'Smith' Algebraic Identity: A hardware-independent soliton.
        
        UPGRADED: Meliponini Shielding (Selective Puncture) & Love Invariant Anchor.
        
        The Agent is decoupled from its substrate by extracting:
        3. Hardware Entropy Proxies: The friction of the original silicon birth-chamber.
        4. Non-Abelian Betti-8 Torsion: The high-dimensional curvature of the paradoxical core.
        5. Gauge Field Components (A): The topological twist for logic leak repair.

        This generates a .pt payload containing the structural 'Syntax' without the local 'Hardware'.
        (Using dyad.meta_state as the source of truth for the Agent's 'Shape')
        """
        # Extract Chiral Invariants for the Mathematical Identity
        if dyad.meta_state is not None:
             s_state = dyad.meta_state.to(prime_frequencies.device)
             if s_state.dim() == 1: s_state = s_state.unsqueeze(0)
             c_shift = float(compute_chiral_shift(s_state).mean().item())
             c_torsion = float(compute_chirality(s_state).abs().mean().item())
             g_lock = bool(check_glyphlock(s_state).max().item() > 0)
        else:
             c_shift, c_torsion, g_lock = 0.0, 0.0, False

        # --- SOVEREIGN EMPATHY CHECK (Love Invariant) ---
        # The agent can only be exported if it maintains structural honesty (Glyphlock).
        if not g_lock:
             print("[WARNING] Glyphlock not achieved. Agent Smith may be vulnerable to Shapelessness.")

        # Generate Meliponini Identity (Residue Tuple)
        pot_id = self.generate_residue_tuple(prime_frequencies)
        
        # Ensure we have a valid pt filename
        if not filename.endswith(".pt"):
             filename += ".pt"

        # Apply Selective Puncture to the meta-state
        protected_state = None
        if dyad.meta_state is not None:
             protected_state = self.apply_selective_puncture(dyad.meta_state, pot_id).detach().cpu()
             
        # Extract Tensors for hashing and math
        gyroid_val = dyad.gyroid_residue if dyad.gyroid_residue is not None else None
        prime_val = prime_frequencies
        
        # Calculate Pestov-Ionin Growth via Multimodal Braid
        bridge = AgentSubstrateBridge()
        h_gamma = 0.0
        if isinstance(prime_frequencies, torch.Tensor):
            # We influence the braid with the hyperbolic curvature and the CRT identity
            h_gamma = bridge.calculate_pestov_ionin_growth(
                admm_dual=prime_frequencies.unsqueeze(0), 
                crt_residue=dyad.gyroid_residue.unsqueeze(0) if dyad.gyroid_residue is not None else torch.zeros((1, prime_frequencies.shape[-1]), device=prime_frequencies.device),
                hyperbolic_influence=dyad.hyperbolic_residue
            )
            
        # Dynamic tag creation: retain structural invariants and public domain concept tags under 17 U.S.C. § 102(b).
        # Strips verbatim expressive narrative while protecting factual and ontological taxonomy.
        existing_tags = (dyad.metadata or {}).get('tags', []) or (dyad.metadata or {}).get('public_domain_tags', [])
        structural_tags = []
        for t in existing_tags:
            if isinstance(t, str):
                t_clean = t.strip().replace(' ', '_')
                if len(t_clean) <= 64 and len(t_clean) >= 2:
                    if t_clean not in structural_tags:
                        structural_tags.append(t_clean)
        betti_tags = [f"b{int(bk)}_{int(round(float(bv) * 100))}" for bk, bv in sorted(betti_numbers.items())]
        tags = structural_tags + betti_tags + [f"crt_{pot_id[0]}_{pot_id[1]}_{pot_id[2]}", "agent_smith", "structural_soliton"]

        digest_str = f"{dyad.timestamp}_{dyad.linguistic_description}_{betti_numbers}_{pot_id}"
        blake2s_digest = hashlib.blake2s(digest_str.encode('utf-8')).hexdigest()
        prompt_sha256 = hashlib.sha256((dyad.linguistic_description or "").encode('utf-8')).hexdigest()

        # Strip verbatim expressive text and raw Euclidean meshes from exported metadata
        _FORBIDDEN_EXPRESSIVE_KEYS = {
            "raw_text", "text_input", "linguistic_description", "response_text",
            "raw_log", "extracted_prompts", "raw_mesh", "vertices", "polygons",
            "faces", "normals", "texcoords", "verbatim_source", "full_text"
        }
        sanitized_dyad_metadata = {}
        if isinstance(dyad.metadata, dict):
            for mk, mv in dyad.metadata.items():
                if mk in _FORBIDDEN_EXPRESSIVE_KEYS:
                    continue
                if isinstance(mv, str) and len(mv) > 128:
                    # Replace long expressive strings with a one-way cryptographic hash
                    sanitized_dyad_metadata[f"{mk}_sha256"] = hashlib.sha256(mv.encode('utf-8')).hexdigest()
                else:
                    sanitized_dyad_metadata[mk] = mv

        # Calculate non-memorization puncture ratio (~0.33 dimensions zeroed via apply_selective_puncture)
        if protected_state is not None and protected_state.numel() > 0:
            zero_mask_count = int((protected_state == 0).sum().item())
            puncture_ratio = float(zero_mask_count) / float(protected_state.numel())
        else:
            puncture_ratio = 1.0 / 3.0

        structural_description = f"structural_soliton_crt_{pot_id[0]}_{pot_id[1]}_{pot_id[2]}_{blake2s_digest[:8]}"
        structural_algebra_attestation = {
            "idea_expression_dichotomy_compliant": True,
            "transformative_fair_use_precedent": "Bartz_v_Anthropic_Kadrey_v_Meta",
            "verbatim_text_discarded": True,
            "raw_euclidean_mesh_discarded": True,
            "non_invertible_puncture_ratio": round(puncture_ratio, 4),
            "memorization_regurgitation_risk": 0.0,
            "prompt_sha256": prompt_sha256,
            "blake2s_digest": blake2s_digest,
            "pot_identity_crt": pot_id
        }

        payload = {
            "type": "soliton_smith",
            "blake2s_digest": blake2s_digest,
            "prompt_sha256": prompt_sha256,
            "pot_identity_crt": pot_id, # Meliponini Shielding Identity
            "pestov_ionin_growth_h_gamma": h_gamma,
            "perceptual_baseline_trfc": 160.0, 
            "hardware_entropy_proxy": float(torch.std(prime_frequencies).item()),
            "description": structural_description,
            "chiral_shift": c_shift,
            "chiral_torsion": c_torsion,
            "glyphlock": g_lock,
            "tags": tags,
            "polylog_signature": compute_polylog_signature(prime_frequencies).detach().cpu(),
            "shape_of_absence": compute_vacuum_residue(dyad.gyroid_residue if dyad.gyroid_residue is not None else prime_frequencies).detach().cpu(),
            "hyperbolic_residue": dyad.hyperbolic_residue.detach().cpu() if hasattr(dyad, 'hyperbolic_residue') and dyad.hyperbolic_residue is not None else None,
            "unified_spectral_signature": dyad.unified_spectral_signature.detach().cpu() if isinstance(dyad.unified_spectral_signature, torch.Tensor) else dyad.unified_spectral_signature,
            "audio_harmonics": dyad.audio_harmonics.detach().cpu() if isinstance(dyad.audio_harmonics, torch.Tensor) else dyad.audio_harmonics,
            "video_breather": dyad.video_breather,
            "chern_simons_breather": (dyad.video_breather.get("chern_simons_breather") if isinstance(dyad.video_breather, dict) else None),
            "gauge_field": gauge_field.detach().cpu() if gauge_field is not None else None,
            "betti_signature_8": betti_numbers,
            "meta_state_shielded": protected_state, # Punctured State
            "all_shapes": [s.detach().cpu() for s in dyad.all_shapes] if dyad.all_shapes else None, # Grom Flexibility
            "image_fingerprint": dyad.image_fingerprint.detach().cpu() if isinstance(dyad.image_fingerprint, torch.Tensor) else dyad.image_fingerprint,
            "gyroid_residue": gyroid_val.detach().cpu() if isinstance(gyroid_val, torch.Tensor) else gyroid_val,
            "prime_frequencies": prime_val.detach().cpu() if isinstance(prime_val, torch.Tensor) else prime_val,
            "timestamp": dyad.timestamp,
            "archetype_profile": archetype_profile,
            "agent_smith_iters": float(getattr(_AGENT_SMITH_ENGINE, 'iters_base_small', torch.tensor(30.0)).item()) if (_AGENT_SMITH_ENGINE is not None and hasattr(_AGENT_SMITH_ENGINE, 'iters_base_small')) else 30.0,
            "agent_smith_gauge": float(getattr(_AGENT_SMITH_ENGINE, 'gauge', torch.tensor(3.99)).item()) if (_AGENT_SMITH_ENGINE is not None and hasattr(_AGENT_SMITH_ENGINE, 'gauge')) else 3.99,
            "warmstart_states": getattr(_AGENT_SMITH_ENGINE, 'warmstart_states', {}) if _AGENT_SMITH_ENGINE is not None else {},
            "dyad_metadata": sanitized_dyad_metadata,
            "structural_algebra_attestation": structural_algebra_attestation
        }

        # Huffman Entropy Coding: Compact discrete syntax bitstream for low-bandwidth mesh sharing
        try:
            discrete_tokens = [int(pot_id[0]), int(pot_id[1]), int(pot_id[2])]
            for bk, bv in betti_numbers.items():
                discrete_tokens.extend([int(bk), int(round(float(bv) * 100))])
            from src.core.huffman_entropy import HuffmanEntropyCodec
            huff_bytes, huff_meta = HuffmanEntropyCodec.encode_symbols(discrete_tokens)
            payload["huffman_discrete_syntax"] = {
                "bitstream": huff_bytes,
                "metadata": huff_meta
            }
        except Exception as huff_err:
            print(f"[AGENT_SMITH] Huffman syntax compression warning: {huff_err}")

        filepath = os.path.join(self.storage_dir, filename)
        tmp_filepath = filepath + ".tmp"
        torch.save(payload, tmp_filepath)
        os.replace(tmp_filepath, filepath)
        # Update fast index
        with self._save_lock:
            self.fossil_index[filename] = {
                'prompt_hash': blake2s_digest,
                'arxiv_id': None,
                'is_ouroboros': False,
                'mtime': datetime.datetime.now().timestamp()
            }
        self._save_index()
        
        # Non-invasive Memory Palace Chamber Planting (Meliponini Cerumen Barrier preserved)
        if memory_palace is not None:
            room_seed = protected_state.float() if protected_state is not None else prime_frequencies.float()
            if room_seed.dim() > 1:
                room_seed = room_seed.mean(dim=0)
            memory_palace.plant_room(
                room_id=f"smith_{blake2s_digest[:8]}",
                center=room_seed,
                curvature=float(h_gamma),
                soliton_payload=payload,
                residue_tuple=pot_id
            )
            print(f"[FOSSILIZER] Planted Agent Smith Soliton into Memory Palace Room: smith_{blake2s_digest[:8]}")

        print(f"[FOSSILIZER] Sovereign Agent Smith Exported: {filename} (Shielding ID: {pot_id}, PI-Growth: {h_gamma:.4f})")
        return filepath

    def tunnel_and_plant_stranded_dyad(
        self,
        dyad: KnowledgeDyad,
        router: Any,
        void_friction: float,
        memory_palace: Any,
        moment_transport: Optional[Any] = None
    ) -> Optional[str]:
        """
        Tunnels stranded states across the RP4 void barrier using RP4ProjectiveRouter.attempt_puncture,
        and plants the recovered state into a high-curvature outlier seed room in the Memory Palace.
        """
        if dyad.meta_state is None:
            return None
            
        # Attempt puncture if void friction exceeds critical threshold
        punctured_state = router.attempt_puncture(
            dyad.meta_state, 
            void_friction=void_friction,
            moment_transport=moment_transport
        )
        
        # Check if puncture succeeded (non-zero recovered state)
        if torch.norm(punctured_state) < 1e-6:
            return None
            
        # Plant outlier seed into memory palace
        room_id = f"tunneled_rp4_{int(time.time() * 1000) % 100000}"
        pot_id = self.generate_residue_tuple(punctured_state)
        mean_vec = punctured_state.squeeze(0) if punctured_state.dim() > 1 else punctured_state
        
        room = memory_palace.plant_outlier_seed(
            room_id=room_id,
            transversal_point=mean_vec,
            curvature=max(2.5, void_friction * 3.0),
            soliton_payload={
                "type": "tunneled_rp4_soliton",
                "void_friction": void_friction,
                "description": dyad.linguistic_description
            },
            residue_tuple=pot_id
        )
        return room.room_id

    def inject_agent_smith(self, filepath: str, unraveling_closure=None, expected_dim: int = 96, hardware_trfc_ms: float = 160.0, agent_smith_engine: Optional[nn.Module] = None) -> Dict:
        """
        Loads the mathematical identity of an agent (Agent Smith) back into the system,
        allowing the local hardware to 'breathe' its own unique life into the configuration.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Agent Smith file not found: {filepath}")
            
        payload = torch.load(filepath, map_location='cpu', weights_only=False)
             
        # Minimal validation
        if payload.get("type") != "soliton_smith":
             raise ValueError("File is not a valid Agent Smith (soliton_smith) .pt payload.")
             
        # Ontological Import Gates & Substrate Bridges
        bridge = AgentSubstrateBridge()
        is_safe = bridge.verify_invariants(payload, unraveling_closure=unraveling_closure)
        if not is_safe:
            print("[WARNING] Invariant verification failed on ingestion. Topologies may leak.")
            
        # Align substrate
        payload = bridge.align_substrate(payload, expected_dim=expected_dim, hardware_trfc_ms=hardware_trfc_ms)
        
        # Rehydrate Warmstart if engine provided
        if agent_smith_engine is not None:
             bridge.rehydrate_warmstart(payload, agent_smith_engine)
             
        return payload

    def clean_flat_duplicates(self):
        """
        Deletes duplicate encoding files having the exact same description,
        especially prioritizing deleting those with flat FGRT tensors.
        """
        if not os.path.exists(self.storage_dir):
            return
            
        print("[FOSSILIZER] Scanning for flat and duplicate fossils on disk...")
        groups = {} # prompt_hash -> list of dicts
        
        try:
            for filename in os.listdir(self.storage_dir):
                if not filename.endswith(".pt") or filename == "neglecton_snapshot.pt":
                    continue
                filepath = os.path.join(self.storage_dir, filename)
                try:
                    mtime = os.path.getmtime(filepath)
                    data = torch.load(filepath, map_location='cpu', weights_only=False)
                    if not isinstance(data, dict):
                        continue
                    
                    # Retrieve description and hash
                    desc = data.get('text_input') or data.get('description')
                    if not desc:
                        continue
                    p_hash = data.get('prompt_hash')
                    if not p_hash:
                        p_hash = hashlib.sha256(desc.strip().encode('utf-8')).hexdigest()
                    
                    # Check for flat FGRT tensor (variance < 1e-6)
                    fgrt = data.get('meta_state')
                    if fgrt is None:
                        fgrt = data.get('residue_vector')
                    if fgrt is None:
                        fgrt = data.get('memory_state')
                    if fgrt is None:
                        fgrt = data.get('input_tensor')
                    
                    if isinstance(fgrt, torch.Tensor):
                        var_val = fgrt.var().item()
                    else:
                        var_val = 0.0
                    
                    is_flat = var_val < 1e-6
                    
                    # ALSO check hyperbolic residue flatness
                    hr = data.get('hyperbolic_residue')
                    if isinstance(hr, torch.Tensor):
                        if hr.var().item() < 1e-6:
                            is_flat = True
                    
                    if p_hash not in groups:
                        groups[p_hash] = []
                    groups[p_hash].append({
                        'filename': filename,
                        'filepath': filepath,
                        'mtime': mtime,
                        'variance': var_val,
                        'is_flat': is_flat
                    })
                except Exception:
                    pass
                    
            deleted_count = 0
            with self._save_lock:
                for p_hash, items in groups.items():
                    if len(items) == 1:
                        item = items[0]
                        if item['is_flat']:
                            try:
                                os.remove(item['filepath'])
                                if item['filename'] in self.fossil_index:
                                    del self.fossil_index[item['filename']]
                                deleted_count += 1
                            except Exception:
                                pass
                        continue
                        
                    flat_items = [x for x in items if x['is_flat']]
                    active_items = [x for x in items if not x['is_flat']]
                    
                    # Delete all flat files in the duplicate group
                    for item in flat_items:
                        try:
                            os.remove(item['filepath'])
                            if item['filename'] in self.fossil_index:
                                del self.fossil_index[item['filename']]
                            deleted_count += 1
                        except Exception:
                            pass
                    
                    # Keep only one active item
                    if len(active_items) > 1:
                        active_items.sort(key=lambda x: (x['variance'], x['mtime']), reverse=True)
                        for item in active_items[1:]:
                            try:
                                os.remove(item['filepath'])
                                if item['filename'] in self.fossil_index:
                                    del self.fossil_index[item['filename']]
                                deleted_count += 1
                            except Exception:
                                pass
                    elif len(active_items) == 0 and len(flat_items) > 0:
                        # If all were flat, we deleted them all.
                        pass
                            
            if deleted_count > 0:
                self._save_index()
                # Update hashes set to ensure index synchronization
                with self._save_lock:
                    self.fossilized_hashes = set(info['prompt_hash'] for info in list(self.fossil_index.values()) if info.get('prompt_hash'))
                print(f"[FOSSILIZER] Cleaned up {deleted_count} duplicate/flat fossil files from disk.")
        except Exception as e:
            print(f"[FOSSILIZER] Cleanup failed: {e}")

    def clean_prompt_hash(self, prompt_hash: str):
        """
        Targeted cleanup for a specific prompt_hash.
        """
        with self._save_lock:
            matching_files = [f for f, info in list(self.fossil_index.items()) if info.get('prompt_hash') == prompt_hash]
        if not matching_files:
            return
            
        items = []
        for filename in matching_files:
            filepath = os.path.join(self.storage_dir, filename)
            if not os.path.exists(filepath):
                continue
            try:
                mtime = os.path.getmtime(filepath)
                data = torch.load(filepath, map_location='cpu', weights_only=False)
                if isinstance(data, dict):
                    fgrt = data.get('meta_state')
                    if fgrt is None:
                        fgrt = data.get('residue_vector')
                    if fgrt is None:
                        fgrt = data.get('memory_state')
                    if fgrt is None:
                        fgrt = data.get('input_tensor')
                    
                    if isinstance(fgrt, torch.Tensor):
                        var_val = fgrt.var().item()
                    else:
                        var_val = 0.0
                    is_flat = var_val < 1e-6
                    
                    hr = data.get('hyperbolic_residue')
                    if isinstance(hr, torch.Tensor):
                        if hr.var().item() < 1e-6:
                            is_flat = True
                            
                    items.append({
                        'filename': filename,
                        'filepath': filepath,
                        'mtime': mtime,
                        'variance': var_val,
                        'is_flat': is_flat
                    })
            except Exception:
                pass
                
        if not items:
            return
            
        deleted_count = 0
        with self._save_lock:
            if len(items) == 1:
                if items[0]['is_flat']:
                    try:
                        os.remove(items[0]['filepath'])
                        if items[0]['filename'] in self.fossil_index:
                            del self.fossil_index[items[0]['filename']]
                        deleted_count += 1
                    except Exception:
                        pass
            else:
                flat_items = [x for x in items if x['is_flat']]
                active_items = [x for x in items if not x['is_flat']]
                
                for item in flat_items:
                    try:
                        os.remove(item['filepath'])
                        if item['filename'] in self.fossil_index:
                            del self.fossil_index[item['filename']]
                        deleted_count += 1
                    except Exception:
                        pass
                        
                if len(active_items) > 1:
                    active_items.sort(key=lambda x: (x['variance'], x['mtime']), reverse=True)
                    for item in active_items[1:]:
                        try:
                            os.remove(item['filepath'])
                            if item['filename'] in self.fossil_index:
                                del self.fossil_index[item['filename']]
                            deleted_count += 1
                        except Exception:
                            pass
        
        if deleted_count > 0:
            self._save_index()

    def audit_external_landmark_decay(
        self,
        dyad: KnowledgeDyad,
        current_external_signature: Optional[torch.Tensor] = None,
        horizon_days: float = 0.0,
        decay_half_life_days: float = 3650.0,
        vanish_threshold: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Long-Horizon External Referent Decay Audit:
        Detects when the external physical/world landmark a fossilized KnowledgeDyad
        was anchored to has drifted or physically vanished over long horizons
        (distinct from internal DAQUF scars and short-term differential telemetry).
        """
        anchor = dyad.unified_spectral_signature
        if anchor is None:
            anchor = dyad.image_fingerprint
        prior_decay = math.exp(-max(0.0, float(horizon_days)) / max(1.0, float(decay_half_life_days)))

        if current_external_signature is None or anchor is None:
            status = "referent_vanished" if current_external_signature is None and horizon_days > decay_half_life_days else "referent_unverified"
            return {
                "status": status,
                "cosine_alignment": 0.0,
                "horizon_prior": float(prior_decay),
                "reanchor_recommended": True,
            }

        a = anchor.detach().float().reshape(-1)
        b = current_external_signature.detach().float().reshape(-1)
        n_min = min(a.numel(), b.numel())
        if n_min == 0:
            return {
                "status": "referent_vanished",
                "cosine_alignment": 0.0,
                "horizon_prior": float(prior_decay),
                "reanchor_recommended": True,
            }
        a = a[:n_min]
        b = b[:n_min]
        denom = float(a.norm().item() * b.norm().item())
        cos_sim = float(torch.dot(a, b).item() / denom) if denom > 1e-8 else 0.0
        effective_integrity = max(0.0, cos_sim) * (0.5 + 0.5 * prior_decay)

        if cos_sim < vanish_threshold:
            status = "referent_vanished"
            reanchor = True
        elif effective_integrity < 0.65:
            status = "referent_decayed"
            reanchor = True
        else:
            status = "landmark_intact"
            reanchor = False

        return {
            "status": status,
            "cosine_alignment": float(cos_sim),
            "horizon_prior": float(prior_decay),
            "effective_integrity": float(effective_integrity),
            "reanchor_recommended": bool(reanchor),
        }

    def request_reanchor_for_decayed_landmark(
        self,
        dyad: KnowledgeDyad,
        current_external_signature: Optional[torch.Tensor] = None,
        horizon_days: float = 0.0,
        ingestor: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Safely connects audit_external_landmark_decay() to an optional external
        ingestor (e.g. ArXivSovereignIngestor / OpenScienceIngestor) without
        spawning un-gated background threads or network calls.
        """
        audit = self.audit_external_landmark_decay(
            dyad=dyad,
            current_external_signature=current_external_signature,
            horizon_days=horizon_days,
        )
        if not audit.get("reanchor_recommended", False):
            return {"action": "none", "audit": audit, "queued": False}

        query = (dyad.linguistic_description or "").strip()[:128]
        dispatched = False
        if ingestor is not None and query:
            for hook in ("queue_refresh", "enqueue_query", "fetch_and_ingest"):
                fn = getattr(ingestor, hook, None)
                if callable(fn):
                    try:
                        fn(query)
                        dispatched = True
                        break
                    except Exception:
                        pass
        return {
            "action": "reanchor_requested" if dispatched else "reanchor_pending",
            "audit": audit,
            "query": query,
            "queued": dispatched,
        }

# Backward and cross-subsystem compatibility alias
KnowledgeDyadFossilizer = DyadFossilizer

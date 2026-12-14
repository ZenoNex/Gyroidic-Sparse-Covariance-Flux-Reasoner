import os
import hashlib
try:
    import xxhash
    _HAS_XXHASH = True
except ImportError:
    xxhash = None
    _HAS_XXHASH = False
import math
import torch
from pathlib import Path
from typing import Dict, Any, Union, List, Optional

# Core Gyroidic Imports
from src.core.invariants import get_prime_ladder
from src.core.polynomial_coprime import PolynomialBasis
try:
    from src.core.honest_jitter import harvest_honest_jitter
except ImportError:
    harvest_honest_jitter = None

from src.data.webp_prompt_extractor import WebPPromptExtractor

class UniversalTopologyConverter:
    """
    High-Dimensional Universal Topology Converter (Inspired by p2r3/convert).
    Extracts deep Spectral Tensors, Polynomial CRT Pressure Signatures, and 
    Defect Scout anomalies from arbitrary file types by reusing core Gyroidic systems
    (PolynomialBasis, get_prime_ladder, IVSTEncoder).
    
    Enforces the Output Boundary Policy (finite outputs, structural proxies only)
    while avoiding copyright infringement via non-obstructive embeddings.
    """

    _EXTENSION_HANDLERS: Dict[str, Any] = {}

    @classmethod
    def register_extension_handler(cls, extensions: List[str], handler_fn: Any) -> None:
        """Register a custom artifact handler fn(converter, filepath, ext, die_metadata) for file extensions."""
        for ext in extensions:
            norm = ext.lower() if ext.startswith('.') else f".{ext.lower()}"
            cls._EXTENSION_HANDLERS[norm] = handler_fn

    def __init__(self, target_dim: int = 768, num_moduli: int = 5):
        self.target_dim = target_dim
        self.num_moduli = num_moduli
        
        # IVSTEncoder fallback for media
        try:
            from src.data.ivst_encoder import IVSTEncoder
            self.ivst_encoder = IVSTEncoder()
        except ImportError:
            self.ivst_encoder = None
            
        # 1. DYNAMIC PRIME GENERATION (Avoiding the hard-coded prime heresy)
        # Fetching primes dynamically aligned with MetaPolytopeMatrioshka
        prime_tensor = get_prime_ladder(self.num_moduli)
        self.primes = [int(p.item()) for p in prime_tensor]

        # 2. POLYNOMIAL BASIS INITIALIZATION
        # For mapping raw bytes to the high-dimensional phase space
        self.polynomial_basis = PolynomialBasis(degree=7, basis_type='chebyshev', domain=(-1.0, 1.0))

    def process_artifact(
        self,
        filepath: Union[str, Path],
        die_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Artifact not found: {filepath}")

        ext = filepath.suffix.lower()

        # Silicon Die Automated Patent & Free-Content Compliance Gate (when die_metadata is supplied)
        silicon_die_compliance = None
        if die_metadata is not None:
            from src.data.silicon_die_ingestor import SiliconDiePatentFilter
            report = SiliconDiePatentFilter().verify_admissibility(die_metadata)
            silicon_die_compliance = report.to_dict()
            if not report.admissible:
                return {
                    "format": ext if ext else "unknown",
                    "vetoed": True,
                    "admissible": False,
                    "silicon_die_compliance": silicon_die_compliance,
                    "public_domain_tags": [],
                }
        
        # Custom registered extension handlers take priority before built-in media/byte fallbacks
        if ext in self._EXTENSION_HANDLERS:
            custom_res = self._EXTENSION_HANDLERS[ext](self, filepath, ext, die_metadata)
            if isinstance(custom_res, dict):
                if silicon_die_compliance is not None and "silicon_die_compliance" not in custom_res:
                    custom_res["silicon_die_compliance"] = silicon_die_compliance
                    custom_res["public_domain_tags"] = silicon_die_compliance.get("public_domain_tags", [])
                return custom_res

        # Media Delegation (VideoDyadParser for video bitstreams + IVSTEncoder)
        if ext in ['.mp4', '.mkv', '.avi']:
            try:
                from src.core.video_dyad_parser import VideoDyadParser
                if not hasattr(self, "video_dyad_parser") or self.video_dyad_parser is None:
                    self.video_dyad_parser = VideoDyadParser(chunk_size=256, max_chunks=32, device="cpu")
                atom_info = self.video_dyad_parser._scan_substream_atoms_from_file(str(filepath))
                sig_np = self.video_dyad_parser._chunk_file_to_signal(str(filepath), chunk_size=256, max_chunks=32)
                sig_t = torch.from_numpy(sig_np).float()
                if sig_t.numel() > 0:
                    mollified = self.video_dyad_parser._apply_topological_rotation(sig_t.flatten()[:self.target_dim])
                    if mollified.numel() < self.target_dim:
                        mollified = torch.nn.functional.pad(mollified, (0, self.target_dim - mollified.numel()))
                    byte_map = self._compute_byte_histogram(filepath)
                    return {
                        "format": ext,
                        "spectral_tensor": mollified[:self.target_dim].unsqueeze(0),
                        "pressure_signature": self._compute_crt_pressure(byte_map),
                        "defect_anomalies": self._scout_defects(byte_map),
                        "love_tensor": torch.ones(1, self.target_dim) * (torch.norm(mollified).item() / max(1, self.target_dim)) * 0.1,
                        "universal_signature": hashlib.sha256(f"videodyad_{filepath.name}_{atom_info['atom_entropy']:.6f}".encode()).hexdigest(),
                        "honesty_jitter": float(atom_info.get("atom_entropy", 0.0)),
                        "video_dyad_atoms": atom_info,
                        "mollifier_diagnostics": dict(self.video_dyad_parser.last_mollifier_diagnostics),
                        "ufsc_sieve": self.prime_stride_ufsc_sieve(byte_map),
                    }
            except Exception:
                pass

        if ext in ['.mp4', '.mkv', '.avi', '.mp3', '.wav', '.jpg', '.jpeg', '.png', '.webp'] and self.ivst_encoder is not None:
            # Full IVST Integration: Extract topological footprint from media
            ivst_data = self.ivst_encoder.process_artifact(filepath)
            if "error" not in ivst_data:
                # ROBUSTNESS: Apply AI Piss Filter Compensation to the generated Spectral Tensor
                # If the image was highly degraded (missing blue pixels), we amplify the high-frequency topology 
                # to prevent the system from wholesale rejecting the structure.
                spectral_base = harvest_honest_jitter((1, self.target_dim), device='cpu', scaled=False) * 0.05
                
                vis_topo = ivst_data.get("visual_topology", {})
                if vis_topo and vis_topo.get("piss_filter_detected", False):
                    compensation_factor = vis_topo.get("b_channel_compensation", 1.0)
                    spectral_base = spectral_base * compensation_factor
                
                # Extract hidden prompts if WebP image artifact
                hidden_prompt_meta = {}
                if ext == '.webp':
                    try:
                        webp_extractor = WebPPromptExtractor(filepath.parent)
                        hidden_prompt_meta = webp_extractor.extract_from_webp(filepath)
                    except Exception:
                        hidden_prompt_meta = {}

                # Early return with IVST extraction
                res = {
                    "format": ext,
                    "spectral_tensor": spectral_base,  # Needs unified projector
                    "pressure_signature": torch.zeros(1, self.num_moduli),
                    "defect_anomalies": torch.zeros(1, 256),
                    "love_tensor": torch.zeros(1, self.target_dim),
                    "universal_signature": ivst_data.get("ivst_signature", "unknown"),
                    "honesty_jitter": ivst_data.get("honesty_jitter", 0.0),
                    "ivst_metadata": ivst_data
                }
                if hidden_prompt_meta.get("extracted_prompts"):
                    res["hidden_prompts"] = hidden_prompt_meta["extracted_prompts"]
                    res["prompt_sha256"] = hidden_prompt_meta.get("prompt_sha256")
                if silicon_die_compliance is not None:
                    res["silicon_die_compliance"] = silicon_die_compliance
                    res["public_domain_tags"] = silicon_die_compliance.get("public_domain_tags", [])
                return res

        # 1. Compute Base Entropy Map (Raw Bytes -> Frequency Density)
        byte_map = self._compute_byte_histogram(filepath)
        
        # 2. Extract Spectral Tensor using PolynomialBasis [1, target_dim]
        spectral_tensor = self._compute_spectral_tensor(byte_map, filepath, ext)
        
        # 3. Compute CRT Pressure Signature using dynamic moduli
        pressure_signature = self._compute_crt_pressure(byte_map)
        
        # 4. Generate Defect Scout Anomalies (Homology Pressure proxy)
        defect_anomalies = self._scout_defects(byte_map)

        # 4b. Prime-Stride UFSC Sieve (Unfavorable Semicircle 197-prime 2D unfolding detector)
        ufsc_sieve = self.prime_stride_ufsc_sieve(byte_map)
        
        # 5. Extract Love Tensor (Resonance capacity stub)
        # Replaces random stub with a structural derivation from the spectral tensor's energy
        energy_scalar = torch.norm(spectral_tensor, p=2) / self.target_dim
        love_tensor = torch.ones(1, self.target_dim) * energy_scalar * 0.1

        # Universal Signature (Honest Jitter)
        if harvest_honest_jitter:
            jitter = harvest_honest_jitter((1,), device='cpu', scaled=True).item()
        else:
            jitter = 0.0
            
        signature = hashlib.sha256(f"{filepath.name}_{jitter}".encode()).hexdigest()

        # 5b. Huffman Shannon Source Coding Entropy
        try:
            from src.core.huffman_entropy import HuffmanEntropyCodec
            byte_counts = {i: int(byte_map[i].item() * 100000) for i in range(256) if byte_map[i] > 0}
            huffman_shannon_entropy = HuffmanEntropyCodec.compute_shannon_entropy(byte_counts)
        except Exception:
            huffman_shannon_entropy = 0.0

        topology_data = {
            "format": ext if ext else "unknown",
            "spectral_tensor": spectral_tensor,
            "pressure_signature": pressure_signature,
            "defect_anomalies": defect_anomalies,
            "love_tensor": love_tensor,
            "universal_signature": signature,
            "honesty_jitter": jitter,
            "ufsc_sieve": ufsc_sieve,
            "huffman_shannon_entropy": float(huffman_shannon_entropy)
        }
        if silicon_die_compliance is not None:
            topology_data["silicon_die_compliance"] = silicon_die_compliance
            topology_data["public_domain_tags"] = silicon_die_compliance.get("public_domain_tags", [])
        
        return topology_data

    def get_ui_summary(self, topology_data: Dict[str, Any]) -> Dict[str, Any]:
        """Returns a JSON-serializable summary of the tensors for the frontend."""
        return {
            "format": topology_data["format"],
            "spectral_shape": list(topology_data["spectral_tensor"].shape),
            "spectral_l2_norm": round(torch.norm(topology_data["spectral_tensor"]).item(), 4),
            "crt_moduli": self.primes,
            "pressure_max": round(torch.max(topology_data["pressure_signature"]).item(), 4),
            "defect_count": int(torch.sum(torch.abs(topology_data["defect_anomalies"]) > 0.5).item()),
            "universal_signature": topology_data["universal_signature"],
            "honesty_jitter": round(topology_data["honesty_jitter"], 6),
            "ufsc_sieve": topology_data.get("ufsc_sieve", {})
        }

    def _compute_byte_histogram(self, filepath: Path) -> torch.Tensor:
        """Reads file in chunks and computes normalized byte frequency."""
        hist = torch.zeros(256, dtype=torch.float32)
        with open(filepath, 'rb') as f:
            while chunk := f.read(8192):
                chunk_tensor = torch.tensor(list(chunk), dtype=torch.long)
                hist += torch.bincount(chunk_tensor, minlength=256).float()
        
        total = hist.sum()
        if total > 0:
            hist = hist / total
        return hist

    def _compute_spectral_tensor(self, byte_map: torch.Tensor, filepath: Path, ext: str) -> torch.Tensor:
        """
        Projects raw structure into a high-dimensional Spectral Tensor [1, target_dim].
        Evaluates the PolynomialBasis over the byte frequency map.
        """
        # Normalize byte map to [-1, 1] for Chebyshev evaluation
        x_norm = 2.0 * byte_map - 1.0
        
        # Evaluate basis: returns [256, degree+1]
        basis_evals = self.polynomial_basis.evaluate(x_norm)
        
        # Flatten and project to target_dim via Silicon Sovereignty (Honest Jitter)
        flattened_dim = 256 * (self.polynomial_basis.degree + 1)
        file_size = filepath.stat().st_size if filepath.exists() else 256
        struct_str = f"{file_size}_{ext}_{torch.std(byte_map).item()}"
        if _HAS_XXHASH:
            lsb_salt = float(xxhash.xxh64_intdigest(struct_str.encode()) % 1000000) / 1000000.0
        else:
            lsb_salt = float(int(hashlib.sha256(struct_str.encode()).hexdigest()[:8], 16) % 1000000) / 1000000.0
        
        if harvest_honest_jitter is not None:
            # Sourced from hardware nanosecond time-stalls and DRAM friction
            jitter_matrix = harvest_honest_jitter((flattened_dim, self.target_dim), device='cpu', scaled=False)
            projection_matrix = (jitter_matrix + lsb_salt * 0.01) / math.sqrt(flattened_dim)
        else:
            # Deterministic Weyl sequence fallback anchored on metallic ratio
            indices = torch.arange(flattened_dim * self.target_dim, dtype=torch.float64)
            phi = (math.sqrt(5.0) - 1.0) / 2.0
            weyl = ((indices + 1.0) * phi + lsb_salt) % 1.0
            projection_matrix = ((weyl * 2.0 - 1.0).to(torch.float32)).view(flattened_dim, self.target_dim) / math.sqrt(flattened_dim)
        
        spectral_tensor = torch.matmul(basis_evals.view(1, -1), projection_matrix)
        
        return torch.tanh(spectral_tensor)


    def _compute_crt_pressure(self, byte_map: torch.Tensor) -> torch.Tensor:
        """
        Computes the CRT (Chinese Remainder Theorem) Pressure Signature.
        Maps the byte map to dynamically-fetched co-prime bases.
        Returns a tensor of shape [1, num_moduli].
        """
        pressure = torch.zeros(1, self.num_moduli)
        for i, p in enumerate(self.primes):
            scaled_map = byte_map * 255.0 * p
            remainder = scaled_map - p * torch.floor(scaled_map / p)
            pressure[0, i] = torch.mean(remainder) / p
            
        return pressure

    def _scout_defects(self, byte_map: torch.Tensor) -> torch.Tensor:
        """
        Defect Scout: Identifies sparse anomalies and amplifies them.
        Returns a tensor of shape [1, 256].
        """
        mean_freq = torch.mean(byte_map)
        std_freq = torch.std(byte_map)
        
        z_scores = (byte_map - mean_freq) / (std_freq + 1e-8)
        defects = torch.where(z_scores < -1.0, -z_scores, torch.zeros_like(z_scores))
        
        return torch.tanh(defects).unsqueeze(0)

    def prime_stride_ufsc_sieve(
        self,
        stream_1d: torch.Tensor,
        candidate_primes: List[int] = None
    ) -> Dict[str, Any]:
        """
        Prime-Stride UFSC Sieve (Unfavorable Semicircle `LOCK` 197-pixel Prime Unfolding):
        Folds a 1D temporal/byte stream across candidate prime widths p_k (always including
        197 and dynamic primes from get_prime_ladder) into 2D matrices [rows, p_k] and
        measures vertical inter-row spatial coherence vs. 1D lag-1 baseline.
        Distinguishes steganographic Outsider Art / Sovereign Voynich Signals from Ergodic Slop.
        """
        flat = stream_1d.flatten().float()
        if flat.numel() < 16:
            return {
                "is_ufsc_soliton": False,
                "optimal_prime_stride": 197,
                "coherence_spike_ratio": 1.0,
                "max_spatial_coherence": 0.0
            }

        # Tile if needed so prime widths up to 197 have at least 4 rows for 2D correlation
        if flat.numel() < 197 * 4:
            repeats = (197 * 4 // flat.numel()) + 1
            flat = flat.repeat(repeats)

        if candidate_primes is None:
            ladder = [int(p.item()) for p in get_prime_ladder(12)]
            candidate_primes = sorted(list(set(ladder + [17, 31, 61, 89, 127, 197])))

        # 1D baseline lag-1 autocorrelation
        f_centered = flat - flat.mean()
        denom_1d = float(torch.sum(f_centered ** 2).item()) + 1e-8
        baseline_1d = abs(float(torch.sum(f_centered[:-1] * f_centered[1:]).item()) / denom_1d)

        best_prime = 197
        max_coherence = 0.0
        prime_scores: Dict[int, float] = {}

        for p in candidate_primes:
            if p < 3 or flat.numel() < p * 2:
                continue
            rows = flat.numel() // p
            grid = flat[:rows * p].view(rows, p)
            g_centered = grid - grid.mean(dim=1, keepdim=True)
            row_a = g_centered[:-1, :]
            row_b = g_centered[1:, :]
            num = float(torch.sum(row_a * row_b).item())
            den = math.sqrt(float(torch.sum(row_a ** 2).item()) * float(torch.sum(row_b ** 2).item())) + 1e-8
            spatial_coh = abs(num / den)
            prime_scores[int(p)] = round(spatial_coh, 4)
            if spatial_coh > max_coherence:
                max_coherence = spatial_coh
                best_prime = int(p)

        spike_ratio = max_coherence / max(baseline_1d, 0.05)
        is_soliton = (max_coherence > 0.35) and (spike_ratio > 1.25)
        return {
            "is_ufsc_soliton": bool(is_soliton),
            "optimal_prime_stride": int(best_prime),
            "ufsc_197_coherence": prime_scores.get(197, 0.0),
            "max_spatial_coherence": round(max_coherence, 4),
            "coherence_spike_ratio": round(spike_ratio, 4),
            "prime_stride_scores": prime_scores
        }

    def classify_lychrel_196_soliton(self, seed: int = 196, steps: int = 35) -> Dict[str, Any]:
        """
        Evaluates the Lychrel 196 carry cascade against the prime-stride UFSC sieve at p = 197.
        Determines whether the unhalting carry propagation of 196 forms a lawful
        quasi-periodic soliton across its immediate prime neighbor (197) or true noise.
        """
        from src.core.lychrel_soliton import Lychrel196SolitonEngine
        engine = Lychrel196SolitonEngine()
        report = engine.evaluate_seed(seed=seed, max_steps=steps)
        
        # Build stream from the digit sequence of trajectory
        digit_stream = []
        curr = seed
        for _ in range(steps):
            rev = engine.reverser.reverse_integer(curr)
            curr += rev
            digit_stream.extend([int(c) for c in str(curr)])
            
        dynamic_primes = [int(p.item()) for p in get_prime_ladder(6)]
        sieve_res = self.prime_stride_ufsc_sieve(
            torch.tensor(digit_stream, dtype=torch.float32),
            candidate_primes=dynamic_primes
        )
        return {
            "seed": seed,
            "chiral_curvature": report.chiral_curvature,
            "is_lychrel_soliton": sieve_res.get("is_ufsc_soliton", False),
            "ufsc_197_coherence": sieve_res.get("ufsc_197_coherence", 0.0),
            "optimal_stride": sieve_res.get("optimal_prime_stride", 197),
            "voynich_token_issued": report.voynich_token_issued,
            "sieve_diagnostics": sieve_res
        }


    def ingest_bep_dht_metadata(
        self,
        info_hash: Union[str, bytes],
        metadata_payload: Optional[Union[bytes, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Decentralized P2P DHT Infohash & Metadata Ingestion (BEP 51, BEP 9, BEP 10, BEP 52).
        
        Extracts topological features, prime-stride Unfavorable Semicircle 197 unfolding,
        and CRT polynomial pressure signatures from rolling-cache BitTorrent swarm announcements
        without downloading payload files or relying on fragile ground infrastructure.

        Supports:
        - BEP 51: DHT Infohash Indexing / Scrape response
        - BEP 9: Extension for Peers to Send Metadata Files (ut_metadata)
        - BEP 10: Extension Protocol handshake
        - BEP 52: BitTorrent v2 hybrid SHA-256 infohash support
        """
        if isinstance(info_hash, str):
            clean_hash = info_hash.strip().lower()
            if clean_hash.startswith("urn:btih:"):
                clean_hash = clean_hash[9:]
            try:
                hash_bytes = bytes.fromhex(clean_hash)
            except ValueError:
                hash_bytes = clean_hash.encode("utf-8")
        else:
            hash_bytes = bytes(info_hash)

        # Distinguish v1 (20-byte SHA-1) from v2 (32-byte SHA-256)
        is_bep52_v2 = len(hash_bytes) == 32
        hash_type = "BEP_52_V2_SHA256" if is_bep52_v2 else "BEP_51_V1_SHA1"

        # Combine infohash bytes with metadata payload if present
        if metadata_payload is not None:
            if isinstance(metadata_payload, bytes):
                combined_bytes = hash_bytes + metadata_payload
            elif isinstance(metadata_payload, dict):
                dict_repr = str(sorted(metadata_payload.items())).encode("utf-8")
                combined_bytes = hash_bytes + dict_repr
            else:
                combined_bytes = hash_bytes + str(metadata_payload).encode("utf-8")
        else:
            combined_bytes = hash_bytes

        # Project combined bytes into 1D byte tensor
        byte_vals = [float(b) for b in combined_bytes]
        byte_tensor = torch.tensor(byte_vals, dtype=torch.float32)

        # Compute normalized byte frequency map [256]
        long_tensor = torch.tensor(list(combined_bytes), dtype=torch.long)
        byte_map = torch.bincount(long_tensor, minlength=256).float()
        total_b = byte_map.sum()
        if total_b > 0:
            byte_map = byte_map / total_b

        # 1. Unfavorable Semicircle 197-prime stride sieve
        ufsc_result = self.prime_stride_ufsc_sieve(byte_tensor)

        # 2. Spectral projection into target dimension via polynomial basis
        spec_tensor = self._compute_spectral_tensor(byte_map, Path(f"dht_{hash_bytes.hex()[:8]}.torrent"), ".torrent")

        # 3. Dynamic Coprime Pressure Signature (avoiding hardcoded primes)
        pressure_sig = self._compute_crt_pressure(byte_map)

        # 4. Defect Scout Anomalies
        defects = self._scout_defects(byte_map)

        # 5. Universal Honest Signature
        if harvest_honest_jitter:
            jitter = harvest_honest_jitter((1,), device='cpu', scaled=True).item()
        else:
            jitter = 0.0
        sig_hex = hashlib.sha256(f"{hash_bytes.hex()}_{jitter}".encode()).hexdigest()

        return {
            "hash_type": hash_type,
            "info_hash_hex": hash_bytes.hex(),
            "bep_standards": ["BEP_5", "BEP_9", "BEP_10", "BEP_51", "BEP_52"],
            "spectral_tensor": spec_tensor,
            "pressure_signature": pressure_sig,
            "defect_anomalies": defects,
            "ufsc_sieve": ufsc_result,
            "universal_signature": sig_hex,
            "honesty_jitter": jitter,
            "payload_byte_count": len(combined_bytes)
        }

if __name__ == "__main__":
    converter = UniversalTopologyConverter()
    print("Universal Topology Converter (Tensor Extraction via Gyroidic Primitives) Ready.")

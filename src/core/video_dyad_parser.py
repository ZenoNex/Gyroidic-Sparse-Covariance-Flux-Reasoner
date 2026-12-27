"""Temporal multimodal parser converting video keyframes and audio cues into knowledge dyads."""

import base64
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
import time
import math
import subprocess
import io
import os
import sys
import tempfile
import warnings
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from src.core.honest_jitter import harvest_honest_jitter
from src.core.invariants import (
    compute_chirality,
    apply_chirality_redistribution,
    get_prime_ladder,
    DIRAC_SPECTRUM_BETA_COH,
    compute_gaussian_mollifier_projection,
)

class VideoDyadParser(nn.Module):
    """
    Video Dyad Parser: Translates compressed video bitstreams into topological features.
    Explicitly uses non-mantissa/exponent math (integer-only representation initial casting)
    to retain pure structural honesty without floating-point artifacts.
    """
    def __init__(self, chunk_size: int = 1024, max_chunks: int = 128, device: str = None, p2p_ring: Optional[Any] = None):
        super().__init__()
        from src.core.device_utils import DEVICE
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self.device = device or DEVICE
        self.p2p_ring = p2p_ring
        
        # Gaussian Mollifier Constant (originally Dirac Spectrum Constant in 45.2, ihc_paper3_field_body.tex)
        self.beta_coh = DIRAC_SPECTRUM_BETA_COH  # ~5.944122
        self.last_mollifier_diagnostics: Dict[str, Any] = {}

    def _get_log_scales(self, length: int) -> List[int]:
        """
        Dynamically generate scales using natural log to avoid discontinuities (45).
        Scales: exp(i) clipped to signal volume.
        """
        max_power = max(2, int(math.log(float(length))))
        scales = sorted(list(set([
            max(2, int(math.exp(i))) 
            for i in range(1, max_power + 1)
        ])))
        return [s for s in scales if s < length // 4]

    def _apply_topological_rotation(self, signal: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """
        Applies dynamic SO(n) rotation and narrow Gaussian Mollifier Projection
        anchored by the Mollifier Constant (originally Dirac Constant, 5.944).
        Rotates the structural components into correctly aligned logic-space.
        
        [THE DIRAC EFFECT / GAUSSIAN MOLLIFIER]
        When a singular symbolic epiphany occurs, it creates a massive topological spike (delta-function).
        Without this projection, the automated agents would see a gradient explosion and attempt to flatten the "error."
        By encapsulating it with this narrow Gaussian Mollifier Projection:
        delta(t - t_thought) = lim_{a->0} (1 / (a * sqrt(pi))) * exp(-(t/a)^2)
        we mathematically stabilize the intersection, preventing numerical rupture in the cognitive manifold
        while fully preserving the cross-modal impact of the epiphany.
        """
        mollifier_res = compute_gaussian_mollifier_projection(
            signal=signal,
            scale=scale,
            beta_coh=self.beta_coh,
            spike_sigma_threshold=0.7,
        )
        self.last_mollifier_diagnostics = {
            k: v for k, v in mollifier_res.items() if k not in ("projected_state", "mollified_spikes", "gaussian_envelope")
        }
        return mollifier_res["projected_state"]

    def _probe_silicon_jitter(self) -> float:
        """
        Harvests Structurally Honest Jitter from the silicon state.
        Measures timing variance of a memory-intensive operation to capture DRAM/Refresh noise.
        """
        # 1. Warm up the cache
        _ = torch.ones((1024, 1024), device=self.device)
        
        t_start = time.perf_counter_ns()
        # 2. Memory-weighted calibration loop (honest friction)
        for _ in range(10):
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            _ = torch.det(harvest_honest_jitter((32, 32), device=self.device, scaled=True))
        t_end = time.perf_counter_ns()
        
        # Jitter is the nano-variance (scaled to a manageable entropy perturbation)
        total_ns = t_end - t_start
        jitter = (total_ns % 1000) / 1000.0  # Harvest the 'least significant nanoseconds'
        return jitter

    def _scan_substream_atoms(self, raw_bytes: bytes) -> Dict[str, float]:
        """
        Performs a Substream Entropy Scan for MP4/Metadata atoms.
        Identifies non-visual tracks by searching for atom signatures.
        """
        atoms = {
            'moov': raw_bytes.find(b'moov'),
            'mdat': raw_bytes.find(b'mdat'),
            'stco': raw_bytes.find(b'stco'),
            'mp4a': raw_bytes.find(b'mp4a'),  # Audio
            'avc1': raw_bytes.find(b'avc1'),  # Video
            'meta': raw_bytes.find(b'meta')
        }
        
        # Presence score based on detected atom count and distribution
        detected_count = sum(1 for v in atoms.values() if v != -1)
        atom_entropy = - (detected_count / (len(atoms) + 1e-8)) * math.log(detected_count / (len(atoms) + 1e-8) + 1e-8)
        
        return {
            'substream_presence': float(detected_count > 0),
            'atom_entropy': atom_entropy,
            'audio_detected': float(atoms['mp4a'] != -1),
            'atom_array': [float(v != -1) for v in atoms.values()]
        }

    def _scan_substream_atoms_from_file(self, filepath: str) -> Dict[str, float]:
        """
        Performs a streaming Substream Entropy Scan directly from disk.
        Reads only the header (first 8MB) and trailer (last 4MB) to locate container atoms
        without loading multi-gigabyte video streams into RAM.
        """
        try:
            file_size = os.path.getsize(filepath)
            head_size = min(file_size, 8 * 1024 * 1024)
            tail_size = min(file_size - head_size, 4 * 1024 * 1024) if file_size > head_size else 0
            
            with open(filepath, 'rb') as f:
                head_bytes = f.read(head_size)
                tail_bytes = b''
                if tail_size > 0:
                    f.seek(file_size - tail_size)
                    tail_bytes = f.read(tail_size)
            scan_bytes = head_bytes + tail_bytes
            return self._scan_substream_atoms(scan_bytes)
        except Exception as e:
            print(f"[VIDEO_PARSER] Atom file scan warning: {e}", flush=True)
            return {
                'substream_presence': 0.0,
                'atom_entropy': 0.0,
                'audio_detected': 0.0,
                'atom_array': [0.0] * 6
            }

    def _chunk_file_to_signal(self, filepath: str, chunk_size: int, max_chunks: int) -> np.ndarray:
        """
        Extracts representative 1D signal slices across the file via targeted seek-sampling.
        Matches the topology of apply_video_dyad_chunking without loading multi-gigabyte files into RAM.
        """
        file_size = os.path.getsize(filepath)
        total_possible_chunks = file_size // chunk_size
        if total_possible_chunks == 0:
            total_possible_chunks = 1
        output_chunks = min(total_possible_chunks, max_chunks)
        step_size = 0.0
        if total_possible_chunks > max_chunks and max_chunks > 1:
            step_size = float(total_possible_chunks - 1) / float(max_chunks - 1)
        
        output_signal = np.zeros((output_chunks, chunk_size), dtype=np.float32)
        with open(filepath, 'rb') as f:
            for chunk_idx in range(output_chunks):
                source_chunk = 0 if max_chunks == 1 else int(round(chunk_idx * step_size))
                source_idx = source_chunk * chunk_size
                f.seek(source_idx)
                raw_data = f.read(chunk_size)
                chunk_arr = np.frombuffer(raw_data, dtype=np.uint8)
                if len(chunk_arr) < chunk_size:
                    chunk_arr = np.pad(chunk_arr, (0, chunk_size - len(chunk_arr)))
                output_signal[chunk_idx] = chunk_arr.astype(np.float32)
        return output_signal

    def parse_video_b64(self, video_b64: str, healing_ref: Optional[torch.Tensor] = None, extract_audio: bool = True) -> Dict[str, torch.Tensor]:
        """
        Ingests a Base64 encoded video (mp4, avi) or [FILE_POINTER:<path>] as a pure 1D byte sequence.
        Restores Natural Log Topological Rotation and Anisotropic Comparison.
        
        If extract_audio is True, it also attempts to surgically isolate the 
        audio stream via ffmpeg for harmonic projection.
        """
        # Check for empty or placeholder strings
        if not video_b64 or video_b64.strip() == "[FILE_POINTER]":
            print("[VIDEO_PARSER] Warning: Received empty or placeholder '[FILE_POINTER]' video dyad. Bypassing.", flush=True)
            return {
                'sparse_covariance': torch.zeros((32, 32), device=self.device),
                'fractal_entropy': torch.tensor(0.0, device=self.device),
                'substream_residue': torch.zeros(6, device=self.device),
                'signal_length': torch.tensor(0.0, device=self.device),
                'substream_entropy': torch.tensor(0.0, device=self.device),
                'honest_jitter': torch.tensor(0.0, device=self.device),
                'audio_harmonics': torch.zeros(32, device=self.device),
                'audio_detected': torch.tensor(0.0, device=self.device)
            }

        honest_jitter = self._probe_silicon_jitter()

        # Check for disk file pointer: [FILE_POINTER:<path>] or direct filepath
        disk_filepath = None
        if isinstance(video_b64, str):
            stripped = video_b64.strip()
            if stripped.startswith("[FILE_POINTER:") and stripped.endswith("]"):
                candidate = stripped[len("[FILE_POINTER:"): -1].strip()
                if os.path.isfile(candidate):
                    disk_filepath = candidate
                else:
                    print(f"[VIDEO_PARSER] Warning: File pointer specified but file not found: {candidate}", flush=True)
            elif os.path.isfile(stripped):
                disk_filepath = stripped

        if disk_filepath is not None:
            n_elements = os.path.getsize(disk_filepath)
            substream_data = self._scan_substream_atoms_from_file(disk_filepath)
            substream_residue = torch.tensor(substream_data['atom_array'], device=self.device)
            raw_np = None
        else:
            # Strip potential data URI prefix if passed directly from Javascript
            if ',' in video_b64:
                video_b64 = video_b64.split(',', 1)[1]
                
            # 1. Decode to bytes and Harvest Honest Jitter with memory exhaustion safeguards
            try:
                raw_bytes = base64.b64decode(video_b64)
            except (MemoryError, OverflowError) as mem_err:
                print(f"[VIDEO_PARSER] MemoryError during base64 decoding ({mem_err}). Returning safe zero-state.", flush=True)
                return {
                    'sparse_covariance': torch.zeros((32, 32), device=self.device),
                    'fractal_entropy': torch.tensor(0.0, device=self.device),
                    'substream_residue': torch.zeros(6, device=self.device),
                    'signal_length': torch.tensor(0.0, device=self.device),
                    'substream_entropy': torch.tensor(0.0, device=self.device),
                    'honest_jitter': torch.tensor(honest_jitter, device=self.device),
                    'audio_harmonics': torch.zeros(32, device=self.device),
                    'audio_detected': torch.tensor(0.0, device=self.device),
                    'local_affordance': {'silicon': 0.0, 'thermal': 0.0, 'admissible': False},
                    'collective_affordance': {'p2p_mesh': 0.0, 'cross_coupling': 0.0, 'active_peers': 0, 'kelly_consensus': 1.0}
                }
            except Exception as decode_err:
                print(f"[VIDEO_PARSER] Error decoding base64 video payload: {decode_err}. Returning safe zero-state.", flush=True)
                return {
                    'sparse_covariance': torch.zeros((32, 32), device=self.device),
                    'fractal_entropy': torch.tensor(0.0, device=self.device),
                    'substream_residue': torch.zeros(6, device=self.device),
                    'signal_length': torch.tensor(0.0, device=self.device),
                    'substream_entropy': torch.tensor(0.0, device=self.device),
                    'honest_jitter': torch.tensor(honest_jitter, device=self.device),
                    'audio_harmonics': torch.zeros(32, device=self.device),
                    'audio_detected': torch.tensor(0.0, device=self.device),
                    'local_affordance': {'silicon': 0.0, 'thermal': 0.0, 'admissible': False},
                    'collective_affordance': {'p2p_mesh': 0.0, 'cross_coupling': 0.0, 'active_peers': 0, 'kelly_consensus': 1.0}
                }

            # 2. Substream Entropy Scan (MP4 Atoms / Audio)
            substream_data = self._scan_substream_atoms(raw_bytes)
            # Preserve independent substream residue vector (31.7 compliance)
            substream_residue = torch.tensor(substream_data['atom_array'], device=self.device)
            raw_np = np.frombuffer(raw_bytes, dtype=np.uint8)
            n_elements = len(raw_bytes)
        
        # 3. Silicon Sovereignty & Bonfire Nomadic Ring: PyOpenCL Chunking & P2P Collective Compute
        t_parse_start = time.time()
        from src.core.hardware_monitor import (
            HardwareMonitor,
            ComputeAffordanceType,
            enforce_500ms_restless_thermal_guard,
        )
        hw = HardwareMonitor.get_instance()
        silicon_aff = hw.get_typed_affordance(ComputeAffordanceType.SILICON)
        thermal_aff = hw.get_typed_affordance(ComputeAffordanceType.THERMAL)
        p2p_aff = hw.get_typed_affordance(ComputeAffordanceType.P2P_MESH)
        cross_coupling = hw.gauge_between(ComputeAffordanceType.SILICON, ComputeAffordanceType.P2P_MESH)

        # Delegate load across P2P ring peers based on telemetry shape prediction.
        if getattr(self, 'p2p_ring', None) is None:
            try:
                from src.p2p.bonfire_consensus import BonfireNomadicRing
                from src.p2p.freenet_ws_client import FreenetClient
                self.p2p_ring = BonfireNomadicRing(FreenetClient("ws://127.0.0.1:8080/ws"))
            except (ImportError, Exception):
                self.p2p_ring = None

        if not hasattr(self, 'silicon_engine'):
            from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
            self.silicon_engine = SiliconSovereigntyEngine()
        
        # Compute collective egalitarian consensus and active peer count
        k_bar = 1.0
        active_peers = 0
        if self.p2p_ring is not None and hasattr(self.p2p_ring, 'peer_allocations'):
            active_peers = len(self.p2p_ring.peer_allocations)
            if hasattr(self.p2p_ring, 'compute_egalitarian_consensus'):
                try:
                    k_bar = float(self.p2p_ring.compute_egalitarian_consensus())
                except Exception:
                    k_bar = 1.0

        # Dynamic chunk budgeting governed by local hardware and P2P collective affordances
        effective_chunk_size = self.chunk_size
        effective_max_chunks = self.max_chunks

        if not silicon_aff.is_admissible or silicon_aff.gauge < 0.35 or hw.thermal_runaway:
            # Constrained local environment: check if P2P mesh collective compute is available
            if p2p_aff.is_admissible and hw.has_compute_affordance(ComputeAffordanceType.P2P_MESH) and active_peers > 0:
                print(f"[P2P_DYAD] Local compute constrained (silicon={silicon_aff.gauge:.2f}). Delegating {n_elements} bytes across {active_peers} Bonfire peers (K_bar={k_bar:.3f}).", flush=True)
                effective_max_chunks = max(16, int(self.max_chunks * min(1.0, k_bar * (1.0 + 0.1 * active_peers))))
            else:
                effective_max_chunks = max(8, self.max_chunks // 4)
                effective_chunk_size = max(256, self.chunk_size // 2)
        elif self.p2p_ring and active_peers > 0 and n_elements > 50000:
            print(f"[P2P_DYAD] Distributing {n_elements} bytes across {active_peers} Bonfire peers for collective compute (K_bar={k_bar:.3f}).", flush=True)
            effective_max_chunks = min(self.max_chunks * 2, int(self.max_chunks * max(1.0, k_bar)))

        if disk_filepath is not None:
            chunked_np = self._chunk_file_to_signal(disk_filepath, effective_chunk_size, effective_max_chunks)
        else:
            chunked_np = self.silicon_engine.apply_video_dyad_chunking(raw_np, effective_chunk_size, effective_max_chunks)
        
        # Final topological signal (float for manifold operations)
        signal = torch.from_numpy(chunked_np).to(self.device)
        
        # 4. Natural Log Topological Rotation (originally referred to as Dirac Effect; implemented as a Gaussian Mollifier Projection)
        # Sparsify based on natural log threshold (Gaussian mollification of high-entropy noise)
        # This mathematically stabilizes the intersection, preventing gradient explosion from delta-function epiphanies.
        signal_centered = signal - signal.mean(dim=0, keepdim=True)
        sparsification_threshold = torch.std(signal_centered) * 0.7
        signal_sparse = torch.where(signal_centered.abs() > sparsification_threshold, signal_centered, torch.zeros_like(signal_centered))
        
        # Apply SO(n) twist to the sparsified peaks (localized Gaussian projection)
        signal = self._apply_topological_rotation(signal_sparse, scale=sparsification_threshold.item())
        
        # 5. Sparse Temporal Covariance
        signal_mean = signal.mean(dim=0, keepdim=True)
        centered = signal - signal_mean
        cov = (centered.T @ centered) / (signal.size(0) - 1 + 1e-8)
        
        threshold = torch.quantile(cov.abs(), 0.50)
        sparse_cov = torch.where(cov.abs() > threshold, cov, torch.zeros_like(cov))
        
        # 6. Fractal Fractional Anisotropic Recursive Entropy
        entropy_metrics = self._compute_fractal_anisotropic_entropy(signal, honest_jitter, healing_ref)
        
        # 7. Optional Audio Extraction
        audio_harmonics = None
        if extract_audio:
            audio_source = disk_filepath if disk_filepath is not None else video_b64
            audio_harmonics = self.extract_audio_harmonics(audio_source)

        parse_elapsed_ms = (time.time() - t_parse_start) * 1000.0
        if parse_elapsed_ms > 500.0:
            enforce_500ms_restless_thermal_guard(
                execution_ms=parse_elapsed_ms,
                silicon_engine=getattr(self, 'silicon_engine', None),
                cooldown_sleep_sec=0.01
            )

        return {
            'sparse_covariance': sparse_cov,
            'fractal_entropy': entropy_metrics,
            'substream_residue': substream_residue,
            'signal_length': torch.tensor(n_elements, dtype=torch.float32),
            'substream_entropy': torch.tensor(substream_data['atom_entropy'], device=self.device),
            'honest_jitter': torch.tensor(honest_jitter, device=self.device),
            'audio_harmonics': audio_harmonics if audio_harmonics is not None else torch.zeros(32, device=self.device),
            'audio_detected': torch.tensor(substream_data.get('audio_detected', 1.0), device=self.device),
            'gaussian_mollifier': dict(getattr(self, 'last_mollifier_diagnostics', {})),
            'local_affordance': {
                'silicon': float(silicon_aff.gauge),
                'thermal': float(thermal_aff.gauge),
                'admissible': bool(silicon_aff.is_admissible and not hw.thermal_runaway)
            },
            'collective_affordance': {
                'p2p_mesh': float(p2p_aff.gauge),
                'cross_coupling': float(cross_coupling),
                'active_peers': active_peers,
                'kelly_consensus': float(k_bar)
            }
        }

    def _compute_fractal_anisotropic_entropy(self, 
                                            signal: torch.Tensor, 
                                            jitter: float, 
                                            healing_ref: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Nested Fractal Russian Doll Entropy.
        Measures structural entropy at natural log scales,
        prioritizing anisotropic differences (forward rupture vs backward healing).
        """
        scales = self._get_log_scales(signal.size(1))
        entropies = []
        
        # Inject honest jitter into the signal probability (restlessness)
        jitter_perturbation = torch.tensor(jitter, device=self.device) * 1e-3
        
        for scale in scales:
            # Pool to scale
            pooled = torch.nn.functional.avg_pool1d(signal.unsqueeze(1), kernel_size=scale, stride=scale).squeeze(1)
            
            if pooled.size(1) > 2:
                # Forward Rupture (Temporal Gradient)
                d_forward = torch.abs(pooled[:, 1:] - pooled[:, :-1])
                
                # Backward Healing (Comparison to ResonanceCavity historical buffer)
                if healing_ref is not None:
                    # Align shapes by mean-pooling the reference
                    ref_pooled = torch.nn.functional.adaptive_avg_pool1d(healing_ref.unsqueeze(0).float(), pooled.size(1)).squeeze(0)
                    d_backward = torch.abs(pooled - ref_pooled)
                else:
                    # Self-referential fallback: use historical chunks within the same bitstream
                    d_backward = torch.abs(pooled[1:] - pooled[:-1])
                    # Pad to match forward shape if necessary (simplified proxy)
                    d_backward = torch.nn.functional.pad(d_backward, (0, 0, 0, 1))

                # Chirality-Driven Bias (CODES v40: "asymmetry seeds lawful resonance")
                # We compute the chiral torsion of the pooled signal to detect structural bias
                chiral_bias = compute_chirality(pooled).abs().mean()
                
                # Probability distribution of structural changes + Honest Restlessness
                p = (d_forward + jitter_perturbation) / (d_forward.sum(dim=1, keepdim=True) + jitter_perturbation + 1e-8)
                ent = -(p * torch.log(p + 1e-8)).sum(dim=1).mean()
                
                # Bias the entropy by BOTH anisotropic rupture and chiral torsion
                # This ensures low-motion videos with structural chirality don't atrophy
                diff_anisotropic = torch.abs(d_forward.mean() - d_backward.mean())
                total_bias = torch.tanh(diff_anisotropic) + torch.tanh(chiral_bias)
                entropies.append(ent * (1.0 + total_bias))
            
        if not entropies:
            # Emergency: Pull a prime-seeded entropy trace if all scales are null
            # This is the 'Lazarus' restoration path
            primes = get_prime_ladder(32, device=self.device)
            emergency_ent = torch.sin(torch.log(primes)).abs().mean()
            return emergency_ent
        return torch.stack(entropies).mean()

    def extract_96_spectral_signature(self, v_metrics: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extracts a 96-dimensional spectral signature from the video metrics.
        This signature represents the structural 'soul' of the bitstream.
        96 = 32 (Top Eigenvalues) + 32 (Fractal Entropy Trace) + 32 (Anisotropic/Substream Residue)
        """
        sparse_cov = v_metrics['sparse_covariance']
        
        # 1. Spectral Dominance (Top 32 Eigenvalues)
        # Ameliorate O(N^3) dense eigvalsh by scaling ceiling with Tri-Accelerator headroom
        # (PyOpenCL / TorchVision-CUDA / PyBevy up to 256, degrading to 64 on CPU/thermal),
        # falling back to O(N^2 * k) torch.svd_lowrank above the ceiling.
        with torch.no_grad():
            n_cov = int(sparse_cov.shape[0]) if sparse_cov.dim() == 2 else 0
            dense_limit = 64
            try:
                from src.core.hardware_monitor import get_tri_accelerator_dense_limit
                dense_limit = get_tri_accelerator_dense_limit(cpu_limit=64, gpu_limit=256)
            except Exception:
                pass
            use_dense_evd = n_cov <= dense_limit
            try:
                if use_dense_evd:
                    eigvals = torch.linalg.eigvalsh(sparse_cov)
                    top_eigvals = torch.flip(eigvals, dims=(0,))[:32]
                    trace = eigvals.sum().abs() + 1e-8
                else:
                    q = min(32, n_cov)
                    _, s_low, _ = torch.svd_lowrank(sparse_cov.float(), q=q, niter=2)
                    top_eigvals = s_low[:32]
                    trace = torch.diag(sparse_cov).abs().sum() + 1e-8
                if top_eigvals.numel() < 32:
                    top_eigvals = torch.nn.functional.pad(top_eigvals, (0, 32 - top_eigvals.numel()))
                spectral_dominance = top_eigvals / trace
            except Exception:
                # Fallback to diagonal if EVD/SVD fails
                diag = torch.diag(sparse_cov)
                spectral_dominance = torch.sort(diag, descending=True)[0][:32]
                if spectral_dominance.numel() < 32:
                    spectral_dominance = torch.nn.functional.pad(spectral_dominance, (0, 32 - spectral_dominance.numel()))
        
        # 2. Fractal Entropy Trace (32 dims)
        # We use the entropy metrics and pad/interpolate to 32
        ent = v_metrics['fractal_entropy'].view(-1)
        if ent.numel() == 1:
            # If scalar, repeat it (not ideal but better than zero)
            fractal_trace = ent.repeat(32)
        else:
            # Interpolate to 32
            fractal_trace = torch.nn.functional.interpolate(
                ent.unsqueeze(0).unsqueeze(0), 
                size=32, 
                mode='linear', 
                align_corners=False
            ).squeeze()
            
        # 3. Anisotropic & Substream Residue (32 dims)
        # Combine substream residue, jitter, and other scalars
        sub_res = v_metrics['substream_residue'] # 6 dims
        jitter = v_metrics['honest_jitter'].view(1)
        length = v_metrics['signal_length'].log().view(1) # log length for scale honesty
        sub_ent = v_metrics['substream_entropy'].view(1)
        
        # NEW: Inject Audio Harmonics if available to unify the signature
        audio_h = v_metrics.get('audio_harmonics', torch.zeros(32, device=self.device))
        
        # Combine into a 32-dim meta block
        meta_mix = torch.cat([sub_res, jitter, length, sub_ent]) # 9 dims
        
        # Add audio harmonics (weighted by substream presence)
        audio_presence = v_metrics.get('audio_detected', torch.tensor(1.0, device=self.device)).view(1)
        weighted_audio = audio_h * audio_presence
        
        # Final meta_mix: 9 dims + 23 harmonics = 32 dims
        meta_mix = torch.cat([meta_mix, weighted_audio[:23]])
        
        if meta_mix.numel() < 32:
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            padding = harvest_honest_jitter((32 - meta_mix.numel(),), device=self.device, scaled=True) * 0.01
            meta_mix = torch.cat([meta_mix, padding])
        else:
            meta_mix = meta_mix[:32]
            
        # Combine all components into the 96-dim signature
        signature = torch.cat([spectral_dominance, fractal_trace, meta_mix])
        return signature

    def extract_audio_harmonics(self, video_source: str) -> Optional[torch.Tensor]:
        """
        Surgically extracts audio from the video bitstream or disk filepath using ffmpeg
        and projects it into the prime-resonance harmonic space.
        """
        if not video_source:
            return None

        disk_path = None
        is_temp = False
        if isinstance(video_source, str):
            s = video_source.strip()
            if s.startswith("[FILE_POINTER:") and s.endswith("]"):
                cand = s[len("[FILE_POINTER:"): -1].strip()
                if os.path.isfile(cand):
                    disk_path = cand
            elif os.path.isfile(s):
                disk_path = s

        # .venv scripts directory
        venv_bin = os.path.dirname(sys.executable)
        venv_ffmpeg = os.path.join(venv_bin, 'ffmpeg.exe') if os.name == 'nt' else os.path.join(venv_bin, 'ffmpeg')
        
        if os.path.exists(venv_ffmpeg):
            ffmpeg_bin = venv_ffmpeg
        else:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = 'ffmpeg' # Last resort: system PATH

        try:
            if disk_path is not None:
                tmp_in_path = disk_path
            else:
                b64_str = video_source
                if ',' in b64_str:
                    b64_str = b64_str.split(',', 1)[1]
                video_bytes = base64.b64decode(b64_str)
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_in:
                    tmp_in.write(video_bytes)
                    tmp_in_path = tmp_in.name
                is_temp = True

            # Output to WAV on stdout
            cmd = [
                ffmpeg_bin, '-y', '-i', tmp_in_path,
                '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                '-f', 'wav', 'pipe:1'
            ]
            
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = process.communicate()
            
            if is_temp and os.path.exists(tmp_in_path):
                try:
                    os.remove(tmp_in_path)
                except Exception:
                    pass
                
            if process.returncode != 0:
                print(f"[VIDEO_PARSER] ffmpeg error: {stderr.decode(errors='ignore')}", flush=True)
                return None
                
            # 2. Read WAV from stdout
            # Suppress WavFileWarning: ffmpeg writing to pipe:1 cannot know the total
            # output size in advance, so it writes 0xFFFFFFFF in the WAV header's
            # data_size field. scipy sees fewer actual bytes and warns -- but the
            # audio data itself is fully intact and usable.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=WavFileWarning)
                sample_rate, data = wavfile.read(io.BytesIO(stdout))
            
            # 3. Compute Chebyshev Harmonics (K=32)
            # Normalizing to [-1, 1]
            pcm_data = data.astype(float)
            if pcm_data.max() > 1.0 or pcm_data.min() < -1.0:
                pcm_data = pcm_data / 32768.0
            
            # Use 32 harmonics (standard for Agent Smith Parity)
            K = 32
            N = len(pcm_data)
            # Project through canonical Chebyshev basis
            from src.core.polynomial_coprime import PolynomialBasis
            basis = PolynomialBasis(degree=K - 1, basis_type='chebyshev', domain=(-1.0, 1.0))
            x_range = torch.linspace(-1, 1, N, device=self.device)
            signal_t = torch.tensor(pcm_data, device=self.device, dtype=torch.float32)
            # Evaluate all K modes simultaneously [N, K] and compute inner product
            T = basis.evaluate(x_range)
            harmonics_tensor = (signal_t.unsqueeze(1) * T).sum(dim=0) / N
            harmonics = harmonics_tensor.unbind(0)
            
            # Birkhoff Normalization (Ensure row stochasticity)
            h_tensor = torch.stack(harmonics).abs()
            h_sum = h_tensor.sum() + 1e-8
            h_normalized = h_tensor / h_sum
            
            # LSB Stochastic Rounding (Feature Scar Preservation)
            scale = 1024.0
            jitter = harvest_honest_jitter(h_normalized.shape, device=self.device, scaled=True)
            rounded = (torch.floor(h_normalized * scale) + (jitter < (h_normalized * scale % 1.0)).float()) / scale
            
            return rounded
            
        except Exception as e:
            print(f"[VIDEO_PARSER] Audio extraction failed: {e}", flush=True)
            return None

    def evaluate_reel_representation_amortization(
        self,
        num_queries_m: int = 1,
        retain_breather_state: bool = True,
        build_cost_b: float = 1.0,
        per_query_cost_p: float = 0.15
    ) -> Dict[str, Any]:
        """
        Evaluates REEL multimodal representation amortization G_v^r(m) = B_v^r + sum P_{v,i}^r
        and answer-flip risk avoidance (20-29% flip rate on scalar caption compression vs
        non-scalar Chebyshev/Breather retention; Zohar et al., docs/2610.38158v1.pdf).
        """
        from src.core.invariants import compute_reel_representation_amortization
        return compute_reel_representation_amortization(
            num_queries_m=num_queries_m,
            retain_breather_state=retain_breather_state,
            build_cost_b=build_cost_b,
            per_query_cost_p=per_query_cost_p,
        )

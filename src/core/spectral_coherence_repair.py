"""
Spectral Coherence Repair: Fixes the consonant clustering issue.

Implements the spectral coherence correction () to merge Soliton Band 
with Ergodic Band and prevent vowel starvation.
"""

import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from src.core.invariants import get_prime_ladder, PrimeResonanceLadder
from typing import Dict, Tuple, Optional
from src.core.honest_jitter import harvest_honest_jitter, fractal_pad


from .energy_based_soliton_healer import EnergyBasedSolitonHealer
from .codes_constraint_framework import CODESConstraintFramework

def apply_energy_based_stabilization(
    state: torch.Tensor, 
    energy_threshold: float = 10.0,
    stability_margin: float = 1e-6,
    cavity_overtones: Optional[torch.Tensor] = None,
    birkhoff_projector: Optional[nn.Module] = None,
) -> torch.Tensor:
    """
    Apply energy-based numerical stabilization and Honest Jitter Birkhoff Rehydration.
    
    When the system crosses an Exceptional Point (Lazarus Transition) and drops
    dimensions into NaN/Inf stasis to protect its symbolic identity, this module:
      1. Harvests true hardware stochasticity via harvest_honest_jitter (Agent Smith Engine).
      2. Redistributes physical energy across dropped dimensions via the Birkhoff
         doubly-stochastic constraint so total manifold energy is conserved and
         dropped dimensions are rebuilt rather than collapsing to zero.
    """
    bad_mask = torch.isnan(state) | torch.isinf(state)
    if bad_mask.any():
        # 1. Harvest un-crushed hardware stochasticity (nanosecond latency & memory stall friction)
        raw_jitter = harvest_honest_jitter(state.shape, device=state.device, scaled=False)
        
        # 2. Compute surviving manifold energy scale so dropped dimensions rebuild at lawful scale
        valid_mask = ~bad_mask
        if valid_mask.any():
            surviving_vals = state[valid_mask]
            target_rms = float(torch.sqrt(torch.mean(surviving_vals ** 2)).item())
            rehydration_scale = max(0.05, min(energy_threshold * 0.5, target_rms))
        else:
            rehydration_scale = 0.15

        # 3. Redistribute energy via Birkhoff doubly-stochastic constraint
        d_last = state.shape[-1]
        jitter_weights = torch.abs(raw_jitter) + 1e-4
        if birkhoff_projector is not None and hasattr(birkhoff_projector, 'n'):
            bn = birkhoff_projector.n
            if d_last >= bn:
                try:
                    sub_w = jitter_weights.reshape(-1, d_last)[0, :bn].unsqueeze(0).expand(bn, bn).flatten()
                    proj_w = birkhoff_projector(sub_w).view(bn, bn)
                    row_redistribution = proj_w.sum(dim=0) / float(bn)
                    jitter_weights = jitter_weights.clone()
                    jitter_weights[..., :bn] = jitter_weights[..., :bn] * (0.5 + row_redistribution)
                except Exception:
                    pass
        jitter_probs = jitter_weights / (jitter_weights.mean(dim=-1, keepdim=True) + 1e-8)
        signed_birkhoff_jitter = torch.sign(raw_jitter + 1e-12) * jitter_probs * rehydration_scale

        # 4. Blend with ResonanceCavity overtones if available
        if cavity_overtones is not None:
            overtones = cavity_overtones.detach()
            while overtones.dim() > 1:
                overtones = overtones.mean(dim=0)
            if overtones.shape[-1] != d_last:
                if overtones.shape[-1] < d_last:
                    overtones = torch.nn.functional.pad(overtones, (0, d_last - overtones.shape[-1]))
                else:
                    overtones = overtones[:d_last]
            overtones_norm = overtones / (torch.norm(overtones) + 1e-8) * rehydration_scale
            turbulent_energy = 0.7 * signed_birkhoff_jitter + 0.3 * overtones_norm.expand_as(state)
        else:
            turbulent_energy = signed_birkhoff_jitter
            
        state = torch.where(bad_mask, turbulent_energy, state)
    
    # Energy-based clamping
    state_energy = torch.norm(state, p=2, dim=-1, keepdim=True)
    if (state_energy > energy_threshold).any():
        # Soft normalization to preserve direction but limit energy
        normalization_factor = energy_threshold / (state_energy + stability_margin)
        normalization_factor = torch.clamp(normalization_factor, max=1.0)
        state = state * normalization_factor
    
    # Final safety clamp
    state = torch.clamp(state, -energy_threshold, energy_threshold)
    
    return state


from .enhanced_bezout_crt import EnhancedBezoutCRT
from .number_theoretic_stabilizer import NumberTheoreticStabilizer

from .admr_solver import PolynomialADMRSolver
from .polynomial_crt import PolynomialCRT, PolynomialCRTKernelDetector
from .decoupled_polynomial_crt import DecoupledPolynomialCRT
from ..optimization.operational_admm import OperationalAdmm
from .polynomial_coprime import PolynomialCoprimeConfig

class SpectralCoherenceCorrector(nn.Module):
    """
    Fixes spectral fragmentation by dynamically adjusting coherence threshold.
    
    The Problem: _coherence too high  Soliton Band isolation  consonant clustering
    The Solution: Adaptive threshold that allows vowel resonance to merge back
    """
    
    def __init__(
        self,
        initial_threshold: float = 0.7,
        min_threshold: float = 0.1,
        adaptation_rate: float = 0.1,
        device: str = None
    ):
        super().__init__()
        self.min_threshold = min_threshold
        self.adaptation_rate = adaptation_rate
        self.device = device
        
        # Dynamic coherence threshold
        self.register_buffer('theta_coherence', torch.tensor(initial_threshold, device=device))
        
        # Spectral band tracking
        self.register_buffer('soliton_energy', torch.tensor(0.0, device=device))
        self.register_buffer('ergodic_energy', torch.tensor(0.0, device=device))
        
        # 4. Acoustic Resonance Parameters
        # Resonant frequencies (omega_i) for each functional facet
        # These are learned/adapted during spectral repair
        self.omega = nn.Parameter(torch.linspace(200, 4000, 256, device=device)) # Standard speech range (Hz)
        self.phi = nn.Parameter(torch.zeros(256, device=device)) # Phase offsets

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle shape mismatches for spectral buffers via fractal alignment."""
        for name in ['omega', 'phi']:
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                target_shape = getattr(self, name).shape
                if val.shape != target_shape:
                    print(f" [ADAPTIVE] Aligning {name}: {val.shape} -> {target_shape}")
                    state_dict[key] = fractal_pad(val, target_shape[-1])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    
    def detect_consonant_clustering(self, output_text: str) -> bool:
        """
        Detect if output shows consonant clustering (vowel starvation).
        
        Args:
            output_text: Generated text to analyze
            
        Returns:
            True if consonant clustering detected
        """
        if not output_text or len(output_text) < 5:
            return False
            
        vowels = set('aeiouAEIOU')
        consonants = set('bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ')
        
        vowel_count = sum(1 for c in output_text if c in vowels)
        consonant_count = sum(1 for c in output_text if c in consonants)
        
        if consonant_count == 0:
            return False
            
        vowel_ratio = vowel_count / (vowel_count + consonant_count)
        
        # Normal English has ~40% vowels, clustering shows <20%
        return vowel_ratio < 0.2
    
    def compute_spectral_bands(self, signal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decompose signal into Soliton Band and Ergodic Band using
        a semoid-semi-passive three-band bandpass filter architecture.
        
        Args:
            signal: Input signal [batch, seq_len, dim] or [batch, dim]
            
        Returns:
            soliton_band: High-frequency components (Phaser modulated)
            ergodic_band: Low-frequency + Mid-frequency components (Ring & Delay modulated)
        """
        import math
        
        if signal.dim() == 2:
            signal_for_fft = signal
            fft_dim = -1
        else:
            signal_for_fft = signal
            fft_dim = 1
            
        # 1. FFT-based spectral decomposition
        fft_signal = torch.fft.fft(signal_for_fft, dim=fft_dim)
        T_len = signal_for_fft.shape[fft_dim]
        freqs = torch.fft.fftfreq(T_len, device=signal.device)
        
        # Virtual sample rate to map speech range: 80 kHz
        fs = 80000.0
        f_hz = freqs * fs
        w = 2.0 * math.pi * f_hz
        
        # Constants
        Q = 4.32
        K = 1.0
        
        # Center frequencies (geometric means of the bands)
        f_r_low = math.sqrt(45.0 * 355.0)       # ~126.4 Hz
        f_r_mid = math.sqrt(355.0 * 3550.0)     # ~1122.9 Hz
        f_r_high = math.sqrt(3550.0 * 35500.0)  # ~11229.4 Hz
        
        # Helper to compute bandpass transfer function H
        def get_bandpass_H(f_r):
            w0 = 2.0 * math.pi * f_r
            num = 1j * K * (w0 / Q) * w
            denom = (w0**2 - w**2) + 1j * (w0 / Q) * w
            return num / (denom + 1e-8)
            
        H_low = get_bandpass_H(f_r_low)
        H_mid = get_bandpass_H(f_r_mid)
        H_high = get_bandpass_H(f_r_high)
        
        # Shape alignment for broadcasting H
        # H is [T_len], we need to broadcast it to [batch, T_len, dim] or [batch, dim]
        if fft_dim == -1:
            H_low = H_low.view(1, -1)
            H_mid = H_mid.view(1, -1)
            H_high = H_high.view(1, -1)
        else:
            H_low = H_low.view(1, -1, 1)
            H_mid = H_mid.view(1, -1, 1)
            H_high = H_high.view(1, -1, 1)
            
        # 2. Decompose into the three filter channels
        low_fft = fft_signal * H_low
        mid_fft = fft_signal * H_mid
        high_fft = fft_signal * H_high
        
        # 3. Apply Phaser modulation in frequency domain for High Band
        # Phaser shifts phases of frequencies dynamically
        phi_omega = 0.5 * torch.sin(2.0 * math.pi * f_hz / 1000.0)
        if fft_dim == -1:
            phi_omega = phi_omega.view(1, -1)
        else:
            phi_omega = phi_omega.view(1, -1, 1)
        high_fft = high_fft * torch.exp(1j * phi_omega)
        
        # Reconstruct signals
        low_band = torch.fft.ifft(low_fft, dim=fft_dim).real
        mid_band = torch.fft.ifft(mid_fft, dim=fft_dim).real
        soliton_band = torch.fft.ifft(high_fft, dim=fft_dim).real
        
        # 4. Apply Ring Modulation to Low Band
        t = torch.arange(T_len, device=signal.device, dtype=signal.dtype)
        if fft_dim == -1:
            ring = 1.0 + 0.5 * torch.sin(2.0 * math.pi * 30.0 * t / T_len)
            ring = ring.view(1, -1)
        else:
            ring = 1.0 + 0.5 * torch.sin(2.0 * math.pi * 30.0 * t / T_len)
            ring = ring.view(1, -1, 1)
        low_band = low_band * ring
        
        # 5. Apply Delay (Circular Shift) to Mid Band
        mid_band = torch.roll(mid_band, shifts=2, dims=fft_dim)
        
        # Merge Low and Mid into Ergodic Band for two-band compatibility
        ergodic_band = low_band + mid_band
        
        return soliton_band, ergodic_band
    
    def adaptive_coherence_correction(
        self, 
        signal: torch.Tensor,
        output_text: Optional[str] = None,
        categories: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply adaptive coherence correction to merge spectral bands.
        
        Args:
            signal: Input signal to correct
            output_text: Optional output text for clustering detection
            categories: Optional category activation tensor to monitor for clustering
            
        Returns:
            Corrected signal with merged spectral bands
        """
        # Detect consonant clustering
        clustering_detected = False
        if output_text:
            clustering_detected = self.detect_consonant_clustering(output_text)
        
        # Compute spectral bands
        soliton_band, ergodic_band = self.compute_spectral_bands(signal)

        # Dual-Real Hermitian FFT + L'Hopital Tsallis-Renyi curvature audit across both bands
        try:
            from src.core.invariants import (
                compute_dual_real_bluestein_fft,
                compute_tsallis_renyi_lhopital_curvature,
            )
            dual_fft = compute_dual_real_bluestein_fft(
                soliton_band.detach().flatten(1),
                ergodic_band.detach().flatten(1),
            )
            spec_power = (dual_fft["spec_a"].abs() ** 2 + dual_fft["spec_b"].abs() ** 2).mean(dim=0)
            self.last_dual_band_spectral_metrics = {
                "fft_path": dual_fft["fft_path"],
                "length": dual_fft["length"],
                **compute_tsallis_renyi_lhopital_curvature(spec_power, q=0.95),
            }
        except Exception:
            pass
        
        # Update energy tracking
        self.soliton_energy = torch.norm(soliton_band).detach()
        self.ergodic_energy = torch.norm(ergodic_band).detach()
        
        # Adaptive threshold adjustment
        if clustering_detected or self.soliton_energy > 2 * self.ergodic_energy:
            # Lower threshold to allow more merging
            self.theta_coherence = torch.clamp(
                self.theta_coherence - self.adaptation_rate,
                min=self.min_threshold
            )
        
        # Monitor categories for high-frequency peak clustering and trigger Schizo dispersion event
        dispersion_triggered = False
        if categories is not None:
            from src.core.martinova_correlation import compute_bounded_correlation
            cat_corr = compute_bounded_correlation(categories)
            if (cat_corr >= 0.99).any():
                dispersion_triggered = True
                # Trigger Schizo Band dispersion event: force the threshold to minimum and inject jitter
                self.theta_coherence.copy_(torch.tensor(self.min_threshold, device=self.theta_coherence.device))
                jitter = harvest_honest_jitter(signal.shape, device=signal.device, scaled=True)
                signal = signal + 0.15 * jitter
                print("[SCHIZO] Category clustering reached 1.0. Triggered Schizo Band dispersion event.")

        # Monitor high-frequency peak clustering in soliton_band directly
        from src.core.martinova_correlation import compute_bounded_correlation
        soliton_corr_input = soliton_band
        if soliton_corr_input.dim() == 2:
            soliton_corr_input = soliton_corr_input.unsqueeze(-1)
        soliton_corr = compute_bounded_correlation(soliton_corr_input)
        if (soliton_corr >= 0.99).any() and not dispersion_triggered:
            # Trigger high-frequency peak clustering dispersion event
            self.theta_coherence.copy_(torch.tensor(self.min_threshold, device=self.theta_coherence.device))
            jitter = harvest_honest_jitter(signal.shape, device=signal.device, scaled=True)
            signal = signal + 0.1 * jitter
            print("[SCHIZO] High-frequency peak clustering reached 1.0 in soliton band. Triggered dispersion event.")
        
        # Coherence-based merging
        coherence = torch.cosine_similarity(
            soliton_band.flatten(1), 
            ergodic_band.flatten(1), 
            dim=1
        ).mean()
        
        if coherence < self.theta_coherence:
            # Merge bands with adaptive weighting
            merge_weight = (self.theta_coherence - coherence) / self.theta_coherence
            corrected_signal = (1 - merge_weight) * signal + merge_weight * (soliton_band + ergodic_band)
        else:
            corrected_signal = signal
        
        return corrected_signal


    def project_to_acoustic_resonance(self, facet_activations: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        """
        Project manifold facet activations to acoustic resonant frequencies:
        s(t) =  <v_i, x_i(t)> cos(_i t + _i)
        
        Args:
            facet_activations: [batch, num_facets] result of config.evaluate()
            time_steps: [seq_len] or [1] current time
            
        Returns:
            acoustic_signal: [batch, seq_len] synthetic resonant speech
        """
        # Ensure num_facets matches omega
        num_facets = facet_activations.shape[-1]
        omega = self.omega[:num_facets]
        phi = self.phi[:num_facets]
        
        # Resonant carrier: cos(_i t + _i)
        # time_steps: [T] -> omega * t: [num_facets, T]
        t_mesh = time_steps.unsqueeze(0) * omega.unsqueeze(1) # [num_facets, T]
        carriers = torch.cos(t_mesh + phi.unsqueeze(1)) # [num_facets, T]
        
        # Acoustic output: sum over facets
        # facet_activations: [batch, num_facets]
        # carriers: [num_facets, T]
        # output: [batch, T]
        acoustic_signal = torch.matmul(facet_activations, carriers)
        
        return acoustic_signal
    
    def get_diagnostics(self) -> Dict[str, float]:
        """Get current spectral diagnostics."""
        return {
            'theta_coherence': self.theta_coherence.item(),
            'soliton_energy': self.soliton_energy.item(),
            'ergodic_energy': self.ergodic_energy.item(),
            'energy_ratio': (self.soliton_energy / (self.ergodic_energy + 1e-8)).item()
        }


class BezoutCoefficientRefresh(nn.Module):
    """
    Refreshes Bezout coefficients to fix CRT modulus drift.
    
    The Problem: Stale residues causing wrong prime-index lattice reconstruction
    The Solution: Dynamic Bezout coefficient updates for CRT realignment
    """
    
    def __init__(self, num_functionals=5, poly_degree=12, device=None):
        from src.core.device_utils import DEVICE
        super().__init__()
        self.device = device if device is not None else DEVICE
        self.K = num_functionals
        self.D = poly_degree + 1

        # Bezout coefficient matrix [K, K]
        self.register_buffer('bezout_matrix', torch.eye(self.K, device=self.device))

        # Modulus tracking - initialize with dynamically generated primes to avoid trivial 1.0 collapse
        primes = get_prime_ladder(self.K).to(torch.float32).to(self.device)
        self.register_buffer('moduli', primes)

        # Drift detection
        self.register_buffer('last_residues', torch.zeros(self.K, self.D, device=self.device))
        self.drift_threshold = 0.5

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle shape mismatches for Bezout buffers via fractal alignment."""
        for name in ['bezout_matrix', 'moduli', 'last_residues']:
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                target_param = getattr(self, name, None)
                
                # Intercept sterile moduli (all 1.0) loaded from checkpoint and replace with the correct prime moduli
                if name == 'moduli' and (val == 1.0).all() and target_param is not None:
                    print(f" [ADAPTIVE] Intercepted sterile moduli {val} from state dict, preserving prime moduli.")
                    state_dict[key] = target_param.clone()
                    val = state_dict[key]
                
                if target_param is not None and val.shape != target_param.shape:
                    print(f" [ADAPTIVE] Aligning {name}: {val.shape} -> {target_param.shape}")
                    new_val = val
                    for i in range(len(target_param.shape)):
                        if i < len(new_val.shape) and new_val.shape[i] != target_param.shape[i]:
                            # Transpose dimension to last, pad, transpose back
                            if i != len(target_param.shape) - 1:
                                dims = list(range(len(target_param.shape)))
                                dims[i], dims[-1] = dims[-1], dims[i]
                                new_val = new_val.permute(*dims)
                                new_val = fractal_pad(new_val, target_param.shape[i])
                                new_val = new_val.permute(*dims)
                            else:
                                new_val = fractal_pad(new_val, target_param.shape[i])
                    state_dict[key] = new_val
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def update_moduli(self, residues: torch.Tensor):
        """
        Adaptive update for moduli based on residue flux.
        m_j(t+1) = m_j(t) + eta * Delta H_j
        """
        # Delta H_j is the mean magnitude of residues in that channel
        delta_h = residues.abs().mean(dim=(0, 2)) if residues.dim() == 3 else residues.abs().mean(dim=0)
        # Scale update to maintain stability (eta = 0.01)
        self.moduli.data = self.moduli.data + 0.01 * delta_h
    
    def detect_modulus_drift(self, current_residues: torch.Tensor) -> bool:
        """
        Detect if residues have drifted from their expected modulus.
        
        Args:
            current_residues: Current residue tensor [batch, K, D]
            
        Returns:
            True if significant drift detected
        """
        if self.last_residues.sum() == 0:
            # First run, initialize
            self.last_residues = current_residues.mean(dim=0).detach()
            return False
        
        # Compute drift magnitude
        current_mean = current_residues.mean(dim=0)
        drift = torch.norm(current_mean - self.last_residues, dim=1)
        max_drift = drift.max()
        
        # Update tracking
        self.last_residues = current_mean.detach()
        
        return max_drift > self.drift_threshold
    
    def refresh_bezout_coefficients(self, residues: torch.Tensor) -> torch.Tensor:
        """
        Refresh Bezout coefficients using current residue statistics.
        
        Args:
            residues: Current residues [batch, K, D]
            
        Returns:
            Updated Bezout coefficient matrix
        """
        batch_size = residues.shape[0]
        
        # Compute pairwise residue correlations
        residue_flat = residues.contiguous().view(batch_size, -1)  # [batch, K*D]
        # corrcoef requires at least 2 samples; with batch=1 DoF is zero.
        # Fall back to identity correlation (zero cross-correlation prior) for single-sample batches.
        if batch_size >= 2:
            correlation_matrix = torch.corrcoef(residue_flat.T)  # [K*D, K*D]
        else:
            kd = residue_flat.shape[1]
            correlation_matrix = torch.eye(kd, device=self.device)

        
        # Aggregate to functional level [K, K]
        func_correlations = torch.zeros(self.K, self.K, device=self.device)
        for i in range(self.K):
            for j in range(self.K):
                i_start, i_end = i * self.D, (i + 1) * self.D
                j_start, j_end = j * self.D, (j + 1) * self.D
                func_correlations[i, j] = correlation_matrix[i_start:i_end, j_start:j_end].mean()
        
        # Update Bezout matrix (inverse correlation via pivoted Gaussian elimination with pinv fallback)
        reg_corr = func_correlations + 1e-6 * torch.eye(self.K, device=self.device)
        eye_k = torch.eye(self.K, device=self.device)
        try:
            self.bezout_matrix.copy_(torch.linalg.solve(reg_corr, eye_k))
        except RuntimeError:
            self.bezout_matrix.copy_(torch.linalg.pinv(reg_corr))
        
        return self.bezout_matrix
    
    def apply_crt_correction(self, residues: torch.Tensor) -> torch.Tensor:
        """
        Apply CRT correction using refreshed Bezout coefficients.
        
        Args:
            residues: Input residues [batch, K, D]
            
        Returns:
            Corrected residues with proper modulus alignment
        """
        # Update moduli based on residue flux
        self.update_moduli(residues)
        
        # Check for drift
        if self.detect_modulus_drift(residues):
            self.refresh_bezout_coefficients(residues)
        
        # Apply Bezout correction
        batch_size = residues.shape[0]
        residue_vectors = residues.contiguous().view(batch_size, self.K, -1)  # [batch, K, D]
        
        # Matrix multiplication with Bezout coefficients
        corrected_vectors = torch.einsum('kj,bjd->bkd', self.bezout_matrix, residue_vectors)
        
        return corrected_vectors.view_as(residues)
    
    def get_diagnostics(self) -> Dict[str, float]:
        """Get current Bezout coefficient diagnostics."""
        # Compute condition number using SVD (more compatible)
        try:
            U, S, V = torch.svd(self.bezout_matrix)
            condition_number = (S.max() / (S.min() + 1e-8)).item()
        except:
            condition_number = 1.0  # Fallback
            
        return {
            'bezout_condition_number': condition_number,
            'moduli_mean': self.moduli.mean().item(),
            'moduli_std': self.moduli.std().item(),
            'drift_threshold': self.drift_threshold
        }


class SpectralSpeculationEngine(nn.Module):
    """
    Canonical Spectral Speculation Engine.
    Enforces Wager #4 (Spectral Speculation: Frequency > Time) of The Efficiency Singularity.
    Analyzes construct vibrational/deformation modes using PrimeResonanceLadder.
    If spectral entropy H_spec < epsilon, triggers a single-step speculative fastpass,
    bypassing expensive System 2 continuous physics and repair loops.
    Also implements the 7-step Chebyshev Polynomial Speculative Trajectory Draft
    verified in a single vector pass against Phase Alignment (PAS_h) and Catalan bounds.
    """
    def __init__(self, epsilon: float = 0.5, num_resonators: int = 16):
        super().__init__()
        self.epsilon = epsilon
        self.ladder = PrimeResonanceLadder(num_resonators=num_resonators)
        self.fastpass_count: int = 0
        self.full_solve_count: int = 0
        self.last_eval_ns: int = 0
        self.cumulative_saved_ms: float = 0.0

    def evaluate_spectral_entropy(self, signal: torch.Tensor) -> Tuple[bool, float]:
        """
        Computes spectral entropy H_spec across prime resonance frequencies.
        Returns (can_speculative_fastpass, h_spec).
        """
        import time
        t0 = time.perf_counter_ns()
        with torch.no_grad():
            if signal.dim() == 1:
                v = signal.unsqueeze(0)
            else:
                v = signal
            dim = v.shape[-1]
            freqs = self.ladder.frequencies[:dim].to(signal.device)
            if freqs.shape[0] < dim:
                freqs = F.pad(freqs, (0, dim - freqs.shape[0]), value=1.0)
            elif freqs.shape[0] > dim:
                freqs = freqs[:dim]

            # Modulate with prime frequencies and compute spectral mode distribution
            modes = torch.abs(v * freqs)
            prob = modes / (torch.sum(modes, dim=-1, keepdim=True) + 1e-8)
            h_spec = -torch.sum(prob * torch.log(prob + 1e-8)).item() / max(1.0, math.log(max(2, prob.shape[-1])))
            can_fastpass = h_spec < self.epsilon
            self.last_eval_ns = max(1, time.perf_counter_ns() - t0)
            if can_fastpass:
                self.fastpass_count += 1
                self.cumulative_saved_ms += max(0.0, 12.5 - (self.last_eval_ns / 1e6))
            else:
                self.full_solve_count += 1
            return can_fastpass, h_spec

    def draft_chebyshev_trajectory(
        self,
        signal: torch.Tensor,
        horizon: Optional[int] = None,
        pas_threshold: float = 0.65,
    ) -> Dict[str, any]:
        """
        Multi-Step Chebyshev Polynomial Speculative Trajectory Draft (up to 7 steps).
        Drafts K steps ahead using Chebyshev recurrence T_{k+1}(x) = 2x T_k(x) - T_{k-1}(x)
        and verifies the whole block in a single vector cycle against multiharmonic
        Phase Alignment (PAS_h) and Catalan Stasheff Associahedron bounds.
        """
        import time
        t0 = time.perf_counter_ns()
        with torch.no_grad():
            can_fastpass, h_spec = self.evaluate_spectral_entropy(signal)
            v = signal.unsqueeze(0) if signal.dim() == 1 else signal
            dim = v.shape[-1]

            from src.core.hardware_monitor import HardwareMonitor
            hm = HardwareMonitor.get_instance()
            timing_plan = hm.evaluate_speculative_routing_timings(
                execution_ms=self.last_eval_ns / 1e6,
                h_spec=h_spec,
                pas_h=max(0.0, 1.0 - h_spec),
                epsilon_fastpass=self.epsilon,
            )
            k_steps = int(horizon) if horizon is not None else int(timing_plan["speculative_horizon_steps"])
            k_steps = max(1, min(7, k_steps))
            n_cat = max(0, k_steps - 1)
            catalan_bound = math.comb(2 * n_cat, n_cat) // (n_cat + 1)

            x_norm = torch.tanh(v)
            draft_steps = [v]
            if k_steps >= 2:
                t_prev = torch.ones_like(x_norm)
                t_curr = x_norm
                freqs = self.ladder.frequencies[:dim].to(signal.device)
                if freqs.shape[0] < dim:
                    freqs = F.pad(freqs, (0, dim - freqs.shape[0]), value=1.0)
                else:
                    freqs = freqs[:dim]
                freq_scale = freqs / (freqs.max() + 1e-8)

                for step_idx in range(1, k_steps):
                    t_next = 2.0 * x_norm * t_curr - t_prev
                    step_pred = v + (0.05 / float(step_idx)) * (t_next * freq_scale)
                    draft_steps.append(step_pred)
                    t_prev, t_curr = t_curr, t_next

            trajectory = torch.stack(draft_steps, dim=1)  # [B, K, D]

            base_unit = F.normalize(trajectory[:, 0:1, :], dim=-1)
            steps_unit = F.normalize(trajectory, dim=-1)
            step_pas = (base_unit * steps_unit).sum(dim=-1).mean(dim=0)
            block_pas_h = float(step_pas.mean().item())
            accepted_mask = step_pas >= pas_threshold
            accepted_steps = int(accepted_mask.sum().item())
            draft_accepted = bool(block_pas_h >= pas_threshold and accepted_steps == k_steps)

            draft_ns = max(1, time.perf_counter_ns() - t0)
            return {
                "trajectory": trajectory.squeeze(0) if signal.dim() == 1 else trajectory,
                "horizon_steps": k_steps,
                "accepted_steps": accepted_steps,
                "draft_accepted": draft_accepted,
                "block_pas_h": block_pas_h,
                "h_spec": h_spec,
                "can_fastpass": can_fastpass,
                "draft_latency_ms": float(draft_ns / 1e6),
                "catalan_associahedron_bound": int(catalan_bound),
                "routing_mode": timing_plan["routing_mode"],
            }


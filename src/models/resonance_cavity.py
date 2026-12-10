"""
Resonance cavity memory module for persistent self-model storage.

Modular resonant cavity per prime field with introspection integration
and GDPO-enhanced residue pattern storage.

Author: William Matthew Bryant
Enhanced: January 2026 with GDPO integration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import hashlib
import struct
import sys
import os
try:
    import xxhash
    _HAS_XXHASH = True
except ImportError:
    xxhash = None
    _HAS_XXHASH = False
from typing import Dict, List, Optional, Tuple, Any
from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.honest_jitter import harvest_honest_jitter, fractal_pad
from src.core.invariants import PHI, get_ihc_ladder_scale



class GyroidicFluxAlignment(nn.Module):
    """
    Speculative Primitive: Gyroidic Flux Alignment Operator.
    
    "Bends" residue weights toward low-violation paths based on local manifold curvature.
    w_hat = w * exp( - Violation / Flux_Integral )
    """
    def __init__(self, dim: int, diffusivity_init: float = 0.5):
        """
        Initialize the Flux Alignment Operator.
        
        Args:
            dim: The dimensionality of the hidden states.
            diffusivity_init: Initial diffusivity constant (kappa) for flux.
        """
        super().__init__()
        self.dim = dim
        self.diffusivity = nn.Parameter(torch.tensor(diffusivity_init)) # kappa
        
    def forward(self, residue_weights: torch.Tensor, gcve_pressure: torch.Tensor) -> torch.Tensor:
        """
        Args:
            residue_weights: [batch, K, D] (or similar) weights
            gcve_pressure: [batch] Gyroid violation
        """
        if gcve_pressure is None:
            return residue_weights
            
        # Reshape violation for broadcasting: [batch, 1, 1]
        v = gcve_pressure.view(-1, 1, 1) if gcve_pressure.dim() == 1 else gcve_pressure
        
        # Approximate Flux Integral over Manifold M
        # flux ~ kappa * grad(phi)
        # We approximate this denominator as a learned scaling of the weights' energy
        grad_phi_proxy = torch.norm(residue_weights, dim=-1, keepdim=True) # [batch, K, 1]
        flux_integral = self.diffusivity * grad_phi_proxy.mean(dim=1, keepdim=True) + 1e-6
        
        # Warp Factor
        # exp( - V / Flux )
        warp = torch.exp( - v / flux_integral )
        
        return residue_weights * warp


class HeritableTrustVault(nn.Module):
    """
    Symbolic trust: topological cache of successful symbolic partitions.
    Uses residue pattern hashing (no gradients required).
    
    Allows contradictory trusted patterns to coexist until selection.
    """
    def __init__(self, table_size: int = 1024, k_dim: int = 5, salt: Optional[bytes] = None):
        """
        Initialize the Heritable Trust Vault.
        
        Args:
            table_size: Number of slots in the symbolic trust table.
            k_dim: Dimensionality of the residue patterns to be cached.
            salt: Optional 16-byte salt for cross-run hash determinism. If None,
                  uses GYROIDIC_HASH_SALT env var or a deterministic canonical salt.
        """
        super().__init__()
        self.table_size = table_size
        self.k_dim = k_dim
        # Store high-survivorship residue vectors: [size, K]
        self.register_buffer('trust_table', torch.zeros(table_size, k_dim))
        self.register_buffer('trust_scores', torch.zeros(table_size))
        self.register_buffer('longevity', torch.zeros(table_size, dtype=torch.long))
        # Domain-separated HKDF vault key kept STRICTLY outside state_dict() so checkpoints
        # never leak secret salt bytes; only non-secret salt_id metadata persists.
        import os
        import secrets
        from src.safety.pqc_crypto import DOMAIN_TRUST_VAULT, compute_salt_id, derive_domain_subkey

        raw_seed: Optional[bytes] = None
        if salt is not None:
            raw_seed = bytes(salt)
        elif 'GYROIDIC_HASH_SALT' in os.environ and os.environ['GYROIDIC_HASH_SALT']:
            raw_seed = os.environ['GYROIDIC_HASH_SALT'].encode('utf-8')
        else:
            try:
                from src.safety.hardware_fingerprint import load_or_create_node_salt_envelope
                env = load_or_create_node_salt_envelope()
                self._vault_hmac_key = env.derive_subkey(DOMAIN_TRUST_VAULT)
                self.salt_id = env.salt_id
                self.previous_salt_id = env.previous_salt_id
                self._previous_vault_hmac_key = env.derive_previous_subkey(DOMAIN_TRUST_VAULT)
                raw_seed = None
            except Exception:
                raw_seed = secrets.token_bytes(32)

        if raw_seed is not None:
            self._vault_hmac_key = derive_domain_subkey(raw_seed, DOMAIN_TRUST_VAULT)
            self.salt_id = compute_salt_id(raw_seed)
            self.previous_salt_id = None
            self._previous_vault_hmac_key = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Scrub any legacy _hash_salt buffer present in older checkpoints before loading
        state_dict.pop(prefix + '_hash_salt', None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _hash(self, residues: torch.Tensor, key_bytes: Optional[bytes] = None) -> torch.Tensor:
        """
        Hash symbolic residues [batch, K] to [batch] table indices using the non-persisted
        HKDF trust-vault subkey (no secret buffer leakage into checkpoints).
        """
        r_cpu = residues.detach().cpu()
        active_key = key_bytes if key_bytes is not None else self._vault_hmac_key
        indices = []
        for row in r_cpu:
            row_ints = (row.float().clamp(-3e4, 3e4) * 100).short().numpy().tobytes()
            if _HAS_XXHASH:
                slot = xxhash.xxh64_intdigest(active_key + row_ints) % self.table_size
            else:
                digest = hashlib.sha3_256(active_key + row_ints).digest()
                slot = struct.unpack_from('<Q', digest)[0] % self.table_size
            indices.append(slot)
        return torch.tensor(indices, dtype=torch.long, device=residues.device)

    def rotate_salt_and_reindex(self, new_master_seed: bytes, account: str = "default") -> str:
        """
        Deterministically re-indexes non-zero trust_table slots across salt rotation,
        preserving previous_salt_id for rollback/auditing visibility.
        """
        from src.safety.pqc_crypto import DOMAIN_TRUST_VAULT, compute_salt_id, derive_domain_subkey

        new_key = derive_domain_subkey(new_master_seed, DOMAIN_TRUST_VAULT, account=account)
        new_id = compute_salt_id(new_master_seed)
        old_table = self.trust_table.clone()
        old_scores = self.trust_scores.clone()
        old_longevity = self.longevity.clone()

        new_table = torch.zeros_like(old_table)
        new_scores = torch.zeros_like(old_scores)
        new_longevity = torch.zeros_like(old_longevity)

        active_mask = (old_longevity > 0) | (old_scores > 0)
        active_indices = torch.nonzero(active_mask, as_tuple=False).flatten()
        if active_indices.numel() > 0:
            rehashed = self._hash(old_table[active_indices], key_bytes=new_key)
            for idx_src, idx_dst in zip(active_indices.tolist(), rehashed.tolist()):
                if old_scores[idx_src] >= new_scores[idx_dst]:
                    new_table[idx_dst] = old_table[idx_src]
                    new_scores[idx_dst] = old_scores[idx_src]
                    new_longevity[idx_dst] = old_longevity[idx_src]

        with torch.no_grad():
            self.trust_table.copy_(new_table)
            self.trust_scores.copy_(new_scores)
            self.longevity.copy_(new_longevity)

        self.previous_salt_id = self.salt_id
        self._previous_vault_hmac_key = self._vault_hmac_key
        self.salt_id = new_id
        self._vault_hmac_key = new_key
        return new_id

    def compute_prequential_mdl_survivorship(
        self,
        residues: torch.Tensor,
        quant_levels: int = 16,
        active_param_bits: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Prequential MDL & Surplus Description Length (SDL) survivorship scoring for Signal Sovereignty.
        Delegates to `HuffmanEntropyCodec.encode_predictive_arithmetic` gated by
        `ComputeAffordanceType.ALGORITHMIC` so compressible, fast-adapting residue patterns
        receive higher heritable trust without bloating decoder complexity.
        """
        from src.core.huffman_entropy import HuffmanEntropyCodec
        from src.core.hardware_monitor import ComputeAffordanceType, get_affordance_budget

        q_levels = max(2, int(quant_levels))
        eff_max_syms, aff = get_affordance_budget(
            ComputeAffordanceType.ALGORITHMIC, base_steps=128, min_steps=8
        )
        r_2d = residues.detach().float()
        if r_2d.dim() == 1:
            r_2d = r_2d.unsqueeze(0)
        elif r_2d.dim() > 2:
            r_2d = r_2d.flatten(1)

        batch_size = r_2d.shape[0]
        mdl_weights: List[float] = []
        total_l_online = 0.0
        total_sdl = 0.0
        total_gain = 0.0
        alphabet = list(range(q_levels))

        for i in range(batch_size):
            row = r_2d[i]
            if row.numel() > eff_max_syms:
                stride = max(1, row.numel() // eff_max_syms)
                row = row[::stride][:eff_max_syms]
            r_min = float(row.min().item())
            r_max = float(row.max().item())
            span = max(r_max - r_min, 1e-8)
            syms = ((row - r_min) / span * (q_levels - 1)).round().clamp(0, q_levels - 1).long().cpu().tolist()
            _, meta = HuffmanEntropyCodec.encode_predictive_arithmetic(
                syms, alphabet=alphabet, online_adapt=True
            )
            n_sym = max(1, len(syms))
            l_online = float(meta.get("shannon_cross_entropy", meta.get("total_bits", 0.0)))
            gain = float(meta.get("online_adaptation_gain_bits", 0.0))

            counts: Dict[int, int] = {}
            for s in syms:
                counts[s] = counts.get(s, 0) + 1
            h_emp = sum(-c * math.log2(max(c / float(n_sym), 1e-12)) for c in counts.values())
            sdl = max(0.0, l_online - h_emp)

            # Fast-adapting, low-SDL residue patterns gain higher heritable survivorship
            gain_factor = max(0.25, 1.0 + gain / max(l_online + 1.0, 1.0))
            sdl_penalty = 1.0 / (1.0 + sdl / max(float(n_sym), 1.0))
            mdl_weights.append(gain_factor * sdl_penalty)
            total_l_online += l_online
            total_sdl += sdl
            total_gain += gain

        weight_tensor = torch.tensor(mdl_weights, dtype=residues.dtype, device=residues.device)
        mean_l_online = total_l_online / max(1, batch_size)
        return {
            "mdl_survivorship": weight_tensor,
            "mean_online_codelength_bits": mean_l_online,
            "mean_surplus_description_length_bits": total_sdl / max(1, batch_size),
            "mean_online_adaptation_gain_bits": total_gain / max(1, batch_size),
            "hutter_total_mdl_bits": float(active_param_bits) + mean_l_online,
            "affordance_gauge": float(getattr(aff, "gauge", 1.0)),
        }

    def update(
        self,
        residues: torch.Tensor,
        survivorship: torch.Tensor,
        use_mdl_weighting: bool = False,
        quant_levels: int = 16,
    ):
        """
        Update trust table with surviving patterns.
        Contradictory patterns are allowed via soft-overwriting or separate slots.
        When `use_mdl_weighting=True`, weights survivorship by prequential MDL gain / SDL.
        """
        eff_survivorship = survivorship
        if use_mdl_weighting:
            mdl_report = self.compute_prequential_mdl_survivorship(
                residues, quant_levels=quant_levels
            )
            self.last_mdl_report = mdl_report
            eff_survivorship = survivorship * mdl_report["mdl_survivorship"].to(survivorship.device)

        indices = self._hash(residues)
        for i, idx in enumerate(indices):
            # Trust is heritable: surviving patterns amplify their slot's survival
            # We allow slight variation by blending residues if trust is high,
            # but preserve contradictions by only updating if trust is significantly higher.
            if eff_survivorship[i] > self.trust_scores[idx]:
                if residues.shape[1] == self.k_dim:
                    self.trust_table[idx] = residues[i]
                else:
                    self.trust_table[idx] = residues[i].mean()
                
                self.trust_scores[idx] = eff_survivorship[i]
            
            self.longevity[idx] += 1

    def query(self, residues: torch.Tensor) -> torch.Tensor:
        """
        Retrieve trust scores for queried residue patterns.
        """
        indices = self._hash(residues)
        return self.trust_scores[indices]


# Canonical alias for SymbolicTrustTable (Wager #4 / RIC persistence)
SymbolicTrustTable = HeritableTrustVault


class BreatherMode(nn.Module):
    """
    Localized Breather Mode (RIC Eq 6).
    
    Implements sine-Gordon breather solitons as concept packet storage:
        u_n(x,t) = 4*arctan[ (sqrt(1-w^2)/w) * (1/cosh(sqrt(1-w^2)*(x-x_n))) * sin(w*t) ]
    
    Properties:
        - Localized: doesn't spread (concept coherence)
        - Periodic: doesn't decay (persistent memory)
        - Survives collisions intact (concept packets don't destroy each other)
    """
    def __init__(self, num_breathers: int = 10, dim: int = 64):
        """
        Initialize Breather Modes.
        
        Args:
            num_breathers: Number of sine-Gordon solitons to maintain.
            dim: Output dimensionality for projection.
        """
        super().__init__()
        self.num_breathers = num_breathers
        self.dim = dim
        
        # Breather frequencies: omega_n = 1/p_n (inverse primes ensure omega < 1)
        primes = self._generate_primes(num_breathers)
        omegas = 1.0 / primes.float()
        self.register_buffer('omegas', omegas)  # [num_breathers]
        
        # Center positions: evenly spaced across the manifold
        centers = torch.linspace(-math.pi, math.pi, num_breathers)
        self.register_buffer('centers', centers)  # [num_breathers]
        
        # Precompute sqrt(1 - omega^2) for stability
        sqrt_term = torch.sqrt(1.0 - omegas ** 2)
        self.register_buffer('sqrt_term', sqrt_term)  # [num_breathers]
        
        # Amplitude projection: maps breather output to hidden_dim
        self.projection = nn.Linear(num_breathers, dim, bias=False)
        
        # Internal clock
        self.register_buffer('t', torch.tensor(0.0))
    
    def _generate_primes(self, n: int) -> torch.Tensor:
        """Generates the first n primes via centralized FGRT ladder to preserve Lazarus synchronization."""
        from src.core.invariants import PrimeResonanceLadder
        ladder = PrimeResonanceLadder(num_resonators=n)
        return ladder.primes
    
    def evaluate(
        self,
        x: torch.Tensor,
        t: Optional[float] = None,
        gauge_field: Optional[torch.Tensor] = None,
        chern_simons_level: int = 1,
        chiral_torsion: Optional[float] = None
    ) -> torch.Tensor:
        """
        Evaluate all breather modes at positions x and time t with non-Abelian Chern-Simons coupling.
        
        Args:
            x: [batch, spatial_dim] or [spatial_dim] positions along the manifold
            t: Time (uses internal clock if None)
            gauge_field: Optional [dim, dim] non-Abelian gauge connection 1-form A
            chern_simons_level: Level k governing the topological twist
            chiral_torsion: Optional scalar chiral torsion rotation angle
        
        Returns:
            breather_field: [batch, num_breathers] breather amplitudes
        """
        if t is None:
            t = self.t.item()
        
        if x.dim() == 1:
            x = x.unsqueeze(0)  # [1, spatial_dim]
        
        # Use mean of spatial coordinates as 1D position proxy
        x_pos = x.mean(dim=-1)  # [batch]
        
        # Non-Abelian Chern-Simons Holonomy Shift & Curvature Twist
        holonomy_shift = 0.0
        kappa_twist = 0.0
        cs_action_phase = 0.0
        safe_k = max(int(chern_simons_level), 1)
        
        if gauge_field is not None and gauge_field.numel() > 0:
            # 1. Holonomy phase shift from gauge field trace: dx_n = Tr(A) / (2pi * k)
            trace_a = torch.trace(gauge_field[:min(4, gauge_field.shape[0]), :min(4, gauge_field.shape[-1])])
            holonomy_shift = float(trace_a.item()) / (2.0 * math.pi * safe_k)
            
            # 2. Curvature twist: F = A - A^T, kappa = ||F||_F
            d_min = min(gauge_field.shape[0], gauge_field.shape[1])
            f_mat = gauge_field[:d_min, :d_min] - gauge_field[:d_min, :d_min].t()
            kappa_twist = float(torch.norm(f_mat, p='fro').item())
            
            # 3. Chern-Simons line integral action phase
            cs_action_phase = float(safe_k / (4.0 * math.pi) * trace_a.item())

        # u_n(x,t) = 4*arctan[ (sqrt(1-w^2)/w) * sech(sqrt(1-w^2)*(x-x_n-shift)) * sin(w*t) ]
        results = []
        for n in range(self.num_breathers):
            w = self.omegas[n]
            # Frequency twist governed by non-Abelian curvature (preserving w < 1 stability)
            if kappa_twist > 1e-6:
                w_eff = w / (1.0 + kappa_twist / (float(safe_k) * 10.0))
                sq_eff = torch.sqrt(torch.clamp(1.0 - w_eff ** 2, min=1e-6))
            else:
                w_eff = w
                sq_eff = self.sqrt_term[n]
                
            x_n = self.centers[n] + holonomy_shift
            
            # Amplitude ratio
            amp_ratio = sq_eff / (w_eff + 1e-8)
            
            # Sech envelope (localization)
            sech_arg = sq_eff * (x_pos - x_n)
            sech_val = 1.0 / (torch.cosh(sech_arg) + 1e-8)
            
            # Temporal oscillation
            sin_val = torch.sin(w_eff * t)
            
            # Full breather
            u_n = 4.0 * torch.arctan(amp_ratio * sech_val * sin_val)
            
            # Chern-Simons chiral dressing & torsion rotation
            if abs(cs_action_phase) > 1e-6 or (chiral_torsion is not None and abs(chiral_torsion) > 1e-6):
                phi_twist = cs_action_phase + (float(chiral_torsion) if chiral_torsion is not None else 0.0)
                # Alternate mode 90-degree chiral rotation to prevent 0.8824 flatline
                if n % 2 == 1:
                    u_n = u_n * math.cos(phi_twist) - torch.cos(w_eff * t) * math.sin(phi_twist)
                else:
                    u_n = u_n * math.cos(phi_twist) + torch.cos(w_eff * t) * math.sin(phi_twist)
                    
            # Inverted Hypersphere Cosmology (IHC): 33-shell golden ratio ladder scaling
            u_n = u_n * get_ihc_ladder_scale(n, num_shells=33)
            results.append(u_n)
        
        return torch.stack(results, dim=-1)  # [batch, num_breathers]

    
    def forward(
        self,
        x: torch.Tensor,
        dt: float = 0.1,
        excitation: Optional[torch.Tensor] = None,
        gauge_field: Optional[torch.Tensor] = None,
        chern_simons_level: int = 1,
        chiral_torsion: Optional[float] = None
    ) -> torch.Tensor:
        """
        Advance breather clock and return projected breather field.
        
        Args:
            x: [batch, dim] state positions
            dt: Time step
            excitation: Optional [batch, num_breathers] external media excitation
            gauge_field: Optional [dim, dim] non-Abelian gauge connection 1-form A
            chern_simons_level: Level k governing the topological twist
            chiral_torsion: Optional scalar chiral torsion rotation angle
        
        Returns:
            breather_contribution: [batch, dim] projected breather excitations
        """
        self.t += dt
        amplitudes = self.evaluate(
            x,
            gauge_field=gauge_field,
            chern_simons_level=chern_simons_level,
            chiral_torsion=chiral_torsion
        )  # [batch, num_breathers]
        
        if excitation is not None:
            # Inject external media energy into the standing waves
            # Ensures structural honesty by driving manifold transition with media bits
            # Align excitation to num_breathers if needed
            if excitation.shape[-1] != self.num_breathers:
                # Simple adaptive pooling/interpolation for shape alignment
                excitation = torch.nn.functional.adaptive_avg_pool1d(
                    excitation.unsqueeze(1), self.num_breathers
                ).squeeze(1)
            amplitudes = amplitudes + excitation
            
        return self.projection(amplitudes)  # [batch, dim]

class ResonanceCavity(nn.Module):
    """
    Extra-cavity resonator for Heritable Trust and residue pattern memory.
    
    Update rule (Signal Sovereignty-enhanced):
        dC/dt = -Gamma * C^n - lambda * C + eta * (Grad_S . Grad_Omega) + xi * (B . C)
        Where:
            C: Cavity mode state
            Gamma: Decay rate
            n: Signal Sovereignty exponent
            lambda: Damping
            Grad_S: Gradient from introspective directions (Validation)
            Grad_Omega: Gradient from System 1 predictions (Intention)
            B: Braid Group steering matrix
            xi: Braid influence

            (legacy: dM/dt = -M +  A_ij^H  R_ij +   introspection_direction +   residue_patterns)
            
    Stores:
        - Validated introspective directions (moral, creative, metacognitive)
        - Stable residue patterns from SignalSovereignty-reconstructed samples
        - Per-prime field importance weights (Heritable Trust)
        - Braid Group steering matrix for non-commutative path dependence
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_modes: int = 64,
        poly_config: Optional['PolynomialCoprimeConfig'] = None,
        decay_rate: float = 0.1,
        introspection_weight: float = 0.5,
        residue_weight: float = 0.05,
        violation_weight: float = 0.4, # Weight for GCVE violation feedback
        modular: bool = True,
        track_residues: bool = True
    ):
        """
        Initialize the Resonance Cavity.
        
        Args:
            hidden_dim: The dimensionality of the hidden states.
            num_modes: Number of resonant modes to track per prime field.
            poly_config: Configuration for the co-prime polynomial basis.
            decay_rate: Temporal decay constant for memory preservation.
            introspection_weight: Gain for the introspection feedback loop.
            residue_weight: Weight for symbolic residue pattern updates.
            violation_weight: Gain for GCVE topological pressure feedback.
            modular: If True, maintains separate cavities for each prime field.
            track_residues: If True, enables symbolic trust caching.
        """
        
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_modes = num_modes
        # Extract K from polynomial config or use default
        if poly_config is not None:
            self.poly_config = poly_config
            self.K = poly_config.k if modular else 1
        else:
            # Fallback: create default config
            from src.core.polynomial_coprime import PolynomialCoprimeConfig
            self.poly_config = PolynomialCoprimeConfig(k=5, degree=4)
            self.K = 5 if modular else 1
        self.decay_rate = decay_rate
        self.introspection_weight = introspection_weight
        self.residue_weight = residue_weight
        self.violation_weight = violation_weight
        self.modular = modular
        self.track_residues = track_residues
        
        # 1. Memory state: [K, num_modes, hidden_dim]
        # Each prime field has its own resonant modes
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        self.register_buffer(
            'M',
            harvest_honest_jitter((self.K, num_modes, hidden_dim), scaled=True)
        )
        
        # Spatial Non-Mode-Locking via Einstein Monotile Wall Reflections
        try:
            from src.topology.einstein_monotile import get_einstein_tessellation
            self.einstein_tessellation = get_einstein_tessellation()
        except ImportError:
            self.einstein_tessellation = None
        
        # 2. Dark Matter Store (Speculative Latent states)
        # Counterfactual/unrealized topological flows
        self.register_buffer(
            'D_dark',
            torch.zeros(self.K, num_modes, hidden_dim)
        )
        
        # Symbolic pattern hashing
        if track_residues:
            self.trust_vault = HeritableTrustVault(
                table_size=num_modes * self.K,
                k_dim=self.poly_config.k * (self.poly_config.degree + 1)
            )
        
        # Mutation bias based on trust (heritability)
        self.register_buffer('mutation_bias', torch.ones(self.K))
        
        # Learnable coupling matrices
        self.coupling = nn.ModuleList([
            nn.Linear(hidden_dim, num_modes, bias=False)
            for _ in range(self.K)
        ])
        
        # Residue stores for prior calculation
        self.register_buffer(
            'residue_memory',
            torch.zeros(self.K, num_modes, self.poly_config.degree + 1)
        )
        self.register_buffer(
            'pattern_confidence',
            torch.ones(self.K, num_modes)
        )
        
        # 5. Breather Modes (RIC Eq 6): Localized concept packets
        self.breather = BreatherMode(
            num_breathers=min(10, self.K * 2),
            dim=hidden_dim
        )
        # 6. Flux Alignment
        self.flux_alignment = GyroidicFluxAlignment(dim=hidden_dim)
        
        # 7. Braid Group Steering (Non-commutative path dependency)
        from src.core.zeitgeist_router import BraidGroupMatrices
        self.braid_matrices = BraidGroupMatrices(n=self.K)
        self.braid_steering_weight = nn.Parameter(torch.tensor(0.15)) # xi
        
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle shape mismatches for resonance buffers via fractal alignment."""
        for name in ['M', 'D_dark', 'residue_memory', 'pattern_confidence', 'mutation_bias']:
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                target_param = getattr(self, name, None)
                if target_param is not None and val.shape != target_param.shape:
                    print(f" [ADAPTIVE] Aligning {name}: {val.shape} -> {target_param.shape}")
                    new_val = val
                    # Align each dimension via fractal padding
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
        
    @torch.no_grad()
    def update(
        self,
        attention_states: torch.Tensor,
        introspection_directions: Optional[torch.Tensor] = None,
        expected_residues: Optional[torch.Tensor] = None,
        gcve_pressures: Optional[torch.Tensor] = None,
        multimodal_excitation: Optional[torch.Tensor] = None,
        field_idx: int = 0,
        dt: float = 0.1,
        reconstruction_pressure: Optional[torch.Tensor] = None,
        refined_residues: Optional[torch.Tensor] = None,
        instability_severity: float = 0.0,
        braid_word: Optional[List[int]] = None,
        bouligand_bubble_residual: Optional[torch.Tensor] = None,
        nostalgic_leak_signal: Optional[torch.Tensor] = None,
        gauge_field: Optional[torch.Tensor] = None,
        chern_simons_level: int = 1
    ):
        """
        Update resonance cavity memory (GDPO-enhanced + GCVE + System 2 Feedback).
        
        Args:
            attention_states: [batch, seq_len, hidden_dim] attention outputs
            introspection_directions: Optional [batch, hidden_dim] validated directions
            expected_residues: Optional [batch, K] System 1 guess
            gcve_pressures: Optional [batch, num_windows] GCVE violation scores
            multimodal_excitation: Optional [batch, dim] external media excitation
            field_idx: Which prime field (0 to K-1)
            dt: Time step for update
            reconstruction_pressure: Optional [batch] CRT reconstruction errors
            refined_residues: Optional [batch, K] System 2 (Physics) ground truth
            instability_severity: Normalized [0, 1] indicator of topological panic (aborts)
            braid_word: Optional[List[int]] word for Braid Group Steering
            nostalgic_leak_signal: Optional [batch, hidden_dim] unknowledge flux signal
        
        CODES v40 Invariant: 
            Manifold Stability: 7.6. Memory updates are gated by instability 
            severity to prevent the 'fossilization' of fractured states.
        """
        if field_idx >= self.K:
            field_idx = 0
        
        # Fractal (Reflective) Padding for dimensional alignment
        if attention_states.shape[-1] != self.hidden_dim:
            attention_states = fractal_pad(attention_states, self.hidden_dim)

        batch_size, seq_len, _ = attention_states.shape
        
        # Decide which residues to store: Physics (Refined) > Intuition (Expected)
        # "System 2 trains System 1's memory"
        target_residues_for_storage = refined_residues if refined_residues is not None else expected_residues
        
        # Decay term: -M
        decay_term = -self.decay_rate * self.M[field_idx]  # [num_modes, hidden_dim]
        
        # Attention-driven excitation:  A_ij^H  R_ij
        # Compute coupling between attention states and modes
        coupling_weights = self.coupling[field_idx](
            attention_states.mean(dim=1)  # [batch, hidden_dim]
        )  # [batch, num_modes]
        
        # Weighted sum of attention states
        excitation = torch.einsum(
            'bm,bh->mh',
            coupling_weights,
            attention_states.mean(dim=1)
        )  # [num_modes, hidden_dim]
        excitation = excitation / (batch_size + 1e-8)
        
        # Introspection feedback:   introspection_direction
        introspection_term = torch.zeros_like(self.M[field_idx])
        if introspection_directions is not None:
            # Broadcast introspection direction to all modes
            introspection_avg = introspection_directions.mean(dim=0)  # [hidden_dim]
            introspection_term = self.introspection_weight * introspection_avg.unsqueeze(0)
            # [1, hidden_dim] -> broadcast to [num_modes, hidden_dim]
            introspection_term = introspection_term.expand(self.num_modes, -1)
            
        # GCVE Violation feedback: _v  gcve_pressures
        # High violation -> amplify "defect modes" to force attention to resolve topology
        violation_term = torch.zeros_like(self.M[field_idx])
        if gcve_pressures is not None:
             # Aggregate violation severity [batch]
             mean_violation = gcve_pressures.mean() 
             
             # INSTABILITY AWARENESS:
             # If system is actively aborting (instability_severity > 0),
             # we Amplify the violation signal to force a state shift.
             if instability_severity > 0:
                 mean_violation *= (1.0 + instability_severity * 2.0)
                 
             # Add isotropic excitation proportional to violation
             # (In a full version, this would be mode-specific, but isotropic is a good start)
             violation_term = self.violation_weight * mean_violation * torch.ones_like(self.M[field_idx])
        
        # Residue pattern feedback:   residue_patterns (Symbolic Hashing)
        # INSTABILITY GATING: Do not memorize patterns if system is in topological panic!
        if self.track_residues and target_residues_for_storage is not None and instability_severity < 0.5:
            # Store high-quality residue patterns (low reconstruction pressure)
            if reconstruction_pressure is not None:
                # Survivorship index based on inverse pressure
                survivorship = 1.0 / (reconstruction_pressure + 1e-4)
                
                # Update trust vault with symbolic residue vectors (flattened)
                self.trust_vault.update(
                    target_residues_for_storage.flatten(1),
                    survivorship
                )
        
        # Harmonic-Differential Equivalence Map (Bostick, 2025)
        # dC/dt = Gamma * C^n - lambda * C + eta * (Grad_S . Grad_Omega)
        # Mapping:
        # C      -> self.M[field_idx] (Memory State / Coherence Density)
        # Gamma  -> excitation (Positive Feedback from Attention)
        # lambda -> self.decay_rate (Leakage)
        # eta    -> self.violation_weight (Coupling Gain)
        # Grad_S -> mean_violation (Entropy Gradient)
        # Grad_O -> introspection_term (Possibility Gradient)
        
        Gamma_term = excitation
        lambda_term = -self.decay_rate * self.M[field_idx]
        eta_term = violation_term + introspection_term # Combined coupling fields
        
        # --- MISCHIEF BAND (Documentation Inspired) ---
        # Reward topological violations with "mischief" to prevent collapse.
        # When mean_violation is low (Play), we inject more mischief to explore.
        mischief_strength = 0.05 * (1.0 - torch.tanh(mean_violation if 'mean_violation' in locals() else torch.tensor(0.0)))
        # SILICON SOVEREIGNTY: Replace stochastic mischief with Honest Jitter
        mischief_noise = harvest_honest_jitter(self.M[field_idx].shape, device=self.M.device, scaled=True) * (mischief_strength * 10.0)
        
        # Evaluate breather contribution with multimodal injection
        # --- BREATHER MODE INTEGRATION (RIC Eq 6) ---
        # Localized breather excitations preserve concept packets as
        # standing-wave interference patterns within the cavity.
        # We combine Input Position (Attention) with Memory Position (M)
        # to ensure both new excitation and historical preservation.
        breather_pos_proxy = 0.7 * attention_states.mean(dim=1) + 0.3 * self.M[field_idx].mean(dim=0, keepdim=True)
        breather_excitation = self.breather(
            breather_pos_proxy, 
            dt=dt,
            excitation=multimodal_excitation,
            gauge_field=gauge_field,
            chern_simons_level=chern_simons_level
        )
        
        # --- UNKNOWLEDGE FLUX INTEGRATION (Nostalgic Leak) ---
        # The Nostalgic Leak acts as an envoy, seeding new localized attractors 
        # from unknowledge/mischief without being scalarized away.
        leak_envoy = 0.0
        if nostalgic_leak_signal is not None:
            # Align dimension if needed
            if nostalgic_leak_signal.shape[-1] != self.M[field_idx].shape[-1]:
                nostalgic_leak_signal = fractal_pad(nostalgic_leak_signal, self.M[field_idx].shape[-1])
            leak_envoy = nostalgic_leak_signal.mean(dim=0, keepdim=True).expand_as(self.M[field_idx])
            
        # dC/dt = Gamma + lambda + eta + mischief + breather + leak_envoy
        dC_dt = Gamma_term + lambda_term + eta_term + mischief_noise + leak_envoy
        
        # Average over batch for global mode update
        breather_avg = breather_excitation.mean(dim=0, keepdim=True) # [1, hidden_dim]
        dC_dt = dC_dt + 0.05 * breather_avg.expand_as(dC_dt)
        
        # --- BRAID GROUP STEERING (Phase 18 Sovereign Invariant) ---
        # Matrix B braids the prime fields, forcing path-dependent memory updates.
        if braid_word:
            # Word matrix B is [K, K]
            with torch.no_grad():
                B = self.braid_matrices.compute_word_matrix(braid_word).to(self.M.device)
            # Apply to M [K, modes, dim] along the K-axis
            # We treat steering as a differential nudge: xi * (B . M - M)
            # This ensures that an identity braid (e) has zero steering effect.
            braid_target = torch.einsum('ij,jmd->imd', B, self.M)
            steering_term = self.braid_steering_weight * (braid_target - self.M)
            dC_dt = dC_dt + steering_term[field_idx] # Update for current field
        
        # Update Memory for Non-Teleological Flow
        # dt represents the "Manifold Clock"
        self.M[field_idx] = self.M[field_idx] + dt * dC_dt

        # --- EINSTEIN MONOTILE WALL REFLECTION (Spatial Non-Mode-Locking) ---
        # The Einstein tile acts as the spatial mirror of the Prime Resonance Ladder:
        # Reflects modes off an aperiodic monotile boundary so spatial nodal lines
        # never form degenerate periodic interference patterns or rigid standing traps.
        if hasattr(self, 'einstein_tessellation') and self.einstein_tessellation is not None:
            self.M[field_idx] = self.einstein_tessellation.break_spatial_mode_lock(
                self.M[field_idx], coupling_gain=0.015
            )
        
        # --- Speculative Neuroscience Layer: Dark Matter Accumulation ---
        # Dark matter captures the "unreconciled" residues (the holes).
        # We use multimodal_excitation as a proxy for refined_residues (Gap A) if missing.
        target_ref_residues = refined_residues if refined_residues is not None else multimodal_excitation
        if target_ref_residues is not None:
             # Use current field's refined residue
             r_ref = target_ref_residues[:, field_idx].mean() if target_ref_residues.dim() > 1 else target_ref_residues.mean()
             r_exp = (expected_residues[:, field_idx].mean() if expected_residues.dim() > 1 else expected_residues.mean()) if expected_residues is not None else 0.0
             
             residue_gap = torch.abs(r_ref - r_exp)
             gap_scale = torch.abs(r_ref)
        else:
             # TEXT/STANDARD MODE: Unreconciled topological holes
             residue_gap = torch.norm(excitation - self.M[field_idx]) / (self.hidden_dim ** 0.5)
             gap_scale = 1.0
             
        if residue_gap > 0.05:
             # Inject gap into dark matter as a "speculative trace"
             # Scaled by the gap size to ensure collision 'seeds' it
             dD_dt = (excitation - self.M[field_idx]) * residue_gap * gap_scale
             self.D_dark[field_idx] += dt * 0.1 * dD_dt

        if bouligand_bubble_residual is not None:
             # Seed the dark matter field with the non-smooth jump vector
             jump_term = bouligand_bubble_residual.mean(dim=0, keepdim=True).expand_as(self.D_dark[field_idx])
             self.D_dark[field_idx] += dt * 0.5 * jump_term
        
        # Normalize to prevent blow-up (Lipschitz Bound enforcement)
        # But allow small violations to preserve resonance vibrancy
        # (Soft normalization instead of hard clipping/division if possible)
        norm = torch.norm(self.M[field_idx], dim=-1, keepdim=True)
        self.M[field_idx] = self.M[field_idx] / (norm + 1e-8)
        
        # Dark matter damping (gradual fossilization)
        self.D_dark[field_idx] *= 0.99

        if field_idx == 0:
            try:
                self.last_nonlocal_wave_eval = self.evaluate_nonlocal_wave_damping_and_dn_potential(
                    state_u=self.M[field_idx], dt=dt
                )
            except Exception:
                self.last_nonlocal_wave_eval = None
            try:
                self.last_bessel_seiche_eval = self.evaluate_bessel_j0_and_seiche_standing_wave(
                    state_u=self.M[field_idx]
                )
            except Exception:
                self.last_bessel_seiche_eval = None
    
    def prime_harmonic_field(
        self,
        t: float,
        field_idx: int = 0,
        num_harmonics: int = 20
    ) -> torch.Tensor:
        """
        Prime-Anchored Harmonic Field (RIC Eq 5).
        
        F(t) = _{n=1}^{N} a_n  sin(2  p_n  t + _n)
        
        where:
            a_n: Amplitude derived from cavity mode energy (evolved, not learned)
            p_n: n-th prime number (via PrimeResonanceLadder)
            _n: Phase offset (derived from memory state, accumulates like Berry phase)
        
        This field is the "carrier wave" of the system's cognitive state.
        Peaks at certain prime harmonics correspond to activated concept clusters.
        
        Args:
            t: Time parameter
            field_idx: Which prime field cavity to derive amplitudes from
            num_harmonics: Number of prime harmonics to superpose
            
        Returns:
            field_value: Scalar field evaluation F(t)
            
        CODES v40 Invariant: 
            Asymmetry Seeds Resonance: 10.1. The harmonic field is the 
            macroscopic projection of the cavity's chiral asymmetric state.
        """
        from src.core.invariants import PrimeResonanceLadder
        
        if field_idx >= self.K:
            field_idx = 0
        
        # Get prime frequencies: f_{p_n} = 2ln(p_n)
        ladder = PrimeResonanceLadder(num_resonators=num_harmonics)
        freqs, rep_mirrors, status = ladder.forward()
        freqs = freqs.to(self.M.device)  # [num_harmonics]
        
        # Derive amplitudes from cavity mode energies (evolved, not learned)
        # a_n = ||M[field_idx, n, :]|| for modes that exist, else decay
        M_field = self.M[field_idx]  # [num_modes, hidden_dim]
        mode_energies = torch.norm(M_field, dim=-1)  # [num_modes]
        
        # Map num_modes  num_harmonics via adaptive pooling or truncation
        if mode_energies.shape[0] >= num_harmonics:
            amplitudes = mode_energies[:num_harmonics]
        else:
            # Pad with decaying amplitudes
            padding = torch.zeros(
                num_harmonics - mode_energies.shape[0],
                device=self.M.device
            )
            amplitudes = torch.cat([mode_energies, padding])
        
        # Derive phase offsets from memory state structure
        # _n = angle of mean of n-th mode vector (Berry-like accumulated phase)
        phases = torch.zeros(num_harmonics, device=self.M.device)
        for n in range(min(num_harmonics, self.num_modes)):
            mode_vec = M_field[n]  # [hidden_dim]
            # Interpret first two components as complex pair for phase extraction
            if mode_vec.shape[0] >= 2:
                phases[n] = torch.atan2(mode_vec[1], mode_vec[0])
        
        # Evaluate harmonic field: F(t) =  a_n  sin(f_n  t + _n)
        field_value = torch.sum(amplitudes * torch.sin(freqs * t + phases))
        
        return field_value
    
    def query(
        self,
        query_vector: torch.Tensor,
        field_idx: int = 0,
        top_k: int = 5,
        load: float = 0.0
    ) -> Dict[str, torch.Tensor]:
        """
        Query resonance cavity for relevant modes.
        
        Args:
            query_vector: [batch, hidden_dim] query
            field_idx: Which prime field to query
            top_k: Number of top resonant modes to return
            load: Current system load proxy for adaptive pruning
            
        Returns:
            Dictionary with:
                - 'modes': [batch, top_k, hidden_dim]
                - 'resonance_scores': [batch, top_k]
        
        CODES v40 Invariant: 
            Non-Teleological Retrieval: 44.2. Querying is a resonance matching 
            process, not a semantic look-up.
        """
        if field_idx >= self.K:
            field_idx = 0
        
        batch_size = query_vector.shape[0]
        
        # Normalize query
        query_norm = query_vector / (torch.norm(query_vector, dim=-1, keepdim=True) + 1e-8)
        
        # Compute resonance with all modes
        modes = self.M[field_idx]  # [num_modes, hidden_dim]
        
        # Cosine similarity
        resonance = torch.mm(query_norm, modes.t())  # [batch, num_modes]
        
        # ADAPTIVE MODE PRUNING:
        # Under high load, we reduce the number of active modes to retrieve.
        if load > 0.5:
            top_k = max(1, int(top_k * (1.0 - (load - 0.5) * 1.5)))

        # Get top-k
        top_scores, top_indices = torch.topk(resonance, k=min(top_k, self.num_modes), dim=-1)
        
        # Gather top modes
        top_modes = modes[top_indices]  # [batch, top_k, hidden_dim]
        
        return {
            'modes': top_modes,
            'resonance_scores': top_scores
        }
    
    def get_mutation_bias(self, current_residues: torch.Tensor) -> torch.Tensor:
        """
        Compute mutation bias factors per sample based on trust in the current pattern.
        """
        if not self.track_residues:
            return torch.ones(current_residues.shape[0], device=current_residues.device)
            
        trust = self.trust_vault.query(current_residues)
        # Higher trust -> lower mutation strength (stabilization)
        bias = torch.exp(-trust)
        return bias
    
    def get_residue_prior(
        self,
        field_idx: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get stored residue patterns as prior for GDPO KL regularization.
        
        Args:
            field_idx: Optional specific field, or None for all fields
            
        Returns:
            residue_prior: [K] or [1] expected residue values
            confidence: [K] or [1] confidence scores
        """
        if not self.track_residues:
            # Return default uniform prior
            if field_idx is not None:
                return torch.zeros(1, device=self.M.device), torch.zeros(1, device=self.M.device)
            return torch.zeros(self.K, device=self.M.device), torch.zeros(self.K, device=self.M.device)
        
        if field_idx is not None:
            # Single field - return weighted average over modes
            weights = torch.softmax(self.pattern_confidence[field_idx], dim=0)
            prior = torch.sum(
                weights.unsqueeze(-1) * self.residue_memory[field_idx],
                dim=0
            )
            conf = self.pattern_confidence[field_idx].mean()
            return prior.squeeze(), conf
        else:
            # All fields
            priors = []
            confs = []
            for k in range(self.K):
                weights = torch.softmax(self.pattern_confidence[k], dim=0)
                prior = torch.sum(
                    weights.unsqueeze(-1) * self.residue_memory[k],
                    dim=0
                )
                priors.append(prior.squeeze())
                confs.append(self.pattern_confidence[k].mean())
            
            return torch.stack(priors), torch.stack(confs)
    
    def forward(
        self,
        attention_states: torch.Tensor,
        introspection_directions: Optional[torch.Tensor] = None,
        expected_residues: Optional[torch.Tensor] = None,
        gcve_pressures: Optional[torch.Tensor] = None,
        multimodal_excitation: Optional[torch.Tensor] = None,
        reconstruction_pressure: Optional[torch.Tensor] = None,
        refined_residues: Optional[torch.Tensor] = None,
        instability_severity: float = 0.0,
        braid_word: Optional[List[int]] = None,
        nav_mode: str = 'VOID',
        archetype_leak: float = 0.0,
        bouligand_bubble_residual: Optional[torch.Tensor] = None,
        dt: float = 0.1,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Update all field cavities and return aggregated memory state.
        
        Args:
            attention_states: [batch, seq_len, hidden_dim]
            introspection_directions: Optional [batch, hidden_dim]
            expected_residues: Optional [batch, K] for residue pattern storage
            gcve_pressures: Optional [batch, num_windows] GCVE violation scores
            multimodal_excitation: Optional [batch, dim] external media excitation
            reconstruction_pressure: Optional [batch] for quality filtering
            refined_residues: Optional [batch, K] System 2 feedback
            instability_severity: [0, 1] topological panic indicator
            braid_word: Optional [List[int]] word for Braid Group Steering
            nav_mode: Navigation mode (VOID, etc)
            archetype_leak: Archetypal resonance leakage gain
            bouligand_bubble_residual: Optional [batch, dim] non-smooth jump vector
            dt: Time step for update
            
        Returns:
            Dictionary with:
                - 'memory_state': [batch, K * num_modes, hidden_dim]
                - 'residue_prior': [K] or None
                - 'prior_confidence': [K] or None
        
        CODES v40 Invariant: 
            Evolution Owns Time: 105. The forward pass is an evolutionary 
            step where the cavity state adapts to input pressure.
        """
        # Update each field
        for k in range(self.K):
            self.update(
                attention_states,
                introspection_directions,
                expected_residues,
                gcve_pressures,
                multimodal_excitation=multimodal_excitation,
                field_idx=k,
                dt=dt,
                reconstruction_pressure=reconstruction_pressure,
                refined_residues=refined_residues,
                instability_severity=instability_severity,
                braid_word=braid_word,
                bouligand_bubble_residual=bouligand_bubble_residual
            )
        
        # Return current memory state (flattened across fields)
        batch_size = attention_states.shape[0]
        memory = self.M.unsqueeze(0).expand(batch_size, -1, -1, -1)
        dark_matter = self.D_dark.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        # Combined Speculative Output (M + D_dark)
        # Phi_spec = sigma( L + C_res + D_dark )
        speculative_state = memory + 0.1 * dark_matter
        
        memory_flat = speculative_state.reshape(batch_size, self.K * self.num_modes, self.hidden_dim)
        
        # Apply Flux Alignment (Gyroidic Warping)
        if gcve_pressures is not None:
             mean_violation = gcve_pressures.mean(dim=1) if gcve_pressures.dim() > 1 else gcve_pressures
             memory_flat = self.flux_alignment(memory_flat, gcve_pressure=mean_violation)
        
        # Get residue priors for KL regularization
        residue_prior, prior_confidence = self.get_residue_prior()

        nonlocal_wave_eval = getattr(self, 'last_nonlocal_wave_eval', None)
        if nonlocal_wave_eval is None:
            nonlocal_wave_eval = self.evaluate_nonlocal_wave_damping_and_dn_potential(
                state_u=self.M, dt=dt
            )
            self.last_nonlocal_wave_eval = nonlocal_wave_eval
        bessel_seiche_eval = getattr(self, 'last_bessel_seiche_eval', None)
        if bessel_seiche_eval is None:
            bessel_seiche_eval = self.evaluate_bessel_j0_and_seiche_standing_wave(
                state_u=self.M
            )
            self.last_bessel_seiche_eval = bessel_seiche_eval

        return {
            'memory_state': memory_flat,
            'dark_matter': dark_matter.reshape(batch_size, -1, self.hidden_dim),
            'residue_prior': residue_prior if self.track_residues else None,
            'prior_confidence': prior_confidence if self.track_residues else None,
            'nonlocal_wave_eval': nonlocal_wave_eval,
            'bessel_seiche_eval': bessel_seiche_eval,
        }
    def get_topology_vectors(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate distance embeddings representing chronological and topological proximity.
        
        Args:
            seq_len: Sequence length to generate vectors for
            device: Target device
            
        Returns:
            topology_vectors: [seq_len, hidden_dim] topological proximity vectors
        """
        # Time-based proximity (chronological)
        t = torch.linspace(0, 1, seq_len, device=device).unsqueeze(1)
        
        # Space-based proximity (topological)
        # Use mean of memory state as a representative "anchor" for current manifold position
        anchor = self.M.mean(dim=(0, 1)).unsqueeze(0) # [1, hidden_dim]
        
        # Combine using a sinusoidal embedding for spectral richness
        # This creates a "sliding window" of topological relevance
        indices = torch.arange(seq_len, device=device).float().unsqueeze(1)
        freqs = torch.exp(torch.linspace(0, math.log(10.0), self.hidden_dim, device=device))
        
        # [seq_len, hidden_dim]
        topology_vectors = torch.sin(indices * freqs / 10.0)
        
        # Mix with memory anchor to ground the embeddings in current cavity state
        topology_vectors = 0.8 * topology_vectors + 0.2 * anchor
        
        return topology_vectors

    def evaluate_nonlocal_wave_damping_and_dn_potential(
        self,
        state_u: Optional[torch.Tensor] = None,
        r_viscous: float = 0.25,
        s_elastic: float = 0.75,
        dt: float = 0.1
    ) -> Dict[str, Any]:
        """
        Evaluates the weakly viscous nonlocal fractional wave energy identity
        ([partial_t^2 + 2*(-Delta)^r partial_t + (-Delta)^s + q(x,t)] u = 0, 0 <= r < s)
        and recovers the interior cavity potential q(x,t) via the fractional Laplacian
        Entanglement Principle (Zimmermann, docs/2611.04789v1.pdf).
        """
        from src.core.invariants import compute_nonlocal_wave_viscous_damping_and_dn_potential
        target_state = state_u if state_u is not None else self.M
        return compute_nonlocal_wave_viscous_damping_and_dn_potential(
            state_u=target_state,
            r_viscous=r_viscous,
            s_elastic=s_elastic,
            dt=dt,
        )

    def evaluate_bessel_j0_and_seiche_standing_wave(
        self,
        state_u: Optional[torch.Tensor] = None,
        pool_length_m: float = 10.0,
        pool_depth_m: float = 2.5,
        gravity_g: float = 9.80665,
    ) -> Dict[str, Any]:
        """
        Implements the Circular Pool Bessel J_0(k_n r) Axisymmetric Standing-Wave Substrate
        and Merian's Hydro-Seismic Seiche Resonance Coupling from:
            docs/.../03_philosophy_lore/Gyroidic Reasoner,Physics, Math, Love,an overview.md
        - Roots of J'_0(k_n R) = 0: j'_{0,1} = 3.8317, j'_{0,2} = 7.0156, j'_{0,3} = 10.1735, j'_{0,4} = 13.3237
        - Normalized Nodal Radii (r/R): Fundamental = 0.6276; Mode 2 = (0.3426, 0.7608)
        - Merian's Seiche Period Formula: T = 2 * L / sqrt(g * h), coupling internal standing waves
          to the Earth Hum (1-20 mHz) and oceanic microseisms (0.05-1.0 Hz).
        """
        target = state_u if state_u is not None else self.M
        t_flat = target.detach().float().reshape(-1)
        if t_flat.numel() == 0:
            t_flat = torch.zeros(4)

        # Roots of J'_0(k_n R) = 0
        j0_prime_roots = [3.8317, 7.0156, 10.1735, 13.3237]
        nodal_radii_r_over_R = [0.6276, 0.3426, 0.7608, 0.2359, 0.5244, 0.8351]

        # Radial coordinate r/R in [0, 1] for each state element
        n_pts = t_flat.numel()
        r_norm = torch.linspace(0.0, 1.0, steps=n_pts, device=t_flat.device)

        # Exact Bessel J_0(z) evaluation via torch.special.bessel_j0 (prevents degree-6 Taylor blowup for z > 4)
        def _bessel_j0(z: torch.Tensor) -> torch.Tensor:
            if hasattr(torch.special, "bessel_j0"):
                return torch.special.bessel_j0(z)
            # High-order fallback up to m=24 for environments without torch.special.bessel_j0
            acc = torch.ones_like(z)
            half_z_sq = 0.25 * (z * z)
            term = torch.ones_like(z)
            for m in range(1, 25):
                term = -term * half_z_sq / float(m * m)
                acc = acc + term
            return acc

        mode_energies = []
        for k_root in j0_prime_roots:
            j0_profile = _bessel_j0(k_root * r_norm)
            proj = float(torch.mean(t_flat * j0_profile).item())
            mode_energies.append(abs(proj))

        center_peak_j0_0 = 1.0  # J_0(0) = 1 focal energy convergence anchor
        dimple_jet_active = bool(max(mode_energies) > 0.15)

        # Merian's formula: T = 2 * L / sqrt(g * h)
        L_safe = max(0.5, float(pool_length_m))
        h_safe = max(0.1, float(pool_depth_m))
        merian_period_s = (2.0 * L_safe) / math.sqrt(float(gravity_g) * h_safe)
        seiche_freq_hz = 1.0 / max(1e-6, merian_period_s)
        in_microseism_band = (0.05 <= seiche_freq_hz <= 1.0)

        return {
            "j0_prime_roots": j0_prime_roots,
            "nodal_radii_r_over_R": nodal_radii_r_over_R,
            "bessel_mode_energies": mode_energies,
            "central_peak_j0_origin": center_peak_j0_0,
            "dimple_jet_triggered": dimple_jet_active,
            "merian_seiche_period_sec": merian_period_s,
            "merian_seiche_freq_hz": seiche_freq_hz,
            "oceanic_microseism_phase_locked": in_microseism_band,
        }


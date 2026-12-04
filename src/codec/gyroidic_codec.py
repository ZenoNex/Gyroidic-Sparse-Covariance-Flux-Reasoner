"""
Non-Abelian Gyroidic Image Codec.

Encodes textimage pairs into a topologically structured CRT residue space,
where the encoding path matters (non-commutative) and the residue captures
irreducible text-image entanglement.

Mathematical Formulation:
    E(T, I) = CRT({R_k(T)  G_k(I)}_{k=1..K})

    where:
        R_k = text residue projections (polynomial CRT decomposition)
        G_k = gyroidic image projections (gyroid surface sampling at polynomial frequencies)
        R_k  G_k is non-commutative (matrix multiplication in GL(n))

    Residue = E(T, I) - CRT_inv({R_k(T)})  CRT_inv({G_k(I)})
    Non-zero residue = irreducible entanglement between text and image.

Uses only PyTorch (no Pillow, no OpenCL). Integrates with:
    - PolynomialCoprimeConfig for basis functions, Birkhoff polytope, and frequency generation
    - PolynomialCRT for reconstruction (no reimplementation)
    - Gyroid surface evaluation from analytic functions

Compliance:
    - No hardcoded primes (Governance Rule 13, SYSTEM_ARCHITECTURE Rule 1)
    - PolynomialCoprimeConfig mandatory (Governance Rule 14)
    - Uses existing PolynomialCRT (no reimplementation)
    - Chinese Room doctrine: structural entanglement only, no comprehension claims (PHILOSOPHY 6)

Author: William Matthew Bryant
Created: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.polynomial_crt import PolynomialCRT
from src.codec.conformal_log_polar import ConformalLogPolarProjector
from src.core.modular_virtualization import ModularVirtualizationLayer
from src.core.context_aware_quantizer import ContextAwareQuantizer
from src.core.honest_jitter import fractal_pad


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class CodecConfig:
    """Configuration for the gyroidic codec."""
    K: int = 5                   # Number of CRT residue channels
    n: int = 8                   # Matrix dimension for GL(n) operations
    degree: int = 4              # Polynomial degree for basis functions
    basis_type: str = 'chebyshev'
    gyroid_resolution: int = 32  # Spatial resolution for gyroid sampling
    gyroid_periods: int = 2      # Number of gyroid periods in each dimension
    text_embed_dim: int = 64     # Dimension for text character embeddings
    use_saturation: bool = True  # Apply piecewise saturation gates
    use_conformal_mapping: bool = True # Apply Escher Log-Polar foveal unroll for scale/rotation invariance
    use_mandelbulb_prefold: bool = False # Synergistic Mandelbulb-Gyroidic fractal pre-folding
    mandelbulb_power: int = 8            # Fractal iteration power for Mandelbulb embedder
    device: str = 'cpu'


@dataclass
class EncodingResult:
    """Result of encoding a text-image pair."""
    encoded: torch.Tensor          # [K, n, n]  the combined CRT encoding
    text_residues: torch.Tensor    # [K, n, n]  R_k(T) per channel
    image_residues: torch.Tensor   # [K, n, n]  G_k(I) per channel
    residue: torch.Tensor          # [n, n]  irreducible entanglement
    commutativity_gap: float       # ||AB - BA|| for the encoding
    modular_congruence: float = 0.0 # RNS-based symmetry score
    berry_phases: Optional[torch.Tensor] = None # chiral groupoid tracking for visual twist
    diagnostics: Dict = field(default_factory=dict)


# =============================================================================
# Gyroid Surface Evaluation
# =============================================================================

class GyroidSurface:
    """
    Analytic gyroid surface: a triply-periodic minimal surface.

    The gyroid level set is:
        G(x, y, z) = sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)

    Zero level set G = 0 defines the minimal surface. We sample at
    polynomial-derived frequencies (via PolynomialCoprimeConfig) to create
    K independent channels. No hardcoded primes  frequencies emerge from
    polynomial basis evaluation.
    """

    def __init__(
        self,
        resolution: int = 32,
        periods: int = 2,
        poly_config: Optional[PolynomialCoprimeConfig] = None,
        device: str = 'cpu'
    ):
        self.resolution = resolution
        self.periods = periods
        self.device = device
        self.poly_config = poly_config

        # Create 3D grid
        coords = torch.linspace(0, 2 * math.pi * periods, resolution, device=device)
        self.xx, self.yy, self.zz = torch.meshgrid(coords, coords, coords, indexing='ij')

    def _get_frequency(self, k: int) -> float:
        """
        Derive channel frequency from polynomial evaluation.

        Instead of hardcoded primes, we evaluate the k-th polynomial functional
        at a canonical point and use the absolute value (shifted to be > 1) as
        the frequency multiplier. This ensures incommensurate frequencies
        emerge from the Birkhoff-constrained polynomial basis.
        """
        if self.poly_config is not None:
            # Evaluate _k at canonical point x=0.5 (center of normalized domain)
            x_canonical = torch.tensor([0.5], device=self.device)
            with torch.no_grad():
                phi_k = self.poly_config.evaluate_polynomial(k, x_canonical)
            # Map to positive frequency: |_k| + 1.5 to ensure > 1 and distinct
            freq = abs(phi_k.item()) + 1.5 + k * 0.7
        else:
            # Fallback: irrational frequency spacing (still not hardcoded primes)
            # Uses golden-ratio-derived incommensurate frequencies
            from src.core.invariants import PHI
            freq = 1.0 + k * PHI
        return freq

    def evaluate(self, k: int) -> torch.Tensor:
        """
        Evaluate gyroid at polynomial-derived frequency for channel k.

        G_k(x,y,z) = sin(f_kx)cos(f_ky) + sin(f_ky)cos(f_kz) + sin(f_kz)cos(f_kx)

        Args:
            k: Channel index (0..K-1), frequency derived from PolynomialCoprimeConfig

        Returns:
            field: [resolution, resolution, resolution] gyroid field values
        """
        f = self._get_frequency(k)
        return (
            torch.sin(f * self.xx) * torch.cos(f * self.yy) +
            torch.sin(f * self.yy) * torch.cos(f * self.zz) +
            torch.sin(f * self.zz) * torch.cos(f * self.xx)
        )

    def evaluate_2d_slice(self, k: int, z_val: float = 0.0) -> torch.Tensor:
        """
        Evaluate a 2D slice of the gyroid at fixed z.

        Args:
            k: Channel index
            z_val: Fixed z coordinate

        Returns:
            slice: [resolution, resolution] 2D gyroid slice
        """
        f = self._get_frequency(k)
        coords = torch.linspace(0, 2 * math.pi * self.periods, self.resolution, device=self.device)
        xx, yy = torch.meshgrid(coords, coords, indexing='ij')
        z = torch.tensor(z_val, device=self.device)
        return (
            torch.sin(f * xx) * torch.cos(f * yy) +
            torch.sin(f * yy) * torch.cos(f * z) +
            torch.sin(f * z) * torch.cos(f * xx)
        )

    def mean_curvature_estimate(self, k: int) -> torch.Tensor:
        """
        Estimate mean curvature of the gyroid at channel k.

        Uses finite differences on the level-set function:
            H  -div(G / |G|)

        Returns:
            curvature: [resolution, resolution, resolution]
        """
        G = self.evaluate(k)
        # Central differences
        dx = torch.roll(G, -1, 0) - torch.roll(G, 1, 0)
        dy = torch.roll(G, -1, 1) - torch.roll(G, 1, 1)
        dz = torch.roll(G, -1, 2) - torch.roll(G, 1, 2)

        # Avoid division by zero using the precise float epsilon of the gradient's substrate
        eps = torch.finfo(dx.dtype).eps
        grad_norm = torch.sqrt(dx**2 + dy**2 + dz**2 + eps)
        nx, ny, nz = dx / grad_norm, dy / grad_norm, dz / grad_norm

        # Divergence of unit normal
        div_n = (
            (torch.roll(nx, -1, 0) - torch.roll(nx, 1, 0)) +
            (torch.roll(ny, -1, 1) - torch.roll(ny, 1, 1)) +
            (torch.roll(nz, -1, 2) - torch.roll(nz, 1, 2))
        )
        return -0.5 * div_n


# =============================================================================
# Text Residue Projector
# =============================================================================

class TextResidueProjector(nn.Module):
    """
    Project text into K residue matrices in GL(n).

    T  {R_k(T)}_{k=1..K}, where each R_k  GL(n).

    Process:
        1. Character-level embedding  [len, embed_dim]
        2. Polynomial CRT decomposition into K channels via PolynomialCoprimeConfig
        3. Each channel reshaped to [n, n] matrix
        4. Projected to GL(n) via matrix exponential
    """

    def __init__(self, config: CodecConfig, poly_config: PolynomialCoprimeConfig):
        super().__init__()
        self.config = config
        self.n = config.n
        self.K = config.K
        self.poly_config = poly_config

        # Character embedding (ASCII 0-127 + padding)
        self.char_embed = nn.Embedding(128, config.text_embed_dim, padding_idx=0)

        # Per-channel projectors: embed_dim  n*n
        self.channel_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.text_embed_dim, config.n * config.n),
                nn.Tanh()
            )
            for _ in range(config.K)
        ])
        # Canonical CAQ: dim = n*n
        self.caq = ContextAwareQuantizer(dim=config.n * config.n, max_depth=config.degree)

    def forward(self, text: str) -> torch.Tensor:
        """
        Project text to K residue matrices.

        Args:
            text: Input string

        Returns:
            residues: [K, n, n]  each R_k  GL(n)
        """
        device = self.char_embed.weight.device

        # 1. Encode text as character indices
        char_ids = torch.tensor(
            [ord(c) % 128 for c in text], dtype=torch.long, device=device
        )
        if len(char_ids) == 0:
            char_ids = torch.tensor([0], dtype=torch.long, device=device)

        # 2. Character embeddings  pooled representation
        embeddings = self.char_embed(char_ids)  # [len, embed_dim]
        pooled = embeddings.mean(dim=0)          # [embed_dim]

        # 3. Per-channel projection with polynomial modulation
        residues = []
        for k in range(self.K):
            # Position-dependent modulation via PolynomialCoprimeConfig
            t_norm = torch.tensor([len(text) / 1000.0], device=device).clamp(-1, 1)
            phi_k = self.poly_config.evaluate_polynomial(k, t_norm)
            modulated = pooled * (1.0 + 0.1 * phi_k)

            # Project to nn matrix
            flat_matrix = self.channel_projectors[k](modulated)  # [n*n]
            
            # Apply Context-Aware Quantization (CAQ)
            quantized_flat, _ = self.caq(flat_matrix.unsqueeze(0))
            matrix = quantized_flat.view(self.n, self.n)

            # Project to GL(n) via matrix exponential (Group Theory Invariant)
            gl_matrix = torch.matrix_exp(matrix)
            residues.append(gl_matrix)

        return torch.stack(residues)  # [K, n, n]


# =============================================================================
# Gyroid Image Projector
# =============================================================================

class GyroidImageProjector(nn.Module):
    """
    Project an image (or image-like tensor) into K residue matrices via
    gyroid surface sampling at polynomial-derived frequencies.

    I  {G_k(I)}_{k=1..K}, where each G_k  GL(n).

    Process:
        1. Evaluate gyroid surface at polynomial frequency k
        2. Convolve 2D slice of gyroid with image features
        3. Reshape to [n, n] and project to GL(n) via matrix exponential
    """

    def __init__(self, config: CodecConfig, poly_config: PolynomialCoprimeConfig):
        super().__init__()
        self.config = config
        self.n = config.n
        self.K = config.K
        self.gyroid = GyroidSurface(
            config.gyroid_resolution,
            config.gyroid_periods,
            poly_config=poly_config,
            device=config.device
        )
        
        # Conformal mapping (Log-Polar foveal unrolling) for Scale/Rotation invariance
        self.conformal_wrap = ConformalLogPolarProjector(
            resolution_r=config.gyroid_resolution, 
            resolution_theta=config.gyroid_resolution
        ) if config.use_conformal_mapping else None

        # Mandelbulb Recursive Embedding integration (MGDAS co-processing)
        if getattr(config, 'use_mandelbulb_prefold', False):
            from src.augmentation.mandelbulb_gyroidic_augmenter import MandelbulbEmbedder
            self.mandelbulb_embedder = MandelbulbEmbedder(
                power=getattr(config, 'mandelbulb_power', 8),
                max_iterations=50
            )
        else:
            self.mandelbulb_embedder = None

        # Per-channel projection from gyroid features to GL(n)
        self.channel_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.n * config.n, config.n * config.n),
                nn.Tanh()
            )
            for _ in range(config.K)
        ])
        self.caq = ContextAwareQuantizer(dim=config.n * config.n, max_depth=config.degree)

    def forward(
        self,
        image: Optional[torch.Tensor] = None,
        unified_spectral_signature: Optional[torch.Tensor] = None,
        image_fingerprint: Optional[torch.Tensor] = None,
        audio_harmonics: Optional[torch.Tensor] = None,
        use_mandelbulb_prefold: Optional[bool] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Project image to K residue matrices.

        Args:
            image: Optional [H, W] or [C, H, W] image tensor.
                   If None, uses the gyroid field itself as the "image"
                   (self-referential encoding).
            unified_spectral_signature: Optional 1D signature tensor.
            image_fingerprint: Optional 1D fingerprint tensor.
            audio_harmonics: Optional 1D harmonics tensor.
            use_mandelbulb_prefold: If True, folds signal through MandelbulbEmbedder.

        Returns:
            residues: [K, n, n]  each G_k \in GL(n)
            berry_phases: [K]  accumulated chiral twist
        """
        # Resolve dynamic inputs
        img_input = image
        if img_input is None:
            img_input = unified_spectral_signature
        if img_input is None:
            img_input = image_fingerprint
        if img_input is None:
            img_input = audio_harmonics

        # Direct projection of structured multimodal fingerprint dicts (Chromata, Geometrize, Multi-Basis)
        if isinstance(img_input, dict):
            from src.codec.vision_utilities import project_multimodal_fingerprint_to_96
            img_input = project_multimodal_fingerprint_to_96(img_input).to(self.config.device)


        # Synergistic Mandelbulb-Gyroidic prefolding stage
        apply_mandelbulb = use_mandelbulb_prefold if use_mandelbulb_prefold is not None else (self.mandelbulb_embedder is not None)
        if img_input is not None and apply_mandelbulb:
            try:
                from src.augmentation.mandelbulb_gyroidic_augmenter import MandelbulbEmbedder
                embedder = self.mandelbulb_embedder or MandelbulbEmbedder(
                    power=getattr(self.config, 'mandelbulb_power', 8),
                    max_iterations=50
                )
                if img_input.dim() == 1:
                    m_in = img_input.unsqueeze(0)
                    m_out = embedder(m_in).squeeze(0)
                    # Blend original with Mandelbulb harmonics to enrich spectral depth
                    if m_out.numel() >= img_input.numel():
                        img_input = 0.7 * img_input + 0.3 * m_out[:img_input.numel()]
                elif img_input.dim() == 2:
                    h, w = img_input.shape
                    m_in = img_input.view(1, -1)
                    m_out = embedder(m_in).squeeze(0)
                    if m_out.numel() >= h * w:
                        img_input = 0.7 * img_input + 0.3 * m_out[:h * w].view(h, w)
            except Exception:
                pass

        residues = []
        berry_phases = []
        for k in range(self.K):
            # 1. Get 2D gyroid slice at channel k
            gyroid_slice = self.gyroid.evaluate_2d_slice(k)  # [res, res]

            # 2. Modulate with image if provided
            if img_input is not None:
                is_1d = img_input.dim() == 1
                img_input_dev = img_input.to(gyroid_slice.device, gyroid_slice.dtype)
                img_2d = self._prepare_image(img_input_dev).to(gyroid_slice.device, gyroid_slice.dtype)  # [res, res]
                
                # Check clustering of visual features
                from src.core.martinova_correlation import compute_bounded_correlation
                visual_corr_input = img_2d.unsqueeze(-1) if img_2d.dim() == 2 else img_2d
                visual_corr = compute_bounded_correlation(visual_corr_input).mean().item()
                
                # Map highly clustered visual features into high-curvature saddle points of the gyroid (G=0, high gradient)
                dy, dx = torch.gradient(img_2d if not is_1d else img_2d.float())
                gy, gx = torch.gradient(gyroid_slice)
                
                if visual_corr > 0.5:
                    grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
                    saddle_weight = torch.exp(-torch.abs(gyroid_slice)) * grad_mag
                    saddle_weight = saddle_weight / (saddle_weight.max() + 1e-8)
                    # Bias/amplify clustered features at the saddle points
                    img_2d = img_2d * (1.0 + 1.5 * saddle_weight * visual_corr)
                    print(f" [CODEC] Clustered visual features detected (corr={visual_corr:.3f}). Mapping to high-curvature saddle points.")
                
                modulated = gyroid_slice * img_2d
                
                # Compute Chiral Groupoid Anisotropy (Berry Phase analog)
                # Calculates the geometric twist of image gradients across the gyroid slice
                if is_1d:
                    # Bridge: For 1D spectral residues, twist is modal gradient
                    twist = (img_input_dev.diff().mean() * gyroid_slice.mean()).clamp(-1.0, 1.0)
                else:
                    # Cross product proxy for 2D gradients (curl-like twist)
                    twist = (dx * gy - dy * gx).mean()
                berry_phases.append(twist)
            else:
                modulated = gyroid_slice
                berry_phases.append(torch.tensor(0.0, device=self.config.device))


            # 3. Downsample to nn via adaptive average
            downsampled = self._adaptive_pool(modulated, self.n)  # [n, n]

            # 4. Project through learned layer
            proj_dev = next(self.channel_projectors[k].parameters()).device
            flat = downsampled.reshape(-1).to(proj_dev)  # [n*n]
            projected = self.channel_projectors[k](flat)  # [n*n]
            
            # Apply CAQ
            quantized_flat, _ = self.caq(projected.unsqueeze(0))
            matrix = quantized_flat.view(self.n, self.n)

            # Project to GL(n) via matrix exponential (Group Theory Invariant)
            gl_matrix = torch.matrix_exp(torch.tanh(matrix))
            residues.append(gl_matrix)

        return torch.stack(residues), torch.stack(berry_phases)  # [K, n, n], [K]

    def _prepare_image(self, image: torch.Tensor) -> torch.Tensor:
        """Resize/reshape image to match gyroid resolution."""
        # Handle 1D Spectral Residues (Zero-Mock Path)
        if image.dim() == 1:
            # Reorganize data to group identical/similar values (BWT-like permutation)
            # to make repetitive/spatial patterns apparent for the subsequent stages
            image, _ = torch.sort(image)
            
            # Reshape 1D [24] or [96] into a square Spectral Landscape
            n_in = image.size(0)
            res_side = int(math.ceil(math.sqrt(n_in)))
            
            # Pad to square using Fractal (Reflective) Padding
            target_size = res_side ** 2
            if n_in < target_size:
                image = fractal_pad(image, target_size)
            
            image = image.view(res_side, res_side)
            # Bilinear upsample to gyroid resolution
            image = F.interpolate(image.unsqueeze(0).unsqueeze(0), 
                                size=(self.gyroid.resolution, self.gyroid.resolution), 
                                mode='bilinear', align_corners=False).squeeze()
            return image

        # Handle channel dimension
        if image.dim() == 3:
            image = image.mean(dim=0)  # Average over channels  [H, W]

        # Apply Conformal Escher Mapping if enabled
        if self.conformal_wrap is not None:
            # Transforms Scale -> Shift_X, Rotation -> Shift_Y
            print(" [PIPELINE] CONFORMAL ESCHER LOG-POLAR mapping applied.")
            image = self.conformal_wrap(image)

        # Resize to gyroid resolution
        res = self.config.gyroid_resolution
        if image.shape != (res, res):
            image = nn.functional.interpolate(
                image.unsqueeze(0).unsqueeze(0).float(),
                size=(res, res),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)

        return image

    def _adaptive_pool(self, tensor: torch.Tensor, target_size: int) -> torch.Tensor:
        """Downsample 2D tensor to target_size  target_size."""
        return nn.functional.adaptive_avg_pool2d(
            tensor.unsqueeze(0).unsqueeze(0),
            (target_size, target_size)
        ).squeeze(0).squeeze(0)


# =============================================================================
# Non-Abelian Combiner
# =============================================================================

class NonAbelianCombiner:
    """
    Combine text and image residues via non-commutative matrix multiplication.

    E(T, I) = CRT({R_k(T)  G_k(I)}_{k=1..K})

    The product R_k  G_k is matrix multiplication in GL(n), which is
    NON-COMMUTATIVE: R_k  G_k  G_k  R_k in general.

    This means:
        encode(text, image)  encode(image, text)
        The encoding path MATTERS.
    """

    @staticmethod
    def _bch_approx(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Baker-Campbell-Hausdorff (BCH) Formula approximation for Lie Algebra diagnostic.
        Z = log(exp(X)exp(Y))  X + Y + 0.5[X, Y]
        """
        # Commutator [X, Y] = XY - YX
        commutator = torch.matmul(X, Y) - torch.matmul(Y, X)
        return X + Y + 0.5 * commutator

    @staticmethod
    def combine(
        text_residues: torch.Tensor,
        image_residues: torch.Tensor
    ) -> torch.Tensor:
        """
        Non-abelian combination: Standard Group Multiplication in GL(n).
        """
        return torch.bmm(text_residues, image_residues)

    @staticmethod
    def combine_reverse(
        text_residues: torch.Tensor,
        image_residues: torch.Tensor
    ) -> torch.Tensor:
        """
        Reversed combination: G_k(I)  R_k(T).
        """
        return torch.bmm(image_residues, text_residues)

    @staticmethod
    def commutativity_gap(
        text_residues: torch.Tensor,
        image_residues: torch.Tensor
    ) -> float:
        """
        Measure non-commutativity: ||RG - GR||_F / ||RG||_F

        Returns 0 if commutative (abelian), >0 if non-commutative.
        """
        forward = torch.bmm(text_residues, image_residues)
        reverse = torch.bmm(image_residues, text_residues)
        gap = torch.norm(forward - reverse).item()
        eps = torch.finfo(forward.dtype).eps
        scale = torch.norm(forward).item() + eps
        return gap / scale


# =============================================================================
# CRT Reconstruction Bridge
# =============================================================================

class CodecCRTBridge:
    """
    Bridge between codec's [K, n, n] channel matrices and the
    existing PolynomialCRT reconstruction system.

    Instead of reimplementing CRT, we reshape the codec's matrix channels
    into the [batch, K, D] residue distribution format expected by
    PolynomialCRT.forward(), delegate reconstruction, then reshape back.

    This ensures the codec uses the project's canonical CRT implementation
    with proper majority-symbol and modal consensus reconstruction.
    """

    def __init__(self, poly_config: PolynomialCoprimeConfig):
        self.crt = PolynomialCRT(poly_config, use_soft_reconstruction=True)

    def reconstruct(self, channel_matrices: torch.Tensor) -> torch.Tensor:
        """
        CRT reconstruction from K channel matrices via PolynomialCRT.

        Args:
            channel_matrices: [K, n, n]

        Returns:
            reconstructed: [n, n]
        """
        K, n, _ = channel_matrices.shape

        # Reshape [K, n, n]  [n, K, n] to treat each row as a "batch" sample
        # with K residue channels of dimension n
        reshaped = channel_matrices.permute(1, 0, 2)  # [n, K, n]

        # Delegate to canonical PolynomialCRT
        # We use 'expectation' mode to ensure differentiability for training
        reconstructed = self.crt.forward(
            reshaped,
            mode='expectation',
            return_diagnostics=False
        )  # [n, n]

        return reconstructed

    def reconstruct_inverse(self, channel_matrices: torch.Tensor) -> torch.Tensor:
        """
        CRT-inverse: reconstruct from per-channel matrices independently.
        Used for computing the separable component.

        Uses PolynomialCRT with modal consensus for stability.

        Args:
            channel_matrices: [K, n, n]

        Returns:
            separable: [n, n]
        """
        K, n, _ = channel_matrices.shape
        reshaped = channel_matrices.permute(1, 0, 2)  # [n, K, n]

        reconstructed = self.crt.forward(
            reshaped,
            mode='modal',
            return_diagnostics=False
        )  # [n, n]

        return reconstructed


# =============================================================================
# Residue Extractor
# =============================================================================

class ResidueExtractor:
    """
    Extract the irreducible text-image residue.

    Residue = E(T,I) - CRT_inv({R_k(T)})  CRT_inv({G_k(I)})

    Non-zero residue means text and image are ENTANGLED  there is
    structure in the joint encoding that cannot be decomposed into
    independent "text part" and "image part."

    The  is outer product of the two independently-reconstructed
    matrices, projected back to [n, n].
    """

    @staticmethod
    def extract(
        combined_encoding: torch.Tensor,
        text_residues: torch.Tensor,
        image_residues: torch.Tensor,
        reconstructor: CodecCRTBridge
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the irreducible residue.

        Args:
            combined_encoding: [n, n]  E(T, I) 
            text_residues:  [K, n, n]
            image_residues: [K, n, n]
            reconstructor: CRT bridge instance

        Returns:
            residue: [n, n]  the irreducible entanglement
            diagnostics: dict with residue metrics
        """
        # Reconstruct text-only and image-only
        text_only = reconstructor.reconstruct_inverse(text_residues)    # [n, n]
        image_only = reconstructor.reconstruct_inverse(image_residues)  # [n, n]

        # Separable component: text  image (matrix multiplication as outer product proxy)
        separable = torch.mm(text_only, image_only)  # [n, n]

        # Residue: what CANNOT be separated
        residue = combined_encoding - separable

        # Diagnostics
        residue_norm = torch.norm(residue).item()
        encoding_norm = torch.norm(combined_encoding).item()
        separable_norm = torch.norm(separable).item()

        # Entanglement ratio: measures how much of the combined cross-modal encoding
        # cannot be separated into independent media components.
        # R_entangle = ||Residue|| / ||Combined||
        eps = torch.finfo(combined_encoding.dtype).eps
        entanglement_ratio = residue_norm / (encoding_norm + eps)

        # Spectral analysis of residue using von Neumann entropy
        # Calculated directly on the normalized singular values (SVD) of the residue matrix.
        # Measures the entropic complexity of the cross-modal entanglement.
        svd_vals = torch.linalg.svdvals(residue)
        eps = torch.finfo(svd_vals.dtype).eps
        spectral_entropy = -(
            (svd_vals / (svd_vals.sum() + eps)) *
            torch.log(svd_vals / (svd_vals.sum() + eps) + eps)
        ).sum().item()

        diagnostics = {
            'residue_norm': residue_norm,
            'encoding_norm': encoding_norm,
            'separable_norm': separable_norm,
            'entanglement_ratio': entanglement_ratio,
            'spectral_entropy': spectral_entropy,
            'rank_estimate': (svd_vals > torch.finfo(svd_vals.dtype).eps * 100).sum().item(),
        }

        return residue, diagnostics


# =============================================================================
# Structural Entanglement Gate
# =============================================================================

class StructuralEntanglementGate:
    """
    Structural Entanglement Gate: measures cross-modal residue structure.

    Per the Chinese Room Doctrine (PHILOSOPHY.md 6), this gate does NOT
    claim to assess "understanding." It measures structural entanglement 
    the irreducible topological residue between modalities. Whether this
    constitutes comprehension is a category error; we only report
    admissibility of the encoding's structural coherence.

    The gate acts as an ADMISSIBILITY FILTER:
        - Admissible: sufficient cross-modal structure exists
        - Inadmissible: encoding is separable (no cross-modal structure)
    """

    def __init__(self, entanglement_threshold: float = 0.1):
        """
        Args:
            entanglement_threshold: Minimum entanglement ratio for admissibility.
                Below this, the encoding is structurally separable.
        """
        self.threshold = entanglement_threshold

    def evaluate(
        self,
        residue: torch.Tensor,
        diagnostics: Dict[str, float]
    ) -> Dict[str, Union[bool, float, str]]:
        """
        Evaluate structural admissibility of the encoding.

        Args:
            residue: [n, n] irreducible residue
            diagnostics: From ResidueExtractor

        Returns:
            gate_result: dict with admissibility verdict and structural metrics
        """
        entanglement = diagnostics.get('entanglement_ratio', 0.0)
        spectral_entropy = diagnostics.get('spectral_entropy', 0.0)
        rank = diagnostics.get('rank_estimate', 0)

        is_admissible = entanglement > self.threshold

        # Structural interpretation (no comprehension claims)
        if entanglement < 0.01:
            structural_state = "Separable: modalities encode independently (no cross-modal structure)"
        elif entanglement < self.threshold:
            structural_state = "Weakly entangled: minimal cross-modal residue structure"
        elif entanglement < 0.5:
            structural_state = "Entangled: significant irreducible cross-modal structure"
        else:
            structural_state = "Strongly entangled: deep cross-modal structural coherence"

        return {
            'is_admissible': is_admissible,
            'entanglement_ratio': entanglement,
            'spectral_entropy': spectral_entropy,
            'residue_rank': rank,
            'structural_state': structural_state,
        }


# =============================================================================
# Main Codec: GyroidicCodec
# =============================================================================

class GyroidicCodec(nn.Module):
    """
    Non-Abelian Gyroidic Image Codec.

    Full pipeline:
        1. Text  R_k(T) via polynomial CRT decomposition
        2. Image  G_k(I) via gyroid surface sampling
        3. Combine: E_k = R_k  G_k (non-commutative)
        4. Reconstruct: E = CRT({E_k}) via PolynomialCRT
        5. Extract residue: Res = E - CRT_inv(R)  CRT_inv(G)
        6. Structural Entanglement Gate: admissibility of cross-modal structure

    Usage:
        codec = GyroidicCodec(CodecConfig(K=5, n=8))
        result = codec.encode("hello world")
        result = codec.encode("hello world", image_tensor)
        gap = codec.verify_non_commutativity("hello", image)
    """

    def __init__(self, config: Optional[CodecConfig] = None):
        super().__init__()
        self.config = config or CodecConfig()

        # Create PolynomialCoprimeConfig  mandatory, no silent fallback
        self.poly_config = PolynomialCoprimeConfig(
            k=self.config.K,
            degree=self.config.degree,
            basis_type=self.config.basis_type,
            learnable=False,  # Codec uses fixed polynomial basis
            use_saturation=self.config.use_saturation,
            device=self.config.device,
        )

        # Core components
        self.text_projector = TextResidueProjector(self.config, self.poly_config)
        self.image_projector = GyroidImageProjector(self.config, self.poly_config)
        self.combiner = NonAbelianCombiner()
        self.crt_bridge = CodecCRTBridge(self.poly_config)
        self.residue_extractor = ResidueExtractor()
        self.entanglement_gate = StructuralEntanglementGate()
        
        # Modular Resolve (Gap B Integration)
        self.modular_rns = ModularVirtualizationLayer(dim=self.config.n * self.config.n)

    def encode(
        self,
        text: str,
        image: Optional[torch.Tensor] = None,
        commutativity: str = 'text_first',
        unified_spectral_signature: Optional[torch.Tensor] = None,
        image_fingerprint: Optional[torch.Tensor] = None,
        audio_harmonics: Optional[torch.Tensor] = None,
        use_mandelbulb_prefold: Optional[bool] = None
    ) -> EncodingResult:
        """
        Encode a text-image pair into Non-Abelian CRT residue space.

        Args:
            text: Input text string
            image: Optional image tensor [H,W] or [C,H,W].
                   If None, uses gyroid self-reference.
            commutativity: 'media_first' (M*T), 'text_first' (T*M), or 'symmetric' (Mean).
            unified_spectral_signature: Optional 1D signature tensor.
            image_fingerprint: Optional 1D fingerprint tensor.
            audio_harmonics: Optional 1D harmonics tensor.
            use_mandelbulb_prefold: If True, applies Mandelbulb fractal folding to the visual/spectral signal.

        Returns:
            EncodingResult with full encoding diagnostics
        """
        # 1. Text -> residues
        text_residues = self.text_projector(text)      # [K, n, n]

        # 2. Image -> residues and berry phases (with affordance-gated Mandelbulb prefold)
        eff_mandelbulb = use_mandelbulb_prefold
        codec_batch_gauge = 1.0
        try:
            from src.core.hardware_monitor import get_typed_affordance, ComputeAffordanceType
            batch_aff = get_typed_affordance(ComputeAffordanceType.COMPUTE_BATCH)
            codec_batch_gauge = batch_aff.gauge
            if use_mandelbulb_prefold and not batch_aff.is_admissible:
                eff_mandelbulb = False
        except Exception:
            pass

        image_residues, berry_phases = self.image_projector(
            image=image,
            unified_spectral_signature=unified_spectral_signature,
            image_fingerprint=image_fingerprint,
            audio_harmonics=audio_harmonics,
            use_mandelbulb_prefold=eff_mandelbulb
        )    # [K, n, n], [K]

        # 3. Non-abelian combination
        if commutativity == 'media_first':
            # Reverse order: Image residues act on Text residues (M * T)
            combined_channels = self.combiner.combine_reverse(text_residues, image_residues)
        elif commutativity == 'symmetric':
            # Symmetric combination: Average of both orders to minimize bias
            fwd = self.combiner.combine(text_residues, image_residues)
            rev = self.combiner.combine_reverse(text_residues, image_residues)
            combined_channels = (fwd + rev) * 0.5
        else:
            # Default: Text residues act on Image residues (T * M)
            combined_channels = self.combiner.combine(text_residues, image_residues)

        # 4. CRT reconstruction via PolynomialCRT
        encoded = self.crt_bridge.reconstruct(combined_channels)  # [n, n]

        # 5. Extract residue
        residue, res_diagnostics = self.residue_extractor.extract(
            encoded, text_residues, image_residues, self.crt_bridge
        )

        # 6. Commutativity gap
        comm_gap = self.combiner.commutativity_gap(text_residues, image_residues)

        # 7. Modular Congruence (Prime-based RNS check)
        # Check digit-pattern congruence in the modular torus
        text_flat = text_residues.mean(dim=0).flatten()
        image_flat = image_residues.mean(dim=0).flatten()
        mod_congruence = 1.0 - (self.modular_rns.fast_congruence_check(text_flat.unsqueeze(0), image_flat.unsqueeze(0), tolerance=1.0) if hasattr(self, 'modular_rns') else 0.0)

        # 8. Structural Entanglement Gate (admissibility, not comprehension)
        gate_result = self.entanglement_gate.evaluate(residue, res_diagnostics)

        # Combine all diagnostics
        diagnostics = {
            **res_diagnostics,
            **gate_result,
            'commutativity_gap': comm_gap,
            'modular_congruence': mod_congruence,
        }

        return EncodingResult(
            encoded=encoded,
            text_residues=text_residues,
            image_residues=image_residues,
            residue=residue,
            commutativity_gap=comm_gap,
            modular_congruence=mod_congruence,
            berry_phases=berry_phases,
            diagnostics=diagnostics,
        )

    def verify_non_commutativity(
        self,
        text: str,
        image: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Verify that the encoding is genuinely non-commutative.

        Computes E(T,I) and E(I,T) (reversed order) and measures
        the difference. A non-zero gap proves non-abelian structure.

        Args:
            text: Input text
            image: Optional image tensor

        Returns:
            Dict with commutativity metrics
        """
        text_residues = self.text_projector(text)
        image_residues, _ = self.image_projector(image)

        # Forward: R  G
        forward = self.combiner.combine(text_residues, image_residues)
        forward_recon = self.crt_bridge.reconstruct(forward)

        # Reverse: G  R
        reverse = self.combiner.combine_reverse(text_residues, image_residues)
        reverse_recon = self.crt_bridge.reconstruct(reverse)

        # Metrics
        gap = self.combiner.commutativity_gap(text_residues, image_residues)
        recon_gap = torch.norm(forward_recon - reverse_recon).item()
        determinant_diff = abs(
            torch.det(forward_recon).item() - torch.det(reverse_recon).item()
        )

        return {
            'channel_gap': gap,
            'reconstruction_gap': recon_gap,
            'determinant_diff': determinant_diff,
            'is_non_abelian': gap > torch.finfo(torch.tensor(gap).dtype).eps * 100,
        }
    
    def encode_batch(
        self,
        texts: List[str],
        images: Optional[List[torch.Tensor]] = None
    ) -> List[EncodingResult]:
        """Encode multiple text-image pairs."""
        results = []
        for i, text in enumerate(texts):
            image = images[i] if images and i < len(images) else None
            results.append(self.encode(text, image))
        return results

    def augment_and_encode(
        self,
        text: str,
        image: Optional[torch.Tensor] = None,
        augmentation_factor: int = 1,
        chromatic_mode: str = 'pink',
        commutativity: str = 'text_first'
    ) -> EncodingResult:
        """
        Cooperative single-call integration of MandelbulbAugmenter and GyroidicCodec.
        Applies Mandelbulb-Gyroidic fractal augmentation to the visual/spectral signal,
        then encodes the resulting structured manifold into CRT residue space.
        """
        from src.augmentation.mandelbulb_gyroidic_augmenter import MandelbulbGyroidicAugmenter, AugmentationConfig
        
        proc_img = image
        if proc_img is not None:
            augmenter = MandelbulbGyroidicAugmenter(
                AugmentationConfig(mandelbulb_power=getattr(self.config, 'mandelbulb_power', 8))
            )
            # Ensure 2D format [batch, dim] for augmenter
            in_t = proc_img.unsqueeze(0) if proc_img.dim() == 1 else proc_img
            if in_t.dim() > 2:
                in_t = in_t.view(1, -1)
            aug_t, _ = augmenter(in_t, augmentation_factor=augmentation_factor, chromatic_mode=chromatic_mode)
            proc_img = aug_t[:proc_img.numel()].view_as(proc_img) if proc_img.dim() <= 2 else aug_t
            
        return self.encode(
            text=text,
            image=proc_img,
            commutativity=commutativity,
            use_mandelbulb_prefold=True
        )

    def compute_mutual_information_proxy(
        self,
        result: EncodingResult
    ) -> float:
        """
        Estimate mutual information between text and image modalities
        via the residue structure.

        MI  log(1 + entanglement_ratio)  spectral_entropy(residue)

        This is a structural proxy, not true MI  but correlates with
        cross-modal structure that cannot be factored.
        """
        ent = result.diagnostics.get('entanglement_ratio', 0.0)
        se = result.diagnostics.get('spectral_entropy', 0.0)
        return math.log1p(ent) * se

    def compress_residue_stream(
        self,
        result: EncodingResult,
        quant_levels: int = 32,
        use_predictive_arithmetic: bool = True,
    ) -> Dict[str, Union[int, float, bytes, Dict]]:
        """
        Compress the irreducible CRT residue matrix using the canonical
        HuffmanEntropyCodec (Huffman prefix coding + Context-Adaptive Predictive
        Arithmetic Coding with online deterministic adaptation).
        """
        from src.core.huffman_entropy import HuffmanEntropyCodec

        flat = result.residue.detach().float().flatten()
        if flat.numel() == 0:
            return {"total_symbols": 0, "bits_per_symbol": 0.0, "roundtrip_exact": True}

        r_min = float(flat.min().item())
        r_max = float(flat.max().item())
        span = max(1e-6, r_max - r_min)
        levels = max(2, int(quant_levels))
        symbols = [
            max(0, min(levels - 1, int(round(((float(v) - r_min) / span) * (levels - 1)))))
            for v in flat.tolist()
        ]

        huff_bytes, huff_meta = HuffmanEntropyCodec.encode_symbols(symbols)
        out: Dict[str, Union[int, float, bytes, Dict]] = {
            "total_symbols": len(symbols),
            "huffman_bits": int(huff_meta.get("total_bits", 0)),
            "huffman_shannon_entropy": float(huff_meta.get("shannon_entropy", 0.0)),
            "huffman_avg_code_length": float(huff_meta.get("avg_code_length", 0.0)),
            "huffman_payload_bytes": len(huff_bytes),
        }
        if use_predictive_arithmetic:
            arith_bytes, arith_meta = HuffmanEntropyCodec.encode_predictive_arithmetic(
                symbols, online_adapt=True
            )
            decoded = HuffmanEntropyCodec.decode_predictive_arithmetic(arith_bytes, arith_meta)
            out.update({
                "arithmetic_bits": int(arith_meta.get("total_bits", 0)),
                "arithmetic_bits_per_symbol": float(arith_meta.get("bits_per_symbol", 0.0)),
                "arithmetic_cross_entropy": float(arith_meta.get("shannon_cross_entropy", 0.0)),
                "online_adaptation_gain_bits": float(arith_meta.get("online_adaptation_gain_bits", 0.0)),
                "arithmetic_payload_bytes": len(arith_bytes),
                "roundtrip_exact": bool(decoded == symbols),
            })
        return out


# =============================================================================
# Convenience factory
# =============================================================================

def create_codec(
    K: int = 5,
    n: int = 8,
    resolution: int = 32,
    device: str = 'cpu'
) -> GyroidicCodec:
    """
    Create a GyroidicCodec with sensible defaults.

    Args:
        K: Number of CRT channels (more = richer encoding)
        n: Matrix dimension (larger = more expressive GL(n))
        resolution: Gyroid sampling resolution
        device: PyTorch device

    Returns:
        Configured GyroidicCodec instance
    """
    config = CodecConfig(K=K, n=n, gyroid_resolution=resolution, device=device)
    return GyroidicCodec(config)

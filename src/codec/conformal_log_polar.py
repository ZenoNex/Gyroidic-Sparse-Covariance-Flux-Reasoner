"""
Conformal Log-Polar Projector.

Implements the $f(z) = \\log(z)$ foveal unrolling inspired by M.C. Escher's Print Gallery
and mammalian retinal mapping.

Applying this complex conformal map to a continuous Euclidean image transforms:
1. Scaling (Zooming in/out) -> Horizontal Translation in log space
2. Rotation (Spinning) -> Vertical Translation in log space

By feeding this Log-Polar representation into the Gyroidic Codec, the Reasoner 
achieves strict Scale and Rotation Invariance organically, as the operations 
merely slide the topological invariants along the manifold.
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

class ConformalLogPolarProjector(nn.Module):
    """
    Applies the Conformal Log-Polar wrap to Euclidean image tensors.
    """
    def __init__(self, resolution_r: int = 64, resolution_theta: int = 64):
        """
        Args:
            resolution_r: Resolution along the logarithmic radial axis (horizontal log-space)
            resolution_theta: Resolution along the angular axis (vertical log-space)
        """
        super().__init__()
        self.res_r = resolution_r
        self.res_theta = resolution_theta

    def compute_high_precision_polar_grid(
        self,
        max_r: float = 16.0,
        precision_bits: int = 256,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute high-precision conformal log-polar rotation coordinates (r * cos(theta),
        r * sin(theta)) using Yekaterina Karatsuba's FEE binary splitting for Siegel
        E-functions (exp, cos, sin) when precision_bits >= 128.
        """
        if precision_bits < 128:
            log_r = torch.linspace(0.0, math.log(max(1.0 + 1e-6, max_r)), self.res_r, device=device)
            theta = torch.linspace(0.0, 2.0 * math.pi, self.res_theta, device=device)
            lr_g, th_g = torch.meshgrid(log_r, theta, indexing='ij')
            r_g = torch.exp(lr_g)
            return r_g * torch.cos(th_g), r_g * torch.sin(th_g)

        from src.core.number_theoretic_stabilizer import NumberTheoreticStabilizer
        nts = NumberTheoreticStabilizer(state_dim=max(4, self.res_r), precision_bits=precision_bits)
        scale = float(1 << precision_bits)
        max_lr = math.log(max(1.0 + 1e-6, max_r))
        r_vals = []
        for i in range(self.res_r):
            lr_num = int(round((i / max(1, self.res_r - 1)) * max_lr * 65536))
            exp_scaled, _ = nts.fee_evaluate_siegel_efunction("exp", lr_num, 65536, precision_bits=precision_bits)
            r_vals.append(exp_scaled / scale)
        cos_vals = []
        sin_vals = []
        for j in range(self.res_theta):
            # Rational approximation of 2*pi*j/res_theta with 2^20 denominator
            th_num = int(round((2.0 * math.pi * j / max(1, self.res_theta)) * 1048576))
            c_scaled, _ = nts.fee_evaluate_siegel_efunction("cos", th_num, 1048576, precision_bits=precision_bits)
            s_scaled, _ = nts.fee_evaluate_siegel_efunction("sin", th_num, 1048576, precision_bits=precision_bits)
            cos_vals.append(c_scaled / scale)
            sin_vals.append(s_scaled / scale)

        r_t = torch.tensor(r_vals, dtype=torch.float64, device=device).unsqueeze(1)
        c_t = torch.tensor(cos_vals, dtype=torch.float64, device=device).unsqueeze(0)
        s_t = torch.tensor(sin_vals, dtype=torch.float64, device=device).unsqueeze(0)
        return r_t * c_t, r_t * s_t

    def forward(self, image: torch.Tensor, center: Optional[Tuple[float, float]] = None) -> torch.Tensor:
        """
        Unrolls a Cartesian image [C, H, W] or [H, W] into its Log-Polar representation.

        Args:
            image: Input spatial tensor
            center: Optional (cy, cx) focal point. Defaults to image center.

        Returns:
            log_polar_image: [C, res_r, res_theta] (or [res_r, res_theta])
        """
        is_2d = image.dim() == 2
        if is_2d:
            image = image.unsqueeze(0)  # [1, H, W]

        C, H, W = image.shape
        device = image.device

        # Determine geometric center
        cy = center[0] if center is not None else (H - 1) / 2.0
        cx = center[1] if center is not None else (W - 1) / 2.0

        # Max radius to cover the image (guard 1x1 images against log(0)/ValueError)
        max_r = max(1.0 + 1e-6, math.sqrt(cy**2 + cx**2))

        # Create Log-polar grid
        # log_r ranges from a small value (to avoid log(0)) up to log(max_r)
        min_log_r = math.log(1.0) # Assume center 1 pixel is the singularity hole
        max_log_r = math.log(max_r)
        
        log_r = torch.linspace(min_log_r, max_log_r, self.res_r, device=device)
        theta = torch.linspace(0, 2 * math.pi, self.res_theta, device=device)

        # Meshgrid in log-polar space
        log_r_grid, theta_grid = torch.meshgrid(log_r, theta, indexing='ij')

        # Convert back to Cartesian for grid_sample mapping
        # r = e^(log_r)
        r_grid = torch.exp(log_r_grid)
        x_grid = cx + r_grid * torch.cos(theta_grid)
        y_grid = cy + r_grid * torch.sin(theta_grid)

        # Normalize grid for F.grid_sample [-1, 1] safely when W == 1 or H == 1
        x_norm = (x_grid / max(1, W - 1)) * 2 - 1 if W > 1 else torch.zeros_like(x_grid)
        y_norm = (y_grid / max(1, H - 1)) * 2 - 1 if H > 1 else torch.zeros_like(y_grid)
        
        # [batch=1, H_out, W_out, 2]
        sample_grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)

        # Sample the image
        img_batch = image.unsqueeze(0) # [1, C, H, W]
        unrolled = torch.nn.functional.grid_sample(
            img_batch, 
            sample_grid, 
            mode='bilinear', 
            padding_mode='zeros', 
            align_corners=True
        ).squeeze(0) # [C, res_r, res_theta]

        if is_2d:
            unrolled = unrolled.squeeze(0)

        return unrolled

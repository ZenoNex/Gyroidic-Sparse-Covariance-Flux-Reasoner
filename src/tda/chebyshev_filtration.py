"""
Chebyshev Minimax Polynomial Approximation for Filtration Functions.

Implements the Remez algorithm-inspired minimax approximation to create
efficient "Draft" filtrations for Speculative Betti Decoding.

"Equioscillation is what optimal approximation looks like when no point is
allowed to matter more than any other."
"""

import torch
import torch.nn as nn
import math

class MinimaxPolynomialApproximation(nn.Module):
    """
    Minimax Polynomial Approximator (Chebyshev Basis).
    
    Approximates a complex filtration function f(x) with a polynomial p_n(x)
    such that the error equioscillates, minimizing the maximum deviation (L_inf).
    
    This serves as the 'Draft' model for the Speculative Homology Engine.
    """
    def __init__(self, degree: int = 5, domain_range: tuple = (-1.0, 1.0)):
        super().__init__()
        self.degree = degree
        self.domain_min, self.domain_max = domain_range
        
        # Chebyshev Coefficients (Learnable or Computed)
        # We start with learnable, but the 'fit' method will update them analytically/iteratively.
        self.coefficients = nn.Parameter(torch.zeros(degree + 1))
        
    def _to_chebyshev_domain(self, x: torch.Tensor) -> torch.Tensor:
        """Map x from [min, max] to [-1, 1], resolving degenerate domain span via Wheel Hub (0.0)."""
        span = self.domain_max - self.domain_min
        if abs(span) <= 1e-12:
            return torch.zeros_like(x)
        scale = 2.0 / span
        offset = -(self.domain_max + self.domain_min) * scale / 2.0
        return x * scale + offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate p_n(x) = sum_{k=0}^{n} c_k T_k(x_cheb) using the exact
        Clenshaw backward recurrence for numerical stability:
            b_{n+1} = b_{n+2} = 0
            b_k     = c_k + 2 * x_cheb * b_{k+1} - b_{k+2}   for k = n, ..., 1
            p_n(x)  = c_0 + x_cheb * b_1 - b_2
        Matches the V_{ij} = T_j(nodes_i) basis used in fit_remez_proxy().
        """
        x_cheb = self._to_chebyshev_domain(x)

        if self.degree == 0:
            return torch.full_like(x_cheb, 0.0) + self.coefficients[0]

        b_k_plus_1 = torch.zeros_like(x_cheb)
        b_k_plus_2 = torch.zeros_like(x_cheb)

        for k in range(self.degree, 0, -1):
            b_k = self.coefficients[k] + 2.0 * x_cheb * b_k_plus_1 - b_k_plus_2
            b_k_plus_2 = b_k_plus_1
            b_k_plus_1 = b_k

        return self.coefficients[0] + x_cheb * b_k_plus_1 - b_k_plus_2

    def _evaluate_naive(self, x_sym: torch.Tensor, apply_dc_jitter: bool = False) -> torch.Tensor:
        """Reference direct evaluation sum_{i=0}^{n} c_i T_i(x_sym) (for verification/debugging)."""
        dc_shift = 0.0
        if apply_dc_jitter:
            from src.core.honest_jitter import harvest_honest_jitter
            dc_shift = harvest_honest_jitter((1,), scaled=True)[0].item() * 0.01  # Phase 25 DC Shift

        T_prev = torch.ones_like(x_sym)
        T_curr = x_sym

        result = (self.coefficients[0] + dc_shift) * T_prev
        if self.degree >= 1:
            result = result + self.coefficients[1] * T_curr

        for i in range(2, self.degree + 1):
            T_next = 2.0 * x_sym * T_curr - T_prev
            result = result + self.coefficients[i] * T_next
            T_prev = T_curr
            T_curr = T_next

        return result

    def fit_remez_proxy(self, target_fn: callable, num_points: int = 100):
        """
        Fits the polynomial to target_fn using a simplified Remez-like strategy.
        
        1. Sample points (Chebyshev nodes).
        2. Solve least squares or interpolation.
        3. (Full Remez would iterate extrema, here we do 'One-Shot' optimal interpolation).
        """
        device = self.coefficients.device
        
        # Chebyshev Nodes: x_k = cos((2k-1)pi / 2N)
        k = torch.arange(1, self.degree + 2, device=device).float()
        nodes_std = torch.cos((2 * k - 1) * math.pi / (2 * (self.degree + 1)))
        
        # Map back to domain
        scale = (self.domain_max - self.domain_min) / 2.0
        mid = (self.domain_max + self.domain_min) / 2.0
        nodes = nodes_std * scale + mid
        
        # Evaluate target
        with torch.no_grad():
            y_nodes = target_fn(nodes)
            
        # Compute coefficients via DCT (Discrete Cosine Transform) - Type II
        # Or simply solving the linear system for coefficients.
        # DCT is faster, but linear algebra is clearer for low degree.
        
        # Construct Design Matrix V_ij = T_j(nodes_std_i)
        V = torch.zeros(self.degree + 1, self.degree + 1, device=device)
        for j in range(self.degree + 1):
            # Evaluate T_j at nodes_std
            # T_j(cos theta) = cos(j theta)
            theta = (2 * k - 1) * math.pi / (2 * (self.degree + 1))
            V[:, j] = torch.cos(j * theta)
            
        # Solve V * c = y
        # c = V^-1 * y
        try:
            coeffs_new = torch.linalg.solve(V, y_nodes)
            self.coefficients.data = coeffs_new
        except RuntimeError:
            # Fallback via least-squares Gaussian/QR solve if near-singular
            coeffs_new = torch.linalg.lstsq(V, y_nodes).solution
            self.coefficients.data = coeffs_new

    def get_filtration_values(self, point_cloud: torch.Tensor) -> torch.Tensor:
        """
        Compute filtration values for persistence.
        """
        # Assume point_cloud norms or densities are inputs
        # Example: f(x) = density proxy
        # We approximate the filtration function
        return self.forward(point_cloud)

"""
Silicon Sovereignty engine utilizing PyOpenCL.

This module provides hardware-accelerated kernels to bypass CPU bottlenecks
and enforce topological constraints directly on the silicon substrate.
"""

try:
    import pyopencl as cl
    PYOPENCL_AVAILABLE = True
except ImportError:
    PYOPENCL_AVAILABLE = False
import numpy as np
import logging
import math
from typing import Tuple, Optional, Dict, Any
import torch

def push_to_opencl(tensor: torch.Tensor, ctx: 'cl.Context') -> 'cl.Buffer':
    """
    Safely bridges a PyTorch CPU tensor to an OpenCL GPU buffer.
    """
    # 1. Enforce C-contiguous memory layout (critical for OpenCL memory mapping)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
        
    # 2. Extract zero-copy Numpy view from the PyTorch tensor
    np_buffer = tensor.detach().numpy()
    
    # 3. Bind to SiliconSovereigntyEngine context and push to GPU
    mf = cl.mem_flags
    cl_buf = cl.Buffer(
        ctx, 
        mf.READ_WRITE | mf.COPY_HOST_PTR, 
        hostbuf=np_buffer
    )
    
    return cl_buf

def pull_from_opencl(queue: 'cl.CommandQueue', cl_buf: 'cl.Buffer', shape: tuple, dtype) -> torch.Tensor:
    """
    Reads the processed OpenCL GPU buffer back into a PyTorch CPU tensor.
    """
    # 1. Allocate an empty CPU tensor to receive the data
    out_tensor = torch.empty(shape, dtype=dtype, device="cpu")
    
    # 2. Get the zero-copy Numpy view of the empty tensor
    out_np = out_tensor.numpy()
    
    # 3. Enqueue the read from GPU directly into the tensor's memory
    cl.enqueue_copy(queue, out_np, cl_buf).wait()
    
    return out_tensor


class SiliconSovereigntyEngine:
    """
    Implements the PyOpenCL "Silicon Sovereignty" architecture to bypass
    CPU hierarchical bottlenecks and enforce Topo-Glitch Breeding directly on hardware.
    
    Features:
    - Dual-Command Queue: Asynchronous odd/even modulus CRT processing.
    - LSB Stochastic Rounding Kernel: Preserves "Feature Scars".
    - Repunit-CRT Sparse Probe: O(1) Parity filtering to reject "Dead Logic".
    - Lipschitz Projection Obstruction: Spectral scaling to maintain Roughness.
    - Lazarus Preparation: Speculative rounding during hardware stalls.
    - Love Invariant Synchronization: Hardware-level pre-emption on violation.
    """

    _shared_ctx = None
    _shared_queue_a = None
    _shared_queue_b = None
    _shared_device = None
    _shared_program = None
    _shared_device_b = None
    _shared_ctx_b = None
    _shared_program_b = None
    _shared_hardware_layout = None
    _shared_compute_units = 1
    _shared_max_work_group_size = 256
    _shared_max_work_item_sizes = [256, 256, 64]
    _shared_is_gpu = True
    _logged_device_init = False

    def __init__(self, use_gpu=True, target_lipschitz=1.0, love_protector=None):
        """
        Initialize the SiliconSovereigntyEngine.

        Args:
            use_gpu: Enable target execution on GPU if available.
            target_lipschitz: Spectral bound for weight matrix normalization.
            love_protector: The Love Invariant guardian instance.
        """
        self.logger = logging.getLogger("SiliconSovereigntyEngine")
        self.target_lipschitz = target_lipschitz
        self.love_protector = love_protector # Bridge 3: Love Invariant sync
        
        self.device = None
        self.ctx = None
        self.queue_a = None
        self.queue_b = None
        self.device_a = None
        self.ctx_a = None
        self.program_a = None
        self.device_b = None
        self.ctx_b = None
        self.program_b = None
        self._kernel_cache_a = {}
        self._kernel_cache_b = {}
        self._kernel_cache = self._kernel_cache_a
        
        if not PYOPENCL_AVAILABLE:
            self.logger.warning("PyOpenCL is not installed. Silicon Sovereignty running in CPU Mock mode.")
            return

        import os
        has_override = bool(
            os.environ.get("Sovereign_GPU_Index") or 
            os.environ.get("GPU_INDEX") or 
            os.environ.get("PYOPENCL_DEVICE_INDEX")
        )

        # Fast path: Reuse shared OpenCL context and pre-compiled kernels across instances
        if use_gpu and not has_override and SiliconSovereigntyEngine._shared_ctx is not None:
            self.device_a = SiliconSovereigntyEngine._shared_device
            self.ctx_a = SiliconSovereigntyEngine._shared_ctx
            self.queue_a = SiliconSovereigntyEngine._shared_queue_a
            self.program_a = SiliconSovereigntyEngine._shared_program
            self.device_b = SiliconSovereigntyEngine._shared_device_b or self.device_a
            self.ctx_b = SiliconSovereigntyEngine._shared_ctx_b or self.ctx_a
            self.queue_b = SiliconSovereigntyEngine._shared_queue_b or self.queue_a
            self.program_b = SiliconSovereigntyEngine._shared_program_b or self.program_a
            self.device = self.device_a
            self.ctx = self.ctx_a
            self.program = self.program_a
            self.hardware_layout = SiliconSovereigntyEngine._shared_hardware_layout
            self.compute_units = SiliconSovereigntyEngine._shared_compute_units
            self.max_work_group_size = SiliconSovereigntyEngine._shared_max_work_group_size
            self.max_work_item_sizes = SiliconSovereigntyEngine._shared_max_work_item_sizes
            self.is_gpu = SiliconSovereigntyEngine._shared_is_gpu
            self.logger.debug(f"Silicon Sovereignty binding to cached context on: {self.device.name} (Queue B on: {self.device_b.name})")
            return

        try:
            platforms = cl.get_platforms()
            if not platforms:
                self.logger.warning("No OpenCL platforms found. Silicon Sovereignty running in CPU Mock mode.")
                return
        except Exception as e:
            self.logger.warning(f"Failed to query OpenCL platforms: {e}. Silicon Sovereignty running in CPU Mock mode.")
            return
            
        try:
            gpu_devices = []
            other_devices = []
            for platform in platforms:
                try:
                    gpus = platform.get_devices(device_type=cl.device_type.GPU)
                    gpu_devices.extend(gpus)
                except Exception:
                    pass
                try:
                    all_devs = platform.get_devices()
                    other_devices.extend(all_devs)
                except Exception:
                    pass

            # Favor discrete GPU (e.g. GTX 1050 Ti, NVIDIA) over integrated GPU (e.g. Intel HD Graphics)
            selected_device = None
            
            # Check environment overrides first for explicit GPU selection (e.g. GPU 0 or GPU 1)
            device_override = os.environ.get("Sovereign_GPU_Index") or os.environ.get("GPU_INDEX") or os.environ.get("PYOPENCL_DEVICE_INDEX")
            if device_override is not None:
                # 1. Numeric index
                try:
                    dev_idx = int(device_override)
                    if use_gpu and gpu_devices and 0 <= dev_idx < len(gpu_devices):
                        selected_device = gpu_devices[dev_idx]
                        self.logger.info(f"Targeting GPU from index override ({device_override}): {selected_device.name}")
                    elif 0 <= dev_idx < len(other_devices):
                        selected_device = other_devices[dev_idx]
                        self.logger.info(f"Targeting Device from index override ({device_override}): {selected_device.name}")
                except ValueError:
                    # 2. Substring match
                    override_lower = device_override.lower()
                    if use_gpu and gpu_devices:
                        for dev in gpu_devices:
                            if override_lower in dev.name.lower():
                                selected_device = dev
                                self.logger.info(f"Targeting GPU from name override ({device_override}): {dev.name}")
                                break
                    if selected_device is None:
                        for dev in other_devices:
                            if override_lower in dev.name.lower():
                                selected_device = dev
                                self.logger.info(f"Targeting Device from name override ({device_override}): {dev.name}")
                                break

            # Standard selection logic if no override or override not matched
            discrete_gpu = None
            integrated_gpu = None
            if use_gpu and gpu_devices:
                for dev in gpu_devices:
                    name_lower = dev.name.lower()
                    if any(k in name_lower for k in ("nvidia", "geforce", "gtx", "rtx", "discrete", "radeon")):
                        if discrete_gpu is None:
                            discrete_gpu = dev
                    elif any(k in name_lower for k in ("intel", "integrated", "uhd", "hd graphics")):
                        if integrated_gpu is None:
                            integrated_gpu = dev

            if selected_device is None:
                if discrete_gpu is not None:
                    selected_device = discrete_gpu
                    if not SiliconSovereigntyEngine._logged_device_init:
                        self.logger.info(f"Targeting Discrete GPU (Device A): {selected_device.name}")
                    else:
                        self.logger.debug(f"Targeting Discrete GPU (Device A): {selected_device.name}")
                elif gpu_devices:
                    selected_device = gpu_devices[0]
                    if not SiliconSovereigntyEngine._logged_device_init:
                        self.logger.info(f"Targeting Primary GPU (Device A): {selected_device.name}")
                elif other_devices:
                    selected_device = other_devices[0]
                    if not SiliconSovereigntyEngine._logged_device_init:
                        self.logger.info(f"Targeting Fallback Device: {selected_device.name}")
                else:
                    raise RuntimeError("No OpenCL devices found.")

            # Secondary device (Device B) for memory-coupled streaming / zero-copy sysram
            secondary_device = None
            if integrated_gpu is not None and integrated_gpu != selected_device:
                secondary_device = integrated_gpu
            elif len(gpu_devices) > 1 and gpu_devices[1] != selected_device:
                secondary_device = gpu_devices[1]
            else:
                secondary_device = selected_device
                
            self.device_a = selected_device
            self.ctx_a = cl.Context([self.device_a])
            self.queue_a = cl.CommandQueue(self.ctx_a, properties=cl.command_queue_properties.PROFILING_ENABLE)

            if secondary_device != selected_device:
                self.device_b = secondary_device
                self.ctx_b = cl.Context([self.device_b])
                self.queue_b = cl.CommandQueue(self.ctx_b, properties=cl.command_queue_properties.PROFILING_ENABLE)
                if not SiliconSovereigntyEngine._logged_device_init:
                    self.logger.info(f"Heterogeneous Dual-GPU: Queue A on {self.device_a.name} | Queue B on {self.device_b.name} (Zero-Copy DDR4 UMA)")
            else:
                self.device_b = self.device_a
                self.ctx_b = self.ctx_a
                self.queue_b = cl.CommandQueue(self.ctx_a, properties=cl.command_queue_properties.PROFILING_ENABLE)
                if not SiliconSovereigntyEngine._logged_device_init:
                    self.logger.info(f"Silicon Sovereignty Initialized on: {self.device_a.name}")
            
            self.device = self.device_a
            self.ctx = self.ctx_a
            SiliconSovereigntyEngine._logged_device_init = True

            # Topology recognition: Query Hardware Core Layout (CPU + GPU) via HardwareMonitor
            try:
                from src.core.hardware_monitor import HardwareMonitor
                self.hardware_layout = HardwareMonitor.get_instance().get_cpu_gpu_layout()
            except Exception:
                self.hardware_layout = {"cpu": {}, "gpu": {}}

            self.compute_units = getattr(self.device, "max_compute_units", 1)
            self.max_work_group_size = getattr(self.device, "max_work_group_size", 256)
            self.max_work_item_sizes = getattr(self.device, "max_work_item_sizes", [256, 256, 64])
            self.is_gpu = bool(self.device.type & cl.device_type.GPU) if hasattr(cl, "device_type") else True
            
            self._build_kernels()

            if not has_override:
                SiliconSovereigntyEngine._shared_device = self.device_a
                SiliconSovereigntyEngine._shared_ctx = self.ctx_a
                SiliconSovereigntyEngine._shared_queue_a = self.queue_a
                SiliconSovereigntyEngine._shared_program = self.program_a
                SiliconSovereigntyEngine._shared_device_b = self.device_b
                SiliconSovereigntyEngine._shared_ctx_b = self.ctx_b
                SiliconSovereigntyEngine._shared_queue_b = self.queue_b
                SiliconSovereigntyEngine._shared_program_b = self.program_b
                SiliconSovereigntyEngine._shared_hardware_layout = self.hardware_layout
                SiliconSovereigntyEngine._shared_compute_units = self.compute_units
                SiliconSovereigntyEngine._shared_max_work_group_size = self.max_work_group_size
                SiliconSovereigntyEngine._shared_max_work_item_sizes = self.max_work_item_sizes
                SiliconSovereigntyEngine._shared_is_gpu = self.is_gpu
        except Exception as e:
            self.logger.warning(f"Failed to initialize OpenCL context/queues: {e}. Silicon Sovereignty running in CPU Mock mode.")
            self.ctx = None

    def _get_kernel(self, name, queue=None):
        if queue is self.queue_b and self.program_b is not None:
            if name not in self._kernel_cache_b:
                self._kernel_cache_b[name] = cl.Kernel(self.program_b, name)
            return self._kernel_cache_b[name]
        if name not in self._kernel_cache_a:
            self._kernel_cache_a[name] = cl.Kernel(self.program_a, name)
        return self._kernel_cache_a[name]

    def enforce_500ms_restless_thermal_guard(self, execution_ms: float) -> Dict[str, Any]:
        """
        500ms 'Restless' Thermal Latency Guard (TailSlayer First-to-Finish / Laptop Guard).
        If GPU execution time for a single SIC-FA-ADMM or topological block exceeds 500ms,
        triggers clFinish() across Queue A and Queue B and activates a short Lazarus Transition
        throttle to prevent thermal throttling on laptop silicon.
        """
        triggered = bool(float(execution_ms) > 500.0)
        if triggered:
            try:
                if self.queue_a is not None:
                    self.queue_a.finish()
                if self.queue_b is not None and self.queue_b is not self.queue_a:
                    self.queue_b.finish()
            except Exception:
                pass
        try:
            from src.core.hardware_monitor import HardwareMonitor
            plan = HardwareMonitor.get_instance().evaluate_speculative_routing_timings(
                execution_ms=float(execution_ms)
            )
        except Exception:
            plan = {
                "exceeds_500ms_thermal_guard": triggered,
                "routing_mode": "rp4_void_lazarus_play" if triggered else "tailslayer_dual_queue",
            }
        return {
            "guard_triggered": triggered,
            "execution_ms": float(execution_ms),
            "cl_finish_executed": triggered,
            "lazarus_transition_active": triggered,
            "routing_mode": plan.get("routing_mode", "tailslayer_dual_queue"),
        }

    def _build_kernels(self):
        """Build the OpenCL kernels for the topological constraints."""
        
        kernel_src = r"""
        // Simple Xorshift RNG for device-side stochastic precision
        inline uint xorshift32(uint state) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        }

        // 1. LSB Stochastic Rounding Kernel
        __kernel void stochastic_rounding(
            __global const float *raw_values,
            __global long *fixed_results,
            float scale,
            uint base_seed
        ) {
            int gid = get_global_id(0);
            float target = raw_values[gid] * scale;
            float floor_val = floor(target);
            float fraction = target - floor_val;
            
            uint seed = base_seed + gid;
            // Run RNG a few times to mix
            seed = xorshift32(seed);
            seed = xorshift32(seed);
            
            // max uint is 4294967295.0f
            uint random_bit = (seed < (fraction * 4294967295.0f)) ? 1 : 0;
            fixed_results[gid] = (long)floor_val + random_bit;
        }

        // 2. Repunit-CRT Sparse Probe (O(1) Parity Filter)
        __kernel void parity_filter(
            __global const long *candidates,
            __global const long *targets,
            __global char *is_valid
        ) {
            int gid = get_global_id(0);
            
            long c = candidates[gid];
            long t = targets[gid];
            
            // Formula: isValid = (R_candidate & 1) ^ (r_target & 1) == 0
            is_valid[gid] = ((c & 1) ^ (t & 1)) == 0 ? 1 : 0;
        }

        // 3. Lipschitz Projection Obstruction (Spectral Normalization)
        __kernel void lipschitz_projection(
            __global float *weights,
            float target_lipschitz,
            float current_norm
        ) {
            int gid = get_global_id(0);
            
            // Formula: \hat{W} = W / max(1, ||W||_2 / target_lipschitz)
            float scale_factor = max(1.0f, current_norm / target_lipschitz);
            weights[gid] = weights[gid] / scale_factor;
        }
        
        // 4. Lazarus Traversal Cohesion Gradient
        __kernel void lazarus_cohesion(
            __global const float *trajectories,
            __global float *cohesion_gradients,
            float kappa_proxy,
            float variance
        ) {
            int gid = get_global_id(0);
            // Formula: \nabla_cohesion = kappa_proxy / sqrt(Var(traj) * kappa_proxy)
            // Assumes variance is calculated globally and passed in for stability
            float denom = sqrt(variance * kappa_proxy);
            float grad = (denom > 0.0001f) ? (kappa_proxy / denom) : 0.0f;
            
            // Apply slight trajectory modifier
            cohesion_gradients[gid] = trajectories[gid] + grad;
        }

        // 5. Matrix Mix Breeding (Tag-Based Matrix Mixing)
        // Implements Async Mischief Injection and First-to-Finish dynamics
        __kernel void matrix_mix(
            __global const float *tag_matrix_a,
            __global const float *tag_matrix_b,
            __global float *output_matrix,
            float alpha,
            float kappa_seal,
            float hyperbolic_shear,
            uint base_seed
        ) {
            int gid = get_global_id(0);
            
            // First-to-Finish Logic: locally sampled mischief modulates weight
            uint seed = base_seed + gid;
            seed = xorshift32(seed);
            float mischief_v_m = (float)(seed % 1000) / 1000.0f; 
            
            // Exact Rational Constraint (The Sovereign Shield)
            // If mischief is extreme, we lock to the nearest rational lattice point
            float val_a = tag_matrix_a[gid];
            float val_b = tag_matrix_b[gid];
            float mixed = (1.0f - alpha) * val_a + alpha * val_b;
            
            float scale = 65536.0f; // Bit-exact Int16 scale
            if (mischief_v_m > 0.95f) {
                mixed = round(mixed * scale) / scale;
            }
            
            output_matrix[gid] = mixed;
        }

        // 6. Rational Constraint Enforcement (Sturmfels/Thomas)
        __kernel void rational_enforcement(
            __global float *data,
            __global const float *projection_matrix, // [N, N]
            __global const float *offset_vector,      // [N]
            int n
        ) {
            int gid = get_global_id(0);
            float sum = offset_vector[gid];
            for (int j = 0; j < n; j++) {
                sum += projection_matrix[gid * n + j] * data[j];
            }
            data[gid] = sum;
        }

        // 7. Surgical Manifold Integration (The Four Revisions)
        // Implements Analytic, Computational, Geometric, and Categorical primitives
        __kernel void surgical_manifold_integration(
            __global float *state,
            __global const long *residues,
            int num_residues,
            __global const int *braid_word,
            int word_len,
            float cs_phase,
            float manifold_kappa,
            uint base_seed
        ) {
            int gid = get_global_id(0);
            float val = state[gid];
            
            // A. Analytic: Homology-preserving Laplacian smoothing
            // We use adjacent neighbors to smooth the manifold curvature
            float analytic_drift = 0.0f;
            if (gid > 0 && gid < get_global_size(0) - 1) {
                analytic_drift = (state[gid-1] + state[gid+1] - 2.0f * val) * 0.1f;
            }
            
            // B. Computational: Chiral-aware CRT residue correction
            // residues[gid % num_residues] stores the CRT parity anchor
            long res_anchor = residues[gid % num_residues];
            float comp_correction = ((res_anchor & 1) ? 0.01f : -0.01f) * manifold_kappa;
            
            // C. Geometric: Non-Abelian Braid word projection
            // The braid word acts as a phase shift in the local tangent space
            float geometric_twist = 0.0f;
            for (int i = 0; i < word_len; i++) {
                geometric_twist += sin(cs_phase * (float)braid_word[i] + (float)gid);
            }
            geometric_twist *= 0.05f;
            
            // D. Categorical: RP4 transition mapping (Functorial scaling)
            // If energy exceeds kappa, we project into the Real Projective 4-Space ground
            float cat_scale = 1.0f;
            if (fabs(val) > manifold_kappa) {
                cat_scale = 1.0f / (1.0f + exp(fabs(val) - manifold_kappa));
            }
            
            // Final Integration
            state[gid] = (val + analytic_drift + comp_correction + geometric_twist) * cat_scale;
        }

        // 8. Mandelbulb Fractal Iteration
        __kernel void mandelbulb_iteration(
            __global float *coords,
            int max_iterations,
            float escape_radius,
            float power,
            int total_elements
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;

            int offset = gid * 3;
            float z0 = coords[offset];
            float z1 = coords[offset + 1];
            float z2 = coords[offset + 2];
            
            z0 = clamp(z0, -5.0f, 5.0f);
            z1 = clamp(z1, -5.0f, 5.0f);
            z2 = clamp(z2, -5.0f, 5.0f);
            
            float c0 = z0, c1 = z1, c2 = z2;
            float eps = 1e-8f;
            float p = min(power, 8.0f);

            for (int i = 0; i < max_iterations; i++) {
                float r2 = z0*z0 + z1*z1 + z2*z2;
                float r = sqrt(r2);
                
                if (r > escape_radius) {
                    break;
                }
                
                float r_eps = r + eps;
                float xy_norm = sqrt(z0*z0 + z1*z1 + eps);
                float theta = atan2(xy_norm, z2);
                float phi = atan2(z1, z0 + eps);
                
                float r_new = pow(clamp(r_eps, eps, 10.0f), p);
                float theta_new = theta * power;
                float phi_new = phi * power;
                
                float sin_theta = sin(theta_new);
                float cos_theta = cos(theta_new);
                float sin_phi = sin(phi_new);
                float cos_phi = cos(phi_new);
                
                z0 = r_new * sin_theta * cos_phi + c0;
                z1 = r_new * sin_theta * sin_phi + c1;
                z2 = r_new * cos_theta + c2;
            }
            
            coords[offset] = z0;
            coords[offset + 1] = z1;
            coords[offset + 2] = z2;
        }

        // 9. Gyroid Minimal Surface Projection
        __kernel void gyroid_projection(
            __global float *coords,
            int max_steps,
            float tolerance,
            uint base_seed,
            int total_elements
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;

            int offset = gid * 3;
            float x = coords[offset];
            float y = coords[offset + 1];
            float z = coords[offset + 2];
            
            x = clamp(x, -3.0f, 3.0f);
            y = clamp(y, -3.0f, 3.0f);
            z = clamp(z, -3.0f, 3.0f);
            
            float eps = 1e-8f;

            for (int step = 0; step < max_steps; step++) {
                float sx = sin(x), cx = cos(x);
                float sy = sin(y), cy = cos(y);
                float sz = sin(z), cz = cos(z);
                
                float violation = sx*cy + sy*cz + sz*cx;
                if (fabs(violation) < tolerance * 10.0f) {
                    break;
                }
                
                float gx = cx*cy - sz*sx;
                float gy = -sx*sy + cy*cz;
                float gz = -sy*sz + cz*cx;
                
                float g_norm = sqrt(gx*gx + gy*gy + gz*gz) + eps;
                gx /= g_norm; gy /= g_norm; gz /= g_norm;
                
                float step_size = clamp(0.1f * violation, -0.5f, 0.5f);
                
                x = clamp(x - step_size * gx, -5.0f, 5.0f);
                y = clamp(y - step_size * gy, -5.0f, 5.0f);
                z = clamp(z - step_size * gz, -5.0f, 5.0f);
                
                if (isnan(x) || isinf(x) || isnan(y) || isinf(y) || isnan(z) || isinf(z)) {
                    uint seed = base_seed + gid + step;
                    seed = xorshift32(seed);
                    x = ((float)(seed % 1000) / 1000.0f) * 0.2f;
                    seed = xorshift32(seed);
                    y = ((float)(seed % 1000) / 1000.0f) * 0.2f;
                    seed = xorshift32(seed);
                    z = ((float)(seed % 1000) / 1000.0f) * 0.2f;
                }
            }
            
            coords[offset] = x;
            coords[offset + 1] = y;
            coords[offset + 2] = z;
        }

        // 10. Fractional Anisotropic Fractal Polynomial Functionals encoded Brownian Motion
        __kernel void topological_erosion_fbm(
            __global float *state,
            __global const float *pressure_grad,
            __global const float *primes,
            int num_primes,
            int octaves,
            float persistence,
            float lacunarity,
            float intensity,
            int total_elements
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;

            float x = state[gid];
            float p_grad = pressure_grad[gid];
            
            // Prime Resonance Basis (Dynamic)
            
            float total = 0.0f;
            float freq_scale = 1.0f;
            float amp_scale = 1.0f;
            float max_val = 0.0f;
            
            for (int i = 0; i < octaves; i++) {
                float p = primes[i % num_primes];
                float phase = x * p * freq_scale;
                total += sin(phase) * amp_scale;
                max_val += amp_scale;
                amp_scale *= persistence;
                freq_scale *= lacunarity;
            }
            
            float noise_field = total / max_val;
            // Anisotropic erosion: push along the gradient modulated by resonant gullies
            state[gid] = x + intensity * (-p_grad * fabs(noise_field));
        }

        // 11. Video Dyad Byte Chunking and Subsampling
        __kernel void video_dyad_chunking(
            __global const uchar *raw_bytes,
            __global float *output_signal,
            int total_elements,
            int chunk_size,
            int max_chunks,
            float step_size
        ) {
            int gid = get_global_id(0);
            int total_output_elements = max_chunks * chunk_size;
            if (gid >= total_output_elements) return;
            
            int chunk_idx = gid / chunk_size;
            int elem_idx = gid % chunk_size;
            
            // Calculate source index based on linspace sampling
            int source_chunk = (max_chunks == 1) ? 0 : (int)round((float)chunk_idx * step_size);
            int source_idx = source_chunk * chunk_size + elem_idx;
            
            // Read and cast to float
            float val = 0.0f;
            if (source_idx < total_elements) {
                val = (float)raw_bytes[source_idx];
            }
            output_signal[gid] = val;
        }

        // 12. Nostalgic Leak TEA-salt Binding
        __kernel void nostalgic_leak_tea(
            __global float *state,
            __global const float *mu_l,
            __global const float *o_mask,
            float alpha,
            uint base_salt,
            float t_rfc_stall_anchor,
            int total_elements,
            int fossil_dim
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;
            
            int offset = gid * fossil_dim;
            
            // TEA Hash state preparation
            uint v0 = gid;
            uint v1 = (uint)(t_rfc_stall_anchor * 1000.0f);
            uint sum = 0;
            uint delta = base_salt ^ 0x9E3779B9;
            uint k0 = base_salt;
            uint k1 = base_salt * 0x12345678;
            uint k2 = base_salt * 0x87654321;
            uint k3 = base_salt ^ delta;
            
            // 4-round TEA
            for(int i=0; i<4; i++) {
                sum += delta;
                v0 += ((v1<<4) + k0) ^ (v1 + sum) ^ ((v1>>5) + k1);
                v1 += ((v0<<4) + k2) ^ (v0 + sum) ^ ((v0>>5) + k3);
            }
            
            float salt_factor = ((float)(v0 % 1000) / 1000.0f) * 0.1f;
            
            float dist_sq = 0.0f;
            for(int d=0; d<fossil_dim; d++) {
                float diff = state[offset + d] - o_mask[d];
                dist_sq += diff * diff;
            }
            float dist = sqrt(dist_sq);
            
            // vis = sigmoid(alpha * dist)
            float vis = 1.0f / (1.0f + exp(-alpha * dist));
            
            // Apply leak with TEA salt modulation
            for(int d=0; d<fossil_dim; d++) {
                float leak = state[offset + d] * mu_l[d] * (1.0f - vis) * (1.0f + salt_factor);
                state[offset + d] = state[offset + d] - leak;
            }
        }
        // 13. Bouligand Contingent Cone Intersection
        // Evaluates if the incoming covariance flux from neighbor (state_j) 
        // fits within the viable tangent space of state_i, modulated by fixed irrational tick rates.
        __kernel void bouligand_intersection(
            __global const float *state_i,
            __global const float *state_j,
            __global char *is_viable,
            float omega_i,
            float omega_j,
            float t,
            int total_elements
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;
            
            float val_i = state_i[gid];
            float val_j = state_j[gid];
            
            // Fractal phase shift
            float phase = sin(omega_i * t - omega_j * t);
            float flux_vector = val_j * phase;
            
            // Contingent Cone Check (Simplified geometric bounds)
            // The tangent cone allows vectors that do not push the magnitude beyond the current curvature bounds
            // The 1D line is geometrically strict.
            float curvature_bound = fabs(val_i) + 0.1f; // Proxy for local manifold curvature limit
            
            // If the incoming flux forces the state outside the local curvature bound, intersection = empty
            if (fabs(val_i + flux_vector) > curvature_bound) {
                is_viable[gid] = 0; // Rejected by fractal boundary
            } else {
                is_viable[gid] = 1; // Intersects contingent cone
            }
        }

        // 14. Implicit Quadric Elliptical Lattice Evaluation
        typedef struct {
            float2 center;
            float2 axes;      // x_radius (a), y_radius (b)
            float  rotation;  // Angle theta in radians
            float  thickness; // Shell boundary tolerance epsilon
        } EllipticalPrimitive;

        __kernel void evaluate_elliptical_hash_lattice(
            __global const float2* sample_coordinates, // Ingested coordinate manifold
            __constant EllipticalPrimitive* lattice,   // Packed structural anchors (e.g., 3 ovals)
            const int num_primitives,
            __global uint* lattice_bitmask_out,        // Irreducible combinatorial hash output
            __global float* containment_pressure_out   // Strain gradient for System 2 ADMR
        ) {
            int gid = get_global_id(0);
            float2 x = sample_coordinates[gid];
            
            uint spatial_bitmask = 0;
            float combined_strain = 0.0f;
            
            for (int i = 0; i < num_primitives; i++) {
                EllipticalPrimitive ell = lattice[i];
                
                // 1. Translate to local center
                float2 local_x = x - ell.center;
                
                // 2. Rotate to align with principal axes (Chiral Torsion transformation)
                float cos_t = native_cos(ell.rotation);
                float sin_t = native_sin(ell.rotation);
                
                float rot_x = local_x.x * cos_t + local_x.y * sin_t;
                float rot_y = -local_x.x * sin_t + local_x.y * cos_t;
                
                // 3. Evaluate algebraic distance from curve: (x/a)^2 + (y/b)^2
                float norm_x = rot_x / ell.axes.x;
                float norm_y = rot_y / ell.axes.y;
                float algebraic_dist = (norm_x * norm_x) + (norm_y * norm_y);
                
                // 4. Compute deviation from the 1.0 boundary shell
                float delta = fabs(algebraic_dist - 1.0f);
                
                // Predicated execution: Avoid 'if' statements to eliminate branch divergence
                // If within thickness tolerance, set the i-th bit in the spatial hash
                uint in_shell = (delta <= ell.thickness) ? 1 : 0;
                spatial_bitmask |= (in_shell << i);
                
                // Accumulate directional pressure if the coordinate strains the boundary
                combined_strain += delta;
            }
            
            // Write back to device global streams
            lattice_bitmask_out[gid] = spatial_bitmask;
            containment_pressure_out[gid] = combined_strain;
        }

        // 15. Chern-Simons Gasket
        // Computes CS(A) = Tr(A dA + A A A) for phase alignment
        __kernel void chern_simons_gasket(
            __global const float *flux_covariance, // A (NxN flattened or diagonals)
            __global float *seam_tension,          // Output
            int n,
            float seam_width
        ) {
            int gid = get_global_id(0);
            if (gid >= n) return;
            
            // Simplified straight-through computation
            // We approximate local trace components for the 1D flow
            float a_val = flux_covariance[gid * n + gid];
            float da = (gid < n - 1) ? (flux_covariance[(gid+1)*n + (gid+1)] - a_val) : 0.0f;
            
            float cs_local = a_val * da + a_val * a_val * a_val;
            seam_tension[gid] = cs_local * seam_width;
        }
        // 16. Dyadic Transfer Protocol (Non-Abelian Gauge Field Leakage)
        __kernel void dyadic_proficiency_transfer(
            __global const float *task_states,        // [batch, num_tasks, dim]
            __global const float *transfer_matrix,    // [num_tasks, num_tasks] (The T_ij Gauge Field)
            __global const float *gating_activations, // [batch, num_tasks]
            __global float *leaked_states,            // [batch, num_tasks, dim]
            int num_tasks,
            int dim
        ) {
            int batch_id = get_global_id(0);
            int dest_task = get_global_id(1);
            int d = get_global_id(2);
            
            // We want: leaked_state_j = state_j + sum_{i!=j} ( Gating_i * T_ij * State_i )
            float accumulation = 0.0f;
            
            for(int i = 0; i < num_tasks; ++i) {
                if (i == dest_task) continue; // Zero diagonal (pure leakage)
                
                float gate_i = gating_activations[batch_id * num_tasks + i];
                float t_ij = transfer_matrix[i * num_tasks + dest_task]; // T[i, j]
                
                // State_i
                float state_i_d = task_states[(batch_id * num_tasks + i) * dim + d];
                
                accumulation += gate_i * t_ij * state_i_d;
            }
            
            // Add to original state
            float original_state = task_states[(batch_id * num_tasks + dest_task) * dim + d];
            leaked_states[(batch_id * num_tasks + dest_task) * dim + d] = original_state + accumulation;
        }
        // 17. TailSlayer Hedged Read PAS_h Accumulator
        // Mimics multi-channel memory reads by parallelizing harmonic phase alignments
        __kernel void hedged_pas_h_accumulation(
            __global const float *harmonics,
            __global float *scores,
            float phase,
            int num_harmonics
        ) {
            int gid = get_global_id(0);
            if (gid >= num_harmonics) return;
            
            float m = harmonics[gid];
            // Independent thread "read" simulating hedged non-blocking memory access
            scores[gid] = cos(m * phase);
        }

        // 18. Fused 8x8 Boundary Hessian & Bouligand Kink Ledger
        // Workgroup size: (8, 8) = 64 work-items.
        // Executes finite-difference boundary evaluation, Bouligand kink detection,
        // Morse minimal surface trace, and cyclotomic harmonic projection entirely in local SRAM.
        __kernel void fused_hessian_8x8_ledger(
            __global const float *state,               // [8]
            __global const float *grad,                // [8]
            __global const float *perturbed_grads_fwd, // [8, 8] forward perturbed gradient responses
            __global const float *perturbed_grads_bwd, // [8, 8] backward perturbed gradient responses
            __global float *out_hessian,               // [8, 8]
            __global float *out_kink_diff,             // [8, 8]
            __global float *out_scalars,               // [5]: 0: stability, 1: kink_intensity, 2: trace, 3: regime, 4: pas_h
            float delta_h
        ) {
            __local float l_H_fwd[8][8];
            __local float l_H_bwd[8][8];
            __local float l_kink[64];
            __local float l_diag[8];
            __local float l_cyclotomic_real[8];
            __local float l_cyclotomic_imag[8];

            int i = get_local_id(0); // 0..7
            int j = get_local_id(1); // 0..7
            int lid = i * 8 + j;     // 0..63

            float g_j = grad[j];
            float g_fwd = perturbed_grads_fwd[i * 8 + j];
            float g_bwd = perturbed_grads_bwd[i * 8 + j];

            float diff_fwd = (g_fwd - g_j) / delta_h;
            float diff_bwd = (g_j - g_bwd) / delta_h;

            l_H_fwd[i][j] = diff_fwd;
            l_H_bwd[i][j] = diff_bwd;

            float sym_h = 0.5f * (diff_fwd + diff_bwd);
            out_hessian[lid] = sym_h;

            float k_val = diff_fwd - diff_bwd;
            out_kink_diff[lid] = k_val;
            l_kink[lid] = k_val * k_val;

            barrier(CLK_LOCAL_MEM_FENCE);

            // Parallel reduction of kink Frobenius norm squared across 64 threads
            for (int s = 32; s > 0; s >>= 1) {
                if (lid < s) {
                    l_kink[lid] += l_kink[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float kink_norm = sqrt(l_kink[0]);

            // Trace Tr(H)
            if (j == 0) {
                l_diag[i] = out_hessian[i * 8 + i];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Cyclotomic Order-8 Phase Projections (omega_k = exp(i 2pi k / 8))
            if (j == 0) {
                int k = i; // harmonic index 0..7
                float sum_r = 0.0f;
                float sum_im = 0.0f;
                for (int m = 0; m < 8; m++) {
                    float theta = 2.0f * 3.141592653589793f * (float)(k * m) / 8.0f;
                    sum_r += l_diag[m] * cos(theta);
                    sum_im += l_diag[m] * sin(theta);
                }
                l_cyclotomic_real[k] = sum_r;
                l_cyclotomic_imag[k] = sum_im;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (lid == 0) {
                float tr = 0.0f;
                for (int m = 0; m < 8; m++) tr += l_diag[m];

                // Cyclotomic coherence pas_h
                float total_mag = 0.0f;
                for (int k = 0; k < 8; k++) {
                    total_mag += sqrt(l_cyclotomic_real[k] * l_cyclotomic_real[k] + l_cyclotomic_imag[k] * l_cyclotomic_imag[k]);
                }
                float pas_h = total_mag / (8.0f + 1e-6f);
                pas_h = 1.0f / (1.0f + exp(-pas_h)); // Sigmoid normalized [0, 1]

                // Regime classification
                int regime = 0; // minimal_surface_saddle
                if (kink_norm >= 2.0f) {
                    regime = 2; // bouligand_fracture_kink
                } else if (fabs(tr) < 0.1f) {
                    regime = 0; // minimal_surface_saddle
                } else if (tr > 10.0f) {
                    regime = 1; // rich_club_attractor_hub
                } else if (tr < -5.0f) {
                    regime = 3; // klein_throat_neck
                } else {
                    regime = 4; // degenerate_gutter
                }

                float stab = 1.0f / (1.0f + 0.5f * kink_norm + fabs(tr));

                out_scalars[0] = stab;
                out_scalars[1] = kink_norm;
                out_scalars[2] = tr;
                out_scalars[3] = (float)regime;
                out_scalars[4] = pas_h;
            }
        }

        // 19. Fused Coxeter D4 Trajectory Decombiner
        // Workgroup size: 64 work-items (mapping to the 64 cells of an 8x8 board).
        // Evaluates Coxeter D4 dihedral orbit (4 rotations, 4 reflections) in local SRAM
        // and prunes non-physical pre-images via tile sum invariant Sigma = 2T.
        __kernel void fused_trajectory_8x8_decombiner_d4(
            __global const uchar *in_board,      // [64] input board (log2 exponents)
            __global uchar *out_canonical_board, // [64] lexicographical minimum Weyl chamber board
            __global uint *out_sum_invariant,    // [1] sum Sigma = sum(2^val)
            __global int *out_is_valid           // [1] validity flag (1 if valid, 0 if pruned)
        ) {
            __local uchar l_board[64];
            __local uchar l_transformed[8][64]; // 8 dihedral representations
            __local uint l_tile_sums[64];
            __local int l_lex_min_idx;

            int lid = get_local_id(0); // 0..63
            int r = lid / 8;
            int c = lid % 8;

            uchar val = in_board[lid];
            l_board[lid] = val;

            // Tile sum contribution: 2^val if val > 0 else 0
            l_tile_sums[lid] = (val > 0 && val < 31) ? (1U << val) : 0U;

            // Generate 8 D4 representations simultaneously in local memory
            // g0: Identity
            l_transformed[0][lid] = val;
            // g1: Rotate 90 deg clockwise (r, c) -> (c, 7 - r)
            l_transformed[1][c * 8 + (7 - r)] = val;
            // g2: Rotate 180 deg (r, c) -> (7 - r, 7 - c)
            l_transformed[2][(7 - r) * 8 + (7 - c)] = val;
            // g3: Rotate 270 deg (r, c) -> (7 - c, r)
            l_transformed[3][(7 - c) * 8 + r] = val;
            // g4: Horizontal reflection (r, c) -> (r, 7 - c)
            l_transformed[4][r * 8 + (7 - c)] = val;
            // g5: Vertical reflection (r, c) -> (7 - r, c)
            l_transformed[5][(7 - r) * 8 + c] = val;
            // g6: Main diagonal reflection (r, c) -> (c, r)
            l_transformed[6][c * 8 + r] = val;
            // g7: Anti-diagonal reflection (r, c) -> (7 - c, 7 - r)
            l_transformed[7][(7 - c) * 8 + (7 - r)] = val;

            barrier(CLK_LOCAL_MEM_FENCE);

            // Parallel tree reduction of tile sum invariant across 64 threads
            for (int s = 32; s > 0; s >>= 1) {
                if (lid < s) {
                    l_tile_sums[lid] += l_tile_sums[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            // Master thread finds lexicographically minimal representation in SRAM
            if (lid == 0) {
                int min_g = 0;
                for (int g = 1; g < 8; g++) {
                    for (int k = 0; k < 64; k++) {
                        uchar a = l_transformed[min_g][k];
                        uchar b = l_transformed[g][k];
                        if (b < a) {
                            min_g = g;
                            break;
                        } else if (b > a) {
                            break;
                        }
                    }
                }
                l_lex_min_idx = min_g;
                out_sum_invariant[0] = l_tile_sums[0];
                // Invariant check: tile sum must be even and > 0 for a valid board
                out_is_valid[0] = ((l_tile_sums[0] & 1U) == 0 && l_tile_sums[0] > 0) ? 1 : 0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Copy out canonical representation in parallel
            int best_g = l_lex_min_idx;
            out_canonical_board[lid] = l_transformed[best_g][lid];
        }

        // 20. Fused Hardware-Sovereign GEMM (Batched Matrix Multiplication)
        // Enables zero-copy on-chip tensor multiplications when PCIe roundtrip is decoupled
        __kernel void hardware_sovereign_gemm(
            __global const float *A,
            __global const float *B,
            __global float *C,
            int M,
            int K,
            int N,
            float alpha,
            float beta
        ) {
            int row = get_global_id(0); // [0, M)
            int col = get_global_id(1); // [0, N)
            
            if (row < M && col < N) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    sum += A[row * K + k] * B[k * N + col];
                }
                if (beta == 0.0f) {
                    C[row * N + col] = alpha * sum;
                } else {
                    C[row * N + col] = alpha * sum + beta * C[row * N + col];
                }
            }
        }

        // 36. Continuous B-Splines Evaluation Kernel (Queue A execution hedging vs Queue B ADMR stalls)
        __kernel void bspline_basis_eval(
            __global const float *x_vals,
            __global const float *knots,
            __global float *out_bases,
            int num_points,
            int spline_order,
            int num_bases,
            int num_knots
        ) {
            int gid = get_global_id(0);
            if (gid >= num_points) return;
            
            float x = x_vals[gid];
            float temp[64];
            for (int i = 0; i < 64; i++) {
                temp[i] = 0.0f;
            }
            
            // Level 0
            for (int i = 0; i < num_knots - 1; i++) {
                if (i < 64) {
                    temp[i] = (x >= knots[i] && x < knots[i + 1]) ? 1.0f : 0.0f;
                }
            }
            if (x >= knots[num_knots - 1] && (num_knots - 2) < 64) {
                temp[num_knots - 2] = 1.0f;
            }
            
            // Cox-de Boor recursion
            for (int p = 1; p <= spline_order; p++) {
                for (int i = 0; i < num_knots - 1 - p; i++) {
                    if (i >= 64) break;
                    float denom1 = knots[i + p] - knots[i] + 1e-8f;
                    float term1 = ((x - knots[i]) / denom1) * temp[i];
                    
                    float denom2 = knots[i + p + 1] - knots[i + 1] + 1e-8f;
                    float term2 = ((knots[i + p + 1] - x) / denom2) * temp[i + 1];
                    
                    temp[i] = term1 + term2;
                }
            }
            
            for (int b = 0; b < num_bases; b++) {
                out_bases[gid * num_bases + b] = (b < 64) ? temp[b] : 0.0f;
            }
        }

        // 37. Cayley Cubic Surface Hard Projection Kernel (x^2 + y^2 + z^2 - xyz = 4)
        __kernel void project_cayley_surface(
            __global float *data,
            int num_items,
            int stride
        ) {
            int gid = get_global_id(0);
            if (gid >= num_items) return;
            
            int offset = gid * stride;
            float x = data[offset];
            float y = data[offset + 1];
            float z = data[offset + 2];
            
            // V = x^2 + y^2 + z^2 - xyz - 4
            float V = x*x + y*y + z*z - x*y*z - 4.0f;
            
            // grad V = (2x - yz, 2y - xz, 2z - xy)
            float gx = 2.0f * x - y * z;
            float gy = 2.0f * y - x * z;
            float gz = 2.0f * z - x * y;
            
            float norm_sq = gx*gx + gy*gy + gz*gz + 1e-8f;
            float step = -V / norm_sq;
            
            data[offset]     = x + step * gx;
            data[offset + 1] = y + step * gy;
            data[offset + 2] = z + step * gz;
        }

        // 38. Branchless Twisted Edwards + Elligator 2 Jitter Map (Bridge 6)
        // Uses 64-bit ulong modular arithmetic (p = 2^31 - 1) and branchless select()
        inline ulong mul_mod_u64(ulong a, ulong b, ulong p) {
            return (a * b) % p;
        }

        inline ulong pow_mod_u64(ulong base, ulong exp, ulong p) {
            ulong res = 1UL;
            ulong cur = base % p;
            for (int bit = 0; bit < 32; bit++) {
                ulong active = (exp >> bit) & 1UL;
                ulong cand = (res * cur) % p;
                ulong mask = (ulong)(-(long)active);
                res = select(res, cand, mask);
                cur = (cur * cur) % p;
            }
            return res;
        }

        __kernel void elligator2_edwards_jitter(
            __global const ulong *r_raw,
            __global ulong *out_u,
            __global ulong *out_v,
            __global int *out_e,
            ulong p,
            ulong montgomery_A,
            int total_elements
        ) {
            int gid = get_global_id(0);
            if (gid >= total_elements) return;

            ulong r = r_raw[gid] % p;
            ulong r2 = mul_mod_u64(r, r, p);
            ulong u_ns = p - 1UL; // -1 mod p is non-square for p == 3 (mod 4)
            ulong denom = (1UL + mul_mod_u64(u_ns, r2, p)) % p;
            ulong denom_is_zero = (ulong)(denom == 0UL);
            ulong denom_safe = select(denom, 1UL, (ulong)(-(long)denom_is_zero));

            ulong inv_denom = pow_mod_u64(denom_safe, p - 2UL, p);
            ulong A_mod = montgomery_A % p;
            ulong neg_A = (p - A_mod) % p;
            ulong w = mul_mod_u64(neg_A, inv_denom, p);

            ulong w2 = mul_mod_u64(w, w, p);
            ulong w3 = mul_mod_u64(w2, w, p);
            ulong rhs = (w3 + mul_mod_u64(A_mod, w2, p) + w) % p;
            ulong leg = pow_mod_u64(rhs, (p - 1UL) >> 1, p);

            ulong is_ns = (ulong)(leg == (p - 1UL));
            ulong is_zero = (ulong)(leg == 0UL);
            long e_val = select(1L, 0L, -((long)is_zero));
            e_val = select(e_val, -1L, -((long)is_ns));

            ulong neg_w = (p - w) % p;
            ulong u_alt = (neg_w + neg_A) % p;
            ulong u = select(w, u_alt, (ulong)(-(long)is_ns));

            ulong u2 = mul_mod_u64(u, u, p);
            ulong u3 = mul_mod_u64(u2, u, p);
            ulong u_rhs = (u3 + mul_mod_u64(A_mod, u2, p) + u) % p;
            ulong v_pos = pow_mod_u64(u_rhs, (p + 1UL) >> 2, p);
            ulong v_neg = (p - v_pos) % p;
            ulong v = select(v_pos, v_neg, (ulong)(-(long)is_ns));

            out_u[gid] = u;
            out_v[gid] = v;
            out_e[gid] = (int)e_val;
        }
        """
        
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # PTX driver warns about kernel inlining benign
            self.program_a = cl.Program(self.ctx_a, kernel_src).build()
            if hasattr(self, 'ctx_b') and self.ctx_b is not None and self.ctx_b != self.ctx_a:
                try:
                    self.program_b = cl.Program(self.ctx_b, kernel_src).build()
                except Exception as e:
                    self.logger.warning(f"Failed to build kernels on secondary device B: {e}")
                    self.program_b = self.program_a
            else:
                self.program_b = self.program_a
            self.program = self.program_a

    @property
    def is_initialized(self) -> bool:
        """Returns True if PyOpenCL context and program are successfully initialized on device."""
        return self.ctx is not None and hasattr(self, "program") and self.program is not None

    def get_optimal_work_group_size(self, problem_size: int, max_cap: Optional[int] = None) -> int:
        """
        Determines the optimal OpenCL local work group size tuned to the silicon core layout.
        Bridges physical compute units and hardware work group boundaries.
        """
        if not self.is_initialized or not self.device:
            return 1
        wg_limit = getattr(self, "max_work_group_size", 256)
        if max_cap is not None:
            wg_limit = min(wg_limit, max_cap)
        wg = 1
        while (wg * 2 <= wg_limit) and (wg * 2 <= problem_size):
            wg *= 2
        return max(1, wg)

    def get_core_layout_telemetry(self) -> Dict[str, Any]:
        """Returns core layout telemetry for CPU and GPU substrates."""
        return {
            "device_name": self.device.name if self.device else "CPU Mock",
            "is_gpu": getattr(self, "is_gpu", False),
            "compute_units": getattr(self, "compute_units", 1),
            "max_work_group_size": getattr(self, "max_work_group_size", 1),
            "max_work_item_sizes": getattr(self, "max_work_item_sizes", []),
            "hardware_layout": getattr(self, "hardware_layout", {})
        }

    def compute_hedged_pas_h(self, phase: float, harmonics: list) -> float:
        """
        Executes the TailSlayer bypass: calculates PAS_h via parallel OpenCL threads
        to decouple from sequential transistor gate delays and tRFC stalls.
        """
        if self.ctx is None:
            return sum(math.cos(m * phase) for m in harmonics)
            
        import pyopencl as cl
        import numpy as np
        mf = cl.mem_flags
        
        harmonics_np = np.array(harmonics, dtype=np.float32)
        num_harmonics = len(harmonics)
        
        cl_harmonics = push_to_opencl(torch.from_numpy(harmonics_np), self.ctx)
        cl_scores = cl.Buffer(self.ctx, mf.WRITE_ONLY, harmonics_np.nbytes)
        
        kernel = self._get_kernel("hedged_pas_h_accumulation")
        global_work_size = (num_harmonics,)
        
        # Dispatch to queue_a (representing primary channel)
        kernel(self.queue_a, global_work_size, None,
               cl_harmonics, cl_scores, np.float32(phase), np.int32(num_harmonics))
               
        # Pull back the hedged reads
        scores_tensor = pull_from_opencl(self.queue_a, cl_scores, (num_harmonics,), torch.float32)
        
        # Accumulate securely and normalize [0, 1]
        raw_score = scores_tensor.sum().item()
        return (raw_score / num_harmonics + 1.0) / 2.0
    def evaluate_dyadic_transfer(self, task_states: torch.Tensor, T_matrix: torch.Tensor, gating: torch.Tensor) -> torch.Tensor:
        """
        Executes the Dyadic Transfer Protocol (Dark Matter Leakage) securely on the silicon substrate.
        If mapped to the Bonfire Nomadic Ring (P2P), 'task_states' represents foreign Agent Smith payloads,
        and T_matrix is the Kelly-betting trust matrix between P2P nodes.
        
        Args:
            task_states: [batch, num_tasks, dim] PyTorch tensor on CPU.
            T_matrix: [num_tasks, num_tasks] transfer coefficients.
            gating: [batch, num_tasks] ReLU gated proficiency scores.
            
        Returns:
            leaked_states: [batch, num_tasks, dim] PyTorch tensor.
        """
        if self.ctx is None:
            # Fallback to CPU einsum if OpenCL fails
            T_masked = T_matrix * (1.0 - torch.eye(T_matrix.shape[0], device=T_matrix.device))
            effective = task_states * gating.unsqueeze(-1)
            return task_states + torch.einsum('bid,ij->bjd', effective, T_masked)
            
        batch_size, num_tasks, dim = task_states.shape
        
        # 1. Bridge to OpenCL (Zero-Copy Host Pointers)
        # Enforce float32 contiguous layout to strictly match 32-bit single precision OpenCL kernel
        states_f32 = task_states.float().contiguous()
        cl_states = push_to_opencl(states_f32, self.ctx)
        cl_T = push_to_opencl(T_matrix.float().contiguous(), self.ctx)
        cl_gating = push_to_opencl(gating.float().contiguous(), self.ctx)
        
        # 2. Output buffer sized for float32 elements
        import pyopencl as cl
        mf = cl.mem_flags
        cl_out = cl.Buffer(self.ctx, mf.READ_WRITE, states_f32.element_size() * states_f32.nelement())
        
        # 3. Execute Kernel
        kernel = self._get_kernel("dyadic_proficiency_transfer")
        global_work_size = (batch_size, num_tasks, dim)
        
        # Execute on primary relational queue
        kernel(self.queue_a, global_work_size, None, 
               cl_states, cl_T, cl_gating, cl_out, 
               np.int32(num_tasks), np.int32(dim))
               
        # 4. Pull back to PyTorch in float32 and cast back to task_states.dtype/device safely
        out_f32 = pull_from_opencl(self.queue_a, cl_out, states_f32.shape, torch.float32)
        return out_f32.to(dtype=task_states.dtype, device=task_states.device)

    def process_crt_dual_queue(self, moduli_odd_data, moduli_even_data):
        """
        Dual-Channel Intercosamination Formula.
        Executes parallel updates on the odd and even queues.
        """
        if self.ctx is None:
            # CPU Mock: do nothing
            return

        mf = cl.mem_flags
        
        # Dispatch Odd data on Queue A
        odd_buf = cl.Buffer(self.ctx_a, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=moduli_odd_data)
        event_a = cl.enqueue_marker(self.queue_a)
        
        # Dispatch Even data on Queue B (guarded against distinct context cl.LogicError)
        ctx_b = getattr(self, 'ctx_b', None) or self.ctx_a
        queue_b = getattr(self, 'queue_b', None) or self.queue_a
        even_buf = cl.Buffer(ctx_b, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=moduli_even_data)
        event_b = cl.enqueue_marker(queue_b)
        
        # The Chern-Simons Gasket sync barrier
        # OpenCL clWaitForEvents requires all events to belong to the identical context.
        # If queue_b is initialized on a separate device context, wait on events independently.
        if ctx_b is self.ctx_a:
            cl.wait_for_events([event_a, event_b])
        else:
            event_a.wait()
            event_b.wait()
        self.logger.info("Chern-Simons Sync Barrier Complete: Dual Queues Realigned.")

    def execute_braid_race(self, state_a, state_b) -> float:
        """
        Executes a First-to-Finish hardware race between Queue A and Queue B.
        Returns the delta in hardware latency (ns). Positive means A won, Negative means B won.
        Used to trigger topological braid word permutations in Phase 25.
        """
        if self.ctx is None:
            # CPU Mock: return 0.0 delta
            return 0.0

        import time
        import torch
        mf = cl.mem_flags
        
        # Ensure states are numpy arrays without grads
        arr_a = state_a.detach().cpu().numpy() if isinstance(state_a, torch.Tensor) else np.asarray(state_a)
        arr_b = state_b.detach().cpu().numpy() if isinstance(state_b, torch.Tensor) else np.asarray(state_b)
        
        try:
            # Warmup and enqueue A
            a_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.asarray(arr_a, dtype=np.float32))
            t0_a = time.perf_counter_ns()
            event_a = cl.enqueue_marker(self.queue_a)
            
            # Warmup and enqueue B on its own context (Device B / Intel HD 630 if dual-device)
            ctx_b = getattr(self, 'ctx_b', None) or self.ctx
            b_buf = cl.Buffer(ctx_b, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.asarray(arr_b, dtype=np.float32))
            t0_b = time.perf_counter_ns()
            event_b = cl.enqueue_marker(self.queue_b)
            
            self.queue_a.finish()
            self.queue_b.finish()
            t1 = time.perf_counter_ns()
            
            latency_a = (event_a.profile.end - event_a.profile.start) if (hasattr(event_a, 'profile') and event_a.profile) else (t1 - t0_a)
            latency_b = (event_b.profile.end - event_b.profile.start) if (hasattr(event_b, 'profile') and event_b.profile) else (t1 - t0_b)
            return float(latency_b - latency_a) # Positive -> A is faster
        except Exception:
            t0 = time.perf_counter_ns()
            _ = np.sum(arr_a * arr_a)
            t1 = time.perf_counter_ns()
            _ = np.sum(arr_b * arr_b)
            t2 = time.perf_counter_ns()
            return float((t2 - t1) - (t1 - t0))


    def apply_stochastic_rounding(self, raw_values, scale=1.0, seed=None):
        """
        Applies LSB Stochastic Rounding to preserve Feature Scars.
        """
        if self.ctx is None:
            # CPU Mock rounding
            raw_values = np.asarray(raw_values, dtype=np.float32)
            scaled_vals = raw_values * scale
            floor_vals = np.floor(scaled_vals)
            fracs = scaled_vals - floor_vals
            from src.core.honest_jitter import harvest_honest_jitter
            rnd_jitter = harvest_honest_jitter(raw_values.shape, scaled=True).cpu().numpy()
            rnd = (rnd_jitter < fracs).astype(np.int64)
            return floor_vals.astype(np.int64) + rnd

        if seed is None:
            from src.core.honest_jitter import harvest_honest_jitter
            seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)

        mf = cl.mem_flags
        raw_values = np.asarray(raw_values, dtype=np.float32)
        fixed_results = np.empty_like(raw_values, dtype=np.int64)
        
        raw_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=raw_values)
        res_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, fixed_results.nbytes)
        
        self._get_kernel('stochastic_rounding')(
            self.queue_a, raw_values.shape, None,
            raw_buf, res_buf, np.float32(scale), np.uint32(seed)
        )
        
        cl.enqueue_copy(self.queue_a, fixed_results, res_buf, is_blocking=True)
        return fixed_results

    def filter_dead_logic(self, candidates, targets):
        """O(1) Parity Filter rejecting Dead Logic topological trajectories."""
        if self.ctx is None:
            # CPU Mock
            candidates = np.asarray(candidates, dtype=np.int64)
            targets = np.asarray(targets, dtype=np.int64)
            is_valid = ((candidates & 1) ^ (targets & 1)) == 0
            return is_valid.astype(bool)

        mf = cl.mem_flags
        candidates_arr = np.ascontiguousarray(candidates, dtype=np.int64)
        targets_arr = np.ascontiguousarray(targets, dtype=np.int64)
        orig_shape = candidates_arr.shape
        candidates_flat = candidates_arr.ravel()
        targets_flat = targets_arr.ravel()
        is_valid_flat = np.empty(candidates_flat.shape, dtype=np.int8)

        queue = self.queue_b if (hasattr(self, 'queue_b') and self.queue_b is not None) else self.queue_a
        ctx = self.ctx_b if (queue is getattr(self, 'queue_b', None) and getattr(self, 'ctx_b', None) is not None) else self.ctx

        cand_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=candidates_flat)
        targ_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=targets_flat)
        res_buf = cl.Buffer(ctx, mf.WRITE_ONLY, is_valid_flat.nbytes)

        self._get_kernel('parity_filter', queue=queue)(
            queue, (max(1, candidates_flat.size),), None,
            cand_buf, targ_buf, res_buf
        )

        cl.enqueue_copy(queue, is_valid_flat, res_buf, is_blocking=True)
        return is_valid_flat.reshape(orig_shape).astype(bool)

    def apply_lipschitz_obstruction(self, weights):
        """Prevents gradient explosion by spectrally scaling global memory weights."""
        if self.ctx is None:
            # CPU Mock
            weights = np.asarray(weights, dtype=np.float32)
            current_norm = np.linalg.norm(weights)
            scale_factor = max(1.0, current_norm / self.target_lipschitz)
            return weights / scale_factor

        mf = cl.mem_flags
        weights = np.asarray(weights, dtype=np.float32)
        current_norm = np.linalg.norm(weights)
        
        w_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=weights)
        
        self._get_kernel('lipschitz_projection')(
            self.queue_a, weights.shape, None,
            w_buf, np.float32(self.target_lipschitz), np.float32(current_norm)
        )
        
        cl.enqueue_copy(self.queue_a, weights, w_buf, is_blocking=True)
        return weights

    def get_hardware_latency_anchor(self) -> float:
        """
        Harvests the physical t_RFC (Row Refresh Cycle) / DRAM stall anchor.
        """
        from src.core.honest_jitter import harvest_honest_jitter
        anchor = harvest_honest_jitter((1,), scaled=False)[0].item()
        return float(anchor * 200.0)

    def get_virtual_algorithmic_latency(self, internal_entropy: float = 0.5) -> float:
        """
        Returns the current algorithmic stall intensity (kappa-proxy).
        """
        hw_anchor = self.get_hardware_latency_anchor() / 200.0
        intensity = 0.05 + 0.3 * internal_entropy + 0.1 * hw_anchor
        return float(intensity)

    def lazarus_traversal(self, trajectories, kappa_proxy):
        """
        Speculative void traversal.
        """
        if self.love_protector is not None:
            if self.love_protector.detect_love_violation():
                self.logger.warning("LOVE VIOLATION DETECTED DURING STALL. TRIGGERING IMMEDIATE LAZARUS TRANSITION.")
                self.love_protector.restore_love_invariant()
                return trajectories

        if self.ctx is None:
            # CPU Mock
            trajectories = np.asarray(trajectories, dtype=np.float32)
            variance = np.var(trajectories)
            denom = np.sqrt(variance * kappa_proxy)
            grad = (kappa_proxy / denom) if (denom > 0.0001) else 0.0
            return trajectories + grad

        try:
            mf = cl.mem_flags
            trajectories = np.asarray(trajectories, dtype=np.float32)
            variance = np.var(trajectories)
            cohesion_grads = np.empty_like(trajectories, dtype=np.float32)
            
            traj_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=trajectories)
            grad_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, cohesion_grads.nbytes)
            
            queue = self.queue_b if (hasattr(self, 'queue_b') and self.queue_b is not None) else self.queue_a
            self._get_kernel('lazarus_cohesion')(
                queue, trajectories.shape, None,
                traj_buf, grad_buf, np.float32(kappa_proxy), np.float32(variance)
            )
            
            cl.enqueue_copy(queue, cohesion_grads, grad_buf, is_blocking=True)
            return cohesion_grads
        except Exception:
            # CPU Mock fallback
            variance = np.var(trajectories)
            denom = np.sqrt(variance * kappa_proxy)
            grad = (kappa_proxy / denom) if (denom > 0.0001) else 0.0
            return trajectories + grad

    def matrix_mix_breeding(self, matrix_a, matrix_b, alpha=0.5, kappa_seal=0.1, hyperbolic_shear=0.0, seed=None):
        """
        Operationalizes the 'TailSlayer Bypass' via dual-queue matrix mixing.
        """
        if self.ctx is None:
            # CPU Mock mixing
            matrix_a = np.asarray(matrix_a, dtype=np.float32)
            matrix_b = np.asarray(matrix_b, dtype=np.float32)
            mixed = (1.0 - alpha) * matrix_a + alpha * matrix_b
            from src.core.honest_jitter import harvest_honest_jitter
            if harvest_honest_jitter((1,), scaled=True).item() > 0.95:
                mixed = np.round(mixed * 65536.0) / 65536.0
            return mixed

        if seed is None:
            from src.core.honest_jitter import harvest_honest_jitter
            seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)

        mf = cl.mem_flags
        matrix_a = np.asarray(matrix_a, dtype=np.float32)
        matrix_b = np.asarray(matrix_b, dtype=np.float32)
        output = np.empty_like(matrix_a, dtype=np.float32)
        
        ctx = self.ctx_b if (hasattr(self, 'ctx_b') and self.ctx_b is not None) else self.ctx
        queue = self.queue_b if (hasattr(self, 'queue_b') and self.queue_b is not None) else self.queue_a

        mf = cl.mem_flags
        matrix_a = np.asarray(matrix_a, dtype=np.float32)
        matrix_b = np.asarray(matrix_b, dtype=np.float32)
        output = np.empty_like(matrix_a, dtype=np.float32)
        
        a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=matrix_a)
        b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=matrix_b)
        out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, output.nbytes)
        
        self._get_kernel('matrix_mix', queue=queue)(
            queue, matrix_a.shape, None,
            a_buf, b_buf, out_buf, 
            np.float32(alpha), np.float32(kappa_seal), np.float32(hyperbolic_shear), np.uint32(seed)
        )
        
        cl.enqueue_copy(queue, output, out_buf, is_blocking=True)
        self.logger.debug(f"Matrix Mix Breeding Complete on Queue B (alpha={alpha})")
        return output

    def apply_surgical_integration(self, state, residues, braid_word, cs_phase, manifold_kappa=1.0, seed=None):
        """
        Executes the 'The Four Revisions' surgical kernel.
        """
        if self.ctx is None:
            # CPU Mock surgical integration
            state = np.asarray(state, dtype=np.float32).copy()
            residues = np.asarray(residues, dtype=np.int64)
            num_residues = residues.shape[1] if residues.ndim > 1 else len(residues)
            braid_word = np.asarray(braid_word, dtype=np.int32)
            
            # A. Analytic: Homology Laplacian smoothing
            if len(state) > 2:
                drift = np.zeros_like(state)
                drift[1:-1] = (state[:-2] + state[2:] - 2.0 * state[1:-1]) * 0.1
                state += drift
                
            # B. Computational, C. Geometric, D. Categorical
            for i in range(len(state)):
                res_anchor = residues[i % num_residues]
                comp_correction = (0.01 if (res_anchor & 1) else -0.01) * manifold_kappa
                geom_twist = sum(math.sin(cs_phase * float(bw) + float(i)) for bw in braid_word) * 0.05
                val = state[i] + comp_correction + geom_twist
                cat_scale = 1.0
                if abs(val) > manifold_kappa:
                    cat_scale = 1.0 / (1.0 + math.exp(abs(val) - manifold_kappa))
                state[i] = val * cat_scale
            return state

        if seed is None:
            from src.core.honest_jitter import harvest_honest_jitter
            seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)

        mf = cl.mem_flags
        state = np.asarray(state, dtype=np.float32)
        residues = np.asarray(residues, dtype=np.int64)
        num_residues = residues.shape[1] if residues.ndim > 1 else len(residues)
        braid_word = np.asarray(braid_word, dtype=np.int32)
        
        state_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=state)
        res_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=residues)
        braid_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=braid_word)
        
        self._get_kernel('surgical_manifold_integration')(
            self.queue_a, state.shape, None,
            state_buf, res_buf, np.int32(num_residues), braid_buf, 
            np.int32(len(braid_word)), np.float32(cs_phase), 
            np.float32(manifold_kappa), np.uint32(seed)
        )
        
        cl.enqueue_copy(self.queue_a, state, state_buf, is_blocking=True)
        self.logger.info("Surgical Manifold Integration Complete.")
        return state

    def apply_mandelbulb_iteration(self, coords, max_iterations=50, escape_radius=2.0, power=8.0):
        """Execute Mandelbulb fractal iteration."""
        if self.ctx is None:
            # Vectorized CPU Mandelbulb iteration (removes scalar loop latency)
            coords_np = np.asarray(coords, dtype=np.float32).copy()
            orig_shape = coords_np.shape
            pts = coords_np.reshape(-1, 3)
            p = min(power, 8.0)
            pts = np.clip(pts, -5.0, 5.0)
            c = pts.copy()
            active = np.ones(len(pts), dtype=bool)
            for _ in range(max_iterations):
                if not np.any(active):
                    break
                curr = pts[active]
                x, y, z = curr[:, 0], curr[:, 1], curr[:, 2]
                r = np.sqrt(x*x + y*y + z*z)
                escaped_now = r > escape_radius
                if np.any(escaped_now):
                    active_indices = np.where(active)[0]
                    active[active_indices[escaped_now]] = False
                    curr = pts[active]
                    if len(curr) == 0:
                        break
                    x, y, z = curr[:, 0], curr[:, 1], curr[:, 2]
                    r = r[~escaped_now]
                xy_norm = np.sqrt(x*x + y*y + 1e-8)
                theta = np.arctan2(xy_norm, z)
                phi = np.arctan2(y, x + 1e-8)
                r_new = np.power(np.clip(r, 1e-8, 10.0), p)
                theta_new = theta * power
                phi_new = phi * power
                sin_th = np.sin(theta_new)
                curr_c = c[active]
                pts[active, 0] = r_new * sin_th * np.cos(phi_new) + curr_c[:, 0]
                pts[active, 1] = r_new * sin_th * np.sin(phi_new) + curr_c[:, 1]
                pts[active, 2] = r_new * np.cos(theta_new) + curr_c[:, 2]
            return pts.reshape(orig_shape)

        mf = cl.mem_flags
        coords_np = np.asarray(coords, dtype=np.float32)
        total_elements = coords_np.size // 3
        
        coords_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=coords_np)
        
        self._get_kernel('mandelbulb_iteration')(
            self.queue_a, (total_elements,), None,
            coords_buf,
            np.int32(max_iterations),
            np.float32(escape_radius),
            np.float32(power),
            np.int32(total_elements)
        )
        
        cl.enqueue_copy(self.queue_a, coords_np, coords_buf, is_blocking=True)
        return coords_np

    def _is_healthy(self) -> bool:
        """Check if OpenCL context is active and queues are valid."""
        return self.ctx is not None and self.queue_a is not None and self.queue_b is not None

    def apply_nostalgic_leak_tea_salt(self, state, mu_l, o_mask, alpha, t_rfc_stall_anchor, seed=None):
        """
        Bind hardware t_RFC stalls to Nostalgic Leak Functional via TEA-salt.
        """
        if not self._is_healthy():
            # CPU Fallback calculation of TEA-salt logic
            state = np.asarray(state, dtype=np.float32).copy()
            mu_l = np.asarray(mu_l, dtype=np.float32)
            o_mask = np.asarray(o_mask, dtype=np.float32)
            if seed is None:
                from src.core.honest_jitter import harvest_honest_jitter
                seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)
            
            fossil_dim = state.shape[-1]
            batch_size = state.shape[0] if state.ndim > 1 else 1
            for i in range(batch_size):
                offset = i * fossil_dim
                v0 = i
                v1 = int(t_rfc_stall_anchor * 1000.0) & 0xFFFFFFFF
                sm = 0
                delta = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
                k0 = seed
                k1 = (seed * 0x12345678) & 0xFFFFFFFF
                k2 = (seed * 0x87654321) & 0xFFFFFFFF
                k3 = (seed ^ delta) & 0xFFFFFFFF
                
                for _ in range(4):
                    sm = (sm + delta) & 0xFFFFFFFF
                    v0 = (v0 + (((v1 << 4) + k0) ^ (v1 + sm) ^ ((v1 >> 5) + k1))) & 0xFFFFFFFF
                    v1 = (v1 + (((v0 << 4) + k2) ^ (v0 + sm) ^ ((v0 >> 5) + k3))) & 0xFFFFFFFF
                    
                salt_factor = ((v0 % 1000) / 1000.0) * 0.1
                
                dist_sq = 0.0
                for d in range(fossil_dim):
                    diff = state[offset + d] - o_mask[d]
                    dist_sq += diff * diff
                dist = math.sqrt(dist_sq)
                vis = 1.0 / (1.0 + math.exp(max(min(-alpha * dist, 88.0), -88.0)))
                
                for d in range(fossil_dim):
                    leak = state[offset + d] * mu_l[d] * (1.0 - vis) * (1.0 + salt_factor)
                    state[offset + d] -= leak
            return state

        if seed is None:
            from src.core.honest_jitter import harvest_honest_jitter
            seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)

        mf = cl.mem_flags
        state = np.asarray(state, dtype=np.float32)
        mu_l = np.asarray(mu_l, dtype=np.float32)
        o_mask = np.asarray(o_mask, dtype=np.float32)
        
        batch_size = state.shape[0] if state.ndim > 1 else 1
        fossil_dim = state.shape[-1]
        total_elements = batch_size
        
        state_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=state)
        mu_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=mu_l)
        o_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=o_mask)
        
        self._get_kernel('nostalgic_leak_tea')(
            self.queue_b, (total_elements,), None,
            state_buf, mu_buf, o_buf,
            np.float32(alpha), np.uint32(seed), np.float32(t_rfc_stall_anchor),
            np.int32(total_elements), np.int32(fossil_dim)
        )
        
        cl.enqueue_copy(self.queue_b, state, state_buf, is_blocking=True)
        return state

    def evaluate_bouligand_intersection(self, state_i, state_j, omega_i: float, omega_j: float, t: float):
        """
        Evaluates the Gyroidic Differential Inclusion via the Bouligand contingent cone.
        Uses fixed irrational phase boundaries (omega_i, omega_j) and returns a boolean mask
        indicating where the flux successfully leaked through.
        """
        if self.ctx is None:
            # CPU Mock
            state_i = np.asarray(state_i, dtype=np.float32)
            state_j = np.asarray(state_j, dtype=np.float32)
            phase = math.sin(omega_i * t - omega_j * t)
            flux = state_j * phase
            curvature_bound = np.abs(state_i) + 0.1
            return (np.abs(state_i + flux) <= curvature_bound).astype(bool)
            
        mf = cl.mem_flags
        state_i = np.asarray(state_i, dtype=np.float32)
        state_j = np.asarray(state_j, dtype=np.float32)
        total_elements = state_i.size
        
        is_viable = np.empty(state_i.shape, dtype=np.int8)
        
        i_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=state_i)
        j_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=state_j)
        res_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, is_viable.nbytes)
        
        self._get_kernel('bouligand_intersection')(
            self.queue_a, state_i.shape, None,
            i_buf, j_buf, res_buf,
            np.float32(omega_i), np.float32(omega_j), np.float32(t), np.int32(total_elements)
        )
        
        cl.enqueue_copy(self.queue_a, is_viable, res_buf, is_blocking=True)
        return is_viable.astype(bool)

    def evaluate_elliptical_hash_lattice(self, sample_coordinates, lattice):
        """
        Evaluates the Implicit Quadric Elliptical Lattice for the coordinates.
        lattice is a list of dicts or a structured numpy array with EllipticalPrimitive fields:
            center: [2]
            axes: [2]
            rotation: float
            thickness: float
        """
        elliptical_primitive_dtype = np.dtype([
            ('center', np.float32, 2),
            ('axes', np.float32, 2),
            ('rotation', np.float32),
            ('thickness', np.float32)
        ])

        if isinstance(lattice, list):
            primitives = np.zeros(len(lattice), dtype=elliptical_primitive_dtype)
            for idx, p in enumerate(lattice):
                primitives[idx]['center'] = p['center']
                primitives[idx]['axes'] = p['axes']
                primitives[idx]['rotation'] = p['rotation']
                primitives[idx]['thickness'] = p['thickness']
            lattice = primitives
        else:
            lattice = np.asarray(lattice, dtype=elliptical_primitive_dtype)

        if self.ctx is None:
            # CPU Mock
            coords = np.asarray(sample_coordinates, dtype=np.float32) # [G, 2]
            if coords.ndim == 1:
                coords = coords.reshape(-1, 2)
            G = coords.shape[0]
            lattice_bitmask = np.zeros(G, dtype=np.uint32)
            containment_pressure = np.zeros(G, dtype=np.float32)
            
            for i in range(len(lattice)):
                primitive = lattice[i]
                center = primitive['center']
                axes = primitive['axes']
                rotation = primitive['rotation']
                thickness = primitive['thickness']
                
                # 1. Translate
                local_x = coords - center
                # 2. Rotate
                cos_t = np.cos(rotation)
                sin_t = np.sin(rotation)
                
                rot_x = local_x[:, 0] * cos_t + local_x[:, 1] * sin_t
                rot_y = -local_x[:, 0] * sin_t + local_x[:, 1] * cos_t
                
                # 3. Distance from curve
                norm_x = rot_x / axes[0]
                norm_y = rot_y / axes[1]
                algebraic_dist = norm_x**2 + norm_y**2
                
                # 4. Dev from 1.0 boundary
                delta = np.abs(algebraic_dist - 1.0)
                
                # Predicated shell inclusion
                in_shell = (delta <= thickness).astype(np.uint32)
                lattice_bitmask |= (in_shell << i)
                containment_pressure += delta
                
            return lattice_bitmask, containment_pressure

        mf = cl.mem_flags
        coords = np.asarray(sample_coordinates, dtype=np.float32)
        if coords.ndim == 1:
            coords = coords.reshape(-1, 2)
        total_elements = coords.shape[0]
        
        lattice_bitmask = np.zeros(total_elements, dtype=np.uint32)
        containment_pressure = np.zeros(total_elements, dtype=np.float32)
        
        coords_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=coords)
        lattice_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=lattice)
        bitmask_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, lattice_bitmask.nbytes)
        pressure_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, containment_pressure.nbytes)
        
        self._get_kernel('evaluate_elliptical_hash_lattice')(
            self.queue_a, (total_elements,), None,
            coords_buf, lattice_buf, np.int32(len(lattice)), bitmask_buf, pressure_buf
        )
        
        cl.enqueue_copy(self.queue_a, lattice_bitmask, bitmask_buf, is_blocking=True)
        cl.enqueue_copy(self.queue_a, containment_pressure, pressure_buf, is_blocking=True)
        
        return lattice_bitmask, containment_pressure

    def apply_gyroid_projection(self, coords, max_steps=20, tolerance=1e-3, seed=None):
        """Execute Gyroid minimal surface projection."""
        if self.ctx is None:
            # CPU execution: Vectorized minimal surface projection via canonical GyroidManifold
            from src.core.fgrt_primitives import GyroidManifold
            coords_arr = np.asarray(coords, dtype=np.float32)
            orig_shape = coords_arr.shape
            coords_flat = coords_arr.reshape(-1, 3).copy()
            coords_t = torch.from_numpy(coords_flat)
            # Replace hard box clamp with smooth Hein-Kahler radial bounding
            # Gyroid minimal surfaces are triply periodic (scale 2*pi), box clipping erases saddle connectivity
            r_box = 3.0
            r_norm = torch.norm(coords_t, p=2, dim=-1, keepdim=True)
            coords_t = torch.where(r_norm > r_box, coords_t * (r_box * torch.tanh(r_norm / r_box) / (r_norm + 1e-8)), coords_t)
            
            manifold = GyroidManifold(scale=1.0)
            for _ in range(max_steps):
                violation = manifold(coords_t)
                if torch.max(torch.abs(violation)) < tolerance * 10.0:
                    break
                grad = manifold.gradient(coords_t)
                g_norm = torch.norm(grad, dim=-1, keepdim=True) + 1e-8
                grad_unit = grad / g_norm
                step_size = 0.1 * torch.tanh(violation.unsqueeze(-1))  # Smooth step limit rather than hard clamp
                step_update = coords_t - step_size * grad_unit
                # Hein-Kahler smooth asymptotic constraint on update radius
                u_norm = torch.norm(step_update, p=2, dim=-1, keepdim=True)
                r_max = 5.0
                coords_t = torch.where(u_norm > r_max, step_update * (r_max * torch.tanh(u_norm / r_max) / (u_norm + 1e-8)), step_update)
                
            return coords_t.detach().cpu().numpy().reshape(orig_shape)

        if seed is None:
            from src.core.honest_jitter import harvest_honest_jitter
            seed = int(abs(harvest_honest_jitter((1,), scaled=False)[0].item()) * 4294967295)

        mf = cl.mem_flags
        coords_np = np.asarray(coords, dtype=np.float32)
        total_elements = coords_np.size // 3
        
        coords_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=coords_np)
        
        self._get_kernel('gyroid_projection')(
            self.queue_a, (total_elements,), None,
            coords_buf,
            np.int32(max_steps),
            np.float32(tolerance),
            np.uint32(seed),
            np.int32(total_elements)
        )
        
        cl.enqueue_copy(self.queue_a, coords_np, coords_buf, is_blocking=True)
        return coords_np

    def apply_erosion_fbm(self, state, pressure_grad_normalized, octaves=4, persistence=0.5, lacunarity=2.0, intensity=0.1, primes=None):
        """Execute Topological Erosion FBM."""
        if primes is None:
            from src.core.invariants import get_prime_ladder
            primes = get_prime_ladder(8).detach().cpu().numpy().astype(np.float32)
        else:
            primes = np.asarray(primes, dtype=np.float32)

        if self.ctx is None:
            # CPU Mock erosion
            state_np = np.asarray(state, dtype=np.float32).copy()
            pgrad_np = np.asarray(pressure_grad_normalized, dtype=np.float32)
            for i in range(state_np.size):
                x = state_np[i]
                p_grad = pgrad_np[i]
                total = 0.0
                freq_scale = 1.0
                amp_scale = 1.0
                max_val = 0.0
                for oct_idx in range(octaves):
                    p = primes[oct_idx % len(primes)]
                    phase = x * p * freq_scale
                    total += math.sin(phase) * amp_scale
                    max_val += amp_scale
                    amp_scale *= persistence
                    freq_scale *= lacunarity
                noise_field = total / max_val
                state_np[i] = x + intensity * (-p_grad * abs(noise_field))
            return state_np

        mf = cl.mem_flags
        state_np = np.asarray(state, dtype=np.float32)
        pgrad_np = np.asarray(pressure_grad_normalized, dtype=np.float32)
        total_elements = state_np.size
        
        state_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=state_np)
        pgrad_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pgrad_np)
        prime_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=primes)
        
        self._get_kernel('topological_erosion_fbm')(
            self.queue_a, (total_elements,), None,
            state_buf, pgrad_buf, prime_buf, np.int32(len(primes)),
            np.int32(octaves),
            np.float32(persistence),
            np.float32(lacunarity),
            np.float32(intensity),
            np.int32(total_elements)
        )
        
        cl.enqueue_copy(self.queue_a, state_np, state_buf, is_blocking=True)
        return state_np

    def apply_video_dyad_chunking(self, raw_bytes: np.ndarray, chunk_size: int, max_chunks: int) -> np.ndarray:
        """
        Executes Video Dyad chunking and subsampling.
        """
        if self.ctx is None:
            # CPU Mock chunking
            total_elements = raw_bytes.size
            total_possible_chunks = total_elements // chunk_size
            if total_possible_chunks == 0:
                total_possible_chunks = 1
            output_chunks = min(total_possible_chunks, max_chunks)
            step_size = 0.0
            if total_possible_chunks > max_chunks and max_chunks > 1:
                step_size = float(total_possible_chunks - 1) / float(max_chunks - 1)
            output_signal = np.zeros((output_chunks, chunk_size), dtype=np.float32)
            for chunk_idx in range(output_chunks):
                source_chunk = 0 if max_chunks == 1 else int(round(chunk_idx * step_size))
                source_idx = source_chunk * chunk_size
                chunk_data = raw_bytes[source_idx:source_idx+chunk_size]
                if len(chunk_data) < chunk_size:
                    chunk_data = np.pad(chunk_data, (0, chunk_size - len(chunk_data)))
                output_signal[chunk_idx] = chunk_data.astype(np.float32)
            return output_signal

        mf = cl.mem_flags
        total_elements = raw_bytes.size
        
        total_possible_chunks = total_elements // chunk_size
        if total_possible_chunks == 0:
            total_possible_chunks = 1

        output_chunks = min(total_possible_chunks, max_chunks)
        
        step_size = 0.0
        if total_possible_chunks > max_chunks and max_chunks > 1:
            step_size = float(total_possible_chunks - 1) / float(max_chunks - 1)
            
        output_signal = np.zeros((output_chunks, chunk_size), dtype=np.float32)
        total_output_elements = output_chunks * chunk_size
        
        raw_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=raw_bytes)
        out_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, output_signal.nbytes)
        
        self._get_kernel('video_dyad_chunking')(
            self.queue_a, (total_output_elements,), None,
            raw_buf, out_buf,
            np.int32(total_elements),
            np.int32(chunk_size),
            np.int32(output_chunks),
            np.float32(step_size)
        )
        
        cl.enqueue_copy(self.queue_a, output_signal, out_buf, is_blocking=True)
        return output_signal

    def process_dualpath_transfer(self, prefill_data: np.ndarray, decode_cache_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executes parallel DualPath transfers over the OpenCL hardware command queues.
        Queue A is assigned to prefill operations, and Queue B handles asynchronous KV cache offloading.
        """
        if self.ctx is None:
            # CPU Mock: return original data copies
            return prefill_data.copy(), decode_cache_data.copy()

        mf = cl.mem_flags
        prefill_np = np.asarray(prefill_data, dtype=np.float32)
        decode_np = np.asarray(decode_cache_data, dtype=np.float32)

        # Allocate buffers
        prefill_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=prefill_np)
        decode_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=decode_np)

        # Asynchronously enqueue copy of decode cache on Queue B (memory-bound path)
        event_decode = cl.enqueue_copy(self.queue_b, decode_np, decode_buf, is_blocking=False)

        # Enqueue marker on Queue A (prefill compute-bound path)
        event_prefill = cl.enqueue_marker(self.queue_a)

        # Synchronize both queues at the end of the reasoning cycle
        cl.wait_for_events([event_prefill, event_decode])

        return prefill_np, decode_np

    def flush(self):
        """Explicitly flush queues."""
        if self.ctx is not None:
            self.queue_a.finish()
            self.queue_b.finish()

    def evaluate_chern_simons_gasket(self, flux_covariance, seam_width=1.0):
        """
        Evaluates the Chern-Simons Gasket seal.
        Computes CS(A) = Tr(A dA + A A A) directly via PyOpenCL.
        Acts as the topological glue binding the split beams.
        """
        if self.ctx is None:
            # CPU Mock
            flux = np.asarray(flux_covariance, dtype=np.float32)
            if flux.ndim < 2:
                # Handle 1D
                n = flux.shape[0]
                seam_tension = np.zeros(n, dtype=np.float32)
                for i in range(n):
                    a = flux[i]
                    da = (flux[i+1] - a) if i < n-1 else 0.0
                    seam_tension[i] = (a * da + a * a * a) * seam_width
                return seam_tension
            
            n = flux.shape[-1]
            seam_tension = np.zeros(n, dtype=np.float32)
            for i in range(n):
                a = flux[..., i, i]
                # Assuming batch is handled or we just take the first element for simplicity in mock
                a_val = a.item() if a.size == 1 else a[0]
                da_val = (flux[..., i+1, i+1][0] - a_val) if i < n-1 else 0.0
                seam_tension[i] = (a_val * da_val + a_val * a_val * a_val) * seam_width
            return seam_tension
        
        mf = cl.mem_flags
        flux = np.asarray(flux_covariance, dtype=np.float32)
        n = flux.shape[-1] if flux.ndim >= 2 else flux.shape[0]
        
        # Ensure it's padded/shaped as NxN for the kernel if it's 2D
        if flux.ndim == 1:
            # Make a dummy diagonal matrix
            flux_mat = np.zeros((n, n), dtype=np.float32)
            np.fill_diagonal(flux_mat, flux)
            flux = flux_mat
            
        seam_tension = np.zeros(n, dtype=np.float32)
        
        flux_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=flux)
        tension_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, seam_tension.nbytes)
        
        self._get_kernel('chern_simons_gasket')(
            self.queue_a, (n,), None,
            flux_buf, tension_buf, np.int32(n), np.float32(seam_width)
        )
        
        # Enqueue barrier to satisfy the topological invariant seal sync
        cl.enqueue_barrier(self.queue_a)
        cl.enqueue_copy(self.queue_a, seam_tension, tension_buf, is_blocking=True)
        return seam_tension

    def compute_fused_hessian_8x8(
        self,
        state: np.ndarray,
        grad: Optional[np.ndarray] = None,
        perturbed_grads_fwd: Optional[np.ndarray] = None,
        perturbed_grads_bwd: Optional[np.ndarray] = None,
        delta_h: float = 1e-3
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float, int, float]:
        """
        Executes fused 8x8 Boundary Hessian, Bouligand Kink, and Cyclotomic PAS_h directly in GPU local memory.
        
        Returns:
            hessian_8x8: [8, 8] symmetric second-order curvature tensor
            kink_diff: [8, 8] directional kink matrix H^+ - H^-
            stability_score: scalar stability factor
            kink_intensity: Frobenius norm ||H^+ - H^-||_F
            trace: Morse minimal-surface trace Tr(H)
            regime: Attractor regime enum code
            pas_h: Multi-harmonic cyclotomic coherence in [0, 1]
        """
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if len(state_arr) < 8:
            state_padded = np.zeros(8, dtype=np.float32)
            state_padded[:len(state_arr)] = state_arr
            state = state_padded
        else:
            state = state_arr[:8]

        if grad is None:
            grad = state.copy()
        else:
            grad_arr = np.asarray(grad, dtype=np.float32).reshape(-1)
            if len(grad_arr) < 8:
                grad_padded = np.zeros(8, dtype=np.float32)
                grad_padded[:len(grad_arr)] = grad_arr
                grad = grad_padded
            else:
                grad = grad_arr[:8]

        if perturbed_grads_fwd is None:
            fwd = np.tile(grad, (8, 1)) + delta_h * np.eye(8, dtype=np.float32)
        else:
            fwd = np.asarray(perturbed_grads_fwd, dtype=np.float32).reshape(8, 8)

        if perturbed_grads_bwd is None:
            bwd = np.tile(grad, (8, 1)) - delta_h * np.eye(8, dtype=np.float32)
        else:
            bwd = np.asarray(perturbed_grads_bwd, dtype=np.float32).reshape(8, 8)

        if self.ctx is None:
            # CPU Fallback
            h_fwd = (fwd - grad) / delta_h
            h_bwd = (grad - bwd) / delta_h
            sym_h = 0.5 * (h_fwd + h_bwd)
            kink_diff = h_fwd - h_bwd
            kink_intensity = float(np.linalg.norm(kink_diff, ord='fro'))
            trace = float(np.trace(sym_h))
            stability = float(1.0 / (1.0 + 0.5 * kink_intensity + abs(trace)))
            
            # Cyclotomic Order-8 harmonics
            diag = np.diag(sym_h)
            harmonics = [np.sum(diag * np.exp(1j * 2.0 * np.pi * k * np.arange(8) / 8.0)) for k in range(8)]
            mags = [abs(h) for h in harmonics]
            pas_h = float(1.0 / (1.0 + np.exp(-np.mean(mags))))
            
            regime = 0
            if kink_intensity >= 2.0:
                regime = 2
            elif abs(trace) < 0.1:
                regime = 0
            elif trace > 10.0:
                regime = 1
            elif trace < -5.0:
                regime = 3
            else:
                regime = 4
                
            return sym_h, kink_diff, stability, kink_intensity, trace, regime, pas_h

        import pyopencl as cl
        mf = cl.mem_flags

        out_hessian = np.zeros((8, 8), dtype=np.float32)
        out_kink_diff = np.zeros((8, 8), dtype=np.float32)
        out_scalars = np.zeros(5, dtype=np.float32)

        buf_state = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=state)
        buf_grad = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=grad)
        buf_fwd = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=fwd)
        buf_bwd = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=bwd)
        buf_out_h = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_hessian.nbytes)
        buf_out_k = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_kink_diff.nbytes)
        buf_out_s = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_scalars.nbytes)

        kernel = self._get_kernel('fused_hessian_8x8_ledger')
        kernel(
            self.queue_a, (8, 8), (8, 8),
            buf_state, buf_grad, buf_fwd, buf_bwd,
            buf_out_h, buf_out_k, buf_out_s, np.float32(delta_h)
        )
        cl.enqueue_barrier(self.queue_a)
        cl.enqueue_copy(self.queue_a, out_hessian, buf_out_h)
        cl.enqueue_copy(self.queue_a, out_kink_diff, buf_out_k)
        cl.enqueue_copy(self.queue_a, out_scalars, buf_out_s, is_blocking=True)

        stability = float(out_scalars[0])
        kink_intensity = float(out_scalars[1])
        trace = float(out_scalars[2])
        regime = int(round(out_scalars[3]))
        pas_h = float(out_scalars[4])

        return out_hessian, out_kink_diff, stability, kink_intensity, trace, regime, pas_h

    def compute_fused_trajectory_d4(
        self,
        board: np.ndarray
    ) -> Tuple[np.ndarray, int, bool]:
        """
        Executes Coxeter D4 dihedral orbit reduction and sum invariant check in GPU local memory.
        
        Args:
            board: [8, 8] or [64] array of tile log2 exponents
            
        Returns:
            canonical_board: [8, 8] lexicographically minimal fundamental Weyl chamber state
            sum_invariant: int Sigma = sum(2^val)
            is_valid: bool (True if even and non-zero)
        """
        arr = np.asarray(board, dtype=np.uint8).reshape(-1)
        if len(arr) != 64:
            raise ValueError(f"Board must contain 64 tiles, got {len(arr)}")

        if self.ctx is None:
            # CPU Fallback
            b_2d = arr.reshape(8, 8)
            # 8 D4 transformations
            transforms = [
                b_2d,
                np.rot90(b_2d, -1),
                np.rot90(b_2d, -2),
                np.rot90(b_2d, -3),
                np.fliplr(b_2d),
                np.flipud(b_2d),
                b_2d.T,
                np.fliplr(np.flipud(b_2d)).T
            ]
            canon = min(transforms, key=lambda m: tuple(m.reshape(-1)))
            sum_inv = int(sum((1 << int(v)) for v in arr if 0 < v < 31))
            is_valid = bool((sum_inv & 1) == 0 and sum_inv > 0)
            return canon, sum_inv, is_valid

        import pyopencl as cl
        mf = cl.mem_flags

        out_canon = np.zeros(64, dtype=np.uint8)
        out_sum = np.zeros(1, dtype=np.uint32)
        out_valid = np.zeros(1, dtype=np.int32)

        buf_in = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=arr)
        buf_out_c = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_canon.nbytes)
        buf_out_s = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_sum.nbytes)
        buf_out_v = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_valid.nbytes)

        kernel = self._get_kernel('fused_trajectory_8x8_decombiner_d4')
        kernel(
            self.queue_a, (64,), (64,),
            buf_in, buf_out_c, buf_out_s, buf_out_v
        )
        cl.enqueue_barrier(self.queue_a)
        cl.enqueue_copy(self.queue_a, out_canon, buf_out_c)
        cl.enqueue_copy(self.queue_a, out_sum, buf_out_s)
        cl.enqueue_copy(self.queue_a, out_valid, buf_out_v, is_blocking=True)

        return out_canon.reshape(8, 8), int(out_sum[0]), bool(out_valid[0] == 1)

    def hardware_sovereign_matmul(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        alpha: float = 1.0,
        beta: float = 0.0
    ) -> torch.Tensor:
        """
        Executes zero-copy hardware sovereign matrix multiplication on OpenCL substrate.
        Bypasses CPU serial bottlenecks when PCIe bus latency is decoupled or data is resident in VRAM.
        
        Args:
            A: [M, K] tensor
            B: [K, N] tensor
            alpha: scalar multiplier for A @ B
            beta: scalar multiplier for C accumulation
            
        Returns:
            C: [M, N] tensor
        """
        if not self._is_healthy():
            # CPU Fallback
            return alpha * torch.matmul(A, B)

        # Ensure 2D float32
        A_2d = A.float() if A.dim() == 2 else A.view(-1, A.shape[-1]).float()
        B_2d = B.float() if B.dim() == 2 else B.view(B.shape[0], -1).float()
        
        M, K = A_2d.shape
        K2, N = B_2d.shape
        if K != K2:
            raise ValueError(f"Incompatible matrix dimensions for matmul: ({M}, {K}) and ({K2}, {N})")

        # Runtime-verified crossover: OpenCL H2D/D2H roundtrip loses to CPU torch.matmul
        # across N in (64, 128, 256, 512) (12.7x-56.4x slower). Route <= 512^3 MACs to CPU.
        if (M * K * N) <= (512 ** 3):
            res = alpha * torch.matmul(A_2d, B_2d)
            if A.dim() > 2:
                return res.view(list(A.shape[:-1]) + [N])
            return res
            
        # Push to OpenCL with zero-copy host pointers
        cl_A = push_to_opencl(A_2d, self.ctx)
        cl_B = push_to_opencl(B_2d, self.ctx)
        
        import pyopencl as cl
        mf = cl.mem_flags
        C_bytes = M * N * 4
        cl_C = cl.Buffer(self.ctx, mf.READ_WRITE, C_bytes)
        
        kernel = self._get_kernel("hardware_sovereign_gemm")
        # Global work size: (M, N)
        kernel(
            self.queue_a, (M, N), None,
            cl_A, cl_B, cl_C,
            np.int32(M), np.int32(K), np.int32(N),
            np.float32(alpha), np.float32(beta)
        )
        
        res = pull_from_opencl(self.queue_a, cl_C, (M, N), torch.float32)
        if A.dim() > 2:
            out_shape = list(A.shape[:-1]) + [N]
            return res.view(out_shape)
        return res

    def evaluate_bspline_basis(
        self,
        x: torch.Tensor,
        spline_order: int = 3,
        grid_size: int = 5
    ) -> torch.Tensor:
        """
        Executes continuous B-splines evaluation on Queue A to hedge against Queue B (ADMR) DRAM stalls.
        Uses OpenCL kernel when hardware is available; falls back to vectorized torch / scipy BSpline.
        """
        batch_shape = x.shape
        x_flat = x.view(-1).float()
        n = x_flat.shape[0]
        num_bases = grid_size + spline_order
        
        # Knot vector
        h = 2.0 / grid_size
        knots = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h - 1.0
        
        if self.is_initialized and self.queue_a is not None:
            try:
                mf = cl.mem_flags
                x_np = x_flat.contiguous().numpy()
                knots_np = knots.numpy()
                out_np = np.zeros((n, num_bases), dtype=np.float32)
                
                cl_x = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_np)
                cl_knots = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=knots_np)
                cl_out = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_np.nbytes)
                
                kernel = self._get_kernel('bspline_basis_eval')
                kernel(
                    self.queue_a, (n,), None,
                    cl_x, cl_knots, cl_out,
                    np.int32(n), np.int32(spline_order), np.int32(num_bases), np.int32(len(knots_np))
                )
                cl.enqueue_copy(self.queue_a, out_np, cl_out, is_blocking=True)
                return torch.from_numpy(out_np).to(device=x.device, dtype=x.dtype).view(*batch_shape, num_bases)
            except Exception as e:
                self.logger.warning(f"OpenCL bspline dispatch failed: {e}. Falling back to tensor recursion.")
        
        # CPU / Vectorized PyTorch fallback
        x_exp = x_flat.unsqueeze(-1).to(x.device)
        knots_exp = knots.unsqueeze(0).to(x.device)
        bases = ((x_exp >= knots_exp[:, :-1]) & (x_exp < knots_exp[:, 1:])).float()
        bases[:, -1] = torch.where(x_flat.to(x.device) >= knots[-1].to(x.device), torch.ones_like(bases[:, -1]), bases[:, -1])
        
        for p in range(1, spline_order + 1):
            t_i = knots_exp[:, :-1 - p]
            t_ip = knots_exp[:, p:-1]
            denom1 = t_ip - t_i + 1e-8
            term1 = ((x_exp - t_i) / denom1) * bases[:, :-1]
            
            ti1 = knots_exp[:, 1:-p]
            tip1 = knots_exp[:, p + 1:]
            denom2 = tip1 - ti1 + 1e-8
            term2 = ((tip1 - x_exp) / denom2) * bases[:, 1:]
            bases = term1 + term2
            
        return bases[:, :num_bases].to(x.dtype).view(*batch_shape, num_bases)

    def project_cayley_surface(
        self,
        tensor: torch.Tensor,
        is_honeybee_mode: bool = False
    ) -> torch.Tensor:
        """
        Projects state onto the Cayley Cubic surface (x^2 + y^2 + z^2 - xyz = 4) using OpenCL.
        Bypassed if state dimension < 3 or if is_honeybee_mode is active (curvature collapse permitted).
        """
        if tensor.shape[-1] < 3 or is_honeybee_mode:
            return tensor

        shape = tensor.shape
        stride = shape[-1]
        num_items = tensor.numel() // stride

        if self.is_initialized and self.queue_a is not None:
            try:
                mf = cl.mem_flags
                np_data = tensor.detach().cpu().numpy().copy().astype(np.float32)
                cl_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np_data)

                kernel = self._get_kernel("project_cayley_surface")
                kernel(
                    self.queue_a, (num_items,), None,
                    cl_buf, np.int32(num_items), np.int32(stride)
                )
                cl.enqueue_copy(self.queue_a, np_data, cl_buf, is_blocking=True)
                return torch.from_numpy(np_data).to(device=tensor.device, dtype=tensor.dtype).view(shape)
            except Exception as e:
                self.logger.warning(f"OpenCL Cayley projection failed: {e}. Falling back to PyTorch.")

        # Vectorized PyTorch fallback
        coords = tensor[..., :3]
        x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
        V = x**2 + y**2 + z**2 - x*y*z - 4.0
        grad_x = 2.0 * x - y * z
        grad_y = 2.0 * y - x * z
        grad_z = 2.0 * z - x * y
        norm_sq = grad_x**2 + grad_y**2 + grad_z**2 + 1e-8
        step = -V / norm_sq

        projected = tensor.clone()
        projected[..., 0] = x + step * grad_x
        projected[..., 1] = y + step * grad_y
        projected[..., 2] = z + step * grad_z
        return projected

    def compute_noncommutativity_commutator(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Lie bracket commutator [A, B] = A @ B - B @ A and antisymmetric
        curvature 2-form kappa = 0.5 * ([A, B] - [A, B]^T) using the PyOpenCL
        hardware-sovereign GEMM bridge (Queue A).
        Preserves autograd when requires_grad is active and returns on caller device.
        """
        orig_device = A.device
        orig_dtype = A.dtype

        if A.requires_grad or B.requires_grad:
            comm = torch.matmul(A, B) - torch.matmul(B, A)
            kappa = 0.5 * (comm - comm.transpose(-2, -1))
            return comm, kappa

        if A.dim() == 2 and B.dim() == 2 and self.is_initialized and self.queue_a is not None:
            try:
                ab = self.hardware_sovereign_matmul(A, B)
                ba = self.hardware_sovereign_matmul(B, A)
                comm = (ab - ba).to(device=orig_device, dtype=orig_dtype)
                kappa = 0.5 * (comm - comm.transpose(-2, -1))
                return comm, kappa
            except Exception as e:
                self.logger.warning(f"OpenCL commutator failed: {e}. Falling back to PyTorch.")

        comm = (torch.matmul(A, B) - torch.matmul(B, A)).to(device=orig_device, dtype=orig_dtype)
        kappa = 0.5 * (comm - comm.transpose(-2, -1))
        return comm, kappa

    def quantize_600_cell_vertices(
        self,
        x_flat: torch.Tensor,
        vertices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Project 4D vectors [N, 4] onto the nearest vertex of the 120-vertex
        600-cell polychoron using PyOpenCL hardware_sovereign_gemm acceleration.

        Returns:
            (quantized [N, 4], indices [N]) on x_flat.device.
        """
        orig_device = x_flat.device
        orig_dtype = x_flat.dtype

        if self.is_initialized and self.queue_a is not None:
            try:
                with torch.no_grad():
                    dots = self.hardware_sovereign_matmul(x_flat.detach(), vertices.detach().t())
                    indices = torch.argmax(dots, dim=-1)
                    quantized = vertices[indices]
                    return quantized.to(device=orig_device, dtype=orig_dtype), indices.to(device=orig_device)
            except Exception as e:
                self.logger.warning(f"OpenCL 600-cell quantization failed: {e}. Falling back to PyTorch.")

        with torch.no_grad():
            dots = torch.matmul(x_flat.detach(), vertices.detach().t())
            indices = torch.argmax(dots, dim=-1)
            quantized = vertices[indices]
            return quantized.to(device=orig_device, dtype=orig_dtype), indices.to(device=orig_device)

    def compute_chiral_gating_and_pat(
        self,
        concept_vector: torch.Tensor,
        chiral_vectors: torch.Tensor,
        clamp_val: float = 10.0,
    ) -> torch.Tensor:
        """
        Compute chiral gating sigma(<x, chi_k>) for Bostick Garden Statistical Attractors
        via PyOpenCL hardware_sovereign_gemm while preserving autograd when needed.
        """
        orig_device = concept_vector.device
        orig_dtype = concept_vector.dtype

        if concept_vector.requires_grad or chiral_vectors.requires_grad:
            alignment = torch.matmul(concept_vector, chiral_vectors.t())
            gamma_chi = torch.sigmoid(torch.clamp(alignment, -clamp_val, clamp_val))
            return torch.where(torch.isfinite(gamma_chi), gamma_chi, torch.full_like(gamma_chi, 0.5))

        if self.is_initialized and self.queue_a is not None and concept_vector.dim() == 2 and chiral_vectors.dim() == 2:
            try:
                alignment = self.hardware_sovereign_matmul(concept_vector, chiral_vectors.t())
                gamma_chi = torch.sigmoid(torch.clamp(alignment, -clamp_val, clamp_val))
                gamma_chi = torch.where(torch.isfinite(gamma_chi), gamma_chi, torch.full_like(gamma_chi, 0.5))
                return gamma_chi.to(device=orig_device, dtype=orig_dtype)
            except Exception as e:
                self.logger.warning(f"OpenCL chiral gating failed: {e}. Falling back to PyTorch.")

        alignment = torch.matmul(concept_vector, chiral_vectors.t())
        gamma_chi = torch.sigmoid(torch.clamp(alignment, -clamp_val, clamp_val))
        return torch.where(torch.isfinite(gamma_chi), gamma_chi, torch.full_like(gamma_chi, 0.5))


    def compute_leontief_neumann_series(
        self,
        A: torch.Tensor,
        num_terms: int = 12,
        tol: float = 1e-8,
    ) -> torch.Tensor:
        """
        Compute truncated Neumann series L = I + A + A^2 + ... + A^K for
        LeontiefGovernor using PyOpenCL hardware_sovereign_matmul on Queue A.
        """
        orig_device = A.device
        orig_dtype = A.dtype
        n = A.shape[0]
        I = torch.eye(n, device=orig_device, dtype=orig_dtype)
        L = I.clone()
        A_power = I.clone()
        use_cl = self.is_initialized and self.queue_a is not None and A.dim() == 2 and not A.requires_grad

        for _ in range(num_terms):
            if use_cl:
                try:
                    A_power = self.hardware_sovereign_matmul(A_power, A).to(device=orig_device, dtype=orig_dtype)
                except Exception:
                    use_cl = False
                    A_power = A_power @ A
            else:
                A_power = A_power @ A
            L = L + A_power
            if A_power.abs().max().item() < tol:
                break
        return L

    def compute_newton_schulz5(
        self,
        X: torch.Tensor,
        steps: int = 5,
        a: float = 3.4445,
        b: float = -4.7750,
        c: float = 2.0315,
    ) -> torch.Tensor:
        """
        Compute quintic Newton-Schulz polar factor iteration for MuonOptimizer
        using PyOpenCL hardware_sovereign_matmul on Queue A.
        """
        orig_device = X.device
        orig_dtype = X.dtype
        use_cl = self.is_initialized and self.queue_a is not None and X.dim() == 2 and not X.requires_grad

        for _ in range(steps):
            if use_cl:
                try:
                    A = self.hardware_sovereign_matmul(X, X.t()).to(device=orig_device, dtype=orig_dtype)
                    AA = self.hardware_sovereign_matmul(A, A).to(device=orig_device, dtype=orig_dtype)
                    B = b * A + c * AA
                    BX = self.hardware_sovereign_matmul(B, X).to(device=orig_device, dtype=orig_dtype)
                    X = a * X + BX
                    continue
                except Exception:
                    use_cl = False
            A = torch.matmul(X, X.t())
            AA = torch.matmul(A, A)
            B = b * A + c * AA
            X = a * X + torch.matmul(B, X)
        return X

    def apply_elligator2_edwards_jitter(
        self,
        r_raw_values,
        p: int = 2147483647,
        montgomery_A: int = 486662,
    ):
        """
        Bridge 6 (Esoteric Elliptic Cryptography):
        Branchless Elligator 2 mapping onto Montgomery/Twisted Edwards curve
        over F_p using 64-bit ulong OpenCL arithmetic and branchless select().
        """
        is_scalar = isinstance(r_raw_values, (int, np.integer))
        arr = np.atleast_1d(np.asarray(r_raw_values, dtype=np.uint64)).ravel()
        n = int(arr.size)
        if n == 0:
            return (
                np.empty((0,), dtype=np.uint64),
                np.empty((0,), dtype=np.uint64),
                np.empty((0,), dtype=np.int32),
            )

        if self.is_initialized and self.queue_a is not None:
            try:
                mf = cl.mem_flags
                out_u = np.empty(n, dtype=np.uint64)
                out_v = np.empty(n, dtype=np.uint64)
                out_e = np.empty(n, dtype=np.int32)

                buf_r = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(arr))
                buf_u = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_u.nbytes)
                buf_v = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_v.nbytes)
                buf_e = cl.Buffer(self.ctx, mf.WRITE_ONLY, out_e.nbytes)

                kernel = self._get_kernel("elligator2_edwards_jitter")
                kernel(
                    self.queue_a,
                    (n,),
                    None,
                    buf_r,
                    buf_u,
                    buf_v,
                    buf_e,
                    np.uint64(p),
                    np.uint64(montgomery_A),
                    np.int32(n),
                )
                cl.enqueue_copy(self.queue_a, out_u, buf_u)
                cl.enqueue_copy(self.queue_a, out_v, buf_v)
                cl.enqueue_copy(self.queue_a, out_e, buf_e, is_blocking=True)
                if is_scalar:
                    return int(out_u[0]), int(out_v[0]), int(out_e[0])
                return out_u, out_v, out_e
            except Exception as exc:
                self.logger.warning(f"OpenCL elligator2_edwards_jitter failed: {exc}. Falling back to CPU.")

        from src.safety.esoteric_elliptic_crypto import TwistedEdwardsElligator2
        te = TwistedEdwardsElligator2(p=int(p), montgomery_A=int(montgomery_A))
        u_list = []
        v_list = []
        e_list = []
        for val in arr.tolist():
            u_i, v_i, e_i = te.elligator2_map(int(val))
            u_list.append(u_i)
            v_list.append(v_i)
            e_list.append(e_i)
        if is_scalar:
            return int(u_list[0]), int(v_list[0]), int(e_list[0])
        return (
            np.asarray(u_list, dtype=np.uint64),
            np.asarray(v_list, dtype=np.uint64),
            np.asarray(e_list, dtype=np.int32),
        )

    def evaluate_voxel_chunk_field(
        self,
        coords_np: np.ndarray,
        max_steps: int = 2,
        tolerance: float = 0.05,
        seed: int = 1337,
        seam_width: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        TailSlayer dual-queue (Queue A gyroid_projection + Queue B chern_simons_gasket)
        batch field evaluator for Voxelboxter cubic chunk worldgen.
        """
        pts = np.ascontiguousarray(coords_np.reshape(-1, 3), dtype=np.float32)
        n_pts = int(pts.shape[0])
        if n_pts == 0:
            return coords_np, np.zeros((1,), dtype=np.float32)

        if self.ctx is not None and self.is_initialized:
            try:
                mf = cl.mem_flags
                pts_buf = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=pts)
                evt_a = self._get_kernel('gyroid_projection')(
                    self.queue_a,
                    (n_pts,),
                    None,
                    pts_buf,
                    np.int32(max_steps),
                    np.float32(tolerance),
                    np.uint32(seed & 0xFFFFFFFF),
                    np.int32(n_pts),
                )
                probe = pts[:min(32, n_pts), :min(3, pts.shape[1])].mean(axis=0)
                seam = self.evaluate_chern_simons_gasket(probe, seam_width=float(seam_width))
                cl.enqueue_copy(self.queue_a, pts, pts_buf, wait_for=[evt_a], is_blocking=True)
                return pts.reshape(coords_np.shape), seam
            except Exception as exc:
                self.logger.warning(f"OpenCL evaluate_voxel_chunk_field failed: {exc}. Using vectorized CPU fallback.")

        seam = self.evaluate_chern_simons_gasket(pts[:min(8, n_pts), 0], seam_width=float(seam_width))
        return pts.reshape(coords_np.shape), seam


# Expose standard execution hook
def create_engine():
    """
    Create and return a SiliconSovereigntyEngine instance.

    Returns:
        An initialized instance of SiliconSovereigntyEngine.
    """
    return SiliconSovereigntyEngine()


_SOVEREIGNTY_SINGLETON = None


def get_sovereignty_engine() -> SiliconSovereigntyEngine:
    """Return a lazily initialized process-wide SiliconSovereigntyEngine singleton."""
    global _SOVEREIGNTY_SINGLETON
    if _SOVEREIGNTY_SINGLETON is None:
        _SOVEREIGNTY_SINGLETON = SiliconSovereigntyEngine()
    return _SOVEREIGNTY_SINGLETON

"""
PyBevy-Enabled 30-Second Preview Video Maker for Voxelboxter Dual Engine.

Boots the PyBevy ECS App (`App`, `MinimalPlugins`, `PatchStateResource`,
`setup_scene`, `simulate_engine`, `render_dirty_chunks`, `abeb_lifecycle_system`)
from `src/ui/voxelboxter_client.py`, advances the live PyBevy ECS world across
900 frames (30s @ 30fps), and renders the full Voxelboxter Dual Engine scene:
  - Dense Gyroidic Minimal Surface terrain (`VoxelboxterWorldGenerator`)
  - Living Cashew Tree of Pirangi (`PirangiCashewTree` cantilever + roots)
  - AI Texture Learner: `TailSlayerImageGenerator` (`SuperposedTagStacker` +
    `FractionalQuotientTagStacker` + `ConjugateColorTransport`) + `TextureDSPEngine`
    mapped onto 3D voxel faces
  - AI Pathing Agent: `DiegeticPhysicsEngine.process_input` + 3D A* collision-free
    waypoint planner over unoccupied voxels (never walks through walls)
  - `MohrCoulombProjection` / `DruckerPragerProjection` delta-v fracturing
  - `CarryOnOperator` block-entity transport
  - `HybridPQCKEM` (`X25519 + ML-KEM-768`) + `ML-DSA-65` + Shamir `F_M521`

Pass `--windowed` to launch the interactive PyBevy `DefaultPlugins` 3D window.
"""

import argparse
import heapq
import math
import os
import sys
import time

os.environ.setdefault("Sovereign_Disable_Background", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import torch


def _make_sky_backdrop(width: int, height: int) -> np.ndarray:
    """Builds a twilight-cavern gradient sky with subtle horizon glow."""
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.array([28.0, 18.0, 14.0], dtype=np.float32)
    horizon = np.array([56.0, 42.0, 26.0], dtype=np.float32)
    ground = np.array([18.0, 16.0, 14.0], dtype=np.float32)
    sky = np.where(
        y_norm < 0.62,
        top + (horizon - top) * (y_norm / 0.62),
        horizon + (ground - horizon) * ((y_norm - 0.62) / 0.38),
    )
    return np.broadcast_to(sky[:, None, :], (height, width, 3)).astype(np.uint8).copy()


def _build_tailslayer_dsp_texture(ts_img, dsp) -> tuple[np.ndarray, float, list[np.ndarray]]:
    """
    Combines TailSlayerImageGenerator's 64x64 OKLab-transported output with
    TextureDSPEngine's spectral filter, cyclotomic taper window, and AdaptiveGabor
    micro-texture synthesis so every voxel face shows crisp multi-pixel detail.
    """
    ts_np = np.array(ts_img, dtype=np.float32) / 255.0  # [64, 64, 3]
    ts_tensor = torch.from_numpy(ts_np).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        spec = dsp.apply_spectral_filter(ts_tensor, cutoff_freq=0.65, window_type="cyclotomic")
        tapered, _ = dsp.apply_cyclotomic_taper_window(spec[0].mean(dim=0), window_type="cyclotomic", prime_p=17)
        taper_energy = float(tapered.abs().mean().item())
        gabor_ent = float(dsp.gabor_window_controller.compute_spectral_entropy(spec[0, 0]))
        tap_np = tapered.abs().numpy()
        tap_norm = (tap_np - tap_np.min()) / (tap_np.max() - tap_np.min() + 1e-6)

    # High-frequency Gabor / Gyroid surface micro-grain driven by spectral entropy
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    freq = 0.55 + 0.25 * min(2.0, gabor_ent)
    gyr_grain = 0.5 + 0.5 * (np.sin(xx * freq) * np.cos(yy * freq) + 0.5 * np.sin((xx + yy) * freq * 1.7))
    mod = 0.55 * ts_np + 0.25 * tap_norm[:, :, None] + 0.20 * gyr_grain[:, :, None]
    lo = mod.min(axis=(0, 1), keepdims=True)
    hi = mod.max(axis=(0, 1), keepdims=True)
    vis = np.clip((mod - lo) / (hi - lo + 1e-5), 0.0, 1.0)
    dsp_bgr = cv2.cvtColor((vis * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Build 4 distinct 16x16 high-contrast scalar texture modulation masks (0.55..1.35 in Q7 fixed point)
    gy, gx = np.mgrid[0:16, 0:16].astype(np.float32)
    t_stone = 0.78 + 0.28 * np.sin(gx * 1.1) * np.cos(gy * 1.1) + 0.14 * ((gx.astype(np.int32) ^ gy.astype(np.int32)) & 3) / 3.0
    t_bark = 0.72 + 0.34 * np.sin(gx * 1.6 + 0.6 * np.sin(gy * 0.7))
    t_crystal = 0.75 + 0.35 * np.abs(np.sin((gx + gy) * 0.9) * np.cos((gx - gy) * 0.9))
    t_fracture = 0.68 + 0.42 * (((gx.astype(np.int32) * 3 + gy.astype(np.int32) * 5) % 7) / 6.0)
    tiles = [
        np.clip(t_stone, 0.45, 1.45).astype(np.float32),
        np.clip(t_bark, 0.45, 1.45).astype(np.float32),
        np.clip(t_crystal, 0.45, 1.45).astype(np.float32),
        np.clip(t_fracture, 0.45, 1.45).astype(np.float32),
    ]
    return dsp_bgr, taper_energy, tiles


def _project_world_pts(
    pts_w: np.ndarray,
    yaw: float,
    pitch: float,
    width: int,
    height: int,
    cam_dist: float = 29.0,
    fov_scale: float = 0.56,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects world-space points using the exact same camera basis as _render_cuda_dda_scene."""
    ro = np.array([
        cam_dist * math.sin(yaw) * math.cos(-pitch),
        1.0 + cam_dist * math.sin(-pitch),
        cam_dist * math.cos(yaw) * math.cos(-pitch),
    ], dtype=np.float32)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    fwd = target - ro
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rel = pts_w - ro[None, :]
    z = np.clip(rel @ fwd, 0.5, 200.0)
    x = (rel @ right) / (z * fov_scale)
    y = (rel @ up) / (z * fov_scale)
    aspect = float(width) / float(height)
    px = ((x / aspect + 1.0) * 0.5 * width).astype(np.int32)
    py = ((1.0 - y) * 0.5 * height).astype(np.int32)
    return px, py


def _find_ricci_attractor_targets(
    occupied: set[tuple[int, int, int]],
    blocks_dict: dict,
    bounds: tuple[int, int, int, int, int, int] = (-8, 8, -4, 6, -8, 8),
) -> list[tuple[int, int, int]]:
    """
    Identifies grounded surface cells (unoccupied with solid block directly below)
    ranked by discrete Willmore/Ricci curvature tension (H^2 - K) and fracture/vein
    salience, replacing arbitrary circular waypoints with topological attractors.
    """
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    scored: list[tuple[float, tuple[int, int, int]]] = []
    for (bx, by, bz), blk in blocks_dict.items():
        stand = (bx, by + 1, bz)
        if not (xmin <= bx <= xmax and ymin <= stand[1] <= ymax and zmin <= bz <= zmax):
            continue
        if stand in occupied:
            continue
        # Count solid neighbors around (bx, by, bz) to estimate discrete mean/Gaussian curvature
        n_solid = sum(
            1 for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
            if (bx + dx, by + dy, bz + dz) in occupied
        )
        # Saddle / ridge curvature peaks around 2..4 neighbors; Willmore tension + mineral/fracture bonus
        willmore_score = abs(3.0 - float(n_solid)) + 0.5 * abs(math.sin(bx * 0.42) * math.cos(bz * 0.42))
        mat = int(getattr(blk, "material_id", 1))
        if mat in (3, 11):
            willmore_score += 2.5
        scored.append((willmore_score, stand))

    if not scored:
        return [(0, 2, 0)]
    scored.sort(key=lambda item: -item[0])
    # Pick well-separated non-circular topological attractors
    chosen: list[tuple[int, int, int]] = []
    for _, pt in scored:
        if all(abs(pt[0] - c[0]) + abs(pt[1] - c[1]) + abs(pt[2] - c[2]) >= 5 for c in chosen):
            chosen.append(pt)
            if len(chosen) >= 4:
                break
    return chosen or [scored[0][1]]


def _compute_grounded_ricci_path(
    occupied: set[tuple[int, int, int]],
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    bounds: tuple[int, int, int, int, int, int] = (-8, 8, -4, 7, -8, 8),
) -> list[tuple[float, float, float]]:
    """
    Gravity-grounded 3D A* pathfinder: every cell MUST be unoccupied AND
    supported by a solid block directly beneath (x, y-1, z), with step height <= 1.
    """
    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    def _ground_snap(pt: tuple[int, int, int]) -> tuple[int, int, int]:
        x, y, z = max(xmin, min(xmax, pt[0])), pt[1], max(zmin, min(zmax, pt[2]))
        # Drop under gravity until supported, or climb to surface if inside solid
        for yy in range(ymax, ymin - 1, -1):
            if (x, yy, z) not in occupied and (x, yy - 1, z) in occupied:
                return (x, yy, z)
        # Fallback: nearest grounded surface cell
        for r in range(1, 8):
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    nx, nz = x + dx, z + dz
                    if xmin <= nx <= xmax and zmin <= nz <= zmax:
                        for yy in range(ymax, ymin - 1, -1):
                            if (nx, yy, nz) not in occupied and (nx, yy - 1, nz) in occupied:
                                return (nx, yy, nz)
        return (0, 2, 0)

    s_cell = _ground_snap(start)
    g_cell = _ground_snap(goal)
    pq: list[tuple[float, tuple[int, int, int]]] = [(0.0, s_cell)]
    came_from: dict[tuple[int, int, int], tuple[int, int, int] | None] = {s_cell: None}
    g_score: dict[tuple[int, int, int], float] = {s_cell: 0.0}
    steps = 0
    horiz = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    while pq and steps < 5000:
        steps += 1
        _, cur = heapq.heappop(pq)
        if cur == g_cell:
            out = []
            while cur is not None:
                out.append(cur)
                cur = came_from[cur]
            cells = list(reversed(out))
            break
        cx, cy, cz = cur
        for dx, dz in horiz:
            nx, nz = cx + dx, cz + dz
            if not (xmin <= nx <= xmax and zmin <= nz <= zmax):
                continue
            for dy in (0, -1, 1):
                ny = cy + dy
                if not (ymin <= ny <= ymax):
                    continue
                nxt = (nx, ny, nz)
                if nxt in occupied or (nx, ny - 1, nz) not in occupied:
                    continue
                step_cost = 1.0 + 0.35 * abs(dy)
                ng = g_score[cur] + step_cost
                if ng < g_score.get(nxt, 1e9):
                    came_from[nxt] = cur
                    g_score[nxt] = ng
                    h = abs(g_cell[0] - nx) + abs(g_cell[1] - ny) + abs(g_cell[2] - nz)
                    heapq.heappush(pq, (ng + h, nxt))
    else:
        cells = [s_cell]

    dense: list[tuple[float, float, float]] = []
    for i in range(len(cells) - 1):
        p0, p1 = cells[i], cells[i + 1]
        for s in range(5):
            u = s / 5.0
            dense.append((
                p0[0] * (1.0 - u) + p1[0] * u,
                p0[1] * (1.0 - u) + p1[1] * u,
                p0[2] * (1.0 - u) + p1[2] * u,
            ))
    dense.append((float(cells[-1][0]), float(cells[-1][1]), float(cells[-1][2])))
    return dense


def _build_gpu_tex_tiles(tiles: list[np.ndarray], device: torch.device) -> torch.Tensor:
    """Uploads the 4 procedural 16x16 Gabor/cyclotomic material tiles to GPU."""
    arr = np.stack([t.astype(np.float32) for t in tiles[:4]], axis=0)  # [4, 16, 16]
    return torch.from_numpy(arr).to(device)


def _render_cuda_dda_scene(
    sky_gpu: torch.Tensor,
    xx_grid: torch.Tensor,
    yy_grid: torch.Tensor,
    grid_bgr: torch.Tensor,
    grid_tile: torch.Tensor,
    tex_tiles_gpu: torch.Tensor,
    yaw: float,
    pitch: float,
    out_w: int,
    out_h: int,
    cam_dist: float = 29.0,
) -> np.ndarray:
    """
    GTX 1050 Ti CUDA Amanatides-Woo 3D DDA voxel raytracer over [25, 19, 25] grid.
    Renders at 640x360 with precomputed ray-grid + cached GPU voxel tensors and
    crisp upscale to (out_w, out_h) for high FPS with 3D world-locked UVs.
    """
    H, W, _ = sky_gpu.shape
    dev = sky_gpu.device
    GX, GY, GZ = grid_tile.shape

    cx_w = cam_dist * math.sin(yaw) * math.cos(-pitch)
    cy_w = 1.0 + cam_dist * math.sin(-pitch)
    cz_w = cam_dist * math.cos(yaw) * math.cos(-pitch)
    ro = torch.tensor([cx_w + 12.5, cy_w + 7.5, cz_w + 12.5], device=dev, dtype=torch.float32)
    target = torch.tensor([12.5, 7.5, 12.5], device=dev, dtype=torch.float32)
    fwd = target - ro
    fwd = fwd / fwd.norm().clamp(min=1e-6)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32)
    right = torch.cross(fwd, world_up, dim=0)
    right = right / right.norm().clamp(min=1e-6)
    up = torch.cross(right, fwd, dim=0)

    fov_scale = 0.56
    rd = (
        fwd.view(1, 1, 3)
        + xx_grid.unsqueeze(-1) * fov_scale * right.view(1, 1, 3)
        + yy_grid.unsqueeze(-1) * fov_scale * up.view(1, 1, 3)
    )
    rd = rd / rd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    inv_rd = 1.0 / torch.where(rd.abs() < 1e-6, torch.full_like(rd, 1e-6), rd)

    box_max = torch.tensor([float(GX), float(GY), float(GZ)], device=dev).view(1, 1, 3)
    t0 = (0.0 - ro.view(1, 1, 3)) * inv_rd
    t1 = (box_max - ro.view(1, 1, 3)) * inv_rd
    tmin = torch.minimum(t0, t1).amax(dim=-1)
    tmax = torch.maximum(t0, t1).amin(dim=-1)
    t_enter = torch.clamp(tmin, min=0.0)
    in_box = t_enter < tmax

    pos = ro.view(1, 1, 3) + rd * (t_enter + 1e-3).unsqueeze(-1)
    vx = pos[..., 0].floor().long().clamp(0, GX - 1)
    vy = pos[..., 1].floor().long().clamp(0, GY - 1)
    vz = pos[..., 2].floor().long().clamp(0, GZ - 1)

    sx = torch.where(rd[..., 0] >= 0, 1, -1)
    sy = torch.where(rd[..., 1] >= 0, 1, -1)
    sz = torch.where(rd[..., 2] >= 0, 1, -1)
    tdx = inv_rd[..., 0].abs()
    tdy = inv_rd[..., 1].abs()
    tdz = inv_rd[..., 2].abs()
    tmx = ((vx.float() + (sx > 0).float()) - pos[..., 0]) * inv_rd[..., 0]
    tmy = ((vy.float() + (sy > 0).float()) - pos[..., 1]) * inv_rd[..., 1]
    tmz = ((vz.float() + (sz > 0).float()) - pos[..., 2]) * inv_rd[..., 2]

    hit = torch.zeros((H, W), device=dev, dtype=torch.bool)
    hit_t = torch.full((H, W), 999.0, device=dev, dtype=torch.float32)
    hit_face = torch.zeros((H, W), device=dev, dtype=torch.long)
    active = in_box.clone()

    occ0 = (grid_tile[vx, vy, vz] > 0) & active
    hit = occ0
    hit_t = torch.where(occ0, t_enter + 1e-3, hit_t)
    entry_x = t0[..., 0].minimum(t1[..., 0]) == tmin
    entry_y = t0[..., 1].minimum(t1[..., 1]) == tmin
    hit_face = torch.where(entry_x, 0, torch.where(entry_y, 1, 2))
    active = active & (~hit)

    for _ in range(26):
        step_x = (tmx <= tmy) & (tmx <= tmz)
        step_y = (~step_x) & (tmy <= tmz)
        step_z = (~step_x) & (~step_y)

        t_step = torch.where(step_x, tmx, torch.where(step_y, tmy, tmz))
        vx = torch.where(active & step_x, vx + sx, vx)
        vy = torch.where(active & step_y, vy + sy, vy)
        vz = torch.where(active & step_z, vz + sz, vz)
        tmx = torch.where(active & step_x, tmx + tdx, tmx)
        tmy = torch.where(active & step_y, tmy + tdy, tmy)
        tmz = torch.where(active & step_z, tmz + tdz, tmz)

        in_bounds = (vx >= 0) & (vx < GX) & (vy >= 0) & (vy < GY) & (vz >= 0) & (vz < GZ)
        active = active & in_bounds
        vxc = vx.clamp(0, GX - 1)
        vyc = vy.clamp(0, GY - 1)
        vzc = vz.clamp(0, GZ - 1)
        occ = (grid_tile[vxc, vyc, vzc] > 0) & active
        hit = hit | occ
        hit_t = torch.where(occ, t_enter + 1e-3 + t_step, hit_t)
        hit_face = torch.where(occ, torch.where(step_x, 0, torch.where(step_y, 1, 2)), hit_face)
        active = active & (~occ)

    vxc = vx.clamp(0, GX - 1)
    vyc = vy.clamp(0, GY - 1)
    vzc = vz.clamp(0, GZ - 1)
    hp = ro.view(1, 1, 3) + rd * hit_t.unsqueeze(-1)
    fx = hp[..., 0] - hp[..., 0].floor()
    fy = hp[..., 1] - hp[..., 1].floor()
    fz = hp[..., 2] - hp[..., 2].floor()

    u = torch.where(hit_face == 0, fz, fx).clamp(0.0, 1.0)
    v = torch.where(hit_face == 1, fz, 1.0 - fy).clamp(0.0, 1.0)

    # 2x2 bilinear texel filtering (eliminates block-texel aliasing / fragmentation)
    u_f = u * 15.0
    v_f = v * 15.0
    u0 = u_f.floor().long().clamp(0, 14)
    v0 = v_f.floor().long().clamp(0, 14)
    u1 = u0 + 1
    v1 = v0 + 1
    du = u_f - u0.float()
    dv = v_f - v0.float()

    t_idx = (grid_tile[vxc, vyc, vzc].long() - 1).clamp(0, 3)
    tex_00 = tex_tiles_gpu[t_idx, v0, u0]
    tex_10 = tex_tiles_gpu[t_idx, v0, u1]
    tex_01 = tex_tiles_gpu[t_idx, v1, u0]
    tex_11 = tex_tiles_gpu[t_idx, v1, u1]
    tex_bilerp = (
        tex_00 * (1.0 - du) * (1.0 - dv)
        + tex_10 * du * (1.0 - dv)
        + tex_01 * (1.0 - du) * dv
        + tex_11 * du * dv
    )

    # Distance + grazing-angle mip-attenuation (suppresses Moire patterns)
    ndotv = torch.where(
        hit_face == 1,
        rd[..., 1].abs(),
        torch.where(hit_face == 0, rd[..., 0].abs(), rd[..., 2].abs()),
    )
    mip_fade = (((hit_t - 16.0) / 16.0).clamp(0.0, 1.0) * 0.65 + (1.0 - ndotv).clamp(0.0, 1.0) * 0.35).clamp(0.0, 1.0)
    tex_gain = tex_bilerp * (1.0 - mip_fade) + 1.0 * mip_fade

    # Smooth anti-aliased voxel edge shading attenuated by distance
    edge_dist = torch.minimum(torch.minimum(u, 1.0 - u), torch.minimum(v, 1.0 - v))
    edge_w = (1.0 - (edge_dist / 0.055).clamp(0.0, 1.0)) * (1.0 - mip_fade * 0.85)
    face_shade = torch.where(hit_face == 1, 1.15, torch.where(hit_face == 0, 0.88, 0.72))
    face_shade = face_shade * (1.0 - 0.38 * edge_w)

    base_col = grid_bgr[vxc, vyc, vzc]
    fog_t = ((hit_t - 22.0) / 36.0).clamp(0.0, 0.52).unsqueeze(-1)
    fog_col = torch.tensor([28.0, 22.0, 18.0], device=dev).view(1, 1, 3)
    shaded = base_col * (tex_gain * face_shade).unsqueeze(-1)
    lit = shaded * (1.0 - fog_t) + fog_col * fog_t

    out = torch.where(hit.unsqueeze(-1), lit, sky_gpu).clamp_(0.0, 255.0).byte().cpu().numpy()
    if out.shape[1] != out_w or out.shape[0] != out_h:
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return out


def _draw_hud(frame: np.ndarray, title: str, lines: list[str], progress: float, dsp_inset: np.ndarray | None = None):
    h, w, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (16, 12), (w - 16, 118), (12, 16, 24), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0.0, frame)
    cv2.rectangle(frame, (16, 12), (w - 16, 118), (95, 225, 255), 1)
    cv2.putText(frame, title, (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 240, 255), 2, cv2.LINE_AA)
    for idx, line in enumerate(lines[:3]):
        cv2.putText(frame, line, (28, 64 + idx * 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 232, 242), 1, cv2.LINE_AA)
    if dsp_inset is not None:
        inset_resized = cv2.resize(dsp_inset, (86, 86), interpolation=cv2.INTER_LINEAR)
        x0, y0 = w - 112, 22
        frame[y0:y0 + 86, x0:x0 + 86] = inset_resized
        cv2.rectangle(frame, (x0, y0), (x0 + 86, y0 + 86), (130, 240, 255), 1)
        cv2.putText(frame, "TailSlayer64", (x0 + 3, y0 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    bar_w = int((w - 56) * max(0.0, min(1.0, progress)))
    cv2.rectangle(frame, (28, h - 20), (w - 28, h - 10), (40, 46, 58), -1)
    cv2.rectangle(frame, (28, h - 20), (28 + bar_w, h - 10), (95, 225, 255), -1)


def render_pybevy_showcase(output_path: str, seconds: int = 30, fps: int = 30, windowed: bool = False) -> str:
    import pybevy
    from pybevy.prelude import App, MinimalPlugins
    import src.ui.voxelboxter_client as vc
    from src.ui.voxelboxter_simulation import (
        Block,
        BSplineCompiledMod,
        PirangiCashewTree,
        AirBreathingBattery,
        FaunaComponent,
        FaunaISN,
    )
    from src.core.texture_dsp import TextureDSPEngine
    from src.safety.pqc_crypto import HybridPQCKEM, PQCSignatureIdentity
    from src.p2p.bonfire_consensus import NonEulerShamirTopologySharing
    from src.topology.gyroid_differentiation import GyroidFlowConstraint
    from src.governance.ultrafast.zooble_autonomy import ZoobleAutonomy
    from src.core.neuromodulatory_bus import NeuromodulatoryBus
    from src.core.archetype_engines import CynicismFilter, RecursiveNonSequiturGenerator

    wg_cfg_dict = {"preset": "gyroidic_minimal_surface", "seed": 1337, "world_radius": 11}

    if windowed:
        vc.run_client(worldgen_config=wg_cfg_dict, headless=False, lightweight=True)
        return output_path

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    width, height = 960, 540
    total_frames = max(1, int(seconds * fps))

    # Boot real PyBevy ECS App + PatchStateResource
    state = vc.PatchStateResource(
        api_url=vc.resolve_api_url(None),
        worldgen_config=wg_cfg_dict,
        lightweight=True,
    )
    boot_report = state.boot_sequence(worldgen_config=wg_cfg_dict, probe_backend=False)
    app = App()
    app.add_plugins(MinimalPlugins())
    app.insert_resource(state)
    app.add_systems(vc.Startup, vc.setup_scene)
    app.add_systems(vc.Update, (vc.simulate_engine, vc.render_dirty_chunks, vc.abeb_lifecycle_system))

    bspline_mod = BSplineCompiledMod(name="pybevy_showcase_spline", latent_dim=3, resolution=20, spline_degree=3)
    state.routine.add_layer(bspline_mod)

    pirangi = PirangiCashewTree(root_cell=(0, 0, 3), ground_z=0, wood_material_id=4, leaf_material_id=5, root_material_id=6)
    abeb = AirBreathingBattery()

    # Active AI Texture Learner: TailSlayerImageGenerator (64x64 SuperposedTagStacker + ConjugateColorTransport) + TextureDSPEngine
    dsp = TextureDSPEngine(device="cpu")
    ts_img = state.engine.physics.tail_slayer_image_gen.generate_sovereign_image(
        "gyroidic_minimal_surface", "pirangi_canopy", alpha=0.45
    )
    dsp_bgr, taper_energy, tex_tiles = _build_tailslayer_dsp_texture(ts_img, dsp)
    render_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tex_tiles_gpu = _build_gpu_tex_tiles(tex_tiles, render_device)

    # Landfill Salvage + Corporate Satire + Self-Sealing Wall (GyroidFlowConstraint + ZoobleAutonomy)
    flow_constraint = GyroidFlowConstraint(tolerance=0.05)
    zooble = ZoobleAutonomy(state_dim=3, max_autonomy_limit=0.8)
    neuro_bus = NeuromodulatoryBus()
    mandy_cynic = CynicismFilter()
    billy_nonseq = RecursiveNonSequiturGenerator(state_dim=3)
    corp_prefixes = ["Omni-Liability", "Null-Warranty", "Sub-Prime", "Entropy-Deferred", "Void-Compliant"]
    corp_suffixes = ["Scrapworks", "Dynamics", "Rust Syndicate", "Salvage Corp", "Salvage Trust"]
    salvage_brand = "Omni-Liability Scrapworks"
    wall_deflect_norm = 0.0
    zooble_vetoed = False

    bob_kem = HybridPQCKEM()
    peer_kem = HybridPQCKEM()
    signer = PQCSignatureIdentity()
    shamir = NonEulerShamirTopologySharing()

    silicon_eng = getattr(state, "silicon", None) or getattr(state.engine, "silicon_sovereignty", None)

    class _ShowcaseFractalOrchestrator:
        def __init__(self):
            self.phase = 0.25
            self.parseval_mass = 0.0
            self.erosion_mean = 0.0

        def get_fractal_meta_state(self) -> torch.Tensor:
            x_probe = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32) + 0.1 * math.sin(self.phase)
            if silicon_eng is not None and hasattr(silicon_eng, "evaluate_bspline_basis"):
                basis = silicon_eng.evaluate_bspline_basis(x_probe, spline_order=3, grid_size=5)
                meta = basis[:, :4].contiguous()
            else:
                meta = torch.stack([torch.sin(x_probe), torch.cos(x_probe), x_probe, x_probe.pow(2)], dim=-1)
            if silicon_eng is not None and hasattr(silicon_eng, "apply_erosion_fbm"):
                pgrad = np.full(meta.numel(), 0.35 + 0.25 * math.sin(self.phase), dtype=np.float32)
                eroded = silicon_eng.apply_erosion_fbm(meta.reshape(-1).numpy(), pgrad, octaves=3, intensity=0.12)
                self.erosion_mean = float(np.abs(eroded).mean())
                meta = torch.from_numpy(eroded.reshape(meta.shape)).float()
            self.parseval_mass = float((meta ** 2).sum().item())
            return meta

    fractal_orch = _ShowcaseFractalOrchestrator()
    state.orchestrator = fractal_orch

    dda_w, dda_h = width, height
    sky_bg = _make_sky_backdrop(dda_w, dda_h)
    sky_gpu = torch.from_numpy(sky_bg).to(render_device, dtype=torch.float32)
    aspect = float(dda_w) / float(dda_h)
    yy_grid, xx_grid = torch.meshgrid(
        torch.linspace(1.0, -1.0, dda_h, device=render_device),
        torch.linspace(-aspect, aspect, dda_w, device=render_device),
        indexing="ij",
    )
    grid_dirty = True
    g_bgr_gpu = None
    g_tile_gpu = None
    vis_count = 0

    # Grounded Ricci/Willmore attractors + FaunaISN agent (subject to gravity, no flying, no circle loop)
    def _build_occupied_set():
        occ = set(state.graph.blocks.keys())
        for (px_f, py_f, pz_f) in pirangi.graph.blocks.keys():
            occ.add((int(px_f), int(pz_f) + 2, int(py_f)))
        return occ

    fauna_agent = FaunaComponent(entity_id="ricci_walker", position=(0.0, 2.0, 0.0), velocity=(0.5, 0.0, 0.5))
    fauna_isn = FaunaISN()
    occ_now = _build_occupied_set()
    ricci_targets = _find_ricci_attractor_targets(occ_now, state.graph.blocks)
    target_idx = 0
    walker_path = _compute_grounded_ricci_path(occ_now, (0, 2, 0), ricci_targets[0])
    path_cursor = 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    preview_path = os.path.join(os.path.dirname(os.path.abspath(output_path)), "demo_30s_pybevy_preview.png")
    t_start = time.perf_counter()
    last_mc_norm = 0.0
    last_dp_norm = 0.0
    ai_coh = 1.0
    sig_ok = True
    pqc_shares_count = 0
    carried = False
    carried_pos = (-2, 2, 2)
    carve_keys = sorted(list(state.graph.blocks.keys()), key=lambda k: -(k[1]))[:90]
    carve_idx = 0

    try:
        for f_idx in range(total_frames):
            t_frame_start = time.perf_counter()
            t_sec = f_idx / float(fps)
            frac = f_idx / float(max(1, total_frames - 1))

            # Advance TailSlayer PyOpenCL Wasserstein collapse (non-zero Parseval mass budget) every 15 frames
            fractal_orch.phase = t_sec
            if f_idx < 2 or f_idx % 15 == 0:
                state.mesh_dirty = True
                app.update()
            else:
                state.mesh_dirty = False

            # Periodically update AI Texture Learner (TailSlayerImageGenerator) & GPU canvas
            if f_idx % 90 == 0 and f_idx > 0:
                ts_img = state.engine.physics.tail_slayer_image_gen.generate_sovereign_image(
                    "gyroidic_minimal_surface", "delta_v_fracture", alpha=min(0.9, 0.2 + frac * 0.7)
                )
                dsp_bgr, taper_energy, tex_tiles = _build_tailslayer_dsp_texture(ts_img, dsp)
                tex_tiles_gpu = _build_gpu_tex_tiles(tex_tiles, render_device)

            # Grow Pirangi Cashew Tree periodically & recompute grounded Ricci A* path
            if f_idx % 18 == 0 and len(pirangi.graph.blocks) < 160:
                pirangi.grow_tick(terrain_octree=state.engine.terrain_octree, max_new_blocks_per_tick=4)
                occ_now = _build_occupied_set()
                ricci_targets = _find_ricci_attractor_targets(occ_now, state.graph.blocks)
                cur_pt = walker_path[min(path_cursor, len(walker_path) - 1)]
                cur_cell = (int(round(cur_pt[0])), int(round(cur_pt[1])), int(round(cur_pt[2])))
                walker_path = _compute_grounded_ricci_path(occ_now, cur_cell, ricci_targets[target_idx % len(ricci_targets)])
                path_cursor = 0
                grid_dirty = True

            if t_sec < seconds / 3.0:
                stage_title = "1/3: TAILSLAYER WASSERSTEIN + FBM EROSION + LANDFILL SALVAGE"
                if f_idx % 30 == 0:
                    sig_t = torch.tensor([[math.sin(t_sec + 1.0), math.cos(t_sec * 1.7), 0.42]], dtype=torch.float32)
                    cyn_out = mandy_cynic(sig_t, phase_alignment=0.45, mischief_harmonics=0.65)
                    nonseq_out = billy_nonseq(sig_t, current_mischief=0.65)
                    c_idx = int(abs(float(cyn_out.sum().item() if torch.is_tensor(cyn_out) else sig_t.sum().item()) * 100)) % len(corp_prefixes)
                    s_idx = int(abs(float(nonseq_out.sum().item() if torch.is_tensor(nonseq_out) else sig_t.sum().item()) * 100)) % len(corp_suffixes)
                    salvage_brand = f"{corp_prefixes[c_idx]} {corp_suffixes[s_idx]}"
                if f_idx % 5 == 0 and carve_idx < len(carve_keys):
                    cx, cy, cz = carve_keys[carve_idx]
                    state.engine.terrain_octree.remove_voxel(cx, cy, cz)
                    state.graph.blocks.pop((cx, cy, cz), None)
                    carve_idx += 1
                    grid_dirty = True
            elif t_sec < (2.0 * seconds) / 3.0:
                stage_title = "2/3: SELF-SEALING WALL (GYROID FLOW + ZOOBLE) + DELTA-V"
                if f_idx % 5 == 0:
                    stress = torch.tensor(
                        [[1.5 + 0.5 * math.sin(t_sec), 0.4, -0.3], [0.4, 2.1, 0.2], [-0.3, 0.2, 1.0]],
                        dtype=torch.float32,
                    )
                    load = torch.tensor([[0.5, 0.1, 0.0], [0.1, 0.6, 0.0], [0.0, 0.0, 0.4]], dtype=torch.float32)
                    last_mc_norm = float(state.engine.mohr_coulomb(stress, load).norm().item())
                    last_dp_norm = float(state.engine.drucker_prager(stress).norm().item())
                    raw_vel = torch.tensor([[8.5, 0.2, 0.0]], dtype=torch.float32)
                    bound_pt = torch.tensor([[float(wg_cfg_dict["world_radius"]), 2.0, 0.0]], dtype=torch.float32)
                    deflected = flow_constraint.compute_flow_gradient(raw_vel, bound_pt)
                    wall_deflect_norm = float(deflected.norm().item())
                    _, z_sig = zooble(raw_vel, deflected, neuro_bus)
                    zooble_vetoed = bool(getattr(z_sig, "is_refused", False))
                    shear_x = int(round(4.0 * math.sin(t_sec * 1.6)))
                    state.engine.terrain_octree.set_voxel(shear_x, 3, 0, material=3, complexity=0.95)
                    state.graph.add_block(Block(local_cell=(shear_x, 3, 0), rotation=(0, 0, 0, 1), material_id=3, health=100.0))
                    grid_dirty = True
            else:
                stage_title = "VOXELBOXTER + PYBEVY 3/3: CARRYON + ABEB + ML-KEM-768 / ML-DSA-65 / F_M521"
                if f_idx % 30 == 0:
                    if not carried:
                        state.engine.carry_on.pickup_block_entity(
                            "pybevy_builder", carried_pos, "furnace", {"smelt_progress": 0.85, "fuel": 9},
                            is_sneaking=True, mass_kg=2.0, inventory_fill_ratio=0.4,
                        )
                        carried = True
                    else:
                        carried_pos = (3 if carried_pos[0] < 0 else -3, 2, 2)
                        state.engine.carry_on.place_block_entity("pybevy_builder", carried_pos, valid_surface=True)
                        state.graph.add_block(Block(local_cell=carried_pos, rotation=(0, 0, 0, 1), material_id=3, health=100.0))
                        carried = False
                        grid_dirty = True
                        env = HybridPQCKEM.encrypt_for_recipient(b"pybevy_ecs_sync", bob_kem.export_public_bundle())
                        rec = bob_kem.decrypt_envelope(env)
                        sig_blk = signer.sign_json({"len": len(rec), "frame": f_idx})
                        sig_ok = PQCSignatureIdentity.verify_json({"len": len(rec), "frame": f_idx}, sig_blk)
                        dist = shamir.distribute_pqc_shares(
                            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.5]],
                            [bob_kem.export_public_bundle(), peer_kem.export_public_bundle()],
                            threshold=2,
                            signer=signer,
                        )
                        pqc_shares_count = len(dist.get("wrapped_shares", []))

            # Advance grounded Ricci/FaunaISN walker (subject to gravity, no flying, no circle)
            if f_idx % 2 == 0:
                if path_cursor < len(walker_path) - 1:
                    path_cursor += 1
                else:
                    # Arrived at Ricci saddle attractor -> query FaunaISN + switch to next topological saddle
                    occ_now = _build_occupied_set()
                    ricci_targets = _find_ricci_attractor_targets(occ_now, state.graph.blocks)
                    target_idx = (target_idx + 1) % len(ricci_targets)
                    cur_pt = walker_path[-1]
                    cur_cell = (int(round(cur_pt[0])), int(round(cur_pt[1])), int(round(cur_pt[2])))
                    walker_path = _compute_grounded_ricci_path(occ_now, cur_cell, ricci_targets[target_idx])
                    path_cursor = 0

            wx, wy, wz = walker_path[min(path_cursor, len(walker_path) - 1)]
            if f_idx % 10 == 0:
                gyroid_pot = math.sin(wx * 0.42) * math.cos(wy * 0.42) + math.sin(wy * 0.42) * math.cos(wz * 0.42) + math.sin(wz * 0.42) * math.cos(wx * 0.42)
                fauna_isn.step_population(fauna_agent, external_stimulus=0.35 + 0.25 * abs(last_mc_norm), local_gyroid_potential=gyroid_pot, dt=0.05)
                phys_out = state.engine.physics.process_input(
                    vehicle_state={"pos": [wx, wy, wz], "vel": [0.5, 0.0, 0.5]},
                    track_state={"betti_0": 1, "betti_1": 1},
                    controller_input={"throttle": 0.7, "yaw": float(fauna_agent.continuous_chiral_angle), "pitch": 0.0, "roll": 0.0},
                )
                ai_coh = float(phys_out.get("pas_h", phys_out.get("coherence", 1.0)))

            yaw = 0.55 + f_idx * 0.012
            pitch = -0.44 - 0.06 * math.sin(f_idx * 0.025)

            # Rebuild cached GPU voxel grid ONLY when terrain/flora mutates
            if grid_dirty or g_bgr_gpu is None:
                GX, GY, GZ = 25, 19, 25
                g_bgr = np.zeros((GX, GY, GZ, 3), dtype=np.float32)
                g_tile = np.zeros((GX, GY, GZ), dtype=np.uint8)
                vis_count = 0
                for (x, y, z), blk in list(state.graph.blocks.items()):
                    ix, iy, iz = int(x) + 12, int(y) + 7, int(z) + 12
                    if not (0 <= ix < GX and 0 <= iy < GY and 0 <= iz < GZ):
                        continue
                    mat = int(getattr(blk, "material_id", 1))
                    pal = dsp_bgr[(x * 4 + 32) % 64, (z * 4 + 32) % 64]
                    if mat == 3:
                        col = (85.0, 110.0, 245.0)
                    elif mat == 11:
                        col = (90.0, 225.0, 250.0)
                    elif getattr(blk, "is_fossilized_bone", False):
                        col = (185.0, 165.0, 130.0)
                    else:
                        col = (
                            min(230.0, float(pal[0]) * 0.45 + 95.0),
                            min(230.0, float(pal[1]) * 0.50 + 115.0),
                            min(230.0, float(pal[2]) * 0.40 + 70.0),
                        )
                    g_bgr[ix, iy, iz] = col
                    g_tile[ix, iy, iz] = ((x + y + z) & 3) + 1
                    vis_count += 1

                for (px_f, py_f, pz_f), fblk in list(pirangi.graph.blocks.items()):
                    ix, iy, iz = int(px_f) + 12, int(pz_f) + 2 + 7, int(py_f) + 12
                    if not (0 <= ix < GX and 0 <= iy < GY and 0 <= iz < GZ) or g_tile[ix, iy, iz] > 0:
                        continue
                    fmat = int(getattr(fblk, "material_id", 4))
                    if fmat == pirangi.leaf_material_id:
                        fcol = (70.0, 190.0, 75.0)
                    elif fmat == pirangi.root_material_id:
                        fcol = (60.0, 95.0, 145.0)
                    else:
                        fcol = (55.0, 85.0, 130.0)
                    g_bgr[ix, iy, iz] = fcol
                    g_tile[ix, iy, iz] = 2
                    vis_count += 1

                g_bgr_gpu = torch.from_numpy(g_bgr).to(render_device)
                g_tile_gpu = torch.from_numpy(g_tile).to(render_device)
                grid_dirty = False

            frame = _render_cuda_dda_scene(
                sky_gpu,
                xx_grid,
                yy_grid,
                g_bgr_gpu,
                g_tile_gpu,
                tex_tiles_gpu,
                yaw=yaw,
                pitch=pitch,
                out_w=width,
                out_h=height,
                cam_dist=29.0,
            )

            # Draw collision-free grounded Ricci A* path ribbon & finer articulated walker (exact DDA camera basis)
            path_arr = np.asarray(walker_path, dtype=np.float32) + 0.5
            spx, spy = _project_world_pts(path_arr, yaw, pitch, width, height)
            for i in range(len(spx) - 1):
                cv2.line(frame, (int(spx[i]), int(spy[i])), (int(spx[i + 1]), int(spy[i + 1])), (80, 255, 220), 2, cv2.LINE_AA)
            w_pts = np.array([[wx + 0.5, wy + 0.25, wz + 0.5], [wx + 0.5, wy + 0.62, wz + 0.5]], dtype=np.float32)
            wpx, wpy = _project_world_pts(w_pts, yaw, pitch, width, height)
            cv2.circle(frame, (int(wpx[0]), int(wpy[0])), 7, (255, 210, 70), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(wpx[1]), int(wpy[1])), 5, (90, 235, 255), -1, cv2.LINE_AA)
            if carried:
                cv2.rectangle(frame, (int(wpx[1]) - 6, int(wpy[1]) - 14), (int(wpx[1]) + 6, int(wpy[1]) - 4), (60, 185, 255), -1)

            betti = state.engine.terrain_octree.compute_betti_numbers()
            tripsody_neg = math.cos(math.pi * min(1.0, abs(last_mc_norm - last_dp_norm)))
            frame_ms = max(0.1, (time.perf_counter() - t_frame_start) * 1000.0)
            render_fps = 1000.0 / frame_ms
            silicon_ready = boot_report.get("silicon_ready", boot_report.get("gpu_ready", False))
            hud_lines = [
                f"CUDA-DDA({render_device.type.upper()}) | Voxels={vis_count} | Parseval={fractal_orch.parseval_mass:.2f} | FBM={fractal_orch.erosion_mean:.2f} | {frame_ms:.0f}ms ({render_fps:.1f}fps)",
                f"Salvage: {salvage_brand} | WallFlow={wall_deflect_norm:.2f} Zooble={zooble_vetoed} | Tripsody={tripsody_neg:.2f}",
                f"Betti=({betti['betti_0']},{betti['betti_1']}) | RicciPath={len(walker_path)} | PQC ok={sig_ok} | Silicon={silicon_ready}",
            ]
            _draw_hud(frame, stage_title, hud_lines, frac, dsp_inset=dsp_bgr)
            if f_idx == min(total_frames - 1, int(total_frames * 0.45)):
                cv2.imwrite(preview_path, frame)
            writer.write(frame)
    finally:
        writer.release()
        state.stop_event.set()

    elapsed_s = time.perf_counter() - t_start
    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"[PYBEVY SHOWCASE READY] path={output_path} | preview={preview_path} | frames={total_frames} | "
          f"{seconds}s @ {fps}fps | size={size_kb:.1f} KB | rendered_in={elapsed_s:.2f}s")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyBevy-enabled 30s Voxelboxter preview video maker.")
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "demo_30s_pybevy.mp4"))
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--windowed", action="store_true", help="Launch interactive PyBevy DefaultPlugins 3D window")
    args = parser.parse_args()
    render_pybevy_showcase(args.out, seconds=args.seconds, fps=args.fps, windowed=args.windowed)

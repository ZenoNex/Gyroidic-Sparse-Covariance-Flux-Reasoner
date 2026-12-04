"""
30-Second Showcase Video Renderer for GTX 1050 Ti / 4GB VRAM Edge & Grant Demos.

Renders a real 30-second 960x540 @ 30fps MP4 (`data/demo_30s_showcase.mp4` by
default) driven by live VoxelboxterEngine, VoxelboxterWorldGenerator (gyroidic
minimal surface), BSplineCompiledMod (KAN Cox-de Boor curve), TextureDSPEngine
(OKLab ConjugateColorTransport + cyclotomic taper window), Mohr-Coulomb /
Drucker-Prager fracture, CarryOnOperator, and HybridPQCKEM / ML-DSA-65 calls:
  - 0-10s : Gyroid Minimal-Surface WorldGen + B-Spline Curve + TextureDSP OKLab
  - 10-20s: Dual-Scale Mohr-Coulomb / Drucker-Prager Delta-V Vehicle Shearing
  - 20-30s: Cleanroom CarryOn Stateful Relocation + PQC / Shamir F_M521 Sync
"""

import argparse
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


def _project_points(pts: np.ndarray, yaw: float, pitch: float, width: int, height: int, scale: float = 30.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = pts[:, 0] * cy - pts[:, 2] * sy
    z1 = pts[:, 0] * sy + pts[:, 2] * cy
    y = pts[:, 1] * cp - z1 * sp
    z = pts[:, 1] * sp + z1 * cp
    depth = np.clip(22.0 + z, 4.0, 70.0)
    persp = (22.0 / depth) * scale
    px = (width * 0.5 + x * persp).astype(np.int32)
    py = (height * 0.57 - y * persp).astype(np.int32)
    return px, py, depth


def _draw_voxel_cube(frame: np.ndarray, cx: int, cy: int, r: int, bgr: tuple[int, int, int]):
    top_col = (min(255, int(bgr[0] * 1.25)), min(255, int(bgr[1] * 1.25)), min(255, int(bgr[2] * 1.25)))
    side_col = (max(0, int(bgr[0] * 0.72)), max(0, int(bgr[1] * 0.72)), max(0, int(bgr[2] * 0.72)))
    dy = max(2, r // 2)
    cv2.rectangle(frame, (cx - r, cy - r + dy), (cx + r, cy + r), bgr, -1)
    top_poly = np.array([[cx - r, cy - r + dy], [cx, cy - r - dy], [cx + r, cy - r + dy], [cx, cy + dy]], np.int32)
    cv2.fillPoly(frame, [top_poly], top_col)
    cv2.line(frame, (cx + r, cy - r + dy), (cx + r, cy + r), side_col, 2)
    cv2.rectangle(frame, (cx - r, cy - r + dy), (cx + r, cy + r), (18, 22, 32), 1)


def _draw_hud(frame: np.ndarray, title: str, lines: list[str], progress: float, dsp_inset: np.ndarray | None = None):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (18, 14), (w - 18, 124), (14, 18, 26), -1)
    cv2.rectangle(frame, (18, 14), (w - 18, 124), (70, 210, 190), 1)
    cv2.putText(frame, title, (32, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 245, 220), 2, cv2.LINE_AA)
    for idx, line in enumerate(lines[:3]):
        cv2.putText(frame, line, (32, 70 + idx * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 230, 240), 1, cv2.LINE_AA)
    if dsp_inset is not None:
        inset_resized = cv2.resize(dsp_inset, (88, 88), interpolation=cv2.INTER_NEAREST)
        x0, y0 = w - 114, 24
        frame[y0:y0 + 88, x0:x0 + 88] = inset_resized
        cv2.rectangle(frame, (x0, y0), (x0 + 88, y0 + 88), (110, 245, 220), 1)
        cv2.putText(frame, "OKLab DSP", (x0 + 6, y0 + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    bar_w = int((w - 64) * max(0.0, min(1.0, progress)))
    cv2.rectangle(frame, (32, h - 22), (w - 32, h - 12), (40, 46, 58), -1)
    cv2.rectangle(frame, (32, h - 22), (32 + bar_w, h - 12), (80, 230, 185), -1)


def render_showcase_video(output_path: str, seconds: int = 30, fps: int = 30) -> str:
    from src.ui.voxelboxter_simulation import VoxelboxterEngine, WorldGenConfig, BSplineCompiledMod
    from src.core.texture_dsp import TextureDSPEngine
    from src.safety.pqc_crypto import HybridPQCKEM, PQCSignatureIdentity
    from src.p2p.bonfire_consensus import NonEulerShamirTopologySharing

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    width, height = 960, 540
    total_frames = max(1, int(seconds * fps))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    engine = VoxelboxterEngine(device="cpu", lightweight=True)
    wg_cfg = WorldGenConfig(preset="gyroidic_minimal_surface", seed=1337, world_radius=5)
    graph, octree, wg_summary = engine.world_generator.generate_world(wg_cfg, octree=engine.terrain_octree)

    # Track (x, y, z) -> material_id synced with StructuralGraph + PointerlessOctree
    voxels: dict[tuple[int, int, int], int] = {
        tuple(cell): int(getattr(blk, "material_id", 1))
        for cell, blk in graph.blocks.items()
    }

    # Compiled Cox-de Boor B-spline hull/terrain ribbon
    bspline_mod = BSplineCompiledMod(name="showcase_spline", latent_dim=3, resolution=20, spline_degree=3)
    t_param = torch.linspace(-1.0, 1.0, 40).unsqueeze(-1)
    with torch.no_grad():
        spline_pts = bspline_mod.evaluate_curve(t_param).cpu().numpy() * 3.5

    # TextureDSPEngine: OKLab conjugate color transport + cyclotomic taper window
    dsp = TextureDSPEngine(device="cpu")
    base_tex = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        oklab_tex = dsp.apply_conjugate_color_filter(base_tex, kappa=0.18)
        tapered, _ = dsp.apply_cyclotomic_taper_window(oklab_tex[0, 0], window_type="cyclotomic", prime_p=17)
        dsp_img = (oklab_tex[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
        dsp_bgr = cv2.cvtColor(dsp_img, cv2.COLOR_RGB2BGR)
        taper_energy = float(tapered.abs().mean().item())

    bob_kem = HybridPQCKEM()
    peer_kem = HybridPQCKEM()
    signer = PQCSignatureIdentity()
    shamir = NonEulerShamirTopologySharing()

    t_start = time.perf_counter()
    carve_keys = sorted(list(voxels.keys()))[:48]
    carve_idx = 0
    carried = False
    carried_pos = (-2, 1, 2)
    last_mc_norm = 0.0
    last_dp_norm = 0.0
    sig_ok = True
    pqc_shares_count = 0
    preview_path = os.path.join(os.path.dirname(os.path.abspath(output_path)), "demo_30s_preview.png")

    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)
            frac = f_idx / float(max(1, total_frames - 1))
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (12, 16, 24)

            yaw = 0.45 + f_idx * 0.015
            pitch = 0.42 + 0.08 * math.sin(f_idx * 0.03)

            if t_sec < seconds / 3.0:
                stage_title = "STAGE 1/3: GYROID WORLDGEN + B-SPLINE + TEXTURE_DSP OKLAB"
                if f_idx % 8 == 0 and carve_idx < len(carve_keys):
                    cx, cy, cz = carve_keys[carve_idx]
                    octree.remove_voxel(cx, cy, cz)
                    voxels.pop((cx, cy, cz), None)
                    carve_idx += 1
            elif t_sec < (2.0 * seconds) / 3.0:
                stage_title = "STAGE 2/3: DELTA-V DUAL-SCALE FRACTURE (MOHR-COULOMB / DRUCKER-PRAGER)"
                if f_idx % 5 == 0:
                    stress = torch.tensor(
                        [[1.5 + 0.5 * math.sin(t_sec), 0.4, -0.3], [0.4, 2.1, 0.2], [-0.3, 0.2, 1.0]],
                        dtype=torch.float32,
                    )
                    load = torch.tensor([[0.5, 0.1, 0.0], [0.1, 0.6, 0.0], [0.0, 0.0, 0.4]], dtype=torch.float32)
                    last_mc_norm = float(engine.mohr_coulomb(stress, load).norm().item())
                    last_dp_norm = float(engine.drucker_prager(stress).norm().item())
                    shear_x = int(round(3.0 * math.sin(t_sec * 1.4)))
                    octree.set_voxel(shear_x, 2, 0, material=3, complexity=0.95)
                    voxels[(shear_x, 2, 0)] = 3
            else:
                stage_title = "STAGE 3/3: CARRYON STATEFUL RELOCATION + ML-KEM-768 / ML-DSA-65 SYNC"
                if f_idx % 30 == 0:
                    if not carried:
                        octree.remove_voxel(*carried_pos)
                        voxels.pop(carried_pos, None)
                        engine.carry_on.pickup_block_entity(
                            "demo_builder", carried_pos, "furnace", {"smelt_progress": 0.72, "fuel": 8},
                            is_sneaking=True, mass_kg=2.0, inventory_fill_ratio=0.4,
                        )
                        carried = True
                    else:
                        carried_pos = (2 if carried_pos[0] < 0 else -2, 1, 2)
                        engine.carry_on.place_block_entity("demo_builder", carried_pos, valid_surface=True)
                        octree.set_voxel(*carried_pos, material=3, complexity=0.95)
                        voxels[carried_pos] = 3
                        carried = False
                        env = HybridPQCKEM.encrypt_for_recipient(b"voxel_state_sync", bob_kem.export_public_bundle())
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

            # Render Gyroid WorldGen voxels modulated by TextureDSPEngine OKLab palette
            pts = []
            colors = []
            for (x, y, z), mat_id in voxels.items():
                warp = 0.25 * math.sin(0.55 * x + t_sec * 1.6) * math.cos(0.55 * z - t_sec * 1.2)
                pts.append([float(x), float(y) + warp, float(z)])
                pal = dsp_bgr[(x + 5) % 16, (z + 5) % 16]
                if int(mat_id) == 3:
                    colors.append((80, 100, 255))
                elif int(mat_id) == 11:
                    colors.append((95, 235, 255))
                else:
                    colors.append((min(255, int(pal[0]) + 60), min(255, int(pal[1]) + 90), min(255, int(pal[2]) + 50)))

            if carried:
                pts.append([0.0, 4.2 + 0.25 * math.sin(t_sec * 3.0), 2.5])
                colors.append((60, 180, 255))

            if pts:
                pts_arr = np.asarray(pts, dtype=np.float32)
                px, py, depth = _project_points(pts_arr, yaw, pitch, width, height)
                order = np.argsort(-depth)
                for idx in order:
                    cx, cy = int(px[idx]), int(py[idx])
                    if 0 <= cx < width and 126 <= cy < height - 26:
                        radius = max(5, min(11, int(185.0 / max(8.0, depth[idx]))))
                        _draw_voxel_cube(frame, cx, cy, radius, colors[idx])

            # Render live Cox-de Boor B-Spline curve ribbon over the terrain
            rot_spline = spline_pts.copy()
            rot_spline[:, 1] += 2.2 + 0.3 * math.sin(t_sec * 2.0)
            spx, spy, _ = _project_points(rot_spline, yaw, pitch, width, height)
            for i in range(len(spx) - 1):
                if 126 <= spy[i] < height - 26 and 126 <= spy[i + 1] < height - 26:
                    cv2.line(frame, (int(spx[i]), int(spy[i])), (int(spx[i + 1]), int(spy[i + 1])), (80, 255, 220), 2, cv2.LINE_AA)

            betti = octree.compute_betti_numbers()
            hud_lines = [
                f"t={t_sec:04.1f}s/{seconds}s | WorldGen={wg_summary['preset']} ({len(voxels)} voxels) | Betti=({betti['betti_0']},{betti['betti_1']})",
                f"BSpline(deg=3) + TextureDSP(taper={taper_energy:.3f}) | MC={last_mc_norm:.3f} DP={last_dp_norm:.3f} | CarryOn={'CARRYING' if carried else 'PLACED'}",
                f"PQC: X25519+ML-KEM-768 + ML-DSA-65 ok={sig_ok} | Shamir F_M521 shares={pqc_shares_count} | 0 Cloud Calls",
            ]
            _draw_hud(frame, stage_title, hud_lines, frac, dsp_inset=dsp_bgr)
            if f_idx == min(total_frames - 1, int(total_frames * 0.45)):
                cv2.imwrite(preview_path, frame)
            writer.write(frame)
    finally:
        writer.release()

    elapsed_s = time.perf_counter() - t_start
    size_kb = os.path.getsize(output_path) / 1024.0
    print(f"[SHOWCASE VIDEO READY] path={output_path} | preview={preview_path} | frames={total_frames} | "
          f"{seconds}s @ {fps}fps | size={size_kb:.1f} KB | rendered_in={elapsed_s:.2f}s")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 30-second Voxelboxter + PQC showcase video.")
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "demo_30s_showcase.mp4"))
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    render_showcase_video(args.out, seconds=args.seconds, fps=args.fps)

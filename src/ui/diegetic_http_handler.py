"""
HTTP RequestHandler and live mindmap / server launcher extracted from
src/ui/diegetic_backend.py to keep the core engine modular and maintainable
while resolving live module globals (ENGINE, TRAINING_STATE, etc.) from
src.ui.diegetic_backend at request time.
"""

import datetime
import hashlib
import hmac
import http.server
import json
import logging
import math
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F

PICKLE_VIEWER_PROCESS = None


def _get_backend_mod():
    import src.ui.diegetic_backend as _db
    return _db


def _backend_attr(name: str, default: Any = None) -> Any:
    return getattr(_get_backend_mod(), name, default)


def parse_multipart(body: bytes, boundary: bytes) -> dict:
    """Parses multipart/form-data request body."""
    parts = {}
    boundary_marker = b'--' + boundary
    raw_parts = body.split(boundary_marker)
    for part in raw_parts:
        if not part or part == b'--\r\n' or part == b'--':
            continue
        if part.startswith(b'\r\n'):
            part = part[2:]
        if part.endswith(b'\r\n'):
            part = part[:-2]
        
        if b'\r\n\r\n' not in part:
            continue
        headers_part, content = part.split(b'\r\n\r\n', 1)
        headers = headers_part.decode('utf-8', errors='ignore')
        
        name = None
        filename = None
        for line in headers.split('\r\n'):
            if line.lower().startswith('content-disposition:'):
                parts_disp = line.split(';')
                for p in parts_disp:
                    p = p.strip()
                    if p.startswith('name='):
                        name = p.split('=', 1)[1].strip('"\'')
                    elif p.startswith('filename='):
                        filename = p.split('=', 1)[1].strip('"\'')
        
        if name:
            if filename:
                parts[name] = {
                    'filename': filename,
                    'content': content
                }
            else:
                parts[name] = content.decode('utf-8', errors='ignore')
    return parts


class RequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        origin = self.headers.get('Origin', '')
        if origin.startswith('http://127.0.0.1') or origin.startswith('http://localhost') or origin.startswith('https://127.0.0.1') or origin.startswith('https://localhost'):
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Vary', 'Origin')
        else:
            self.send_header('Access-Control-Allow-Origin', 'http://127.0.0.1')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With, X-Gyroidic-CSRF-Token')
        http.server.SimpleHTTPRequestHandler.end_headers(self)

    def do_OPTIONS(self):
        self.send_response(200, "ok")
        self.end_headers()

    def do_GET(self):
        try:
            from urllib.parse import urlparse, parse_qs
            parsed_url = urlparse(self.path)
            base_path = parsed_url.path
            query = parse_qs(parsed_url.query)
            
            if base_path == '/ts/gyroidic_contracts.ts':
                try:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    ts_path = os.path.join(current_dir, 'ts', 'gyroidic_contracts.ts')
                    if not os.path.exists(ts_path):
                        ts_path = os.path.join('src', 'ui', 'ts', 'gyroidic_contracts.ts')
                    if not os.path.exists(ts_path):
                        self.send_error(404, "TypeScript contracts file not found")
                        return
                    with open(ts_path, 'r', encoding='utf-8') as f:
                        ts_content = f.read()
                    self.send_response(200)
                    self.send_header('Content-type', 'text/typescript; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(ts_content.encode('utf-8'))
                    return
                except Exception as e:
                    self._send_error_json(f"TS contract serve error: {str(e)}")
                    return

            if base_path == '/' or base_path == '':
                # Serve the diegetic terminal HTML
                try:
                    # Use absolute path to ensure we find the file
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    terminal_path = os.path.join(current_dir, 'diegetic_terminal.html')
                    
                    # Fallback to relative path if absolute doesn't work
                    if not os.path.exists(terminal_path):
                        terminal_path = os.path.join('src', 'ui', 'diegetic_terminal.html')
                    
                    if not os.path.exists(terminal_path):
                        self.send_error(404, f"Diegetic terminal HTML not found: {terminal_path}")
                        return
                    
                    with open(terminal_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        # Inject CSRF Token
                        content = content.replace("</head>", f'<meta name="csrf-token" content="{_backend_attr("CSRF_TOKEN")}"></head>')
                    
                    print(f" Diegetic terminal content length: {len(content)}")
                    
                    if len(content) == 0:
                        print(" Diegetic terminal HTML is empty!")
                        self.send_error(500, "Diegetic terminal HTML is empty")
                        return
                    
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(content.encode('utf-8'))
                    print(" Diegetic terminal served successfully")
                    return
                except Exception as e:
                    self.send_error(500, f"Error serving diegetic terminal: {e}")
                    return
            elif base_path.startswith('/graph'):
                try:
                    limit = int(query.get('limit', [1500])[0])
                except (ValueError, TypeError, IndexError):
                    limit = 1500

                force_reload = query.get('force', ['false'])[0].lower() in ('true', '1')

                try:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    graph_mgr = getattr(eng, 'graph_manager', None) if eng is not None else None
                    if not graph_mgr:
                        try:
                            import sys
                            hb_mod = sys.modules.get('hybrid_backend') or sys.modules.get('__main__')
                            ai_sys = getattr(hb_mod, 'AI_SYSTEM', None) if hb_mod is not None else None
                            if ai_sys and getattr(ai_sys, 'graph_manager', None):
                                graph_mgr = ai_sys.graph_manager
                        except Exception:
                            pass
                    if not graph_mgr:
                        from src.topology.embedding_graph import GyroidicGraphManager
                        graph_mgr = GyroidicGraphManager(data_dir=_backend_attr("ENCODING_DIR"), dim=256)
                        if eng is not None:
                            eng.graph_manager = graph_mgr

                    t_graph_start = time.time()
                    # Serve cached graph structure if sufficient nodes exist for requested limit, unless forced
                    current_node_count = len(getattr(graph_mgr, 'nodes', []))
                    last_scan_lim = int(getattr(graph_mgr, '_last_scan_limit', 0) or 0)
                    snapshot_exhausted = bool(getattr(graph_mgr, '_snapshot_exhausted', False))
                    is_procedural = query.get('procedural', ['false'])[0].lower() in ('true', '1')
                    has_sufficient_nodes = (current_node_count > 0) and (
                        is_procedural or last_scan_lim >= limit or current_node_count >= min(limit, 1500) or snapshot_exhausted
                    )
                    load_lock = getattr(graph_mgr, '_load_lock', None)
                    lock_busy = bool(load_lock is not None and load_lock.locked())
                    if (force_reload or not has_sufficient_nodes) and not (lock_busy and current_node_count > 0):
                        # Procedural bootstrap: cap initial synchronous scan so first horizon render never stalls
                        boot_limit = min(limit, 400) if (is_procedural and not force_reload and current_node_count == 0) else limit
                        boot_scan = min(max(300, (boot_limit * 2) if boot_limit else 800), 800 if (is_procedural and not force_reload) else 4000)
                        graph_mgr.load_fossils(
                            limit=boot_limit,
                            scan_limit=boot_scan,
                            use_snapshot=not force_reload
                        )
                        graph_mgr._snapshot_exhausted = True
                    elif is_procedural and not force_reload and current_node_count < min(limit, 1500) and not snapshot_exhausted and not getattr(graph_mgr, '_bg_expanding', False) and not lock_busy:
                        # Non-blocking background expansion so procedural requests return immediately
                        import threading
                        graph_mgr._bg_expanding = True
                        def _bg_expand(gm=graph_mgr, target_lim=min(limit, 1500)):
                            try:
                                gm.load_fossils(limit=target_lim, scan_limit=min(target_lim * 2, 3000), use_snapshot=True)
                                gm._snapshot_exhausted = True
                            except Exception:
                                pass
                            finally:
                                gm._bg_expanding = False
                        threading.Thread(target=_bg_expand, daemon=True).start()

                    # Check for Procedural Load Mode (Geometry Cones, Render Distance, Shear Planes, Occlusion)
                    if is_procedural and hasattr(graph_mgr, 'query_procedural_graph'):
                        try:
                            cx = float(query.get('cam_x', [0.0])[0])
                            cy = float(query.get('cam_y', [0.0])[0])
                            cz = float(query.get('cam_z', [800.0])[0])
                            gx = float(query.get('gaze_x', [0.0])[0])
                            gy = float(query.get('gaze_y', [0.0])[0])
                            gz = float(query.get('gaze_z', [-1.0])[0])
                            dist = float(query.get('dist', [1200.0])[0])
                            fov = float(query.get('fov', [90.0])[0])
                            shear_on = query.get('shear', ['true'])[0].lower() in ('true', '1')
                            occl_on = query.get('occlusion', ['true'])[0].lower() in ('true', '1')

                            graph_data = graph_mgr.query_procedural_graph(
                                camera_pos=(cx, cy, cz),
                                gaze_dir=(gx, gy, gz),
                                fov_deg=fov,
                                render_distance=dist,
                                enable_shear_corridor=shear_on,
                                enable_occlusion_culling=occl_on,
                                max_nodes=limit or 2500
                            )
                        except Exception as proc_err:
                            print(f"[PROCEDURAL GRAPH] Fallback to standard export: {proc_err}")
                            graph_data = json.loads(graph_mgr.export_graph_json())
                    else:
                        graph_data = json.loads(graph_mgr.export_graph_json())

                    elapsed_ms = (time.time() - t_graph_start) * 1000.0
                    print(f"[GRAPH] Served {len(graph_data.get('nodes', []))} nodes, {len(graph_data.get('links', []))} links in {elapsed_ms:.2f}ms (procedural={is_procedural}, cached={has_sufficient_nodes})")

                    f_inst = getattr(eng, 'fossilizer', None) if eng is not None else None
                    total_idx = len(getattr(f_inst, 'fossil_index', {}) or {}) if f_inst is not None else len(getattr(graph_mgr, 'nodes', []))
                    graph_data["total_index"] = total_idx
                    graph_data["cached"] = not force_reload and has_sufficient_nodes
                    graph_data["procedural_mode"] = is_procedural
                    self._send_json(graph_data)
                except Exception as e:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    f_inst = getattr(eng, 'fossilizer', None) if eng is not None else None
                    self._send_json({
                        "nodes": [],
                        "links": [],
                        "error": str(e),
                        "total_index": len(getattr(f_inst, 'fossil_index', {}) or {}) if f_inst is not None else 0,
                        "cached": False
                    })
                return
            elif base_path == '/api/scheduler':
                try:
                    from src.core.hardware_monitor import get_scheduler_telemetry
                    self._send_json(get_scheduler_telemetry())
                except Exception as e:
                    self._send_json({"status": "error", "message": str(e)})
                return
            elif base_path == '/api/index_size':
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                f_inst = getattr(eng, 'fossilizer', None) if eng is not None else None
                size = len(getattr(f_inst, 'fossil_index', {}) or {}) if f_inst is not None else 0
                self._send_json({"total_index": size})
                return
            elif base_path == '/api/progress':
                try:
                    engine_inst = _resolve_live_engine(_backend_attr("ENGINE"))
                    prog = engine_inst.get_generation_progress() if (engine_inst is not None and hasattr(engine_inst, 'get_generation_progress')) else {"is_generating": False}
                    self._send_json({"status": "ok", "progress": prog})
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path in ('/api/hardware', '/api/gpus'):
                try:
                    from src.core.hardware_monitor import get_cpu_gpu_layout
                    layout = get_cpu_gpu_layout()
                    self._send_json({"status": "ok", "layout": layout})
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path in ('/api/compute/feelers', '/api/affordance/feelers'):
                try:
                    from src.core.hardware_monitor import HardwareMonitor
                    feelers = HardwareMonitor.get_instance().probe_compute_feelers()
                    self._send_json({"status": "ok", "feelers": feelers})
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/health':
                self._send_json({"status": "hyper-ring coherent", "version": "1.9.1"})
                return
            elif base_path == '/api/tags':
                try:
                    summary = {}
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    gov = getattr(eng, 'archetypal_governor', None) if eng is not None else None
                    tag_stacker = getattr(gov, 'tag_stacker', None) if gov is not None else None
                    if tag_stacker is not None and hasattr(tag_stacker, 'get_catalog_summary'):
                        summary = tag_stacker.get_catalog_summary()
                    default_tags = ["quantum_gravity", "birkhoff_cone", "hyperbolic_curvature", "science_gw190521", "voynich_f67r", "leylines_flux"]
                    for d_tag in default_tags:
                        if d_tag not in summary:
                            summary[d_tag] = {"admissibility": True, "norm": 1.0, "is_public_domain": True}

                    # Gather public domain tags from Graph Manager and Voxelboxter under Structural Honesty
                    pd_tags = set(["public_domain", "structural_honesty", "anti_counterfactual"])
                    gm = getattr(eng, 'graph_manager', None) if eng is not None else None
                    if gm is not None:
                        for n in getattr(gm, 'nodes', []):
                            for p in getattr(n, 'public_domain_tags', []):
                                pd_tags.add(p)
                                if p not in summary:
                                    summary[p] = {"admissibility": True, "norm": 1.0, "is_public_domain": True}
                    vb_bridge = getattr(eng, '_voxelboxter_vocal_bridge', None) if eng is not None else None
                    if vb_bridge is not None and hasattr(vb_bridge, 'get_public_domain_tags'):
                        for p in vb_bridge.get_public_domain_tags():
                            pd_tags.add(p)
                            if p not in summary:
                                summary[p] = {"admissibility": True, "norm": 1.0, "is_public_domain": True}

                    self._send_json({
                        "status": "ok",
                        "tags": summary,
                        "public_domain_tags": sorted(pd_tags),
                        "structural_honesty": True
                    })
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/api/learned_names':
                try:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is not None and hasattr(eng, "list_learned_names"):
                        learned = eng.list_learned_names()
                    else:
                        learned = {"tags": [], "archetypes": [], "cerumen_pots": [], "fossils": []}
                    self._send_json({"status": "ok", **learned})
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/api/rss/feeds':
                try:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    inv_ing = getattr(eng, 'investor_ingestor', None) if eng is not None else None
                    feeds = inv_ing.get_user_feeds() if (inv_ing is not None and hasattr(inv_ing, 'get_user_feeds')) else []
                    current_hunger = 0.0
                    v_drive = getattr(eng, 'valence_drive', None) if eng is not None else None
                    if v_drive is not None and hasattr(v_drive, 'get_metrics'):
                        current_hunger = v_drive.get_metrics().get('current_hunger_drive', 0.0)
                    self._send_json({
                        "status": "ok",
                        "feeds": feeds,
                        "current_hunger": float(current_hunger),
                        "auto_inject_threshold": 0.6
                    })
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/api/affordances':
                try:
                    from src.core.hardware_monitor import get_affordance_gauges, has_compute_affordance, ComputeAffordanceType
                    aff_telemetry = {
                        'status': 'ok',
                        'gauges': get_affordance_gauges(),
                        'headroom': {
                            'topological': bool(has_compute_affordance(ComputeAffordanceType.TOPOLOGICAL)),
                            'thermal': bool(has_compute_affordance(ComputeAffordanceType.THERMAL)),
                            'silicon': bool(has_compute_affordance(ComputeAffordanceType.SILICON)),
                            'algorithmic': bool(has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)),
                            'diegetic': bool(has_compute_affordance(ComputeAffordanceType.DIEGETIC)),
                            'p2p_mesh': bool(has_compute_affordance(ComputeAffordanceType.P2P_MESH)),
                            'gpu_sovereign': bool(has_compute_affordance(ComputeAffordanceType.GPU_SOVEREIGN)),
                            'compute_batch': bool(has_compute_affordance(ComputeAffordanceType.COMPUTE_BATCH))
                        }
                    }
                    self._send_json(aff_telemetry)
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/api/state':
                try:
                    love_val = 0.0
                    pas_val = 0.0
                    pas_h_val = 0.0
                    surgery_state = "IDLE"
                    regime = "goo"
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is not None:
                        cfg = getattr(eng, 'config', None)
                        if isinstance(cfg, dict):
                            regime = cfg.get('regime', 'goo')
                        lv = getattr(eng, 'love_vector', None)
                        if lv is not None and getattr(lv, 'L', None) is not None:
                            love_val = float(torch.norm(lv.L).item())
                        cd = getattr(eng, 'calm_diagnostics', None)
                        if isinstance(cd, dict):
                            surgery_state = cd.get("trajectory_status", "IDLE")
                        elif getattr(eng, 'meta_state', None) is not None:
                            surgery_state = "ACTIVE"
                        raw_pas = getattr(eng, 'last_pas', None)
                        raw_pas_h = getattr(eng, 'last_pas_h', raw_pas)
                        if raw_pas is not None:
                            try:
                                pas_val = float(raw_pas)
                            except (TypeError, ValueError):
                                pas_val = 0.0
                        if raw_pas_h is not None:
                            try:
                                pas_h_val = float(raw_pas_h)
                            except (TypeError, ValueError):
                                pas_h_val = pas_val
                    self._send_json({
                        "status": "ok",
                        "love_invariant": round(love_val, 3),
                        "pas": round(pas_val, 4),
                        "pas_h": round(pas_h_val, 4),
                        "pusafiliacrimonto_bins": 137,
                        "surgery_indicator": surgery_state,
                        "regime": regime
                    })
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/api/bulletin_board':
                try:
                    bb_data = {}
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is not None:
                        orch = getattr(eng, 'orchestrator', None)
                        orch_bb = getattr(orch, 'bulletin_board', None) if orch is not None else None
                        eng_bb = getattr(eng, 'bulletin_board', None)
                        if orch_bb is not None and hasattr(orch_bb, 'read_metrics'):
                            bb_data = orch_bb.read_metrics()
                        elif eng_bb is not None and hasattr(eng_bb, 'read_metrics'):
                            bb_data = eng_bb.read_metrics()
                    self._send_json({
                        "status": "ok",
                        "metrics": bb_data
                    })
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return
            elif base_path == '/ping':
                self._send_json({
                    "status": "online",
                    "pid": os.getpid(),
                    "uptime": time.time() - START_TIME
                })
                return
            
            elif base_path == '/api/minecraft/scan':
                try:
                    minecraft_dir = os.path.join(os.getcwd(), 'datasets', 'minecraft')
                    os.makedirs(minecraft_dir, exist_ok=True)
                    
                    worlds = []
                    mods = []
                    
                    # Scan for worlds (subdirectories)
                    if os.path.exists(minecraft_dir) and os.path.isdir(minecraft_dir):
                        for item in os.listdir(minecraft_dir):
                            item_path = os.path.join(minecraft_dir, item)
                            try:
                                if os.path.isdir(item_path):
                                    if item in ['.venv', '__pycache__', 'data', 'datasets', 'mods', 'config', 'defaultconfigs', 'logs', 'crash-reports']:
                                        continue
                                    
                                    has_level_dat = os.path.exists(os.path.join(item_path, 'level.dat'))
                                    has_region = os.path.exists(os.path.join(item_path, 'region'))
                                    
                                    worlds.append({
                                        'name': item,
                                        'path': os.path.relpath(item_path, os.getcwd()),
                                        'has_level_dat': has_level_dat,
                                        'has_region': has_region
                                    })
                            except Exception:
                                continue
                    
                    # Scan for mods (JARs and ZIPs) in datasets/minecraft/mods/
                    mods_dir = os.path.join(minecraft_dir, 'mods')
                    if os.path.exists(mods_dir) and os.path.isdir(mods_dir):
                        for item in os.listdir(mods_dir):
                            try:
                                item_path = os.path.join(mods_dir, item)
                                if os.path.isfile(item_path) and item.endswith(('.jar', '.zip')):
                                    mods.append({
                                        'name': item,
                                        'path': os.path.relpath(item_path, os.getcwd()),
                                        'size': os.path.getsize(item_path)
                                    })
                            except Exception:
                                continue
                            
                    self._send_json({
                        'success': True,
                        'worlds': worlds,
                        'mods': mods,
                        'directory': os.path.relpath(minecraft_dir, os.getcwd())
                    })
                except Exception as e:
                    print(f"[WARN] /api/minecraft/scan error: {e}")
                    self._send_json({
                        'success': False,
                        'worlds': [],
                        'mods': [],
                        'error': str(e)
                    })
                return
            
            elif base_path == '/api/splats/scan':
                self._send_json({'success': True, 'splats': [], 'status': 'no_splats'})
                return
            
            # --- LOCAL DATA ENDPOINTS (Phase 1) ---
            elif base_path == '/api/local_datasets':
                datasets = _backend_attr("LOCAL_LOADER").scan()
                summary = _backend_attr("LOCAL_LOADER").get_summary()
                self._send_json({'success': True, **summary})
                return
            
            elif base_path == '/api/training_status':
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                tm = getattr(eng, 'training_manager', None) if eng is not None else None
                if tm is not None:
                    self._send_json(tm.get_status())
                else:
                    self._send_json(_backend_attr("TRAINING_STATE") or {"active": False, "progress": 0, "log": []})
                return
            
            elif base_path in ('/api/security/creator_status', '/api/security/node_account_status'):
                from src.safety.hardware_fingerprint import is_creator_initialized, get_active_node_account_info
                info = get_active_node_account_info(include_private_path=False)
                self._send_json({
                    'status': 'tombstoned' if base_path == '/api/security/creator_status' else 'active',
                    'tombstone': 'Sole Creator paradigm is tombstoned under Option D (Nomadic Sovereignty). Node accounts active.',
                    'initialized': is_creator_initialized(),
                    'account': info.get('account', 'default'),
                    'salt_id': info.get('salt_id', ''),
                    'salt_epoch': info.get('salt_epoch', 0),
                    'previous_salt_id': info.get('previous_salt_id'),
                    'is_external_media': info.get('is_external_media', False),
                    'salt_initialized': info.get('is_initialized', False),
                })
                return

            elif base_path in ('/api/autorun', '/api/autostart'):
                from hybrid_backend import GovernanceManager
                paths = GovernanceManager.get_autostart_paths()
                self._send_json({
                    'status': 'ok',
                    'autorun_enabled': GovernanceManager.get_autostart_status(),
                    'platform': paths['platform'],
                    'target_file': paths['target_file']
                })
                return

            
            # --- GUI SERVING ---
            elif base_path == '/conversational-gui':
                try:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    gui_path = os.path.join(current_dir, 'conversational_web_gui.html')
                    if not os.path.exists(gui_path):
                        gui_path = os.path.join('src', 'ui', 'conversational_web_gui.html')
                    if os.path.exists(gui_path):
                        with open(gui_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html; charset=utf-8')
                        self.end_headers()
                        self.wfile.write(content.encode('utf-8'))
                        return
                    else:
                        self.send_error(404, "Conversational GUI not found")
                        return
                except Exception as e:
                    self.send_error(500, f"Error serving conversational GUI: {e}")
                    return

            elif base_path in ('/benchmark-dashboard', '/benchmarks', '/benchmark_dashboard.html', '/benchmark_dashboard', '/benchmark-dashboard.html'):
                try:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    bench_path = os.path.join(current_dir, 'benchmark_dashboard.html')
                    if not os.path.exists(bench_path):
                        bench_path = os.path.join('src', 'ui', 'benchmark_dashboard.html')
                    if os.path.exists(bench_path):
                        with open(bench_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html; charset=utf-8')
                        self.end_headers()
                        self.wfile.write(content.encode('utf-8'))
                        return
                    else:
                        self.send_error(404, "Benchmark dashboard not found")
                        return
                except Exception as e:
                    self.send_error(500, f"Error serving benchmark dashboard: {e}")
                    return
            
            elif base_path == '/wikipedia-trainer':
                # Serve the Wikipedia trainer HTML
                try:
                    # Use absolute path to ensure we find the file
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    trainer_path = os.path.join(current_dir, 'wikipedia_trainer.html')
                    
                    # Fallback to relative path if absolute doesn't work
                    if not os.path.exists(trainer_path):
                        trainer_path = os.path.join('src', 'ui', 'wikipedia_trainer.html')
                    
                    print(f" Attempting to serve HTML from: {trainer_path}")
                    print(f" File exists: {os.path.exists(trainer_path)}")
                    print(f" Current working directory: {os.getcwd()}")
                    
                    if not os.path.exists(trainer_path):
                        print(f" HTML file not found at {trainer_path}")
                        self.send_error(404, f"HTML file not found: {trainer_path}")
                        return
                    
                    with open(trainer_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    print(f" HTML content length: {len(content)}")
                    
                    if len(content) == 0:
                        print(" HTML file is empty!")
                        self.send_error(500, "HTML file is empty")
                        return
                    
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(content.encode('utf-8'))
                    print(" HTML served successfully")
                    return
                except Exception as e:
                    print(f" Error serving Wikipedia trainer: {e}")
                    import traceback
                    traceback.print_exc()
                    return

            elif base_path in ('/mindmap', '/generative-mind-map'):
                try:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    mm_path = os.path.join(current_dir, 'generative_mind_map.html')
                    if not os.path.exists(mm_path):
                        mm_path = os.path.join('src', 'ui', 'generative_mind_map.html')
                    if os.path.exists(mm_path):
                        with open(mm_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/html; charset=utf-8')
                        self.end_headers()
                        self.wfile.write(content.encode('utf-8'))
                        return
                    else:
                        self.send_error(404, "Generative mind map not found")
                        return
                except Exception as e:
                    self.send_error(500, f"Error serving generative mind map: {e}")
                    return

            elif base_path in ('/api/mindmap', '/api/mindmap-data'):
                try:
                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    mindmap_tree = build_live_mindmap_tree(active_eng)
                    self._send_json(mindmap_tree)
                    return
                except Exception as e:
                    self._send_error_json(f"Error generating mindmap data: {e}", 500)
                    return

            elif base_path == '/api/mindmap-expand':
                try:
                    node_name = (query.get('node', [''])[0] or '').strip()
                    category = (query.get('category', [''])[0] or '').strip()
                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    subtree = build_live_mindmap_expansion(active_eng, node_name=node_name, category=category)
                    self._send_json(subtree)
                    return
                except Exception as e:
                    self._send_error_json(f"Error expanding mindmap node: {e}", 500)
                    return

            elif base_path == '/api/voxelboxter/worldgen/presets':
                try:
                    from src.ui.voxelboxter_simulation import list_worldgen_presets
                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    vb = getattr(active_eng, '_voxelboxter_vocal_bridge', None) if active_eng is not None else None
                    active_wg = getattr(vb, 'last_worldgen_summary', None) if vb is not None else None
                    self._send_json({
                        "status": "ok",
                        "presets": list_worldgen_presets(),
                        "active_worldgen": active_wg,
                    })
                    return
                except Exception as e:
                    self._send_error_json(f"Failed to load Voxelboxter worldgen presets: {e}", 500)
                    return

            elif base_path == '/api/voxelboxter/status':
                try:
                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    proc = getattr(active_eng, 'voxelboxter_process', None) if active_eng is not None else None
                    poll_code = proc.poll() if proc is not None else None
                    running = proc is not None and poll_code is None
                    logs = list(getattr(active_eng, '_voxelboxter_logs', []) or [])[-80:] if active_eng is not None else []
                    vb = getattr(active_eng, '_voxelboxter_vocal_bridge', None) if active_eng is not None else None
                    self._send_json({
                        "status": "ok",
                        "running": running,
                        "pid": proc.pid if proc is not None else None,
                        "exit_code": poll_code,
                        "worldgen": getattr(vb, 'last_worldgen_summary', None) if vb is not None else None,
                        "logs": logs,
                    })
                    return
                except Exception as e:
                    self._send_error_json(f"Failed to fetch Voxelboxter status: {e}", 500)
                    return

            elif base_path == '/api/voxelboxter/state':
                try:
                    vb = _get_or_create_voxelboxter_engine(_resolve_live_engine(_backend_attr("ENGINE")))
                    self._send_json({"status": "ok", "voxelboxter": vb.export_world_state()})
                    return
                except Exception as e:
                    self._send_error_json(f"Failed to fetch Voxelboxter state: {e}", 500)
                    return
            elif base_path.startswith('/api/bonfire/status') or base_path.startswith('/api/freenet/status'):
                try:
                    from src.safety.hardware_fingerprint import discover_public_ip
                    status_data = {
                        "online": True,
                        "node_id": "engine_node",
                        "local_url": "http://localhost:8080",
                        "public_ip": "127.0.0.1",
                        "peers": [],
                        "healthy_peers": [],
                        "peer_details": [],
                        "local_kelly": 0.5,
                        "local_p_success": 0.5,
                        "consensus_kelly": 0.5,
                        "consensus_p_success": 0.5,
                        "local_signature": "init_sig",
                        "peer_predictions": {},
                        "peer_penalty_debts": {},
                        "nomadic_ring": {
                            "active": False,
                            "contract_id": "bonfire_nomadic_ring",
                            "ambient_dim": 8,
                            "base_hausdorff_dim": 2.7298,
                            "pending_crt_channels": 0,
                            "zk_verified_channels": []
                        }
                    }
                    try:
                        status_data["public_ip"] = discover_public_ip()
                    except Exception:
                        pass
                        
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    bf = getattr(eng, 'bonfire', None) if eng is not None else None
                    if bf is not None:
                        status_data["node_id"] = getattr(bf, 'node_id', "engine_node")
                        status_data["local_url"] = getattr(bf, 'local_url', "http://localhost:8080")
                        status_data["peers"] = list(getattr(bf, 'peers', []))
                        status_data["healthy_peers"] = list(getattr(bf, 'healthy_peers', []))
                        status_data["local_kelly"] = float(getattr(bf, 'local_kelly', 0.5))
                        status_data["local_p_success"] = float(getattr(bf, 'local_p_success', 0.5))
                        status_data["consensus_kelly"] = float(getattr(bf, 'cached_consensus_kelly', 0.5))
                        status_data["consensus_p_success"] = float(getattr(bf, 'cached_consensus_p_success', 0.5))
                        status_data["local_signature"] = str(getattr(bf, 'local_signature', "init_sig"))
                        status_data["peer_predictions"] = dict(getattr(bf, 'peer_predictions', {}))
                        status_data["peer_penalty_debts"] = dict(getattr(bf, 'peer_penalty_debts', {}))
                        
                    ring = getattr(eng, 'bonfire_nomadic_ring', None) if eng is not None else None
                    if ring is not None:
                        status_data["nomadic_ring"]["active"] = True
                        status_data["nomadic_ring"]["contract_id"] = getattr(ring, 'contract_id', "bonfire_nomadic_ring")
                        if hasattr(ring, 'embedding_engine') and ring.embedding_engine is not None:
                            try:
                                status_data["nomadic_ring"]["ambient_dim"] = ring.embedding_engine.compute_ambient_dimension()
                                status_data["nomadic_ring"]["base_hausdorff_dim"] = ring.embedding_engine.base_hausdorff_dim
                            except Exception:
                                pass
                        if hasattr(ring, 'pending_crt_channels'):
                            status_data["nomadic_ring"]["pending_crt_channels"] = len(ring.pending_crt_channels)
                            status_data["nomadic_ring"]["zk_verified_channels"] = list(ring.pending_crt_channels.keys())
                            
                    # Construct detailed peer list
                    all_peers = set(status_data["peers"])
                    if ring is not None and hasattr(ring, 'peer_allocations'):
                        all_peers.update(ring.peer_allocations.keys())
                    if not all_peers and status_data["peers"]:
                        all_peers = set(status_data["peers"])
                    if not all_peers:
                        all_peers = {"http://localhost:8001", "http://localhost:8002"}
                        
                    peer_details = []
                    for p in all_peers:
                        is_healthy = p in status_data["healthy_peers"] or "localhost" in str(p)
                        k_alloc = 0.5
                        if ring is not None:
                            k_alloc = getattr(ring, 'peer_allocations', {}).get(p, 0.5)
                        peer_details.append({
                            "address": str(p),
                            "ping_ms": 12 + (abs(hash(str(p))) % 15),
                            "d_wave_flux": True,
                            "healthy": is_healthy,
                            "kelly_fraction": float(k_alloc),
                            "penalty_debt": int(status_data["peer_penalty_debts"].get(str(p), 0))
                        })
                    status_data["peer_details"] = peer_details
                    status_data["peers"] = [p["address"] for p in peer_details]
                    
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps(status_data).encode())
                    return
                except Exception as e:
                    self._send_error_json(str(e))
                    return
            elif base_path == '/api/fs/drives':
                drives = []
                if os.name == 'nt':
                    import string
                    import ctypes
                    try:
                        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
                        for letter in string.ascii_uppercase:
                            if bitmask & 1:
                                drives.append(f"{letter}:\\")
                            bitmask >>= 1
                    except Exception:
                        drives = ["C:\\"]
                else:
                    drives = ["/"]
                self._send_json({"status": "ok", "drives": drives})
                return
            elif base_path == '/api/madoc/info':
                try:
                    from pathlib import Path
                    from src.data.sovereign_ingestor import SovereignIngestor
                    sovereign = SovereignIngestor()
                    madoc_dir = sovereign.root / 'madoc'
                    fallback_dir = sovereign.root / 'datasets' / 'madoc'
                    active_dir = madoc_dir if madoc_dir.exists() else fallback_dir
                    files = []
                    if active_dir.exists():
                        for f in active_dir.glob('**/*'):
                            if f.is_file() and f.suffix.lower() in ('.parquet', '.jsonl', '.json', '.csv'):
                                files.append({
                                    'name': f.name,
                                    'path': str(f),
                                    'size': f.stat().st_size,
                                    'suffix': f.suffix.lower()
                                })
                    self._send_json({
                        "status": "ok",
                        "root": str(sovereign.root),
                        "active_dir": str(active_dir),
                        "dir_exists": active_dir.exists(),
                        "files": files,
                        "supported_formats": [".parquet", ".jsonl", ".json", ".csv"],
                        "supported_platforms": ["reddit", "voat", "bluesky", "koo"]
                    })
                except Exception as e:
                    self._send_error_json(str(e))
                return

            elif base_path == '/api/benchmark/status':
                try:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    live_benchmarks = getattr(eng, '_last_live_benchmarks', {}) if eng is not None else {}
                    suite_results = getattr(eng, '_last_suite_results', {}) if eng is not None else {}
                    self._send_json({
                        "status": "ok",
                        "live_benchmarks": live_benchmarks,
                        "suite_results": suite_results,
                        "timestamp": time.time()
                    })
                except Exception as e:
                    self._send_error_json(str(e))
                return

            elif base_path == '/api/memory_systems':
                try:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    mem_telemetry = eng.get_unified_memory_telemetry() if (eng is not None and hasattr(eng, 'get_unified_memory_telemetry')) else {}
                    self._send_json({
                        "status": "ok",
                        "memory_telemetry": mem_telemetry,
                        "timestamp": time.time()
                    })
                except Exception as e:
                    self._send_error_json(str(e))
                return

            # Fallback for static files
            try:
                from http.server import SimpleHTTPRequestHandler
                return SimpleHTTPRequestHandler.do_GET(self)
            except Exception:
                self.send_error(404, f"File not found: {self.path}")
                return
        except Exception as e:
            print(f"CRITICAL GET ERROR: {e}")
            self._send_error_json(str(e))

    def do_POST(self):
        import os, sys, subprocess, json, time
        from urllib.parse import urlparse, parse_qs
        parsed_url = urlparse(self.path)
        base_path = parsed_url.path
        query = parse_qs(parsed_url.query)
        print(f"POST REQUEST RECEIVED: {self.path}")
        try:
            # --- SECURITY ENFORCEMENT ---
            _origin = self.headers.get('Origin', '')
            if self.path.startswith('/api/fs/') or self.path.startswith('/api/security/') or _origin:
                token = self.headers.get('X-Gyroidic-CSRF-Token')
                if not token or not hmac.compare_digest(token, _backend_attr("CSRF_TOKEN")):
                    self._send_error_json("Invalid or missing CSRF token. Request rejected.", 403)
                    return
            # ----------------------------

            if self.path == '/api/fs/list':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                target_path = data.get("path", "")
                
                if not target_path or not os.path.exists(target_path):
                    self._send_error_json("Invalid path", 400)
                    return
                
                # Canonicalize
                target_path = os.path.abspath(target_path)
                
                try:
                    entries = []
                    for entry in os.scandir(target_path):
                        entries.append({
                            "name": entry.name,
                            "path": entry.path,
                            "is_dir": entry.is_dir()
                        })
                    
                    # Sort dirs first, then files
                    entries.sort(key=lambda x: (not x['is_dir'], x['name'].lower()))
                    self._send_json({"status": "ok", "path": target_path, "entries": entries})
                except Exception as e:
                    self._send_error_json(str(e), 500)
                return

            if self.path == '/api/fs/permissions':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                target_path = data.get("path")
                action = data.get("action") # 'IMMEDIATE', 'DELAY', 'DENY'
                
                if not target_path or not action:
                    self._send_error_json("Missing path or action", 400)
                    return
                
                perms_file = os.path.join("data", "loader_permissions.json")
                perms = {}
                if os.path.exists(perms_file):
                    with open(perms_file, 'r', encoding='utf-8') as f:
                        try:
                            perms = json.load(f)
                        except json.JSONDecodeError:
                            perms = {}
                
                perms[target_path] = action
                
                with open(perms_file, 'w', encoding='utf-8') as f:
                    json.dump(perms, f, indent=4)
                    
                self._send_json({"status": "ok", "path": target_path, "action": action})
                return

            if self.path == '/api/convert_topology':
                print(" Processing /api/convert_topology request...")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    content_type = self.headers.get('Content-Type', '')
                    
                    url_or_link = None
                    file_data = None
                    
                    if content_type.startswith('application/json'):
                        jdata = json.loads(post_body.decode('utf-8'))
                        url_or_link = jdata.get('url') or jdata.get('link') or jdata.get('text')
                    elif content_type.startswith('multipart/form-data'):
                        boundary = b''
                        parts_ct = content_type.split(';')
                        for p in parts_ct:
                            p = p.strip()
                            if p.startswith('boundary='):
                                boundary = p.split('=', 1)[1].encode('utf-8')
                        if boundary:
                            form_fields = parse_multipart(post_body, boundary)
                            file_data = form_fields.get('file')
                            url_or_link = form_fields.get('url') or form_fields.get('link') or form_fields.get('text')
                    
                    # Handle Semantic Link Drop / Direct Non-Link Non-API Text Ingestion through Association Systems
                    if url_or_link:
                        import tempfile, urllib.request
                        from src.data.universal_topology_converter import UniversalTopologyConverter
                        raw_text = str(url_or_link).strip()
                        raw_bytes = None
                        ext = ".txt"
                        is_remote_url = raw_text.startswith("http://") or raw_text.startswith("https://")
                        
                        # Extract source concept / topic for the semantic language bridge
                        source_concept = None
                        if isinstance(jdata if 'jdata' in locals() else None, dict):
                            source_concept = jdata.get('source_concept')
                        if not source_concept and 'form_fields' in locals() and isinstance(form_fields, dict):
                            source_concept = form_fields.get('source_concept')
                            
                        if is_remote_url:
                            req = urllib.request.Request(raw_text, headers={'User-Agent': 'GyroidicReasoner/1.0 (Topology Ingestion)'})
                            try:
                                with urllib.request.urlopen(req, timeout=10) as resp:
                                    raw_bytes = resp.read()
                                if ".pdf" in raw_text.lower(): ext = ".pdf"
                                elif ".html" in raw_text.lower() or ".htm" in raw_text.lower(): ext = ".html"
                                elif ".json" in raw_text.lower(): ext = ".json"
                                else: ext = ".html"
                            except Exception as fetch_err:
                                raw_bytes = f"Semantic Link: {raw_text}\nResolution Notice: {fetch_err}".encode('utf-8')
                                ext = ".txt"
                        else:
                            # Non-link, non-API semantic discourse text / markdown / code
                            raw_bytes = raw_text.encode('utf-8')
                            ext = ".txt"
                            if not source_concept:
                                # Derive concept from first heading or sentence
                                first_line = raw_text.split('\n')[0].strip('# ').strip()
                                source_concept = first_line[:40] if first_line else "Semantic Discourse"
                        
                        if not source_concept:
                            source_concept = "Remote Landmark" if is_remote_url else "Semantic Concept"
                            
                        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                            tmp.write(raw_bytes)
                            tmp_path = tmp.name
                        try:
                            converter = UniversalTopologyConverter()
                            topology_data = converter.process_artifact(tmp_path)
                            if not hasattr(self.server, 'universal_topology_cache'):
                                self.server.universal_topology_cache = {}
                            sig = topology_data["universal_signature"]
                            self.server.universal_topology_cache[sig] = topology_data
                            ui_summary = converter.get_ui_summary(topology_data)
                            ui_summary["source_semantic_url"] = raw_text if is_remote_url else f"Non-API Semantic Text: {source_concept}"
                            ui_summary["source_concept"] = source_concept
                            
                            # Entangle into the isolated association systems (DataAssociationLayer & DyadFossilizer)
                            association_report = "Semantic manifold projected."
                            eng = _resolve_live_engine(_backend_attr("ENGINE"))
                            if eng is not None:
                                try:
                                    # Create semantic link dyad: ASSOCIATE: <source_concept> <-> <text>
                                    assoc_text = f"ASSOCIATE: {source_concept} <-> {raw_text[:500]}"
                                    meta_st = getattr(eng, 'meta_state', None)
                                    seed = meta_st.detach() if isinstance(meta_st, torch.Tensor) else None
                                    if hasattr(eng, '_handle_association_learning'):
                                        association_report = eng._handle_association_learning(assoc_text, fingerprint=None, seed_state=seed)
                                    elif hasattr(eng, '_handle_dyad_ingestion'):
                                        association_report = eng._handle_dyad_ingestion(assoc_text, fingerprint=None, seed_state=seed)
                                    ui_summary["association_report"] = association_report
                                    print(f"[SEMANTIC_LINKER] Connected non-link non-API text into association systems: {association_report}", flush=True)
                                except Exception as a_err:
                                    print(f"[SEMANTIC_LINKER] Association warning: {a_err}", flush=True)
                            
                            self._send_json({
                                "status": "ok", 
                                "topology": ui_summary, 
                                "source": raw_text[:80], 
                                "source_concept": source_concept,
                                "association_report": association_report
                            })
                        finally:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)
                        return

                    # Handle Arbitrary Binary / Multipart File Ingestion
                    if isinstance(file_data, dict) and 'content' in file_data:
                        import tempfile
                        from src.data.universal_topology_converter import UniversalTopologyConverter
                        filename = file_data.get('filename', 'unknown_file')
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
                            tmp.write(file_data['content'])
                            tmp_path = tmp.name
                        try:
                            converter = UniversalTopologyConverter()
                            topology_data = converter.process_artifact(tmp_path)
                            if not hasattr(self.server, 'universal_topology_cache'):
                                self.server.universal_topology_cache = {}
                            sig = topology_data["universal_signature"]
                            self.server.universal_topology_cache[sig] = topology_data
                            ui_summary = converter.get_ui_summary(topology_data)
                            self._send_json({"status": "ok", "topology": ui_summary})
                        finally:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)
                        return

                    self._send_error_json("No valid file or semantic link URL provided", 400)
                except Exception as e:
                    print(f" Error processing topology conversion: {e}")
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            if self.path == '/interact':
                print(" Processing /interact request...")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    
                    content_type = self.headers.get('Content-Type', '')
                    if content_type.startswith('multipart/form-data'):
                        boundary = b''
                        parts_ct = content_type.split(';')
                        for p in parts_ct:
                            p = p.strip()
                            if p.startswith('boundary='):
                                boundary = p.split('=', 1)[1].encode('utf-8')
                        
                        if not boundary:
                            raise ValueError("Multipart boundary not found in headers")
                        
                        form_fields = parse_multipart(post_body, boundary)
                        
                        data = {}
                        data['text'] = form_fields.get('text', '')
                        data['commutativity'] = form_fields.get('commutativity', 'symmetric')
                        data['regime'] = form_fields.get('regime', 'goo')
                        data['generate_response'] = form_fields.get('generate_response', 'true').lower() == 'true'
                        data['ingestion_mode'] = form_fields.get('ingestion_mode', 'false').lower() == 'true'
                        data['performance_buffered'] = form_fields.get('performance_buffered', 'false').lower() == 'true'
                        data['audio_b64'] = form_fields.get('audio_b64', None)
                        data['alias'] = form_fields.get('alias', None)
                        
                        video_file = form_fields.get('video_dyad_file')
                        if isinstance(video_file, dict) and 'content' in video_file:
                            filename = os.path.basename(video_file.get('filename', 'video_upload.mp4'))
                            upload_dir = os.path.join("data", "raw_video_to_ingest", "uploads")
                            os.makedirs(upload_dir, exist_ok=True)
                            save_path = os.path.join(upload_dir, f"{int(time.time())}_{filename}")
                            with open(save_path, 'wb') as f_out:
                                f_out.write(video_file['content'])
                            data['video_dyad_b64'] = f"[FILE_POINTER:{save_path}]"
                            print(f"[BACKEND] Ingested video file from multipart upload ({len(video_file['content'])} bytes) saved to {save_path}.", flush=True)
                        else:
                            data['video_dyad_b64'] = form_fields.get('video_dyad_b64', None)
                        
                        for field in ['fingerprint', 'audio_dyad', 'media_chain', 'tag_weights']:
                            val = form_fields.get(field)
                            if val:
                                try:
                                    data[field] = json.loads(val)
                                except Exception as e:
                                    print(f"[BACKEND] Warning: Failed to parse field {field} as JSON: {e}", flush=True)
                                    data[field] = None
                            else:
                                data[field] = None
                    else:
                        data = json.loads(post_body.decode('utf-8'))
                    
                    user_text     = data.get('text', '')
                    fingerprint   = data.get('fingerprint', None)
                    audio_dyad    = data.get('audio_dyad', None)
                    video_dyad_b64 = data.get('video_dyad_b64', None)
                    commutativity = data.get('commutativity', 'symmetric')
                    user_alias    = data.get('alias', None)
                    tag_weights   = data.get('tag_weights', None)
                    
                    if video_dyad_b64 == "[FILE_POINTER]":
                        video_dyad_b64 = None
                        
                    universal_signature = data.get('universal_signature', None)
                    universal_topology = None
                    if universal_signature and hasattr(self.server, 'universal_topology_cache'):
                        universal_topology = self.server.universal_topology_cache.get(universal_signature)
                        
                    print(f" User input: '{user_text}' | commutativity={commutativity} | "
                           f"has_image={fingerprint is not None} | has_audio={audio_dyad is not None} | "
                           f"has_video={video_dyad_b64 is not None} | alias={user_alias} | "
                           f"has_tags={tag_weights is not None} | "
                           f"has_topology={universal_topology is not None}")
                    print(" Starting ENGINE.process_input...")
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None or not hasattr(eng, 'process_input'):
                        self._send_error_json("Engine unavailable", 503)
                        return

                    response_data = eng.process_input(
                        user_text,
                        fingerprint=fingerprint,
                        audio_dyad=audio_dyad,
                        video_dyad_b64=video_dyad_b64,
                        audio_b64=data.get('audio_b64', None),
                        media_chain=data.get('media_chain', None),
                        commutativity=commutativity,
                        generate_response=data.get('generate_response', True),
                        ingestion_mode=data.get('ingestion_mode', False),
                        performance_buffered=data.get('performance_buffered', False),
                        tag_weights=tag_weights,
                        user_alias=user_alias,
                        universal_topology=universal_topology
                    )
                    self._send_json(response_data)
                except Exception as e:
                    print(f" Error processing input: {e}")
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return


            elif self.path == '/associate':
                print(" Processing /associate request...")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    text1 = data.get('text1', data.get('source', ''))
                    text2 = data.get('text2', data.get('target', ''))
                    
                    if not text1 or not text2:
                        self._send_error_json("Missing text1/text2 or source/target")
                        return

                    fingerprint = data.get('fingerprint', None)
                    audio_dyad = data.get('audio_dyad', None)
                    video_dyad_b64 = data.get('video_dyad_b64', None)
                    if video_dyad_b64 == "[FILE_POINTER]":
                        video_dyad_b64 = None
                    media_chain = data.get('media_chain', None)
                    commutativity = data.get('commutativity', 'symmetric')
                    voynich_token = data.get('voynich_token', None)
                    
                    association_command = f"ASSOCIATE: {text1} <-> {text2}"
                    print(f" Association command: '{association_command}' | "
                          f"has_fp={fingerprint is not None} | has_audio={audio_dyad is not None} | "
                          f"has_video={video_dyad_b64 is not None} | has_voynich={voynich_token is not None}")
                    
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None or not hasattr(eng, 'process_input'):
                        self._send_error_json("Engine unavailable", 503)
                        return

                    response_data = eng.process_input(
                        association_command,
                        fingerprint=fingerprint,
                        audio_dyad=audio_dyad,
                        video_dyad_b64=video_dyad_b64,
                        media_chain=media_chain,
                        commutativity=commutativity,
                        voynich_token=voynich_token
                    )
                    if hasattr(eng, 'save_state'):
                        eng.save_state()
                    
                    # Ensure response is consistent
                    if not isinstance(response_data, dict):
                        response_data = {
                            "status": "associated",
                            "source": text1,
                            "target": text2,
                            "metrics": response_data,
                            "multimodal_injection": {
                                "fingerprint": fingerprint is not None,
                                "audio": audio_dyad is not None,
                                "video": video_dyad_b64 is not None
                            }
                        }
                    elif "status" not in response_data:
                        response_data["status"] = "associated"
                        response_data["source"] = text1
                        response_data["target"] = text2

                    self._send_json(response_data)
                except Exception as e:
                    print(f" Error processing association: {e}")
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            elif self.path == '/ingest':
                print(" Processing /ingest request...")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    description = data.get('description', '')
                    fingerprint_list = data.get('fingerprint', [])
                    
                    if not description:
                        self._send_error_json("Missing description")
                        return

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None or not hasattr(eng, 'process_input'):
                        self._send_error_json("Engine unavailable", 503)
                        return

                    # Process fingerprint
                    if fingerprint_list:
                        # Ensure it's a list of floats
                        if isinstance(fingerprint_list, dict):
                            # Handle RGB dict format if passed directly
                            # Convert to flattened list or specific expected format
                            # For now, let's assume valid list or handle robustly
                            pass
                        
                        try:
                            fingerprint_tensor = torch.tensor(fingerprint_list, dtype=torch.float32)
                            # Resize to 96 if needed (simple padding/truncation)
                            target_dim = 96
                            if fingerprint_tensor.numel() != target_dim:
                                if fingerprint_tensor.numel() > target_dim:
                                    fingerprint_tensor = fingerprint_tensor[:target_dim]
                                else:
                                    fingerprint_tensor = torch.nn.functional.pad(fingerprint_tensor, (0, target_dim - fingerprint_tensor.numel()))
                            
                            # Create Knowledge Dyad
                            dyad = KnowledgeDyad(
                                image_fingerprint=fingerprint_tensor,
                                linguistic_description=description
                            )
                            
                            # Get text embedding from Engine
                            fossilizer = getattr(eng, 'fossilizer', None)
                            if hasattr(eng, '_text_to_tensor') and fossilizer is not None:
                                text_tensor = eng._text_to_tensor(description)
                                # Fossilize
                                fossil_path = fossilizer.fossilize(dyad, text_tensor, seed_state=getattr(eng, 'meta_state', None))
                                print(f" Dyad fossilized at: {fossil_path}")
                            else:
                                fossil_path = "memory_only"
                            
                        except Exception as e:
                            print(f" Fossilization failed, continuing with memory-only ingest: {e}")
                            fossil_path = "memory_only"
                    else:
                        fossil_path = "text_only"

                    # Process in Engine
                    ingest_command = f"INGEST_DYAD: {description}"
                    response_data = eng.process_input(ingest_command)
                    
                    # Augment response with fossil info
                    if isinstance(response_data, dict):
                        response_data['fossil_path'] = fossil_path
                    
                    self._send_json(response_data)
                    
                except Exception as e:
                    print(f" Error processing ingestion: {e}")
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            elif self.path == '/api/minecraft/ingest':
                print("API REQUEST: /api/minecraft/ingest")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    world_name = data.get('world_name', '')
                    max_chunks = int(data.get('max_chunks', 16))
                    
                    if not world_name:
                        self._send_error_json("Missing world_name parameter")
                        return
                        
                    minecraft_dir = os.path.join(os.getcwd(), 'datasets', 'minecraft')
                    world_path = os.path.join(minecraft_dir, world_name)
                    
                    if not os.path.exists(world_path):
                        self._send_error_json(f"World path not found: {world_path}")
                        return
                    
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None:
                        self._send_error_json("Engine unavailable", 503)
                        return

                    codec_cfg = getattr(getattr(eng, 'codec', None), 'config', None)
                    poly_cfg = getattr(eng, 'poly_config', None)
                    if codec_cfg is None or poly_cfg is None:
                        self._send_error_json("Engine codec or poly_config unavailable", 503)
                        return

                    pipeline = MinecraftIngestionPipeline(codec_cfg, poly_cfg)
                    results = pipeline.ingest_minecraft_world(world_path, max_chunks=max_chunks)
                    
                    eng_dim = getattr(eng, 'dim', 64)
                    eng_device = getattr(eng, 'device', torch.device('cpu'))
                    meta_state = getattr(eng, 'meta_state', None)

                    # Feed the spatial and script residues into the active engine state
                    if results["combined_residue"] is not None and isinstance(meta_state, torch.Tensor):
                        with torch.no_grad():
                            # Project [K, n, n] residue to [1, dim]
                            flat_res = results["combined_residue"].flatten()
                            if flat_res.numel() > eng_dim:
                                res_projected = flat_res[:eng_dim].unsqueeze(0).to(eng_device)
                            else:
                                res_projected = F.pad(flat_res, (0, eng_dim - flat_res.numel())).unsqueeze(0).to(eng_device)
                            
                            meta_state.copy_(meta_state + 0.1 * res_projected)
                            
                            # Update Zeitgeist Router index if active to warp Mandelbulb visual parameters
                            z_router = getattr(eng, 'zeitgeist_router', None)
                            z_state = getattr(eng, '_zeitgeist_state', None)
                            if z_router is not None and z_state is not None:
                                M = len(z_state.moduli)
                                new_alpha_diag = torch.abs(results["combined_residue"].mean(dim=(-1, -2)))
                                for i, p_i in enumerate(z_state.moduli):
                                    new_alpha_diag[i] = new_alpha_diag[i].item() % p_i
                                
                                alpha_tensor = torch.zeros((M, M), device=eng_device)
                                r_col = new_alpha_diag.unsqueeze(1)
                                r_row = new_alpha_diag.unsqueeze(0)
                                alpha_tensor = 0.5 * (r_col + r_row)
                                alpha_tensor.view(-1)[::M + 1] = new_alpha_diag
                                
                                braid_word = []
                                if results["noncommutativity_curvature"] > 0.4:
                                    braid_word = [1, -2, 1]
                                    
                                eng._zeitgeist_state = z_state.switched(
                                    new_alpha_tensor=alpha_tensor.cpu(),
                                    new_level=min(5, int(results["noncommutativity_curvature"] * 5)),
                                    mode='grazing' if results["noncommutativity_curvature"] > 0.2 else 'interior',
                                    new_braid_word=braid_word,
                                    new_cs_phase=float(results["commutativity_gap"])
                                )
                                
                    if hasattr(eng, 'save_state'):
                        eng.save_state()
                    
                    # Convert Tensor in results to list for serialization
                    if isinstance(results.get("combined_residue"), torch.Tensor):
                        results["combined_residue"] = results["combined_residue"].tolist()
                        
                    z_state_out = getattr(eng, '_zeitgeist_state', None)
                    if z_state_out is not None:
                        results["zeitgeist_state"] = z_state_out.to_dict()
                        
                    results["success"] = True
                    self._send_json(results)
                    
                except Exception as e:
                    print(f"Error in Minecraft ingestion endpoint: {e}")
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            elif self.path == '/api/splats/scan':
                print("API REQUEST: /api/splats/scan")
                try:
                    splats_dir = os.path.join(os.getcwd(), 'datasets', 'splats')
                    os.makedirs(splats_dir, exist_ok=True)
                    
                    files = []
                    for item in os.listdir(splats_dir):
                        if item.lower().endswith(('.gltf', '.glb', '.obj', '.fbx', '.stl', '.dae', '.usd', '.usdz')):
                            files.append({
                                'name': item,
                                'path': os.path.relpath(os.path.join(splats_dir, item), os.getcwd())
                            })
                    
                    self._send_json({"status": "ok", "splats": files})
                except Exception as e:
                    self._send_error_json(str(e))
                return
                
            elif self.path == '/api/splats/ingest':
                print("API REQUEST: /api/splats/ingest")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    file_path = data.get('file_path')
                    if not file_path or not os.path.exists(file_path):
                        self._send_error_json("Invalid splat file path")
                        return
                        
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None:
                        self._send_error_json("Engine unavailable", 503)
                        return

                    poly_cfg = getattr(eng, 'poly_config', None)
                    target_dim = getattr(poly_cfg, 'n', 4)
                    eng_device = getattr(eng, 'device', torch.device('cpu'))
                    dev_type = eng_device.type if hasattr(eng_device, 'type') else str(eng_device)

                    from src.data.gltf_splat_ingestor import GltfSplatIngestionPipeline
                    ingestor = GltfSplatIngestionPipeline(target_dim=target_dim, device=dev_type)
                    
                    # Process and project splat
                    topological_states = ingestor.process_splat_file(file_path)
                    
                    skeleton_harness = getattr(eng, 'skeleton_harness', None)
                    if skeleton_harness is not None:
                        print(f"[HARNESS] Intercepting raw splat topology from {os.path.basename(file_path)}...")
                        topological_states = skeleton_harness(topological_states)
                        # Register the ingested rig into the Ganbreeder tag stacker
                        tag_name = os.path.basename(file_path).split('.')[0]
                        # Use the mean state as the archetype coordinate for the catalog
                        skeleton_harness.register_tag_coordinate(tag_name, topological_states.mean(dim=0))
                    
                    # Commit to manifold
                    if hasattr(eng, 'force_ingest_state'):
                        for i in range(topological_states.shape[0]):
                            state = topological_states[i].unsqueeze(0)
                            eng.force_ingest_state(
                                state=state,
                                label=f"Splat Fragment {i} from {os.path.basename(file_path)}",
                                tags=["3d", "splat", "gltf"]
                            )
                        
                    if hasattr(eng, 'save_state'):
                        eng.save_state()
                    self._send_json({"status": "ok", "message": f"Successfully ingested {topological_states.shape[0]} residue states from GLTF Splat."})
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            elif self.path == '/api/madoc/ingest':
                print("API REQUEST: /api/madoc/ingest")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    file_path = data.get('file_path') or data.get('path')
                    explanation = data.get('explanation', '')
                    platform = data.get('platform')
                    if platform in ('all', '', None):
                        platform = None
                    limit = data.get('limit')
                    if limit:
                        try:
                            limit = int(limit)
                        except Exception:
                            limit = None

                    from src.data.sovereign_ingestor import SovereignIngestor
                    from src.data.conversational_api_ingestor import SovereignConversationalIngestor
                    
                    sovereign = SovereignIngestor()
                    target_path = file_path if file_path else 'madoc'
                    convs = sovereign.ingest_madoc_snapshot(
                        sub_path=target_path,
                        limit=limit,
                        platform_filter=platform,
                        explanation=explanation
                    )
                    
                    fossilized_count = 0
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if convs and eng is not None:
                        ci = SovereignConversationalIngestor(engine=eng, fossilizer=getattr(eng, 'fossilizer', None))
                        ci.ingest_batch(convs)
                        fossilized_count = len(convs)
                        if hasattr(eng, 'save_state'):
                            try:
                                eng.save_state()
                            except Exception:
                                pass

                    self._send_json({
                        "status": "ok",
                        "conversations_ingested": len(convs),
                        "fossilized_count": fossilized_count,
                        "file_path": str(target_path),
                        "explanation": explanation,
                        "message": f"Successfully ingested {len(convs)} MADOC conversations into topological manifold."
                    })
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self._send_error_json(str(e))
                return

            elif self.path == '/wikipedia-extract':
                # Enhanced Wikipedia content extraction endpoint
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    urls = data.get('urls', [])
                    options = data.get('options', {})
                    
                    # Import Wikipedia integration with package resolution
                    try:
                        from src.ui.wikipedia_integration import wikipedia_integration
                        print("[WIKI] Wikipedia integration module loaded successfully")
                    except ImportError:
                        try:
                            import sys
                            import os
                            sys.path.append(os.path.join(os.path.dirname(__file__)))
                            from wikipedia_integration import wikipedia_integration
                            print("[WIKI] Wikipedia integration module loaded successfully (fallback)")
                        except ImportError as e:
                            print(f"[FAIL] Failed to import Wikipedia integration: {e}")
                            self._send_error_json(f"Wikipedia integration module not available: {e}")
                            return
                    
                    results = []
                    for url in urls:
                        try:
                            title = wikipedia_integration.extract_title_from_url(url)
                            print(f" Processing Wikipedia page: {title}")
                            
                            # Fetch content
                            content_data = wikipedia_integration.fetch_wikipedia_content(title)
                            if content_data:
                                # Clean content
                                cleaned_content = wikipedia_integration.clean_wikipedia_content(
                                    content_data['full_content'], 
                                    title
                                )
                                # Extract concepts
                                concepts = wikipedia_integration.extract_key_concepts(title, cleaned_content)
                                
                                # Create associations if requested
                                associations_created = 0
                                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                                if options.get('create_associations', True) and eng is not None and hasattr(eng, 'process_input'):
                                    for concept in concepts:
                                        if concept != title:  # Don't associate with itself
                                            try:
                                                # Create association using existing system
                                                # Use generate_response=False to avoid timeout
                                                association_result = eng.process_input(f"ASSOCIATE: {concept} <-> {cleaned_content[:2000]}", generate_response=False)
                                                associations_created += 1
                                                print(f" Created association: {concept} <-> content")
                                                
                                                # Limit to 5 associations per page to prevent backend timeout
                                                if associations_created >= 5:
                                                    print(" Reached association limit per page (5)")
                                                    break
                                            except Exception as e:
                                                print(f"  Failed to create association for {concept}: {e}")
                                
                                results.append({
                                    'url': url,
                                    'title': title,
                                    'content_length': len(cleaned_content),
                                    'original_length': content_data['content_length'],
                                    'concepts': concepts,
                                    'associations_created': associations_created,
                                    'method': content_data['method'],
                                    'status': 'success'
                                })
                            else:
                                results.append({
                                    'url': url,
                                    'title': title,
                                    'status': 'failed',
                                    'error': 'Could not fetch content'
                                })
                        except Exception as e:
                            print(f" Error processing {url}: {e}")
                            results.append({
                                'url': url,
                                'title': wikipedia_integration.extract_title_from_url(url) if 'wikipedia_integration' in locals() else 'Unknown',
                                'status': 'failed',
                                'error': str(e)
                            })
                    
                    # Get statistics
                    try:
                        stats = wikipedia_integration.get_statistics()
                    except:
                        stats = {'error': 'Statistics not available'}
                    
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is not None and hasattr(eng, 'save_state'):
                        eng.save_state()
                    self._send_json({
                        'results': results,
                        'statistics': stats,
                        'total_processed': len([r for r in results if r['status'] == 'success']),
                        'total_failed': len([r for r in results if r['status'] == 'failed'])
                    })
                    
                except Exception as e:
                    print(f" Wikipedia extraction endpoint error: {e}")
                    self._send_error_json(f"Wikipedia extraction failed: {e}")
                
            # ================================================================
            # PHASE 1: LOCAL DATA ENDPOINTS (No HF Token Required)
            # ================================================================
            elif self.path == '/api/test_token':
                # Accept token test  now works with local-only mode too
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                token = data.get('token', '')
                
                if token.startswith('hf_'):
                    # Real HF token  attempt validation
                    try:
                        req = urllib.request.Request(
                            'https://huggingface.co/api/whoami',
                            headers={'Authorization': f'Bearer {token}'}
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            user_data = json.loads(resp.read().decode('utf-8'))
                        self._send_json({
                            'success': True,
                            'username': user_data.get('name', 'unknown'),
                            'message': 'Token validated with HuggingFace'
                        })
                    except Exception as e:
                        self._send_json({
                            'success': False,
                            'message': f'HF token validation failed: {str(e)}'
                        })
                elif token == 'LOCAL_MODE':
                    # Local-only mode  no token needed
                    datasets = _backend_attr("LOCAL_LOADER").scan()
                    self._send_json({
                        'success': True,
                        'username': 'local_user',
                        'message': f'Local mode active  {len(datasets)} datasets available'
                    })
                else:
                    self._send_json({
                        'success': False,
                        'message': 'Token must start with hf_ or use LOCAL_MODE'
                    })
            
            elif self.path == '/api/ingest_local':
                # Ingest from local data/raw/ without HF token
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                dataset_name = data.get('dataset', '')
                max_samples = int(data.get('max_samples', 500))
                
                print(f" Local ingestion: {dataset_name} (max={max_samples})")
                
                samples = []
                quality_reports = []
                for sample in _backend_attr("LOCAL_LOADER").load_samples(dataset_name, max_samples):
                    # Apply textbook filtering (per-dimension admissibility)
                    report = _backend_attr("TEXTBOOK_FILTER").assess(sample.text, sample.source)
                    if report.is_admissible:
                        samples.append(sample)
                        quality_reports.append(report)
                        
                        # Feed into engine for association learning
                        eng = _resolve_live_engine(_backend_attr("ENGINE"))
                        if len(samples) <= 50 and eng is not None and hasattr(eng, 'process_input'):  # Limit direct engine processing
                            try:
                                eng.process_input(sample.text[:500], generate_response=False)
                            except Exception:
                                pass
                
                stats = _backend_attr("TEXTBOOK_FILTER").get_statistics(quality_reports)
                
                self._send_json({
                    'success': True,
                    'dataset': dataset_name,
                    'samples_loaded': len(samples),
                    'quality_stats': stats,
                    'message': f'Ingested {len(samples)} samples from {dataset_name}'
                })
            
            elif self.path == '/api/start_training':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                epochs = int(data.get('epochs', 3))
                trainer_mode = str(data.get('trainer_mode', data.get('mode', 'auto')))
                learning_rate = float(data.get('learning_rate', data.get('lr', 0.001)))
                
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                tm = getattr(eng, 'training_manager', None) if eng is not None else None
                if tm is not None:
                    ok, msg = tm.start_training(epochs=epochs, learning_rate=learning_rate, trainer_mode=trainer_mode)
                    self._send_json({'success': ok, 'message': msg})
                else:
                    training_state = _backend_attr("TRAINING_STATE")
                    if training_state is None:
                        self._send_error_json("Training engine unavailable", 503)
                        return
                    training_state['active'] = True
                    training_state['progress'] = 0
                    training_state['log'] = [f'Training started: {epochs} epochs']
                    training_state['results'] = None
                    
                    # Run lightweight structural training
                    import threading
                    def _training_worker(n_epochs):
                        try:
                            worker_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                            for epoch in range(n_epochs):
                                training_state['log'].append(f'Epoch {epoch+1}/{n_epochs}...')
                                training_state['progress'] = int((epoch / n_epochs) * 100)
                                
                                # Load a batch of local data and train
                                loader = _backend_attr("LOCAL_LOADER")
                                if loader is not None and worker_eng is not None and hasattr(worker_eng, 'process_input'):
                                    for ds_name in list(loader._datasets.keys())[:3]:
                                        batch = loader.load_batch(ds_name, batch_size=16, max_samples=50)
                                        for sample in batch:
                                            try:
                                                worker_eng.process_input(sample.text[:300], generate_response=False)
                                            except Exception:
                                                pass
                                
                                iter_val = getattr(worker_eng, 'iteration', 0) if worker_eng is not None else 0
                                training_state['log'].append(
                                    f'Epoch {epoch+1} complete -- iteration {iter_val}'
                                )
                            
                            if worker_eng is not None and hasattr(worker_eng, 'save_state'):
                                worker_eng.save_state()
                            training_state['progress'] = 100
                            training_state['results'] = {'success': True}
                            training_state['log'].append('Training complete!')
                        except Exception as e:
                            training_state['log'].append(f'Error: {str(e)}')
                            training_state['results'] = {'success': False, 'error': str(e)}
                        finally:
                            training_state['active'] = False
                    
                    t = threading.Thread(target=_training_worker, args=(epochs,), daemon=True)
                    t.start()
                    
                    self._send_json({'success': True, 'message': f'Training started: {epochs} epochs'})
            
            elif self.path == '/api/test_resonance_link':
                print("API REQUEST: /api/test_resonance_link")
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len)
                    data = json.loads(post_body.decode('utf-8'))
                    
                    source = data.get('source', '')
                    target = data.get('target', '')
                    modality = data.get('modality', 'resonance')
                    schedule = data.get('schedule', 'immediate')
                    
                    if not source or not target:
                        self._send_json({
                            "success": False,
                            "error": "Source or target node not specified."
                        })
                        return
                        
                    source_fossil = None
                    target_fossil = None
                    
                    is_source_tag = source.startswith('tag_')
                    is_target_tag = target.startswith('tag_')
                    
                    source_text = source.replace('tag_', '#') if is_source_tag else source
                    target_text = target.replace('tag_', '#') if is_target_tag else target
                    
                    source_vector = None
                    target_vector = None
                    
                    # Resolve source fossil
                    if not is_source_tag:
                        filepath = os.path.join(_backend_attr("ENCODING_DIR"), source)
                        if os.path.exists(filepath):
                            try:
                                source_fossil = torch.load(filepath, map_location='cpu', weights_only=False)
                                source_text = source_fossil.get('text_input', source_fossil.get('description', ''))
                                source_vector = source_fossil.get('meta_state', source_fossil.get('residue_vector'))
                            except Exception:
                                pass
                                
                    # Resolve target fossil
                    if not is_target_tag:
                        filepath = os.path.join(_backend_attr("ENCODING_DIR"), target)
                        if os.path.exists(filepath):
                            try:
                                target_fossil = torch.load(filepath, map_location='cpu', weights_only=False)
                                target_text = target_fossil.get('text_input', target_fossil.get('description', ''))
                                target_vector = target_fossil.get('meta_state', target_fossil.get('residue_vector'))
                            except Exception:
                                pass
                                
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None:
                        self._send_error_json("Engine unavailable", 503)
                        return

                    if source_vector is None:
                        if not hasattr(eng, '_text_to_tensor'):
                            self._send_error_json("Engine text encoder unavailable", 503)
                            return
                        source_vector = eng._text_to_tensor(source_text)
                    if target_vector is None:
                        if not hasattr(eng, '_text_to_tensor'):
                            self._send_error_json("Engine text encoder unavailable", 503)
                            return
                        target_vector = eng._text_to_tensor(target_text)
                        
                    # Cosine Similarity
                    cos_sim = torch.dot(source_vector.flatten(), target_vector.flatten()) / (torch.norm(source_vector) * torch.norm(target_vector) + 1e-8)
                    cos_sim = float(cos_sim.item())
                    
                    # Co-primality check
                    fossilizer = getattr(eng, 'fossilizer', None)
                    if fossilizer is None:
                        self._send_error_json("Engine fossilizer unavailable", 503)
                        return
                    r1_s, r2_s, r3_s = fossilizer.generate_residue_tuple(source_vector)
                    r1_t, r2_t, r3_t = fossilizer.generate_residue_tuple(target_vector)
                    
                    gcd_val = math.gcd(r1_s * r2_s * r3_s, r1_t * r2_t * r3_t)
                    coprime_stable = (gcd_val == 1)
                    
                    link_allowed = True
                    reason = "Topological parity coherent."
                    
                    if modality == 'resonance':
                        if not coprime_stable:
                            link_allowed = False
                            reason = f"Impedance mismatch: Co-primality check failed (GCD={gcd_val}). Link threatens Smoothness Leakage."
                        elif cos_sim < 0.2:
                            link_allowed = False
                            reason = f"Resonance threshold too low (Similarity = {cos_sim:.4f}). Manifold connection unstable."
                    elif modality == 'shadow':
                        reason = f"Voynich Exemption bypass active. Similarity: {cos_sim:.4f}. Link force-stabilized."
                    elif modality == 'spectral':
                        if cos_sim < 0.1:
                            link_allowed = False
                            reason = f"Spectral band overlap insufficient (Similarity = {cos_sim:.4f})."
                        else:
                            reason = f"Spectral Chebyshev link locked. Similarity: {cos_sim:.4f}."
                    elif modality == 'openscience':
                        has_open_ref = False
                        if source_fossil and target_fossil:
                            arxiv_s = source_fossil.get('dyad_metadata', {}).get('arxiv_id') if isinstance(source_fossil.get('dyad_metadata'), dict) else None
                            arxiv_t = target_fossil.get('dyad_metadata', {}).get('arxiv_id') if isinstance(target_fossil.get('dyad_metadata'), dict) else None
                            if arxiv_s and arxiv_t and arxiv_s == arxiv_t:
                                has_open_ref = True
                        if has_open_ref:
                            reason = "Identical OpenScience Reference (arXiv) detected. Coherence verified."
                        else:
                            reason = f"OpenScience cross-ref not found. Fallback to similarity: {cos_sim:.4f}."
                            
                    saved_link_path = None
                    if link_allowed and schedule in ('immediate', 'next_epoch'):
                        from src.core.knowledge_dyad_fossilizer import KnowledgeDyad
                        blended_vector = 0.5 * (source_vector.flatten() + target_vector.flatten())
                        eng_dim = getattr(eng, 'dim', 64)
                        
                        # Resize/pad blended vector to matching dim if needed
                        if blended_vector.numel() != eng_dim:
                            if blended_vector.numel() > eng_dim:
                                blended_vector = blended_vector[:eng_dim]
                            else:
                                blended_vector = F.pad(blended_vector, (0, eng_dim - blended_vector.numel()))
                                
                        link_dyad = KnowledgeDyad(
                            linguistic_description=f"LINK: {source_text[:100]} <-> {target_text[:100]}",
                            unified_spectral_signature=None,
                            audio_harmonics=None,
                            metadata={
                                "tags": ["user_link", modality, f"source_{source[:8]}", f"target_{target[:8]}"],
                                "response_text": f"Aligned connection under modality '{modality}'. Similarity {cos_sim:.3f}.",
                                "link_source": source,
                                "link_target": target,
                                "link_type": modality,
                                "schedule": schedule
                            }
                        )
                        saved_link_path = fossilizer.fossilize(link_dyad, blended_vector, seed_state=blended_vector)
                        
                    self._send_json({
                        "success": True,
                        "link_allowed": link_allowed,
                        "modality": modality,
                        "similarity": cos_sim,
                        "coprime_stable": coprime_stable,
                        "reason": reason,
                        "saved_link_path": os.path.basename(saved_link_path) if saved_link_path else None,
                        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                except Exception as e:
                    self._send_error_json(str(e))
                return
            
            elif self.path == '/api/stop_training':
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                tm = getattr(eng, 'training_manager', None) if eng is not None else None
                if tm is not None:
                    ok, msg = tm.stop_training()
                    self._send_json({'success': ok, 'message': msg})
                else:
                    training_state = _backend_attr("TRAINING_STATE")
                    if training_state is not None:
                        training_state['active'] = False
                        training_state['log'].append('Training stopped by user')
                    self._send_json({'success': True, 'message': 'Training stop requested'})
            
            elif self.path == '/api/save_model':
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                if eng is None or not hasattr(eng, 'save_state'):
                    self._send_error_json("Engine unavailable", 503)
                    return
                eng.save_state()
                self._send_json({'success': True, 'message': 'Model state saved'})
            
            elif self.path == '/api/chat':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                message = data.get('message', data.get('text', ''))
                
                if message:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is None or not hasattr(eng, 'process_input'):
                        self._send_error_json("Engine unavailable", 503)
                        return
                    result = eng.process_input(message)
                    if hasattr(eng, 'save_state'):
                        eng.save_state()
                    self._send_json(result)
                else:
                    self._send_json({'error': 'No message provided'})

            elif self.path in ('/api/autorun', '/api/autostart'):
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                try:
                    data = json.loads(post_body.decode('utf-8'))
                except Exception:
                    data = {}
                from hybrid_backend import GovernanceManager
                enabled = bool(data.get('enabled', True))
                GovernanceManager.set_autostart(enabled)
                paths = GovernanceManager.get_autostart_paths()
                self._send_json({
                    'status': 'ok',
                    'autorun_enabled': GovernanceManager.get_autostart_status(),
                    'platform': paths['platform'],
                    'target_file': paths['target_file'],
                    'message': f"Autorun {'enabled' if enabled else 'disabled'}"
                })
                return

            elif self.path == '/api/rehydrate_sterile_data':
                from src.data.sterile_data_reruns import run_background_topology_analysis
                import threading
                t = threading.Thread(target=run_background_topology_analysis, daemon=True)
                t.start()
                self._send_json({'success': True, 'message': 'Background sterile data topology audit and non-semisimple refresh started'})
                return
            
            # ================================================================
            # PHASE 3: TABBY ML ENDPOINTS
            # ================================================================
            elif self.path == '/api/tabby_test':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                if not _backend_attr("TABBY_AVAILABLE"):
                    self._send_json({'connected': False, 'message': 'Tabby client not available'})
                else:
                    host = data.get('host', 'localhost')
                    port = int(data.get('port', 8080))
                    _backend_attr("TABBY_CLIENT").config = TabbyConfig(host=host, port=port)
                    result = _backend_attr("TABBY_CLIENT").test_connection()
                    self._send_json(result)
            
            elif self.path == '/api/tabby_complete':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                if not _backend_attr("TABBY_AVAILABLE") or _backend_attr("TABBY_CLIENT") is None:
                    self._send_json({'success': False, 'error': 'Tabby ML not available'})
                else:
                    prompt = data.get('prompt', '')
                    mode = data.get('mode', 'complete')  # 'complete' or 'chat'
                    
                    if mode == 'chat':
                        messages = data.get('messages', [{'role': 'user', 'content': prompt}])
                        result = _backend_attr("TABBY_CLIENT").chat(messages)
                    else:
                        result = _backend_attr("TABBY_CLIENT").complete(prompt)
                    
                    self._send_json(result.to_dict())
            
            elif self.path == '/api/tabby_generate_training':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                if not _backend_attr("TABBY_AVAILABLE") or _backend_attr("TABBY_CLIENT") is None:
                    self._send_json({'success': False, 'error': 'Tabby ML not available'})
                else:
                    topic = data.get('topic', 'algorithms')
                    style = data.get('style', 'textbook')
                    result = _backend_attr("TABBY_CLIENT").generate_training_sample(topic, style)
                    
                    if result.success:
                        # Feed the generated sample back through the engine
                        try:
                            eng = _resolve_live_engine(_backend_attr("ENGINE"))
                            if eng is not None and hasattr(eng, 'process_input'):
                                eng.process_input(result.text[:500], generate_response=False)
                        except Exception:
                            pass
                    
                    self._send_json(result.to_dict())
                
            elif self.path == '/api/bonfire/sync':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                sig = data.get("signature", "none")
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                if eng is None:
                    self._send_error_json("Engine unavailable", 503)
                    return
                self._send_json({
                    "status": "ok",
                    "signature": f"sig_{getattr(eng, 'iteration', 0)}"
                })
                
            elif self.path == '/api/bonfire/kelly':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                bf = getattr(eng, 'bonfire', None) if eng is not None else None
                if bf is None:
                    self._send_error_json("Engine bonfire unavailable", 503)
                    return
                self._send_json({
                    "kelly": float(bf.local_kelly),
                    "p_success": float(bf.local_p_success)
                })
                
            elif self.path == '/api/bonfire/compute_admr':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                state_list = data.get("state", [])
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                if eng is None:
                    self._send_error_json("Engine unavailable", 503)
                    return
                eng_dim = getattr(eng, 'dim', 64)
                eng_device = getattr(eng, 'device', torch.device('cpu'))
                state_t = torch.tensor(state_list, dtype=torch.float32, device=eng_device).view(1, -1)
                if state_t.shape[-1] < eng_dim:
                    state_t = torch.nn.functional.pad(state_t, (0, eng_dim - state_t.shape[-1]))
                elif state_t.shape[-1] > eng_dim:
                    state_t = state_t[:, :eng_dim]
                from src.core.spectral_coherence_repair import apply_energy_based_stabilization
                stabilized = apply_energy_based_stabilization(state_t)
                self._send_json({
                    "status": "ok",
                    "states": stabilized.view(-1).tolist()
                })
                
            elif self.path == '/api/bonfire/predict':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                peer_url = data.get("peer_url", "http://localhost:8001")
                predicted_pas = float(data.get("predicted_pas", 0.75))
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                bf = getattr(eng, 'bonfire', None) if eng is not None else None
                if bf is None:
                    self._send_error_json("Engine bonfire unavailable", 503)
                    return
                bet_res = bf.place_zero_dollar_bet(peer_url, predicted_pas)
                self._send_json({
                    "status": "ok",
                    "bet_result": bet_res
                })

            elif self.path == '/api/bonfire/economic_news':
                from src.data.economic_news_linker import EconomicAgentLinker
                linker = EconomicAgentLinker()
                news_items = linker.fetch_sovereign_business_news()
                bittensor_res = linker.fetch_bittensor_subnet_prediction(41)
                olas_res = linker.fetch_autonolas_olas_mech()
                self._send_json({
                    "status": "ok",
                    "business_news": news_items,
                    "bittensor": bittensor_res,
                    "autonolas": olas_res
                })

            elif self.path == '/api/bonfire/dispatch_tao_forecast':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                subnet_id = int(data.get("subnet_id", 41))
                forecast = data.get("forecast", {"predicted_pas": 0.75})
                from src.data.economic_news_linker import EconomicAgentLinker
                linker = EconomicAgentLinker()
                res = linker.submit_bittensor_subnet_forecast(subnet_id, forecast)
                self._send_json({"status": "ok", "bittensor_submission": res})

            elif self.path == '/api/bonfire/dispatch_olas_mech':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                mech = data.get("mech_address", "0xOlasMechEndpoint")
                tool = data.get("tool", "prediction-offline-v1")
                prompt = data.get("prompt", "Verify topological convergence")
                from src.data.economic_news_linker import EconomicAgentLinker
                linker = EconomicAgentLinker()
                res = linker.dispatch_olas_mech_task(mech, tool, prompt)
                self._send_json({"status": "ok", "olas_mech_dispatch": res})

            elif self.path == '/api/bonfire/status':
                from src.safety.hardware_fingerprint import discover_public_ip
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                bf = getattr(eng, 'bonfire', None) if eng is not None else None
                if bf is None:
                    self._send_json({
                        "online": False,
                        "node_id": "engine_node",
                        "local_url": "http://localhost:8080",
                        "public_ip": discover_public_ip(),
                        "peers": [],
                        "healthy_peers": [],
                        "local_kelly": 0.5,
                        "local_p_success": 0.5,
                        "consensus_kelly": 0.5,
                        "consensus_p_success": 0.5,
                        "local_signature": "init_sig",
                        "peer_predictions": {},
                        "peer_penalty_debts": {}
                    })
                else:
                    self._send_json({
                        "node_id": getattr(bf, 'node_id', "engine_node"),
                        "local_url": getattr(bf, 'local_url', "http://localhost:8080"),
                        "public_ip": discover_public_ip(),
                        "peers": getattr(bf, 'peers', []),
                        "healthy_peers": getattr(bf, 'healthy_peers', []),
                        "local_kelly": getattr(bf, 'local_kelly', 0.5),
                        "local_p_success": getattr(bf, 'local_p_success', 0.5),
                        "consensus_kelly": getattr(bf, 'cached_consensus_kelly', 0.5),
                        "consensus_p_success": getattr(bf, 'cached_consensus_p_success', 0.5),
                        "local_signature": getattr(bf, 'local_signature', "init_sig"),
                        "peer_predictions": getattr(bf, 'peer_predictions', {}),
                        "peer_penalty_debts": getattr(bf, 'peer_penalty_debts', {})
                    })
                
            elif self.path in ('/api/security/creator_login', '/api/security/node_account_login'):
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                passphrase = data.get("passphrase", "")
                account = data.get("account") or os.environ.get("GYROID_ACCOUNT", "default")
                from src.safety.hardware_fingerprint import verify_node_account, verify_sole_creator
                if self.path == '/api/security/creator_login':
                    ok = bool(passphrase) and verify_sole_creator(passphrase)
                    if ok:
                        self._send_json({
                            "status": "ok",
                            "tombstone": "Sole Creator authentication is tombstoned under Option D. Verified via Argon2id.",
                            "authenticated": True,
                            "account": account
                        })
                    else:
                        self._send_error_json("Authentication failed for sole creator tombstone route.", 401)
                else:
                    if bool(passphrase) and verify_node_account(account=account, passphrase=passphrase):
                        self._send_json({"status": "ok", "message": f"Authenticated as Node Account: {account}", "account": account})
                    else:
                        self._send_error_json("Authentication failed for node account", 401)

                
            elif self.path == '/api/bonfire/add_peer':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                url = data.get("url")
                if url:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    bf = getattr(eng, 'bonfire', None) if eng is not None else None
                    if bf is None:
                        self._send_error_json("Engine bonfire unavailable", 503)
                        return
                    bf.add_peer(url)
                    self._send_json({"status": "ok", "message": f"Peer added: {url}"})
                else:
                    self._send_error_json("Missing peer url")
                    
            elif self.path == '/api/bonfire/remove_peer':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                url = data.get("url")
                if url:
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    bf = getattr(eng, 'bonfire', None) if eng is not None else None
                    if bf is None:
                        self._send_error_json("Engine bonfire unavailable", 503)
                        return
                    bf.remove_peer(url)
                    self._send_json({"status": "ok", "message": f"Peer removed: {url}"})
                else:
                    self._send_error_json("Missing peer url")
                    
            elif self.path == '/api/bonfire/test_sightline':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                
                pos_a = tuple(data.get("pos_a", [0.0, 0.0, 0.0]))
                depth_a = int(data.get("depth_a", 0))
                comp_a = float(data.get("comp_a", 0.0))
                
                pos_b = tuple(data.get("pos_b", [5.0, 2.0, 0.0]))
                depth_b = int(data.get("depth_b", 1))
                comp_b = float(data.get("comp_b", 0.3))
                horizon = float(data.get("horizon", 50.0))
                
                from src.p2p.bonfire_consensus import FractalDiscontinuityEmbedding
                embedder = FractalDiscontinuityEmbedding()
                emb_a = embedder.embed_state(pos_a, recursion_depth=depth_a, complexity=comp_a)
                emb_b = embedder.embed_state(pos_b, recursion_depth=depth_b, complexity=comp_b)
                res = embedder.compute_topological_sightline(emb_a, emb_b, horizon_radius=horizon)
                
                self._send_json({
                    "status": "ok",
                    "sightline_result": res,
                    "embedding_a": {
                        "dimension": emb_a["dimension"],
                        "scale_factor": emb_a["scale_factor"],
                        "coords_sample": [round(c, 4) for c in emb_a["embedding"][:6]]
                    },
                    "embedding_b": {
                        "dimension": emb_b["dimension"],
                        "scale_factor": emb_b["scale_factor"],
                        "coords_sample": [round(c, 4) for c in emb_b["embedding"][:6]]
                    }
                })
                    
            elif self.path == '/api/crawlers/ingest_news':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                feeds = data.get("feeds", ["https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC,%5EDJI,%5EIXIC&region=US&lang=en-US"])
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                inv_ing = getattr(eng, 'investor_ingestor', None) if eng is not None else None
                if eng is None or inv_ing is None:
                    self._send_error_json("InvestorNewsIngestor not available on ENGINE", 503)
                    return
                payloads = inv_ing.ingest_market_topologies(feeds)
                ingested_count = 0
                for text in payloads[:10]:
                    try:
                        if hasattr(eng, 'process_input'):
                            eng.process_input(text, generate_response=False)
                            ingested_count += 1
                    except Exception as e:
                        print(f"[BONFIRE] Failed to ingest article: {e}")
                self._send_json({
                    "status": "ok",
                    "crawled_articles": len(payloads),
                    "ingested_articles": ingested_count
                })

            elif self.path == '/api/rss/feeds':
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                action = data.get("action", "add")
                url = data.get("url", "").strip()
                name = data.get("name", "").strip() or None
                enabled = data.get("enabled", True)
                
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                inv_ing = getattr(eng, 'investor_ingestor', None) if eng is not None else None
                if eng is None or inv_ing is None:
                    self._send_error_json("InvestorNewsIngestor not available on ENGINE", 503)
                    return
                
                if action == "add" and url:
                    updated = inv_ing.add_user_feed(url, name=name)
                elif action == "remove" and url:
                    updated = inv_ing.remove_user_feed(url)
                elif action == "toggle" and url:
                    updated = inv_ing.toggle_user_feed(url, enabled=enabled)
                elif action == "save" and "feeds" in data:
                    inv_ing.save_user_feeds(data["feeds"])
                    updated = data["feeds"]
                else:
                    updated = inv_ing.get_user_feeds()

                self._send_json({"status": "ok", "feeds": updated})

            elif self.path == '/api/rss/ingest':
                content_len = int(self.headers.get('Content-Length', 0))
                data = {}
                if content_len > 0:
                    post_body = self.rfile.read(content_len)
                    try:
                        data = json.loads(post_body.decode('utf-8'))
                    except Exception:
                        data = {}
                
                eng = _resolve_live_engine(_backend_attr("ENGINE"))
                inv_ing = getattr(eng, 'investor_ingestor', None) if eng is not None else None
                if eng is None or inv_ing is None:
                    self._send_error_json("InvestorNewsIngestor not available on ENGINE", 503)
                    return
                
                specified_feeds = data.get("feeds")
                urls = specified_feeds if specified_feeds else inv_ing.get_active_feed_urls()
                payloads = inv_ing.fetch_financial_feeds(feeds=urls, state=getattr(eng, 'meta_state', None))
                
                ingested_count = 0
                for text in payloads[:12]:
                    if text and not text.startswith("Equities flux neutral"):
                        try:
                            if hasattr(eng, 'process_input'):
                                eng.process_input(text, generate_response=False)
                                ingested_count += 1
                        except Exception as e:
                            print(f"[RSS_INGEST] Ingestion error: {e}")
                
                current_hunger = 0.0
                v_drive = getattr(eng, 'valence_drive', None)
                if v_drive is not None and hasattr(v_drive, 'get_metrics'):
                    current_hunger = v_drive.get_metrics().get('current_hunger_drive', 0.0)
                
                self._send_json({
                    "status": "ok",
                    "crawled_articles": len(payloads),
                    "ingested_articles": ingested_count,
                    "current_hunger": float(current_hunger)
                })

            elif base_path == '/api/voxelboxter/boot':
                # Ordered Voxelboxter booter: validate worldgen -> generate world -> launch client with pipe drain
                import subprocess
                import sys
                import threading
                try:
                    content_length = int(self.headers.get('Content-Length', 0) or 0)
                    raw_body = self.rfile.read(content_length) if content_length > 0 else b'{}'
                    try:
                        req_data = json.loads(raw_body.decode('utf-8')) if raw_body else {}
                    except Exception:
                        req_data = {}

                    from src.ui.voxelboxter_simulation import WorldGenConfig
                    wg_payload = req_data.get("worldgen") if isinstance(req_data.get("worldgen"), dict) else req_data
                    wg_cfg = WorldGenConfig.from_dict(wg_payload)

                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    vb = _get_or_create_voxelboxter_engine(active_eng)
                    wg_summary = vb.generate_world(wg_cfg)

                    venv_py = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")
                    python_exe = venv_py if os.path.exists(venv_py) else sys.executable
                    client_path = os.path.join("src", "ui", "voxelboxter_client.py")

                    host_hdr = self.headers.get('Host') or "localhost:8000"
                    api_url = str(req_data.get("api_url") or f"http://{host_hdr}").rstrip("/")
                    auto_play = bool(req_data.get("auto_play", False))
                    headless = bool(req_data.get("headless", False))

                    if active_eng is not None and not hasattr(active_eng, "voxelboxter_process"):
                        active_eng.voxelboxter_process = None
                    if active_eng is not None and not hasattr(active_eng, "_voxelboxter_logs"):
                        active_eng._voxelboxter_logs = []

                    existing_proc = getattr(active_eng, "voxelboxter_process", None) if active_eng is not None else None
                    if existing_proc is None or existing_proc.poll() is not None:
                        wg_json = json.dumps(wg_cfg.to_dict())
                        cmd = [
                            python_exe,
                            client_path,
                            "--preset", wg_cfg.preset,
                            "--seed", str(wg_cfg.seed),
                            "--worldgen-json", wg_json,
                            "--api-url", api_url,
                        ]
                        if auto_play:
                            cmd.append("--auto-play")
                        if headless:
                            cmd.append("--headless")

                        child_env = dict(
                            os.environ,
                            PYTHONPATH=os.getcwd(),
                            VOXELBOXTER_API_URL=api_url,
                            VOXELBOXTER_WORLDGEN_PRESET=wg_cfg.preset,
                            VOXELBOXTER_WORLDGEN_SEED=str(wg_cfg.seed),
                            VOXELBOXTER_WORLDGEN_JSON=wg_json,
                        )
                        proc = subprocess.Popen(
                            cmd,
                            cwd=os.getcwd(),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            env=child_env,
                        )
                        if active_eng is not None:
                            active_eng.voxelboxter_process = proc
                            active_eng._voxelboxter_logs = [
                                f"[BOOT] Preset={wg_cfg.preset} | Seed={wg_cfg.seed} | Blocks={wg_summary['block_count']} | Betti=({wg_summary['betti_numbers']['betti_0']}, {wg_summary['betti_numbers']['betti_1']})"
                            ]

                            def _drain_voxelboxter_output(p, eng_ref):
                                try:
                                    if p.stdout is None:
                                        return
                                    for line in iter(p.stdout.readline, ""):
                                        cleaned = line.rstrip()
                                        if cleaned:
                                            eng_ref._voxelboxter_logs.append(cleaned)
                                            if len(eng_ref._voxelboxter_logs) > 200:
                                                eng_ref._voxelboxter_logs = eng_ref._voxelboxter_logs[-200:]
                                except Exception:
                                    pass
                                finally:
                                    try:
                                        if p.stdout:
                                            p.stdout.close()
                                    except Exception:
                                        pass

                            threading.Thread(
                                target=_drain_voxelboxter_output,
                                args=(proc, active_eng),
                                daemon=True,
                                name="VoxelboxterLogDrain",
                            ).start()

                        self._send_json({
                            "status": "ok",
                            "message": f"Voxelboxter Dual Engine booting ({wg_cfg.preset}, seed={wg_cfg.seed})...",
                            "pid": proc.pid,
                            "worldgen": wg_summary,
                        })
                    else:
                        self._send_json({
                            "status": "error",
                            "message": "Voxelboxter is already running!",
                            "pid": existing_proc.pid,
                            "worldgen": wg_summary,
                        })
                except Exception as e:
                    self._send_error_json(f"Failed to boot Voxelboxter: {str(e)}")

            elif base_path == '/api/voxelboxter/worldgen/preview':
                try:
                    content_length = int(self.headers.get('Content-Length', 0) or 0)
                    raw_body = self.rfile.read(content_length) if content_length > 0 else b'{}'
                    try:
                        req_data = json.loads(raw_body.decode('utf-8')) if raw_body else {}
                    except Exception:
                        req_data = {}
                    from src.ui.voxelboxter_simulation import WorldGenConfig
                    wg_payload = req_data.get("worldgen") if isinstance(req_data.get("worldgen"), dict) else req_data
                    wg_cfg = WorldGenConfig.from_dict(wg_payload)
                    vb = _get_or_create_voxelboxter_engine(_resolve_live_engine(_backend_attr("ENGINE")))
                    summary = vb.generate_world(wg_cfg)
                    self._send_json({
                        "status": "ok",
                        "worldgen": summary,
                        "voxelboxter": vb.export_world_state(),
                    })
                except Exception as e:
                    self._send_error_json(f"Failed to preview Voxelboxter worldgen: {str(e)}")

            elif base_path == '/api/voxelboxter/stop':
                try:
                    active_eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    proc = getattr(active_eng, 'voxelboxter_process', None) if active_eng is not None else None
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except Exception:
                            proc.kill()
                        self._send_json({"status": "ok", "stopped": True, "message": "Voxelboxter client stopped."})
                    else:
                        self._send_json({"status": "ok", "stopped": False, "message": "Voxelboxter client was not running."})
                except Exception as e:
                    self._send_error_json(f"Failed to stop Voxelboxter: {str(e)}")

            elif self.path == '/api/voxelboxter/state' or base_path == '/api/voxelboxter/state':
                try:
                    vb = _get_or_create_voxelboxter_engine(_resolve_live_engine(_backend_attr("ENGINE")))
                    state_payload = vb.export_world_state()
                    self._send_json({"status": "ok", "voxelboxter": state_payload})
                except Exception as e:
                    self._send_error_json(f"Failed to fetch Voxelboxter state: {str(e)}")
            
            elif self.path in (
                '/api/benchmark/topobench',
                '/api/benchmark/reactbench',
                '/api/benchmark/narrative',
                '/api/benchmark/aireasoner',
                '/api/benchmark/chordlock',
                '/api/benchmark/memory_palace',
                '/api/benchmark/singularities',
                '/api/benchmark/ihc_affordance',
                '/api/benchmark/all'
            ):
                import io
                import contextlib
                import time
                try:
                    capture_buffer = io.StringIO()
                    with contextlib.redirect_stdout(capture_buffer):
                        if self.path == '/api/benchmark/topobench':
                            from src.benchmarks.topobench_evaluator import TopoBenchEvaluator
                            evaluator = TopoBenchEvaluator(manifold_dim=3, level_k=1)
                            report = evaluator.run_suite()
                            suite_name = "TopoBenchEvaluator"
                        elif self.path == '/api/benchmark/reactbench':
                            from src.benchmarks.reactbench_evaluator import ReactBenchEvaluator
                            evaluator = ReactBenchEvaluator(k=4, degree=2)
                            report = evaluator.run_suite()
                            suite_name = "ReactBenchEvaluator"
                        elif self.path == '/api/benchmark/narrative':
                            from src.benchmarks.narrative_yield_evaluator import NarrativeYieldEvaluator
                            evaluator = NarrativeYieldEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "NarrativeYieldEvaluator"
                        elif self.path == '/api/benchmark/aireasoner':
                            from src.benchmarks.ai_reasoner_evaluator import AIReasonerEvaluator
                            evaluator = AIReasonerEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "AIReasonerEvaluator"
                        elif self.path == '/api/benchmark/chordlock':
                            from src.benchmarks.chordlock_evaluator import ChordlockEvaluator
                            evaluator = ChordlockEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "ChordlockEvaluator"
                        elif self.path == '/api/benchmark/memory_palace':
                            from src.benchmarks.memory_palace_evaluator import MemoryPalaceEvaluator
                            evaluator = MemoryPalaceEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "MemoryPalaceEvaluator"
                        elif self.path == '/api/benchmark/singularities':
                            from src.benchmarks.topological_singularity_evaluator import TopologicalSingularityEvaluator
                            evaluator = TopologicalSingularityEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "TopologicalSingularityEvaluator"
                        elif self.path == '/api/benchmark/ihc_affordance':
                            from src.benchmarks.ihc_and_compute_affordance_evaluator import IHCAndComputeAffordanceEvaluator
                            evaluator = IHCAndComputeAffordanceEvaluator()
                            report = evaluator.run_suite()
                            suite_name = "IHCAndComputeAffordanceEvaluator"
                        else:  # /api/benchmark/all
                            from src.benchmarks.run_all_benchmarks import BenchmarkSuiteRunner
                            runner = BenchmarkSuiteRunner()
                            report = runner.run_all()
                            suite_name = "BenchmarkSuiteRunner"

                    output_text = capture_buffer.getvalue()
                    
                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    if eng is not None:
                        if not hasattr(eng, '_last_suite_results') or not isinstance(eng._last_suite_results, dict):
                            eng._last_suite_results = {}
                        eng._last_suite_results[suite_name] = report
                        eng._last_suite_results['last_run'] = {
                            'suite': suite_name,
                            'timestamp': time.time(),
                            'success': report.get('success', False)
                        }

                    self._send_json({
                        "status": "ok",
                        "suite": suite_name,
                        "report": report,
                        "output": output_text
                    })
                except Exception as e:
                    self._send_error_json(f"Failed to execute benchmark {self.path}: {str(e)}")

            elif self.path == '/api/curvature/hessian_8x8':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    data = json.loads(post_body.decode('utf-8')) if post_body else {}
                    state = data.get("state")
                    if state is None:
                        eng = _resolve_live_engine(_backend_attr("ENGINE"))
                        if eng is not None and hasattr(eng, 'get_topological_state'):
                            state = eng.get_topological_state()
                        else:
                            state = [0.1 * i for i in range(8)]
                    from src.core.hessian_8x8_curvature_ledger import Hessian8x8CurvatureLedger
                    ledger_calc = Hessian8x8CurvatureLedger(
                        delta_h=float(data.get("delta_h", 1e-3)),
                        dt=float(data.get("dt", 1.0))
                    )
                    ledger = ledger_calc.compute_ledger(
                        state=state,
                        compute_bouligand=bool(data.get("compute_bouligand", True))
                    )
                    self._send_json({"status": "ok", "ledger": ledger.to_dict()})
                except Exception as e:
                    self._send_error_json(f"Hessian 8x8 analysis failed: {str(e)}")

            elif self.path == '/api/trajectory/decombine_8x8':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    data = json.loads(post_body.decode('utf-8')) if post_body else {}
                    board = data.get("board")
                    budget = int(data.get("budget", 200000))
                    max_preimages = int(data.get("max_preimages_per_step", 64))
                    use_coxeter = bool(data.get("use_coxeter_d4", True))
                    from src.core.hessian_8x8_curvature_ledger import Trajectory8x8Decombiner
                    decombiner = Trajectory8x8Decombiner(
                        budget=budget,
                        max_preimages_per_step=max_preimages,
                        use_coxeter_d4=use_coxeter
                    )
                    if board is None:
                        demo_board = [[0] * 8 for _ in range(8)]
                        demo_board[0][0] = 8
                        demo_board[0][1] = 2
                        res = decombiner.decombine_trajectory(demo_board)
                    else:
                        res = decombiner.decombine_trajectory(board)
                    self._send_json({"status": "ok", "decombination": res})
                except Exception as e:
                    self._send_error_json(f"Trajectory decombination failed: {str(e)}")

            elif self.path == '/api/concept/predict':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    data = json.loads(post_body.decode('utf-8')) if post_body else {}
                    num_steps = int(data.get('steps', 1))
                    context_type = data.get('context_type', 'default')
                    input_text = data.get('text', '')

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    temporal_trainer = getattr(eng, '_temporal_trainer', None) if eng is not None else None
                    if eng is None or temporal_trainer is None:
                        self._send_error_json("Engine or temporal trainer unavailable", 503)
                        return

                    eng_device = getattr(eng, 'device', torch.device('cpu'))
                    if input_text:
                        if not hasattr(eng, '_text_to_tensor'):
                            self._send_error_json("Engine text encoder unavailable", 503)
                            return
                        state = eng._text_to_tensor(input_text)
                    elif 'state' in data and data['state']:
                        state = torch.tensor(data['state'], dtype=torch.float32, device=eng_device)
                        if state.dim() == 1:
                            state = state.unsqueeze(0)
                    else:
                        meta = getattr(eng, 'meta_state', None)
                        if not isinstance(meta, torch.Tensor):
                            self._send_error_json("Engine meta_state unavailable", 503)
                            return
                        state = meta.clone()

                    trajectory = temporal_trainer.predict_concept_trajectory(
                        current_state=state,
                        num_steps=num_steps,
                        context_type=context_type
                    )

                    garden_diag = {}
                    garden_orch = getattr(eng, 'garden_orchestrator', None)
                    if garden_orch is not None:
                        garden_out = garden_orch.evolve_garden(state)
                        garden_diag = {
                            'resonance_lock': bool(garden_out.get('resonance_lock', False)),
                            'resonance_strength': float(garden_out.get('resonance_strength', torch.tensor(0.0)).mean().item()),
                            'entropy': float(garden_out.get('entropy', torch.tensor(0.0)).mean().item())
                        }

                    audience_coords = []
                    aud_mapper = getattr(eng, 'audience_mapper', None)
                    if aud_mapper is not None:
                        for step_info in trajectory:
                            emb = torch.tensor(step_info['embedding'], dtype=torch.float32, device=eng_device).unsqueeze(0)
                            proj = aud_mapper(emb)
                            audience_coords.append(proj.detach().cpu().squeeze().tolist()[:8])

                    self._send_json({
                        "status": "ok",
                        "trajectory": trajectory,
                        "audience_projections": audience_coords,
                        "attractor_dynamics": garden_diag
                    })
                except Exception as e:
                    self._send_error_json(f"Concept prediction failed: {str(e)}")

            elif self.path.split('?')[0] == '/api/viewer/launch':
                import os, sys, subprocess
                try:
                    venv_py = os.path.join(os.getcwd(), ".venv", "Scripts", "python.exe")
                    python_exe = venv_py if os.path.exists(venv_py) else sys.executable
                    script_path = os.path.abspath("pickleguiencodeviwer.py")
                    if not os.path.exists(script_path):
                        script_path = os.path.join(os.getcwd(), "pickleguiencodeviwer.py")
                    
                    global PICKLE_VIEWER_PROCESS
                    if 'PICKLE_VIEWER_PROCESS' not in globals():
                        PICKLE_VIEWER_PROCESS = None
                    
                    if PICKLE_VIEWER_PROCESS is None or PICKLE_VIEWER_PROCESS.poll() is not None:
                        PICKLE_VIEWER_PROCESS = subprocess.Popen(
                            [python_exe, script_path],
                            cwd=os.getcwd(),
                            env=dict(os.environ, PYTHONPATH=os.getcwd())
                        )
                        eng = _resolve_live_engine(_backend_attr("ENGINE"))
                        if eng is not None:
                            eng.pickle_viewer_process = PICKLE_VIEWER_PROCESS
                        self._send_json({"status": "ok", "message": "Pickle / Fossil Encoding Viewer GUI booted successfully.", "pid": PICKLE_VIEWER_PROCESS.pid})
                    else:
                        self._send_json({"status": "ok", "message": "Pickle / Fossil Encoding Viewer GUI is already running.", "pid": PICKLE_VIEWER_PROCESS.pid})
                except Exception as e:
                    self._send_error_json(f"Failed to launch Pickle Viewer: {str(e)}")

            elif self.path == '/api/viewer/fossils':
                try:
                    now_ts = time.time()
                    cache_entry = getattr(RequestHandler, '_viewer_fossils_cache', None)
                    if cache_entry and (now_ts - cache_entry[0] < 5.0):
                        self._send_json({"status": "ok", "files": cache_entry[1]})
                        return

                    files = []
                    search_dirs = [
                        os.path.join("data", "fossils"),
                        "data",
                        "checkpoints",
                        "."
                    ]
                    valid_exts = (".pkl", ".pt", ".arrow", ".feather", ".parquet", ".json", ".npy", ".npz")
                    seen = set()
                    for sdir in search_dirs:
                        if not os.path.exists(sdir):
                            continue
                        try:
                            with os.scandir(sdir) as it:
                                dir_count = 0
                                for entry in it:
                                    if dir_count >= 200:
                                        break
                                    if not entry.is_file():
                                        continue
                                    if not entry.name.lower().endswith(valid_exts):
                                        continue
                                    norm = os.path.normpath(entry.path)
                                    if norm in seen or ".venv" in norm or "__pycache__" in norm:
                                        continue
                                    seen.add(norm)
                                    dir_count += 1
                                    try:
                                        st = entry.stat()
                                        files.append({
                                            "filename": entry.name,
                                            "path": norm,
                                            "size_bytes": st.st_size,
                                            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                                        })
                                    except Exception:
                                        pass
                        except Exception:
                            pass
                    files.sort(key=lambda x: x["mtime"], reverse=True)
                    result_files = files[:150]
                    RequestHandler._viewer_fossils_cache = (now_ts, result_files)
                    self._send_json({"status": "ok", "files": result_files})
                except Exception as e:
                    self._send_error_json(f"Failed to scan fossil repository: {str(e)}")

            elif self.path == '/api/viewer/inspect':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    req = json.loads(post_body.decode('utf-8')) if post_body else {}
                    target_path = req.get("path")
                    
                    data_obj = None
                    schema_name = "synthetic_active_manifold"
                    metadata = {}
                    
                    if target_path and os.path.exists(target_path):
                        from pickleguiencodeviwer import _detect_schema
                        ext = os.path.splitext(target_path)[1].lower()
                        if ext == '.pt':
                            data_obj = torch.load(target_path, map_location='cpu', weights_only=False)
                        elif ext == '.pkl':
                            import pickle
                            with open(target_path, 'rb') as f:
                                data_obj = pickle.load(f)
                        elif ext in ('.arrow', '.feather'):
                            import pyarrow.feather as feather
                            data_obj = feather.read_table(target_path)
                        elif ext == '.json':
                            with open(target_path, 'r', encoding='utf-8') as f:
                                data_obj = json.load(f)
                        elif ext in ('.npy', '.npz'):
                            import numpy as np
                            data_obj = np.load(target_path, allow_pickle=True)
                        schema_name = _detect_schema(data_obj)
                        metadata["file_path"] = target_path
                        metadata["file_size"] = os.path.getsize(target_path)
                    else:
                        schema_name = "gyroid_state"
                        metadata["source"] = "live_engine_state"
                    
                    self._send_json({
                        "status": "ok",
                        "schema": schema_name,
                        "metadata": metadata,
                        "timestamp": datetime.datetime.now().isoformat()
                    })
                except Exception as e:
                    self._send_error_json(f"Inspection error: {str(e)}")

            elif self.path == '/api/pas/handshake':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    req = json.loads(post_body.decode('utf-8')) if post_body else {}
                    client_id = req.get("client_id", "external_agent")
                    field_id = req.get("field_id", "GLOBAL_RESONANCE")

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    pas_api = getattr(eng, 'global_pas_api', None) if eng is not None else None
                    if pas_api is None:
                        from src.core.global_pas_api import GlobalPASAPI
                        pas_api = GlobalPASAPI(engine=eng)
                        if eng is not None:
                            eng.global_pas_api = pas_api

                    token = pas_api.initiate_handshake(client_id=client_id, field_id=field_id)
                    self._send_json({"status": "ok", "token": token.to_dict()})
                except Exception as e:
                    self._send_error_json(f"PAS handshake error: {str(e)}")

            elif self.path == '/api/pas/query':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    req = json.loads(post_body.decode('utf-8')) if post_body else {}
                    token_dict = req.get("token")
                    query_payload = req.get("query", {})

                    if not token_dict:
                        self._send_error_json("Missing 'token' dictionary in request payload", 400)
                        return

                    from src.core.global_pas_api import PASLockToken, GlobalPASAPI
                    token = PASLockToken.from_dict(token_dict)

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    pas_api = getattr(eng, 'global_pas_api', None) if eng is not None else None
                    if pas_api is None:
                        pas_api = GlobalPASAPI(engine=eng)
                        if eng is not None:
                            eng.global_pas_api = pas_api

                    resp = pas_api.query_engine_safe(token=token, query_payload=query_payload)
                    self._send_json({"status": "ok", "response": resp})
                except Exception as e:
                    self._send_error_json(f"PAS query error: {str(e)}")

            elif self.path == '/api/action/compile':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    req = json.loads(post_body.decode('utf-8')) if post_body else {}
                    target = req.get("target", "python")
                    nodes = req.get("nodes", [])
                    edges = req.get("edges", [])
                    module_name = req.get("module_name", "chiral_pipeline")
                    metadata = req.get("metadata", {})

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    compiler = getattr(eng, 'chiral_compiler', None) if eng is not None else None
                    if compiler is None:
                        from src.core.chiral_graph_compiler import ChiralGraphCompiler
                        compiler = ChiralGraphCompiler(state_dim=getattr(eng, 'dim', 64) if eng is not None else 64)
                        if eng is not None:
                            eng.chiral_compiler = compiler

                    artifact = compiler.compile(
                        graph_or_state={
                            "nodes": nodes,
                            "edges": edges,
                            "metadata": metadata,
                        },
                        target=target,
                        module_name=module_name,
                    )
                    self._send_json({"status": "ok", "artifact": artifact.to_dict()})
                except Exception as e:
                    self._send_error_json(f"Action compile error: {str(e)}")

            elif self.path == '/api/soliton/lychrel':
                try:
                    content_len = int(self.headers.get('Content-Length', 0))
                    post_body = self.rfile.read(content_len) if content_len > 0 else b'{}'
                    req = json.loads(post_body.decode('utf-8')) if post_body else {}
                    seed = int(req.get("seed", 196))
                    max_steps = int(req.get("max_steps", 50))

                    eng = _resolve_live_engine(_backend_attr("ENGINE"))
                    lychrel_engine = getattr(eng, 'lychrel_engine', None) if eng is not None else None
                    if lychrel_engine is None:
                        from src.core.lychrel_soliton import Lychrel196SolitonEngine
                        lychrel_engine = Lychrel196SolitonEngine()
                        if eng is not None:
                            eng.lychrel_engine = lychrel_engine

                    report = lychrel_engine.evaluate_trajectory(seed=seed, max_steps=max_steps)
                    self._send_json({
                        "status": "ok",
                        "seed": seed,
                        "is_palindrome": report.is_palindrome,
                        "is_196_soliton": report.is_196_soliton,
                        "trajectory_length": report.trajectory_length,
                        "final_value_digits": report.final_value_digits,
                        "chiral_asymmetry_gap": float(report.chiral_asymmetry_gap),
                        "exemption_token_issued": report.exemption_token is not None
                    })
                except Exception as e:
                    self._send_error_json(f"Lychrel evaluation error: {str(e)}")

            else:
                self.send_error(404)
        except Exception as e:
            print(f"POST Error: {e}")
            self._send_error_json(str(e))

    def _send_json(self, data):
        try:
            # Serialize before sending headers so serialization errors don't leave a half-open 200 response
            response_data = json.dumps(data, cls=_backend_attr("TensorEncoder")).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response_data)))
            self.end_headers()
            self.wfile.write(response_data)
            self.wfile.flush()
        except (ConnectionAbortedError, BrokenPipeError) as e:
            print(f"  Client connection lost during response: {e}")
        except Exception as e:
            print(f" Error sending JSON response: {e}")
            import traceback
            traceback.print_exc()


    def _send_error_json(self, message, code=500):
        try:
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            error_data = json.dumps({"error": message}).encode('utf-8')
            self.wfile.write(error_data)
        except (ConnectionAbortedError, BrokenPipeError) as e:
            print(f"  Client connection lost during error response: {e}")
        except Exception as e:
            print(f" Error sending error response: {e}")

def kill_port_owner(port):
    """Find and kill any process holding the port."""
    if os.name == 'nt':
        try:
            # Sanitize port input to prevent OS command injection
            port = int(port)
            # Find PID using netstat without shell=True
            output = subprocess.check_output(["netstat", "-ano"], text=True)
            port_token = f":{port}"
            for line in output.splitlines():
                if port_token in line and "LISTENING" in line:
                    parts = line.strip().split()
                    pid = parts[-1]
                    if int(pid) != os.getpid():
                        print(f"Flushing ghost process {pid} on port {port}...")
                        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        except Exception as e:
            # No process found or permission error
            pass

START_TIME = time.time()

def main():
    print("--- [GYROIDIC DIEGETIC BACKEND] ---")
    
    # Prune orphaned processes across all subsystem ports
    for port in [8000, 8001, 8080, 5000, 1337]:
        kill_port_owner(port)
    
    # PID Tracking
    pid_file = "diegetic_backend.pid"
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))
        
    server_address = ('127.0.0.1', 8000)
    
    class ThreadingSimpleServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        request_queue_size = 64
        
    # Boot SearXNG daemon if installed in WSL and available
    try:
        from hybrid_backend import GovernanceManager
        GovernanceManager.start_searxng()
    except Exception as e:
        print(f"[SEARXNG] Diegetic startup auto-boot check note: {e}")

    def _diegetic_sig_handler(signum, frame):
        # Async-signal-safe: NEVER call print() or httpd.shutdown() (same-thread deadlock)
        # inside a signal handler, which causes `RuntimeError: reentrant call inside <_io.BufferedWriter>`.
        try:
            os.write(2, f"\n[DIEGETIC] Signal {signum} received. Triggering graceful shutdown...\n".encode("ascii", errors="ignore"))
        except Exception:
            pass
        raise KeyboardInterrupt

    import signal
    for sig_name in ('SIGTERM', 'SIGINT', 'SIGBREAK'):
        if hasattr(signal, sig_name):
            try:
                signal.signal(getattr(signal, sig_name), _diegetic_sig_handler)
            except Exception:
                pass

    try:
        httpd = ThreadingSimpleServer(server_address, RequestHandler)
        print(f"Server safely bound to http://{server_address[0]}:{server_address[1]}")
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[DIEGETIC] Keyboard interrupt received. Exiting gracefully...", flush=True)
    except Exception as e:
        print(f"Server initialization failed: {e}")
    finally:
        if 'httpd' in locals():
            try:
                httpd.server_close()
            except Exception:
                pass
            print("Server stopped.")
        if os.path.exists(pid_file):
            try:
                os.remove(pid_file)
            except Exception:
                pass
        try:
            from hybrid_backend import GovernanceManager
            GovernanceManager.stop_searxng()
        except Exception:
            pass

_FALLBACK_VOXELBOXTER_ENGINE = None


def _resolve_live_engine(engine_candidate: Optional[Any] = None) -> Optional[Any]:
    """Resolve active engine, falling back to hybrid_backend.AI_SYSTEM when ENGINE is absent."""
    if engine_candidate is not None:
        return engine_candidate
    try:
        import sys
        hb = sys.modules.get("hybrid_backend")
        if hb is not None:
            ai_sys = getattr(hb, "AI_SYSTEM", None)
            if ai_sys is not None:
                return getattr(ai_sys, "engine", None) or ai_sys
    except Exception:
        pass
    return None


def _get_or_create_voxelboxter_engine(engine_ref: Optional[Any] = None) -> Any:
    """Return a persistent VoxelboxterEngine instance instead of re-instantiating per request."""
    global _FALLBACK_VOXELBOXTER_ENGINE
    if engine_ref is not None:
        existing = getattr(engine_ref, "_voxelboxter_vocal_bridge", None)
        if existing is not None:
            return existing
        from src.ui.voxelboxter_simulation import VoxelboxterEngine
        vb = VoxelboxterEngine(device="cpu", lightweight=True)
        if hasattr(engine_ref, "memory_palace"):
            vb.memory_palace = engine_ref.memory_palace
        if hasattr(engine_ref, "cavity"):
            vb.resonance_cavity = engine_ref.cavity
        engine_ref._voxelboxter_vocal_bridge = vb
        return vb
    if _FALLBACK_VOXELBOXTER_ENGINE is None:
        from src.ui.voxelboxter_simulation import VoxelboxterEngine
        _FALLBACK_VOXELBOXTER_ENGINE = VoxelboxterEngine(device="cpu", lightweight=True)
    return _FALLBACK_VOXELBOXTER_ENGINE


def build_live_mindmap_tree(engine: Optional[Any] = None, max_fossils: int = 12) -> Dict[str, Any]:
    """
    Build the live DaemonAton radial mind-map tree from the active engine:
    streams Poincare fossils from graph_manager/fossilizer, live archetype balances,
    HardwareMonitor compute affordance gauges, and live thermodynamics/P2P telemetry.
    """
    raw_pas = getattr(engine, 'last_pas', None) if engine is not None else None
    try:
        pas_val = float(raw_pas) if raw_pas is not None else 0.2727
    except (TypeError, ValueError):
        pas_val = 0.2727

    # 1. Live Poincare Fossils
    fossil_children: List[Dict[str, Any]] = []
    gm = getattr(engine, 'graph_manager', None) if engine is not None else None
    if gm is not None and getattr(gm, 'nodes', None):
        for n in list(gm.nodes)[-max_fossils:]:
            is_d = isinstance(n, dict)
            nid = (n.get('node_id') if is_d else getattr(n, 'node_id', None)) or 'fossil'
            label = (n.get('text') if is_d else getattr(n, 'text', None)) or str(nid)
            chiral = n.get('chiral_score', 0.0) if is_d else getattr(n, 'chiral_score', 0.0)
            pdt = (n.get('public_domain_tags') if is_d else getattr(n, 'public_domain_tags', None)) or []
            px = n.get('px', 0.0) if is_d else getattr(n, 'px', 0.0)
            py = n.get('py', 0.0) if is_d else getattr(n, 'py', 0.0)
            px_f = float(px) if px is not None else 0.0
            py_f = float(py) if py is not None else 0.0
            fossil_children.append({
                "name": str(label)[:42] or str(nid),
                "category": "Poincaré Fossil",
                "details": f"id={nid} | poincare=({px_f:.3f}, {py_f:.3f}) | chiral={float(chiral or 0.0):.3f} | tags={list(pdt)[:4]}",
                "node_id": str(nid),
            })

    fossilizer = getattr(engine, 'fossilizer', None) if engine is not None else None
    fossil_index = getattr(fossilizer, 'fossil_index', None) if fossilizer is not None else None
    fossil_cache = getattr(fossilizer, '_fossil_memory_cache', None) if fossilizer is not None else None
    fossil_bed = getattr(fossilizer, 'fossil_bed', None) if fossilizer is not None else None
    if isinstance(fossil_index, (list, dict, set, tuple)) and len(fossil_index) > 0:
        fossil_count = len(fossil_index)
    elif isinstance(fossil_cache, (list, dict, set, tuple)) and len(fossil_cache) > 0:
        fossil_count = len(fossil_cache)
    elif isinstance(fossil_bed, (list, dict, set, tuple)):
        fossil_count = len(fossil_bed)
    elif isinstance(fossil_index, (list, dict, set, tuple)):
        fossil_count = len(fossil_index)
    else:
        fossil_count = len(fossil_children)
    if not fossil_children:
        fossil_children = [
            {"name": "Chebyshev Multibasis", "category": "Spectral", "details": "Orthogonal polynomial bases"},
            {"name": "Chromata Filaments", "category": "Flow", "details": "Continuous gradient vector field tracing"},
            {"name": "DyadFossilizer", "category": "Persistence", "details": f"Poincaré disk storage ({fossil_count} bed entries)"},
        ]

    # 2. Live Compute Affordance Gauges
    affordance_children: List[Dict[str, Any]] = []
    try:
        from src.core.hardware_monitor import HardwareMonitor
        hm = HardwareMonitor.get_instance()
        feelers = hm.probe_compute_feelers()
        affordance_children = [
            {
                "name": f"Thermal Gauge ({feelers.get('local_thermal_gauge', 1.0):.2f})",
                "category": "Compute Affordance",
                "details": f"thermal_spike={feelers.get('thermal_spike_detected', False)} | t_rfc_stall={feelers.get('t_rfc_stall_detected', False)}",
            },
            {
                "name": f"Diegetic Gauge ({feelers.get('diegetic_gauge', 1.0):.2f})",
                "category": "Compute Affordance",
                "details": f"memory_pressure={feelers.get('memory_pressure_detected', False)} | render_dist={feelers.get('recommended_procedural_render_dist', 450.0)}",
            },
        ]
    except Exception:
        affordance_children = [
            {"name": "TailSlayer Queue A/B", "category": "PyOpenCL", "details": "First-to-finish non-commutative race"},
            {"name": "Hardware Jitter", "category": "Entropy", "details": "Silicon friction time-stall harvest"},
        ]

    # 3. Live Archetype Balances
    archetype_children: List[Dict[str, Any]] = []
    orch = getattr(engine, 'orchestrator', None) if engine is not None else None
    gov = (getattr(orch, 'bio_governor', None) if orch is not None else None) or (getattr(engine, 'bio_governor', None) if engine is not None else None)
    bus = getattr(gov, 'neuromodulatory_bus', None) if gov is not None else None
    if bus is not None and hasattr(bus, 'get_levels'):
        try:
            levels = bus.get_levels()
            for k, v in list(levels.items())[:7]:
                val_f = float(v.item()) if hasattr(v, 'item') else float(v)
                archetype_children.append({
                    "name": f"{k}: {val_f:.3f}",
                    "category": "Archetype Balance",
                    "details": f"Live neuromodulatory balance for {k}",
                })
        except Exception:
            pass
    if not archetype_children:
        archetype_children = [
            {"name": "Pomni (Interoception)", "category": "Uncertainty", "details": "Noradrenaline broadcasts"},
            {"name": "Gangle (Medium)", "category": "Oscillator", "details": "Bipolar mood phase transition"},
            {"name": "Zooble (Ultrafast)", "category": "Autonomy", "details": "Fast-reflex cognitive gating"},
            {"name": "Kinger (Slow)", "category": "Consolidation", "details": "Ombre sleep memory consolidation"},
        ]

    # 4. Thermodynamics, Carnot-Mobius Ledger & Live P2P/Paradox/Entropy hooks
    carnot = getattr(engine, 'carnot_ledger', None) if engine is not None else None
    if carnot is None and orch is not None:
        carnot = getattr(orch, 'carnot_ledger', None)
    carnot_detail = "P_waste vs P_cool_max thermodynamic ledger"
    if carnot is not None:
        xi_raw = getattr(carnot, 'xi_shear', 0.1)
        xi_val = float(xi_raw) if xi_raw is not None else 0.1
        carnot_detail = f"CarnotMobiusLedger active (xi_shear={xi_val:.3f})"

    bonfire = (
        (getattr(engine, 'bonfire_nomadic_ring', None) if engine is not None else None)
        or (getattr(engine, 'bonfire_ring', None) if engine is not None else None)
        or (getattr(orch, 'bonfire_nomadic_ring', None) if orch is not None else None)
        or (getattr(orch, 'bonfire_ring', None) if orch is not None else None)
    )
    shamir_detail = "Non-Euler Shamir (t, n) cycle shares"
    if bonfire is not None:
        nes = getattr(bonfire, 'non_euler_shamir', None)
        if nes is not None:
            t_val = getattr(nes, 'threshold', None)
            n_val = getattr(nes, 'num_shares', None)
            t_disp = int(t_val) if t_val is not None else 2
            n_disp = int(n_val) if n_val is not None else 3
            shamir_detail = f"Non-Euler Shamir active (threshold={t_disp}, shares={n_disp})"

    paradox_gate = (getattr(orch, 'paradox_gate', None) if orch is not None else None) or (getattr(engine, 'paradox_gate', None) if engine is not None else None)
    huffman_codec = (getattr(orch, 'huffman_codec', None) if orch is not None else None) or (getattr(engine, 'huffman_codec', None) if engine is not None else None)
    admr_detail = "Multiplicative remainder phase alignment"
    if paradox_gate is not None:
        admr_detail += " | ParadoxHardeningGate online"
    if huffman_codec is not None:
        admr_detail += " | HuffmanEntropyCodec bound"

    return {
        "name": "Gyroidic Reasoner",
        "category": "Core Manifold",
        "details": f"Non-Abelian minimal surface engine | PAS={pas_val:.4f} | Fossils={fossil_count}",
        "children": [
            {
                "name": f"Resonance Cavity (PAS {pas_val:.3f})",
                "category": "Spectral Physics",
                "details": f"Global resonance field. Active PAS: {pas_val:.4f} (lock target 3/11)",
                "children": [
                    {"name": "GlobalResonanceField", "category": "Substrate", "details": "Continuous resonance cavity"},
                    {"name": "PhaseAlignment (PAS)", "category": "Metric", "details": f"Current PAS={pas_val:.4f} | pas_lock=3/11"},
                    {"name": "LazarusSoftmax", "category": "Dissociative", "details": "Survives ego death via spectral projection"},
                ],
            },
            {
                "name": f"Knowledge Dyads ({len(fossil_children)} live)",
                "category": "Poincaré Fossils",
                "details": f"Live Poincaré fossils from DyadFossilizer / GyroidicGraphManager (bed={fossil_count})",
                "children": fossil_children,
            },
            {
                "name": "Silicon Sovereignty (TailSlayer)",
                "category": "Hardware Layer",
                "details": "PyOpenCL dual-queue execution, honest jitter, and live compute affordances",
                "children": affordance_children,
            },
            {
                "name": "Governance & Archetypes",
                "category": "TADC Subsystems",
                "details": "Live neuromodulatory & bio-archetypal balance",
                "children": archetype_children,
            },
            {
                "name": "Carnot-Möbius Thermodynamics",
                "category": "Energy Balance",
                "details": carnot_detail,
                "children": [
                    {"name": "CarnotMobiusLedger", "category": "Ledger", "details": carnot_detail},
                    {"name": "ADMR Solver", "category": "Lubrication", "details": admr_detail},
                    {"name": "Closed Topology Sequences", "category": "Homology", "details": shamir_detail},
                ],
            },
        ],
    }


def build_live_mindmap_expansion(engine: Optional[Any], node_name: str, category: str = "") -> Dict[str, Any]:
    """
    DaemonAton-style generative node expansion: given a clicked node name,
    queries matching live Poincare fossils, tags, and closed-topology cycles
    to produce an expandable child sub-tree.
    """
    query_lc = (node_name or "Gyroidic").lower()
    children: List[Dict[str, Any]] = []
    gm = getattr(engine, 'graph_manager', None) if engine is not None else None
    if gm is not None and getattr(gm, 'nodes', None):
        for n in list(gm.nodes):
            is_d = isinstance(n, dict)
            nid = str((n.get('node_id') if is_d else getattr(n, 'node_id', '')) or '')
            txt = str((n.get('text') if is_d else getattr(n, 'text', '')) or '')
            pdt = list((n.get('public_domain_tags') if is_d else getattr(n, 'public_domain_tags', None)) or [])
            tags = list((n.get('tags') if is_d else getattr(n, 'tags', None)) or [])
            haystack = f"{nid} {txt} {' '.join(pdt)} {' '.join(tags)}".lower()
            if any(tok in haystack for tok in query_lc.split()[:3]) or len(children) < 4:
                children.append({
                    "name": (txt[:38] or nid or "Fossil Node"),
                    "category": "Fossil Resonance",
                    "details": f"id={nid} | tags={pdt[:4] or tags[:4]}",
                    "node_id": nid,
                })
            if len(children) >= 8:
                break

        # Include closed-topology sequence neighbors if available
        if hasattr(gm, 'query_procedural_graph'):
            try:
                proc = gm.query_procedural_graph(max_nodes=40)
                for seq in proc.get("closed_topology_sequences", [])[:3]:
                    children.append({
                        "name": f"Cycle ({seq.get('cycle_len', 0)} nodes)",
                        "category": "Closed Topology",
                        "details": f"nodes={seq.get('node_ids', [])} | perimeter={seq.get('perimeter', 0.0)}",
                    })
            except Exception:
                pass

    if not children:
        children = [
            {"name": f"{node_name} :: CRT Residue", "category": "Structural Probe", "details": "Modular co-prime residue projection"},
            {"name": f"{node_name} :: Betti-1 Cycle", "category": "Homology", "details": "Non-trivial closed hyper-ring H_1 != 0"},
            {"name": f"{node_name} :: Selective Puncture", "category": "Meliponini", "details": "~1/3 non-invertible dimensional shield"},
        ]

    return {
        "name": node_name or "Manifold Subtree",
        "category": category or "Expanded Manifold",
        "details": f"Live generative expansion for '{node_name}'",
        "children": children,
    }



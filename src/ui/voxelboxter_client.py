"""
Voxelboxter Game Client - Dual Creation/Play Engine
Built on PyBevy (Python Real-Time Engine)

This Freenet client enforces Patch Sovereignty. It separates "Creation Mode" 
(additive/subtractive layered B-Splines with Admin roles) from "Play Mode" 
(Survival logic, RigidBody physics, mass calculation). 

Author: William Matthew Bryant
Date: August 2026
"""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import json
import time
import argparse
import logging
import threading
import requests
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

try:
    import pybevy
    from pybevy.prelude import (
        App,
        DefaultPlugins,
        MinimalPlugins,
        WindowPlugin,
        Window,
        Commands,
        Res,
        ResMut,
        Query,
        Transform,
        Vec3,
        Color,
        Startup,
        Update,
        Resource,
        Camera3d,
        PointLight,
        DirectionalLight,
        Assets,
        Mesh,
        Cuboid,
        Sphere,
        Entity,
        Mut,
        With,
        Without,
        StandardMaterial,
        Mesh3d,
        MeshMaterial3d,
        Time,
        KeyCode,
        MouseButton,
        ButtonInput,
        Quat,
        DistanceFog,
        FogFalloff,
        entrypoint,
    )
    from pybevy.camera import ClearColor, VisibilityRange
    from pybevy.image import Image
    from pybevy.input import AccumulatedMouseMotion, AccumulatedMouseScroll
    from pybevy.ui import Node, BackgroundColor, BorderColor, UiRect, Val, PositionType
    from pybevy.window import WindowResolution, CursorOptions, CursorGrabMode
    _pybevy_resource_decorator = getattr(pybevy, "resource", lambda cls: cls)
    _PyBevyResourceBase = Resource
except Exception as _pybevy_err:
    logging.warning("PyBevy is not installed or failed to load (%s). Running in headless simulation fallback mode.", _pybevy_err)
    pybevy = None
    _pybevy_resource_decorator = lambda cls: cls
    _PyBevyResourceBase = object

import torch
from src.core.honest_jitter import harvest_honest_jitter
from src.safety.subversive_oracle import ResonantSVNNOracle
from src.core.orchestrator import UniversalOrchestrator
from src.safety.red_teaming import RedTeamProjection
from src.core.jspace_pca_mapper import JSpacePCAMapper

from src.ui.voxelboxter_simulation import (
    StructuralGraph, RigidBody, AddonRoutine, BSplineCompiledMod, 
    BooleanXORLayer, Role, PermissionsManager, InventoryComponent,
    AirBreathingBattery, VehicleEngine, EnvironmentalAtmosphere,
    WorldGenConfig, WORLDGEN_PRESETS, VoxelboxterEngine
)

try:
    from src.scripting.node_environment import PhysicalNodeEditor
except ImportError:
    PhysicalNodeEditor = None


def resolve_api_url(explicit_url: str = None) -> str:
    """Resolve the active Diegetic/Hybrid backend URL before launching telemetry."""
    if explicit_url:
        return str(explicit_url).rstrip("/")
    env_url = os.environ.get("VOXELBOXTER_API_URL") or os.environ.get("MAIN_BACKEND_URL")
    if env_url:
        return str(env_url).rstrip("/")
    for candidate in ("http://localhost:8000", "http://localhost:1337"):
        try:
            res = requests.get(f"{candidate}/ping", timeout=0.6)
            if res.status_code == 200:
                return candidate
        except Exception:
            continue
    return "http://localhost:8000"


API_URL = os.environ.get("VOXELBOXTER_API_URL") or os.environ.get("MAIN_BACKEND_URL") or "http://localhost:8000"


class BootStage(Enum):
    UNINITIALIZED = "UNINITIALIZED"
    HANDSHAKE = "HANDSHAKE"
    SILICON_READY = "SILICON_READY"
    ENGINE_READY = "ENGINE_READY"
    WORLDGEN_COMPLETE = "WORLDGEN_COMPLETE"
    RUNNING = "RUNNING"


class EngineMode(Enum):
    CREATION = auto()  # Admin/Creative mode: edit addon routines freely
    PLAY = auto()      # Survival/Physics mode: lock routines, apply physics

@_pybevy_resource_decorator
class PatchStateResource(_PyBevyResourceBase):
    """ECS Resource holding the simulation graph, roles, worldgen state, and reasoner telemetry."""
    def __init__(self, api_url: str = None, worldgen_config: dict = None, lightweight: bool = False):
        if _PyBevyResourceBase is not object:
            super().__init__()
        self.graph = StructuralGraph()
        self.routine = AddonRoutine() # The layered blueprint
        self.mesh_dirty = False
        self.lightweight = bool(lightweight)
        self.api_url = (api_url or API_URL).rstrip("/")
        self.boot_stage = BootStage.UNINITIALIZED
        self.boot_report = {}
        self.stop_event = threading.Event()
        self.engine = None
        self.silicon_ready = False
        wg_init = dict(worldgen_config or {})
        wg_init.setdefault("world_radius", 14)
        self.worldgen_config = WorldGenConfig.from_dict(wg_init)
        self.worldgen_summary = None
        
        self.mode = EngineMode.CREATION
        self.permissions = PermissionsManager()
        self.local_inventory = InventoryComponent()
        self.local_peer_id = "ADMIN_OWNER_1337"
        
        # Grant ADMIN on unconfigured local profiles; enforce Argon2id /login when Option-D passphrase hygiene is active
        try:
            from src.safety.hardware_fingerprint import load_or_create_node_salt_envelope
            _salt_env = load_or_create_node_salt_envelope()
            _requires_pass = bool(getattr(_salt_env, "passphrase_auth", None))
        except Exception:
            _requires_pass = False
        self.permissions.roles[self.local_peer_id] = Role.BUILDER if _requires_pass else Role.ADMIN
        self.copyable_text_enabled = True
        self.alien_script_locked = True
        self.admin_password_tooltip = (
            "[JEI INSPECTOR] Admin Password & Node Auth Files:\n"
            "1. src/safety/hardware_fingerprint.py : verify_node_account(), verify_sole_creator(), resolve_node_salt_path()\n"
            "2. data/.node_secret & data/creator_sig.json : 32-byte HMAC cryptographic node salt / keyfile\n"
            "3. .gyroid_config.json & hybrid_backend.py : node_account (GYROID_ACCOUNT) & security_salt_path (GYROID_SALT_PATH)\n"
            "4. src/ui/diegetic_backend.py : /api/security/creator_login & /api/security/node_account_login\n"
            "5. src/ui/voxelboxter_client.py & src/ui/voxelboxter_simulation.py : Role.ADMIN granted via PermissionsManager"
        )
        
        # Reasoner Telemetry
        self.fingerprint_energy = 0.0
        self.last_update = time.time()
        self.lock = threading.RLock()
        
        # Physical Scripting Window
        self.node_editor = None
        
        # S-VNN Chat Monitoring
        self.chat_queue = []
        self.chat_history = []  # For TrustInheritanceTracker / context
        try:
            self.orchestrator = UniversalOrchestrator(dim=32)
        except Exception as e:
            logging.warning(f"Failed to initialize UniversalOrchestrator: {e}")
            self.orchestrator = None
            
        self.svnn_oracle = ResonantSVNNOracle(hidden_dim=32, orchestrator=self.orchestrator)
        self.red_team_proj = RedTeamProjection(hidden_dim=32)
        self.pca_mapper = JSpacePCAMapper(n_components=10)
        
        # Silicon Sovereignty Engine for PyOpenCL Acceleration
        try:
            from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
            self.silicon_sovereignty = SiliconSovereigntyEngine(use_gpu=(not self.lightweight))
            self.silicon_ready = bool(getattr(self.silicon_sovereignty, "ctx", None) is not None)
            logging.info(
                "Silicon Sovereignty Engine (PyOpenCL) initialized for Voxelboxter Client (gpu_ready=%s).",
                self.silicon_ready,
            )
        except Exception as e:
            self.silicon_sovereignty = None
            self.silicon_ready = False
            logging.warning("Silicon Sovereignty Engine unavailable (%s). Running CPU fallback.", e)

        # In-Game Configuration GUI & Advanced Cleanroom Extensions
        from src.environment.cleanroom_advanced_extensions import (
            GliderConfig, OpenGliderKinematics, StratosphericBalloon,
            LargeVeinWorldGenerator, RailNetworkSystem, EntangledBindingSystem,
            AutoPlantManager, BiomeReactor, ClarityFogParameters, AnalogLever,
            SlurpInteraction, MetalAnvil, DespawnCustomizer, LootBagSystem,
            BalancedToolTracker, PortableUtilitiesKit, BlockPeripheralAdapter,
            RemoteCursorItem, AutonomousLuggageStorage, SlimalyzerSensor,
            SonicGlassesSensor, RecursiveSphericalPortal, Hyperdimensional4DEngine
        )
        self.glider_config = GliderConfig()
        self.glider = OpenGliderKinematics(config=self.glider_config)
        self.balloons: list = []
        self.vein_generator = LargeVeinWorldGenerator()
        self.rail_network = RailNetworkSystem()
        self.entangled_system = EntangledBindingSystem()
        self.auto_plant = AutoPlantManager()
        self.biome_reactor = BiomeReactor()
        self.clarity_fog = ClarityFogParameters()
        self.analog_levers: dict = {}
        self.metal_anvils: dict = {}
        self.despawn_manager = DespawnCustomizer()
        self.lootbags = LootBagSystem()
        self.camp_kit = PortableUtilitiesKit()
        self.remote_cursor = RemoteCursorItem()
        self.luggage_companions: dict = {
            "default": (
                self.orchestrator.luggage_storage
                if (self.orchestrator is not None and getattr(self.orchestrator, "luggage_storage", None) is not None)
                else AutonomousLuggageStorage(owner_id="client_luggage")
            )
        }
        self.luggage_storage = self.luggage_companions["default"]
        self.recursive_portal = RecursiveSphericalPortal()
        self.engine_4d = Hyperdimensional4DEngine()

        # Bind Sovereign Memory Systems from UniversalOrchestrator (or standalone cleanroom fallbacks)
        from src.environment.cleanroom_mechanics import (
            ChiselsAndBitsMicroOctree,
            MultiMineMemory,
            PurgatoryBufferMap,
        )
        from src.ui.voxelboxter_simulation import PointerlessOctree
        self.chisels_bits = (
            self.orchestrator.chisels_bits
            if (self.orchestrator is not None and getattr(self.orchestrator, "chisels_bits", None) is not None)
            else ChiselsAndBitsMicroOctree()
        )
        self.multi_mine = (
            self.orchestrator.multi_mine
            if (self.orchestrator is not None and getattr(self.orchestrator, "multi_mine", None) is not None)
            else MultiMineMemory()
        )
        self.purgatory = (
            self.orchestrator.purgatory
            if (self.orchestrator is not None and getattr(self.orchestrator, "purgatory", None) is not None)
            else PurgatoryBufferMap()
        )
        self.terrain_octree = (
            self.orchestrator.terrain_octree
            if (self.orchestrator is not None and getattr(self.orchestrator, "terrain_octree", None) is not None)
            else PointerlessOctree(max_depth=4)
        )
        self.memory_palace = getattr(self.orchestrator, "memory_palace", None)
        self.resonance_cavity = getattr(self.orchestrator, "resonance_cavity", None)
        self.trust_vault = getattr(self.orchestrator, "trust_vault", None)
        self.larynx = getattr(self.orchestrator, "larynx", None)
        self.archetype_governor = getattr(self.orchestrator, "archetypal_governor", None)

    def vocalize_psychotopological_substrate(
        self,
        substrate_state: torch.Tensor = None,
        prompt_text: str = "",
        mode: str = "sing",
        audio_harmonics_k64: torch.Tensor = None,
        max_steps: int = 24,
        pas_h: float = 0.78,
        external_pressure: float = 0.35,
    ) -> dict:
        """
        Delegates psychotopological substrate & archetype singing/talking in the Voxelboxter Client
        to the Unicorn Synthesis pipeline with strict Compute Affordance governance.
        """
        if self.orchestrator is not None and hasattr(
            self.orchestrator, "vocalize_psychotopological_substrate"
        ):
            return self.orchestrator.vocalize_psychotopological_substrate(
                substrate_state=substrate_state,
                prompt_text=prompt_text,
                mode=mode,
                audio_harmonics_k64=audio_harmonics_k64,
                max_steps=max_steps,
                pas_h=pas_h,
                external_pressure=external_pressure,
            )
        from src.ui.voxelboxter_simulation import VoxelboxterEngine

        sim_engine = VoxelboxterEngine(device="cpu")
        return sim_engine.vocalize_psychotopological_substrate(
            substrate_state=substrate_state,
            prompt_text=prompt_text,
            mode=mode,
            audio_harmonics_k64=audio_harmonics_k64,
            max_steps=max_steps,
            pas_h=pas_h,
            external_pressure=external_pressure,
        )

    def boot_sequence(self, worldgen_config: dict = None, probe_backend: bool = True) -> dict:
        """
        Ordered, race-free Voxelboxter booter sequence:
          1. HANDSHAKE: verify backend API reachability (non-blocking short probe).
          2. SILICON_READY: verify PyOpenCL SiliconSovereigntyEngine / CPU fallback.
          3. ENGINE_READY: eagerly initialize VoxelboxterEngine BEFORE ECS/telemetry loops.
          4. WORLDGEN_COMPLETE: run selected WorldGenConfig into StructuralGraph & PointerlessOctree.
          5. RUNNING: unlock telemetry daemon and ECS render/simulation ticks.
        """
        t0 = time.perf_counter()
        self.boot_stage = BootStage.HANDSHAKE
        backend_reachable = False
        if probe_backend:
            for probe_path in ("/api/status", "/ping"):
                try:
                    resp = requests.get(f"{self.api_url}{probe_path}", timeout=1.2)
                    if resp.status_code == 200:
                        backend_reachable = True
                        break
                except Exception:
                    continue

        self.boot_stage = BootStage.SILICON_READY
        from src.core.hardware_monitor import (
            HardwareMonitor,
            enforce_500ms_restless_thermal_guard,
            get_compute_affordance_telemetry,
        )
        from src.safety.hardware_fingerprint import get_stable_hardware_fingerprint
        hm = HardwareMonitor.get_instance()
        hm.get_cpu_gpu_layout(max_age_sec=60.0)
        self.hardware_fingerprint = get_stable_hardware_fingerprint()
        self.silicon_ready = bool(
            self.silicon_sovereignty is not None
            and getattr(self.silicon_sovereignty, "ctx", None) is not None
        )

        self.boot_stage = BootStage.ENGINE_READY
        if self.engine is None:
            self.engine = VoxelboxterEngine(device="cpu", lightweight=self.lightweight)
            if self.silicon_sovereignty is not None and getattr(self.engine, "silicon_sovereignty", None) is None:
                self.engine.silicon_sovereignty = self.silicon_sovereignty

        cfg = WorldGenConfig.from_dict(worldgen_config) if worldgen_config is not None else self.worldgen_config
        self.worldgen_config = cfg
        with self.lock:
            from src.ui.voxelboxter_simulation import ensure_patch_roads_and_clearance
            summary = self.engine.generate_world(cfg)
            self.graph = self.engine.constructs["world_terrain"]
            self.terrain_octree = self.engine.terrain_octree
            # Pregenerate full 5x3x5 horizon (75 cubic chunks, 80m x 48m x 80m around spawn)
            # using PyOpenCL/vectorized generation before handing controls to the player.
            self.graph.blocks.clear()
            preloaded_chunks = set()
            init_coords = [
                (cx_i, cy_i, cz_i)
                for cx_i in (-2, -1, 0, 1, 2)
                for cy_i in (-1, 0, 1)
                for cz_i in (-2, -1, 0, 1, 2)
            ]
            for (cx_i, cy_i, cz_i) in init_coords:
                t_wg = time.perf_counter()
                self.engine.world_generator.generate_cubic_chunk(
                    cx_i, cy_i, cz_i, cfg, self.graph, self.terrain_octree, chunk_size=32
                )
                enforce_500ms_restless_thermal_guard(
                    (time.perf_counter() - t_wg) * 1000.0,
                    silicon_engine=self.silicon_sovereignty,
                )
                preloaded_chunks.add((cx_i, cy_i, cz_i))
            self._generated_cubic_chunks = preloaded_chunks
            self._dirty_cubic_chunks = None
            road_rep = ensure_patch_roads_and_clearance(
                self.graph, self.terrain_octree, r=32, y_half=16, road_y=0, min_clearance=5, pave_blocks=False
            )
            summary["block_count"] = len(self.graph.blocks)
            summary["road_clearance"] = road_rep
            self.worldgen_summary = summary
            self.graph.dirty = False
            self.mesh_dirty = True
            try:
                from src.core.euler_tour_lca import EulerTourSparseTableLCA
                adj = {(0, 0, 0): []}
                for ck_n in preloaded_chunks:
                    if ck_n == (0, 0, 0):
                        continue
                    parent_ck = (
                        ck_n[0] - (1 if ck_n[0] > 0 else (-1 if ck_n[0] < 0 else 0)),
                        ck_n[1] - (1 if ck_n[1] > 0 else (-1 if ck_n[1] < 0 else 0)),
                        ck_n[2] - (1 if ck_n[2] > 0 else (-1 if ck_n[2] < 0 else 0)),
                    )
                    if parent_ck not in preloaded_chunks:
                        parent_ck = (0, 0, 0)
                    adj.setdefault(parent_ck, []).append(ck_n)
                    adj.setdefault(ck_n, [])
                self._chunk_lca = EulerTourSparseTableLCA(adj, root=(0, 0, 0))
            except Exception:
                self._chunk_lca = None

        self.boot_stage = BootStage.WORLDGEN_COMPLETE
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.boot_report = {
            "status": "ok",
            "api_url": self.api_url,
            "backend_reachable": backend_reachable,
            "silicon_ready": self.silicon_ready,
            "hardware_fingerprint": getattr(self, "hardware_fingerprint", ""),
            "compute_affordance": get_compute_affordance_telemetry(),
            "engine_ready": self.engine is not None,
            "pybevy_available": pybevy is not None,
            "worldgen": summary,
            "boot_time_ms": elapsed_ms,
        }
        self.boot_stage = BootStage.RUNNING
        logging.info(
            "[Voxelboxter Boot] Stage=%s | preset=%s seed=%s blocks=%s silicon=%s backend=%s (%.1f ms)",
            self.boot_stage.value,
            cfg.preset,
            cfg.seed,
            summary.get("block_count", 0),
            self.silicon_ready,
            backend_reachable,
            elapsed_ms,
        )
        return self.boot_report

    def update_ingame_options_gui(self, options: dict) -> dict:
        """In-game options config GUI for live tuning of wind, flight, and damage."""
        if "wind_sensitivity" in options:
            self.glider_config.wind_sensitivity = float(options["wind_sensitivity"])
        if "durability_loss_per_km" in options:
            self.glider_config.durability_loss_per_km = float(options["durability_loss_per_km"])
        if "drag_coeff" in options:
            self.glider_config.drag_coeff = float(options["drag_coeff"])
        if "fog_density" in options:
            self.clarity_fog.fog_density = float(options["fog_density"])
        return {
            "wind_sensitivity": self.glider_config.wind_sensitivity,
            "durability_loss_per_km": self.glider_config.durability_loss_per_km,
            "drag_coeff": self.glider_config.drag_coeff,
            "fog_density": self.clarity_fog.fog_density,
            "status": "CONFIG_APPLIED"
        }

def fetch_telemetry_loop(state: PatchStateResource):
    """Background thread to poll the Diegetic/Hybrid Engine for telemetry after boot completes."""
    while not state.stop_event.is_set():
        if state.boot_stage != BootStage.RUNNING:
            state.stop_event.wait(0.2)
            continue
        try:
            status_res = requests.get(f"{state.api_url}/api/status", timeout=2)
            if status_res.status_code == 200:
                s_data = status_res.json()
                with state.lock:
                    if s_data.get("active_fingerprint"):
                        state.fingerprint_energy = s_data["active_fingerprint"].get("chebyshev_degree", 0.0)
                        
                        # In CREATION mode, dynamically add addon layers based on telemetry
                        if state.mode == EngineMode.CREATION and state.fingerprint_energy > 0.5:
                            if len(state.routine.layers) < 5: # Limit layers for prototype
                                x_end = int(state.fingerprint_energy * 10)
                                new_layer = BSplineCompiledMod(f"EnergySweep_{x_end}", latent_dim=3)
                                state.routine.add_layer(new_layer)
                                state.graph.dirty = True # Force rebuild
                                state.mesh_dirty = True
                    else:
                        state.fingerprint_energy *= 0.95 # Decay if absent
                        
            state.last_update = time.time()
        except requests.exceptions.RequestException:
            pass # Engine might be offline
        state.stop_event.wait(1.0)

def switch_game_mode(state: PatchStateResource, target_mode: EngineMode):
    """Handles the transition between Creation and Play."""
    with state.lock:
        role = state.permissions.get_role(state.local_peer_id)
        
        if target_mode == EngineMode.CREATION:
            if role in (Role.ADMIN, Role.BUILDER):
                state.mode = EngineMode.CREATION
                logging.info("[Patch Sovereignty] Switched to CREATION mode. Addon routines unlocked.")
            else:
                logging.warning("[Patch Sovereignty] Access Denied. You do not have BUILDER permissions.")
                
        elif target_mode == EngineMode.PLAY:
            state.mode = EngineMode.PLAY
            logging.info("[Patch Sovereignty] Switched to PLAY mode. Simulating physics.")
            
            # If entering survival without admin rights, hook Chisels & Bits Micro-Octree & Purgatory Buffer
            if role == Role.VISITOR:
                logging.info("[Inventory Hook] Visitor status confirmed. Harvesting Chisels & Bits micro-voxels into local inventory...")
                for coord, block in list(state.graph.blocks.items()):
                    mat_id = getattr(block, "material_id", 1)
                    if hasattr(state, "chisels_bits") and state.chisels_bits is not None:
                        carved = state.chisels_bits.chisel_carve_bit(
                            coord[0], coord[1], coord[2],
                            sx=0, sy=0, sz=0,
                            material_id=mat_id,
                            octree=getattr(state, "terrain_octree", None),
                        )
                        harvest_mat = carved if carved > 0 else mat_id
                    else:
                        harvest_mat = mat_id
                    state.local_inventory.block_masses[harvest_mat] = (
                        state.local_inventory.block_masses.get(harvest_mat, 0) + 1
                    )
                if hasattr(state, "purgatory") and state.purgatory is not None:
                    state.purgatory.suspend_stranded_states(
                        torch.tensor([float(len(state.graph.blocks))], dtype=torch.float32),
                        origin_id=f"visitor_graph_{state.local_peer_id}",
                    )
                state.graph = StructuralGraph() # Clear world representation for visitors temporarily
                state.graph.dirty = True

def setup_scene(commands: 'Commands'):
    """Setup the environment, lighting, and camera using PyBevy 0.3+ prelude primitives."""
    logging.info("Setting up Voxelboxter Dual Engine Scene...")
    
    if pybevy:
        commands.spawn(
            Camera3d(),
            DistanceFog(
                color=Color.srgb(0.16, 0.22, 0.30),
                falloff=FogFalloff.Linear(start=36.0, end=84.0),
            ),
            Transform.from_xyz(-14.0, 1.05, 0.0).looking_at(Vec3(0.0, 0.9, 0.0), Vec3.Y),
        )
        commands.spawn(
            DirectionalLight(illuminance=12000.0, shadow_maps_enabled=False),
            Transform.from_xyz(12.0, 24.0, 14.0).looking_at(Vec3.ZERO, Vec3.Y),
        )
        commands.spawn(
            PointLight(color=Color.WHITE, intensity=400000.0),
            Transform.from_xyz(-10.0, 20.0, 10.0),
        )

def toggle_physical_node_editor(state: 'PatchStateResource', force_open: bool = False) -> bool:
    """
    Toggle (or force-open) the native DearPyGui Physical Scripting Console
    (`src/scripting/node_environment.py`) via Ctrl+Shift+B or `/addon node`.
    """
    if PhysicalNodeEditor is None:
        logging.warning("[Physical Scripting] PhysicalNodeEditor (src/scripting/node_environment.py) unavailable.")
        return False
    with state.lock:
        if state.node_editor is None:
            state.node_editor = PhysicalNodeEditor(patch_state=state)
        fpos = getattr(state, "_fps_pos", [-14.0, 1.05, 0.0])
        fyaw = float(getattr(state, "_fps_yaw", -1.5707963))
        import math as _m
        ax = int(round((fpos[0] - _m.sin(fyaw) * 4.5) / 0.5))
        ay = int(round((fpos[1] + 1.0) / 0.5))
        az = int(round((fpos[2] - _m.cos(fyaw) * 4.5) / 0.5))
        if not state.node_editor.running:
            state._script_anchor_cell = (ax, ay, az)
        if force_open:
            if not state.node_editor.running:
                state.node_editor.start()
            return True
        is_open = bool(state.node_editor.toggle())
        logging.info(
            "[Physical Scripting] DearPyGui Console %s (Ctrl+Shift+B).",
            "OPENED" if is_open else "CLOSED",
        )
        return is_open


def _apply_scripted_routine_overlay(state: 'PatchStateResource') -> None:
    """
    Non-destructively overlay `state.routine` layers onto `state.graph.blocks`
    near `_script_anchor_cell`, preserving procedural Gyroid worldgen terrain.
    """
    from src.ui.voxelboxter_simulation import Block
    prev_cells = set(getattr(state, "_scripted_addon_cells", set()) or set())
    touched_chunks = set()
    cbk = getattr(state, "_chunk_block_keys", None)

    for old_c in prev_cells:
        if old_c in state.graph.blocks:
            state.graph.remove_block(old_c)
            ck = (old_c[0] // 32, old_c[1] // 32, old_c[2] // 32)
            touched_chunks.add(ck)
            if cbk is not None and ck in cbk:
                try:
                    cbk[ck].remove(old_c)
                except ValueError:
                    pass

    new_scripted = set()
    if state.routine.layers:
        ax, ay, az = getattr(state, "_script_anchor_cell", (-20, 4, 0))
        addon_graph = state.routine.generate_graph()
        for local_c, blk in addon_graph.blocks.items():
            wc = (int(local_c[0]) + ax, int(local_c[1]) + ay, int(local_c[2]) + az)
            if wc not in state.graph.blocks:
                placed = Block(
                    local_cell=wc,
                    rotation=getattr(blk, "rotation", (0, 0, 0, 1)),
                    material_id=getattr(blk, "material_id", 20),
                    health=float(getattr(blk, "health", 100.0)),
                    parent_id="node_scripted_mod",
                    tags=["scripted_addon", "dearpygui_node"],
                    public_domain_tags=["voxelboxter", "physical_scripting"],
                )
                state.graph.add_block(placed)
                new_scripted.add(wc)
                ck = (wc[0] // 32, wc[1] // 32, wc[2] // 32)
                touched_chunks.add(ck)
                if cbk is not None:
                    cbk.setdefault(ck, []).append(wc)

    state._scripted_addon_cells = new_scripted
    if touched_chunks:
        pb_map = getattr(state, "_prebuilt_chunk_meshes", None)
        if pb_map is not None:
            for ck in touched_chunks:
                pb_map.pop(ck, None)
        if getattr(state, "_pybevy_meshes_spawned", False):
            dirty_set = getattr(state, "_dirty_cubic_chunks", None)
            if dirty_set is None:
                dirty_set = set()
            dirty_set.update(touched_chunks)
            state._dirty_cubic_chunks = dirty_set
        state.mesh_dirty = True


def simulate_engine(state: 'ResMut[PatchStateResource]', commands: 'Commands'):
    """
    ECS System: Processes the Dual Engine logic.
    Uses separate graph.dirty and mesh_dirty flags so rebuilding the graph
    does not clobber downstream mesh regeneration in render_dirty_chunks.
    """
    with state.lock:
        if state.mode == EngineMode.CREATION:
            # Overlay addon layer stack non-destructively onto worldgen terrain
            if state.graph.dirty:
                if state.routine.layers or getattr(state, "_scripted_addon_cells", None):
                    logging.info(f"[Creation Mode] Applying {len(state.routine.layers)} scripted addon layers...")
                    _apply_scripted_routine_overlay(state)
                state.graph.dirty = False
                state.mesh_dirty = True
                
        elif state.mode == EngineMode.PLAY:
            # Tick VoxelboxterEngine (vehicles, ABEB, FaunaISN, Pirangi flora)
            play_tick = int(getattr(state, "_play_tick_counter", 0)) + 1
            state._play_tick_counter = play_tick
            if state.engine is not None and play_tick % 10 == 0:
                try:
                    state.engine.tick(0.016)
                except Exception:
                    pass
                # Grow Pirangi Cashew Tree periodically into the live voxel graph
                if not hasattr(state, "_pirangi_tree"):
                    try:
                        from src.ui.voxelboxter_simulation import PirangiCashewTree
                        state._pirangi_tree = PirangiCashewTree(root_cell=(0, 0, 3), ground_z=0)
                    except Exception:
                        state._pirangi_tree = None
                tree = getattr(state, "_pirangi_tree", None)
                if tree is not None and play_tick % 60 == 0 and len(tree.graph.blocks) < 120:
                    try:
                        from src.ui.voxelboxter_simulation import ensure_patch_roads_and_clearance
                        before_n = len(tree.graph.blocks)
                        tree.grow_tick(terrain_octree=state.engine.terrain_octree, max_new_blocks_per_tick=4)
                        if len(tree.graph.blocks) > before_n:
                            for (px_f, py_f, pz_f), pblk in tree.graph.blocks.items():
                                cell = (int(px_f), int(pz_f) + 2, int(py_f))
                                if cell not in state.graph.blocks:
                                    state.graph.blocks[cell] = pblk
                                    cbk = getattr(state, "_chunk_block_keys", None)
                                    if cbk is not None:
                                        cbk.setdefault((cell[0] // 32, cell[1] // 32, cell[2] // 32), []).append(cell)
                            dirty_set = getattr(state, "_dirty_cubic_chunks", None)
                            if dirty_set is None:
                                dirty_set = set()
                            dirty_set.add((0, 0, 0))
                            state._dirty_cubic_chunks = dirty_set
                            state.mesh_dirty = True
                    except Exception:
                        pass
            if state.graph.dirty:
                if any(getattr(l, "name", "").startswith("NodeCompiledMod_") for l in state.routine.layers) or getattr(state, "_scripted_addon_cells", None):
                    _apply_scripted_routine_overlay(state)
                if len(state.graph.blocks) <= 8000:
                    islands = state.graph.find_disconnected_components()
                    if len(islands) > 1:
                        logging.warning(f"[Play Mode] Construct fractured into {len(islands)} pieces! Spawning debris RigidBodies.")
                        if state.engine is not None and hasattr(state.engine, "rigid_bodies"):
                            from src.ui.voxelboxter_simulation import RigidBody
                            for idx_i, isl in enumerate(islands[1:6]):
                                if len(isl) <= 64:
                                    c_cell = next(iter(isl))
                                    state.engine.rigid_bodies[f"debris_{play_tick}_{idx_i}"] = RigidBody(
                                        entity_id=f"debris_{play_tick}_{idx_i}",
                                        mass=float(len(isl)),
                                        position=(float(c_cell[0]) * 0.5, float(c_cell[1]) * 0.5, float(c_cell[2]) * 0.5),
                                        linear_velocity=(0.0, -0.5, 0.0),
                                    )
                state.graph.dirty = False
                state.mesh_dirty = True

def _build_live_fractal_meta_state(state: 'PatchStateResource') -> 'torch.Tensor':
    """Build a non-zero B-spline + FBM fractal_meta_state for TailSlayer Parseval mass budget."""
    import math
    import numpy as np
    phase = 0.25 + 0.1 * float(len(getattr(state.graph, "blocks", {})) % 64)
    x_probe = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32) + 0.1 * math.sin(phase)
    silicon = getattr(state.engine, "silicon_sovereignty", None) if state.engine is not None else None
    if silicon is not None and hasattr(silicon, "evaluate_bspline_basis"):
        basis = silicon.evaluate_bspline_basis(x_probe, spline_order=3, grid_size=5)
        meta = basis[:, :4].contiguous()
    else:
        meta = torch.stack([torch.sin(x_probe), torch.cos(x_probe), x_probe, x_probe.pow(2)], dim=-1)
    if silicon is not None and hasattr(silicon, "apply_erosion_fbm"):
        pgrad = np.full(meta.numel(), 0.35 + 0.25 * math.sin(phase), dtype=np.float32)
        eroded = silicon.apply_erosion_fbm(meta.reshape(-1).numpy(), pgrad, octaves=3, intensity=0.12)
        meta = torch.from_numpy(eroded.reshape(meta.shape)).float()
    if state.engine is not None and getattr(state.engine, "resonance_cavity", None) is not None:
        try:
            with torch.no_grad():
                cav_mem = getattr(state.engine.resonance_cavity, "memory_traces", None)
                if isinstance(cav_mem, torch.Tensor) and cav_mem.numel() >= 4:
                    meta = meta + 0.05 * cav_mem.reshape(-1)[: meta.numel()].reshape(meta.shape).to(meta.dtype)
        except Exception:
            pass
    return meta


def render_dirty_chunks(state: 'ResMut[PatchStateResource]'):
    """
    ECS System: Detects dirty mesh regions in the StructuralGraph and 
    regenerates PyBevy meshes using PyOpenCL zero-copy when available.
    """
    with state.lock:
        from src.core.hardware_monitor import (
            HardwareMonitor,
            enforce_500ms_restless_thermal_guard,
            has_compute_affordance,
            ComputeAffordanceType,
        )
        hm = HardwareMonitor.get_instance()
        if hm.thermal_runaway or not has_compute_affordance(ComputeAffordanceType.SILICON):
            return
        now_t = time.time()
        should_deform = (not getattr(state, "_tailslayer_boot_done", False)) or (
            state.graph.dirty and (now_t - float(getattr(state, "_last_tailslayer_t", 0.0))) >= 4.0
        )
        if should_deform:
            state._tailslayer_boot_done = True
            state._last_tailslayer_t = now_t
            if state.engine is None:
                state.engine = VoxelboxterEngine(device="cpu", lightweight=state.lightweight)
            
            # Fetch the fractal meta state from the orchestrator if available
            fractal_state = None
            if hasattr(state, 'orchestrator') and state.orchestrator:
                fractal_state = state.orchestrator.get_fractal_meta_state()
            if fractal_state is None or float((fractal_state ** 2).sum().item()) <= 1e-6:
                fractal_state = _build_live_fractal_meta_state(state)
                
            logging.debug("[PyOpenCL] Pushing dirty voxel chunk to Silicon Sovereignty Engine.")
            
            # Call the PyOpenCL TailSlayer Wasserstein Collapse natively under 500ms thermal guard
            t_cl = time.perf_counter()
            state.engine._deform_terrain_mesh_pybevy(fractal_meta_state=fractal_state)
            try:
                if not hasattr(state, "_hessian_ledger"):
                    from src.core.hessian_8x8_curvature_ledger import Hessian8x8CurvatureLedger
                    state._hessian_ledger = Hessian8x8CurvatureLedger()
                flat_meta = fractal_state.reshape(-1)
                h_res = state._hessian_ledger.compute_boundary_curvature_ledger(flat_meta[:16])
                admr_norm = 0.0
                if hasattr(state.engine, "physics") and hasattr(state.engine.physics, "admr"):
                    with torch.no_grad():
                        admr_dim = getattr(state.engine.physics.admr, "state_dim", 16)
                        s_probe = flat_meta[:admr_dim].unsqueeze(0)
                        if s_probe.shape[-1] < admr_dim:
                            s_probe = torch.nn.functional.pad(s_probe, (0, admr_dim - s_probe.shape[-1]))
                        admr_out = state.engine.physics.admr(s_probe)
                        admr_norm = float(admr_out.norm().item()) if isinstance(admr_out, torch.Tensor) else 0.0

                # JEPA transition energy via ResonanceLarynx
                jepa_energy = 0.0
                if getattr(state.engine, "larynx", None) is not None and hasattr(state.engine.larynx, "compute_jepa_transition_energy"):
                    with torch.no_grad():
                        l_dim = getattr(state.engine.larynx, "hidden_dim", 32)
                        cur_j = flat_meta[:l_dim].unsqueeze(0)
                        if cur_j.shape[-1] < l_dim:
                            cur_j = torch.nn.functional.pad(cur_j, (0, l_dim - cur_j.shape[-1]))
                        prev_j = getattr(state, "_prev_jepa_state", cur_j)
                        jepa_t = state.engine.larynx.compute_jepa_transition_energy(prev_j, cur_j)
                        jepa_energy = float(jepa_t.item()) if isinstance(jepa_t, torch.Tensor) else float(jepa_t)
                        state._prev_jepa_state = cur_j.detach()

                # 4D 600-cell polytope quantization via Polychoron600Quantizer
                poly600_norm = 0.0
                try:
                    if not hasattr(state, "_polychoron_600"):
                        from src.core.polychoron_quantization import Polychoron600Quantizer
                        state._polychoron_600 = Polychoron600Quantizer()
                    with torch.no_grad():
                        q600_in = flat_meta[:4].unsqueeze(0)
                        if q600_in.shape[-1] < 4:
                            q600_in = torch.nn.functional.pad(q600_in, (0, 4 - q600_in.shape[-1]))
                        q600_out = state._polychoron_600(q600_in)
                        q600_t = q600_out[0] if isinstance(q600_out, tuple) else q600_out
                        poly600_norm = float(q600_t.norm().item()) if isinstance(q600_t, torch.Tensor) else 0.0
                except Exception:
                    pass

                # Collatz carry-cascade & Baker Diophantine near-miss audit
                collatz_near_miss = False
                try:
                    if not hasattr(state, "_mod_virt"):
                        from src.core.modular_virtualization import ModularVirtualizationLayer
                        state._mod_virt = ModularVirtualizationLayer(dim=16)
                    c_in = flat_meta[:16]
                    if c_in.numel() < 16:
                        c_in = torch.nn.functional.pad(c_in, (0, 16 - c_in.numel()))
                    c_audit = state._mod_virt.audit_collatz_carry_and_diophantine_near_miss(c_in)
                    collatz_near_miss = bool(c_audit.get("diophantine_near_miss", False))
                except Exception:
                    pass

                # Kinger Ombre Effect (50-slot FIFO consolidation & admin lucidity)
                kinger_lucid = False
                try:
                    bio_gov = getattr(state.engine, "bio_governor", None)
                    kinger = getattr(bio_gov, "kinger", None) if bio_gov is not None else None
                    if kinger is not None:
                        if not hasattr(state, "_neuromod_bus"):
                            from src.core.neuromodulatory_bus import NeuromodulatoryBus
                            state._neuromod_bus = NeuromodulatoryBus()
                        from src.core.hardware_monitor import ComputeAffordanceType
                        k_dim = getattr(kinger, "state_dim", 32)
                        k_in = flat_meta[:k_dim].unsqueeze(0)
                        if k_in.shape[-1] < k_dim:
                            k_in = torch.nn.functional.pad(k_in, (0, k_dim - k_in.shape[-1]))
                        with torch.no_grad():
                            _, kinger_lucid = kinger(
                                k_in,
                                state._neuromod_bus,
                                environmental_rendering_pressure=max(0.0, 1.0 - float(hm.thermal_margin)),
                                thermal_affordance=hm.get_typed_affordance(ComputeAffordanceType.THERMAL),
                            )
                except Exception:
                    pass

                state._ai_manifold_telemetry = {
                    "regime": str(getattr(h_res, "regime", "minimal_surface")),
                    "trace": float(getattr(h_res, "trace", 0.0)),
                    "morse_index": int(getattr(h_res, "morse_index", 0)),
                    "admr_norm": round(admr_norm, 4),
                    "jepa_energy": round(jepa_energy, 4),
                    "poly600_norm": round(poly600_norm, 4),
                    "collatz_near_miss": collatz_near_miss,
                    "kinger_lucid": bool(kinger_lucid),
                    "lca_depth_nodes": len(getattr(getattr(state, "_chunk_lca", None), "node_depth", {})),
                }
            except Exception:
                pass
            enforce_500ms_restless_thermal_guard(
                (time.perf_counter() - t_cl) * 1000.0,
                silicon_engine=getattr(state.engine, "silicon_sovereignty", None),
            )
            
            state.graph.dirty = False
            if not pybevy:
                state.mesh_dirty = False


def _make_procedural_voxel_png(mat_id: int, size: int = 64, texture_dsp=None, fossil_phase: float = 0.0) -> bytes:
    """Generate a crisp procedural 64x64 PNG texture modulated by TextureDSPEngine & ResonanceCavity fossil phase."""
    import numpy as np
    import cv2

    palettes = {
        1: ((98, 114, 126), (72, 86, 98)),     # Gyroid basalt / slate
        2: ((74, 128, 92), (52, 96, 68)),      # Pirangi moss / lichen
        3: ((162, 134, 98), (124, 100, 72)),   # Weathered sandstone / roadbed
        4: ((86, 142, 68), (58, 102, 46)),     # Bio-canopy olive
        11: ((196, 158, 72), (146, 114, 48)),  # Mineral / soliton vein
    }
    c0, c1 = palettes.get(int(mat_id), palettes[1])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)
    # Gyroidal / crystalline micro-pattern + fossil phase + TextureDSPEngine spectral + cyclotomic taper
    wave = 0.5 + 0.5 * np.sin(u * np.pi * 6.0 + 0.7 * np.cos(v * np.pi * 6.0) + float(mat_id) + float(fossil_phase))
    if texture_dsp is not None:
        try:
            with torch.no_grad():
                if hasattr(texture_dsp, "apply_cyclotomic_taper_window"):
                    w_t = torch.from_numpy(wave).unsqueeze(0).unsqueeze(0).float()
                    tapered, _ = texture_dsp.apply_cyclotomic_taper_window(w_t, window_type="cyclotomic", prime_p=17)
                    wave = np.clip(0.80 * wave + 0.20 * tapered.squeeze().cpu().numpy(), 0.0, 1.0)
        except Exception:
            pass
    grain = (((xx.astype(np.int32) * 73856093) ^ (yy.astype(np.int32) * 19349663) ^ (int(mat_id) * 83492791)) & 15) / 15.0
    blend = np.clip(0.65 * wave + 0.35 * grain, 0.0, 1.0)[..., None]
    rgb = np.array(c0, dtype=np.float32) * (1.0 - blend) + np.array(c1, dtype=np.float32) * blend
    if texture_dsp is not None:
        try:
            with torch.no_grad():
                if hasattr(texture_dsp, "apply_spectral_filter"):
                    rgb_chw = torch.from_numpy(rgb / 255.0).permute(2, 0, 1).unsqueeze(0).float()
                    spec_chw = texture_dsp.apply_spectral_filter(rgb_chw, cutoff_freq=0.65, window_type="hann")
                    spec_hwc = spec_chw.squeeze(0).permute(1, 2, 0).cpu().numpy()
                    rgb = np.clip(0.70 * rgb + 0.30 * np.clip(spec_hwc * 255.0, 0.0, 255.0), 0.0, 255.0)
                if hasattr(texture_dsp, "apply_conjugate_color_filter"):
                    rgb_t = torch.from_numpy(rgb / 255.0).unsqueeze(0).float()
                    cc_t = texture_dsp.apply_conjugate_color_filter(rgb_t, kappa=0.06)
                    rgb = np.clip(cc_t.squeeze(0).cpu().numpy() * 255.0, 0.0, 255.0)
        except Exception:
            pass
    border = (xx < 1) | (xx >= size - 1) | (yy < 1) | (yy >= size - 1)
    rgb[border] *= 0.86
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(rgb[..., 2], 0, 255).astype(np.uint8)  # B
    rgba[..., 1] = np.clip(rgb[..., 1], 0, 255).astype(np.uint8)  # G
    rgba[..., 2] = np.clip(rgb[..., 0], 0, 255).astype(np.uint8)  # R
    rgba[..., 3] = 255
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("Failed to encode procedural voxel texture")
    return buf.tobytes()


def _find_ricci_attractor_targets(
    occupied: set,
    blocks_dict: dict,
    bounds: tuple = (-12, 12, -8, 12, -12, 12),
) -> list:
    """
    Identifies grounded surface cells (unoccupied with solid block directly below)
    ranked by discrete Willmore/Ricci curvature tension (H^2 - K) and fracture/vein
    salience, replacing arbitrary/N-pattern waypoints with topological attractors.
    """
    import math
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    scored = []
    for (bx, by, bz), blk in blocks_dict.items():
        stand = (bx, by + 1, bz)
        if not (xmin <= bx <= xmax and ymin <= stand[1] <= ymax and zmin <= bz <= zmax):
            continue
        if stand in occupied:
            continue
        n_solid = sum(
            1 for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
            if (bx + dx, by + dy, bz + dz) in occupied
        )
        willmore_score = abs(3.0 - float(n_solid)) + 0.5 * abs(math.sin(bx * 0.42) * math.cos(bz * 0.42))
        mat = int(getattr(blk, "material_id", 1))
        if mat in (3, 11):
            willmore_score += 2.5
        scored.append((willmore_score, stand))

    if not scored:
        return [(0, 2, 0)]
    scored.sort(key=lambda item: -item[0])

    # Expand walkable connected component from highest-scoring grounded cell
    # so all selected Ricci attractors are mutually reachable without wall-clipping.
    from collections import deque
    seed = scored[0][1]
    reachable = {seed}
    q = deque([seed])
    horiz = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while q and len(reachable) < 400:
        cx, cy, cz = q.popleft()
        for dx, dz in horiz:
            nx, nz = cx + dx, cz + dz
            if not (xmin <= nx <= xmax and zmin <= nz <= zmax):
                continue
            for dy in (0, -1, 1):
                ny = cy + dy
                if not (ymin <= ny <= ymax):
                    continue
                nxt = (nx, ny, nz)
                if nxt not in reachable and nxt not in occupied and (nx, ny - 1, nz) in occupied:
                    reachable.add(nxt)
                    q.append(nxt)

    chosen = []
    for _, pt in scored:
        if pt in reachable and all(abs(pt[0] - c[0]) + abs(pt[1] - c[1]) + abs(pt[2] - c[2]) >= 4 for c in chosen):
            chosen.append(pt)
            if len(chosen) >= 5:
                break
    return chosen or [seed]


def _compute_grounded_ricci_path(
    occupied: set,
    start: tuple,
    goal: tuple,
    bounds: tuple = (-12, 12, -8, 12, -12, 12),
) -> list:
    """
    Gravity-grounded 3D A* pathfinder: every cell MUST be unoccupied AND
    supported by a solid block directly beneath (x, y-1, z), with step height <= 1.
    Never teleports through solid walls.
    """
    import heapq
    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    def _ground_snap(pt: tuple) -> tuple:
        x, y, z = max(xmin, min(xmax, pt[0])), pt[1], max(zmin, min(zmax, pt[2]))
        for yy in range(ymax, ymin - 1, -1):
            if (x, yy, z) not in occupied and (x, yy - 1, z) in occupied:
                return (x, yy, z)
        for r in range(1, 10):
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
    pq = [(0.0, s_cell)]
    came_from = {s_cell: None}
    g_score = {s_cell: 0.0}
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

    dense = []
    for i in range(len(cells) - 1):
        p0, p1 = cells[i], cells[i + 1]
        for s in range(6):
            u = s / 6.0
            dense.append((
                p0[0] * (1.0 - u) + p1[0] * u,
                p0[1] * (1.0 - u) + p1[1] * u,
                p0[2] * (1.0 - u) + p1[2] * u,
            ))
    dense.append((float(cells[-1][0]), float(cells[-1][1]), float(cells[-1][2])))
    return dense


def _build_binary_greedy_cubic_chunk_meshes(
    blocks_dict: dict,
    occupied: set,
    chunk_size: int = 32,
    voxel_scale: float = 0.5,
    only_chunks: set = None,
    ao_chunks: set = None,
) -> list:
    """
    Partition voxels into 32x32x32 Cubic Chunks (16m x 16m x 16m at voxel_scale=0.5)
    ordered by Morton Z-order + CRT modular residue, perform vectorized 64-bit
    bitwise face culling on a 34x34x34 padded bitmask, and greedily merge
    exposed faces per material into gapless chunk VBOs.
    """
    import numpy as np
    from src.ui.voxelboxter_simulation import morton_encode

    cs = int(chunk_size)  # 32 (fits in uint64 bits 0..33 with 1-voxel padding)
    vs = float(voxel_scale)
    chunks = {}
    for (bx, by, bz), blk in blocks_dict.items():
        cx = bx // cs
        cy = by // cs
        cz = bz // cs
        ck = (cx, cy, cz)
        if only_chunks is not None and ck not in only_chunks:
            continue
        chunks.setdefault(ck, []).append((bx - cx * cs, by - cy * cs, bz - cz * cs, int(getattr(blk, "material_id", 1))))

    ordered_keys = sorted(
        chunks.keys(),
        key=lambda k: morton_encode(max(0, k[0] + 16), max(0, k[1] + 16), max(0, k[2] + 16)),
    )

    face_specs = [
        (1, 1, (0.0, 1.0, 0.0)),    # +Y
        (1, -1, (0.0, -1.0, 0.0)),  # -Y
        (0, 1, (1.0, 0.0, 0.0)),    # +X
        (0, -1, (-1.0, 0.0, 0.0)),  # -X
        (2, 1, (0.0, 0.0, 1.0)),    # +Z
        (2, -1, (0.0, 0.0, -1.0)),  # -Z
    ]

    def _ao_corner(nx: int, ny: int, nz: int, u_step: tuple, v_step: tuple) -> float:
        s1 = 1 if (nx + u_step[0], ny + u_step[1], nz + u_step[2]) in occupied else 0
        s2 = 1 if (nx + v_step[0], ny + v_step[1], nz + v_step[2]) in occupied else 0
        c = 1 if (nx + u_step[0] + v_step[0], ny + u_step[1] + v_step[1], nz + u_step[2] + v_step[2]) in occupied else 0
        occ_cnt = 3 if (s1 and s2) else (s1 + s2 + c)
        return (1.0, 0.86, 0.72, 0.58)[occ_cnt]

    results = []
    u64_one = np.uint64(1)
    for ckey in ordered_keys:
        cx, cy, cz = ckey
        ox, oy, oz = cx * cs, cy * cs, cz * cs
        # Sparse bit-population: set interior bits directly from chunks[ckey] + 6 boundary shells
        occ_u64 = np.zeros((cs + 2, cs + 2), dtype=np.uint64)
        local_mats = {}
        for lx, ly, lz, mid in chunks[ckey]:
            local_mats[(lx, ly, lz)] = mid
            occ_u64[ly + 1, lz + 1] |= (u64_one << np.uint64(lx + 1))

        # Populate only the 1-voxel neighbor border faces from adjacent chunks
        for py in range(cs):
            gy = oy + py
            for pz in range(cs):
                gz = oz + pz
                if (ox - 1, gy, gz) in occupied:
                    occ_u64[py + 1, pz + 1] |= u64_one
                if (ox + cs, gy, gz) in occupied:
                    occ_u64[py + 1, pz + 1] |= (u64_one << np.uint64(cs + 1))
        for px in range(cs):
            gx = ox + px
            bit_x = u64_one << np.uint64(px + 1)
            for pz in range(cs):
                gz = oz + pz
                if (gx, oy - 1, gz) in occupied:
                    occ_u64[0, pz + 1] |= bit_x
                if (gx, oy + cs, gz) in occupied:
                    occ_u64[cs + 1, pz + 1] |= bit_x
            for py in range(cs):
                gy = oy + py
                if (gx, gy, oz - 1) in occupied:
                    occ_u64[py + 1, 0] |= bit_x
                if (gx, gy, oz + cs) in occupied:
                    occ_u64[py + 1, cs + 1] |= bit_x

        core = occ_u64[1 : cs + 1, 1 : cs + 1]
        interior_mask = np.uint64(((1 << cs) - 1) << 1)
        core_masked = core & interior_mask

        vis_masks = {
            (0, 1): (core_masked & ~(core >> u64_one)) >> u64_one,
            (0, -1): (core_masked & ~(core << u64_one)) >> u64_one,
            (1, 1): (core_masked & ~occ_u64[2 : cs + 2, 1 : cs + 1]) >> u64_one,
            (1, -1): (core_masked & ~occ_u64[0:cs, 1 : cs + 1]) >> u64_one,
            (2, 1): (core_masked & ~occ_u64[1 : cs + 1, 2 : cs + 2]) >> u64_one,
            (2, -1): (core_masked & ~occ_u64[1 : cs + 1, 0:cs]) >> u64_one,
        }

        mats = {}
        for axis, sign, normal in face_specs:
            vmask = vis_masks[(axis, sign)]
            nz_y, nz_z = np.nonzero(vmask)
            if len(nz_y) == 0:
                continue
            slices = {}
            for ly, lz in zip(nz_y.tolist(), nz_z.tolist()):
                bits = int(vmask[ly, lz])
                while bits:
                    lsb = bits & -bits
                    lx = lsb.bit_length() - 1
                    bits ^= lsb
                    mid = local_mats.get((lx, ly, lz), 1)
                    nx = ox + lx + (sign if axis == 0 else 0)
                    ny = oy + ly + (sign if axis == 1 else 0)
                    nz = oz + lz + (sign if axis == 2 else 0)
                    if axis == 1:
                        d_val, u, v = ly, lx, lz
                        du, dv = (1, 0, 0), (0, 0, 1)
                    elif axis == 0:
                        d_val, u, v = lx, lz, ly
                        du, dv = (0, 0, 1), (0, 1, 0)
                    else:
                        d_val, u, v = lz, lx, ly
                        du, dv = (1, 0, 0), (0, 1, 0)

                    if ao_chunks is None or ckey in ao_chunks:
                        ao00 = _ao_corner(nx, ny, nz, (-du[0], -du[1], -du[2]), (-dv[0], -dv[1], -dv[2]))
                        ao10 = _ao_corner(nx, ny, nz, du, (-dv[0], -dv[1], -dv[2]))
                        ao11 = _ao_corner(nx, ny, nz, du, dv)
                        ao01 = _ao_corner(nx, ny, nz, (-du[0], -du[1], -du[2]), dv)
                    else:
                        ao00 = ao10 = ao11 = ao01 = 1.0
                    slices.setdefault(d_val, {})[(u, v)] = (mid, ao00, ao10, ao11, ao01)

            for d_val, grid in slices.items():
                visited = set()
                for (u0, v0) in sorted(grid.keys()):
                    if (u0, v0) in visited:
                        continue
                    cell_sig = grid[(u0, v0)]
                    mid, ao00, ao10, ao11, ao01 = cell_sig
                    w = 1
                    while (u0 + w, v0) not in visited and grid.get((u0 + w, v0)) == cell_sig:
                        w += 1
                    h = 1
                    while True:
                        if not all(
                            (u0 + du_i, v0 + h) not in visited and grid.get((u0 + du_i, v0 + h)) == cell_sig
                            for du_i in range(w)
                        ):
                            break
                        h += 1
                    for du_i in range(w):
                        for dv_i in range(h):
                            visited.add((u0 + du_i, v0 + dv_i))

                    if mid not in mats:
                        mats[mid] = ([], [], [], [], [])
                    pos_l, nrm_l, uv_l, col_l, idx_l = mats[mid]
                    base_v = len(pos_l)
                    p = float(d_val) + 0.5 * float(sign)
                    u_a, u_b = float(u0) - 0.5, float(u0 + w) - 0.5
                    v_a, v_b = float(v0) - 0.5, float(v0 + h) - 0.5
                    fw, fh = float(w), float(h)

                    if axis == 1 and sign == 1:
                        verts = [(u_a, p, v_a), (u_a, p, v_b), (u_b, p, v_b), (u_b, p, v_a)]
                        uvs = [(0.0, 0.0), (0.0, fh), (fw, fh), (fw, 0.0)]
                        aos = [ao00, ao01, ao11, ao10]
                    elif axis == 1 and sign == -1:
                        verts = [(u_a, p, v_a), (u_b, p, v_a), (u_b, p, v_b), (u_a, p, v_b)]
                        uvs = [(0.0, 0.0), (fw, 0.0), (fw, fh), (0.0, fh)]
                        aos = [ao00, ao10, ao11, ao01]
                    elif axis == 0 and sign == 1:
                        verts = [(p, v_a, u_a), (p, v_b, u_a), (p, v_b, u_b), (p, v_a, u_b)]
                        uvs = [(0.0, 0.0), (0.0, fh), (fw, fh), (fw, 0.0)]
                        aos = [ao00, ao01, ao11, ao10]
                    elif axis == 0 and sign == -1:
                        verts = [(p, v_a, u_a), (p, v_a, u_b), (p, v_b, u_b), (p, v_b, u_a)]
                        uvs = [(0.0, 0.0), (fw, 0.0), (fw, fh), (0.0, fh)]
                        aos = [ao00, ao10, ao11, ao01]
                    elif axis == 2 and sign == 1:
                        verts = [(u_a, v_a, p), (u_b, v_a, p), (u_b, v_b, p), (u_a, v_b, p)]
                        uvs = [(0.0, 0.0), (fw, 0.0), (fw, fh), (0.0, fh)]
                        aos = [ao00, ao10, ao11, ao01]
                    else:
                        verts = [(u_a, v_a, p), (u_a, v_b, p), (u_b, v_b, p), (u_b, v_a, p)]
                        uvs = [(0.0, 0.0), (0.0, fh), (fw, fh), (fw, 0.0)]
                        aos = [ao00, ao01, ao11, ao10]

                    pos_l.extend(verts)
                    nrm_l.extend([normal, normal, normal, normal])
                    uv_l.extend(uvs)
                    col_l.extend([(ao, ao, ao, 1.0) for ao in aos])
                    idx_l.extend([base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3])

        chunk_mats = {}
        for mid, (pos_l, nrm_l, uv_l, col_l, idx_l) in mats.items():
            if idx_l:
                chunk_mats[mid] = (
                    np.array(pos_l, dtype=np.float32) * vs,
                    np.array(nrm_l, dtype=np.float32),
                    np.array(uv_l, dtype=np.float32),
                    np.array(col_l, dtype=np.float32),
                    np.array(idx_l, dtype=np.uint32),
                )
        if chunk_mats:
            crt_sig = (cx % 3, cy % 5, cz % 7)
            results.append((ckey, (float(ox) * vs, float(oy) * vs, float(oz) * vs), crt_sig, chunk_mats))
    return results


_HOTBAR_SPECS = [
    (1, "Basalt", (0.35, 0.41, 0.46)),
    (2, "Moss", (0.26, 0.46, 0.33)),
    (3, "Sandstone", (0.64, 0.52, 0.36)),
    (4, "Canopy", (0.30, 0.50, 0.24)),
    (11, "Mineral", (0.76, 0.60, 0.26)),
]


def _build_bspline_ribbon_mesh(pts: list, half_width: float = 1.15, thickness: float = 0.16):
    """
    Sweeps a continuous non-block curved B-spline road ribbon using a Bishop/Frenet
    frame (tangent T, lateral R = T x Y, surface normal U = R x T) with beveled curbs.
    Returns (pos_arr, nrm_arr, uv_arr, col_arr, idx_arr) or None.
    """
    import numpy as np
    if len(pts) < 2:
        return None
    pos_l, nrm_l, uv_l, col_l, idx_l = [], [], [], [], []
    n_pts = len(pts)
    cum_len = 0.0
    rings = []
    prev_rx, prev_rz = 1.0, 0.0
    for i in range(n_pts):
        px, py, pz = pts[i]
        p_prev = pts[max(0, i - 2)]
        p_next = pts[min(n_pts - 1, i + 2)]
        tx, ty, tz = p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2]
        t_len = max(1e-6, (tx * tx + ty * ty + tz * tz) ** 0.5)
        tx, ty, tz = tx / t_len, ty / t_len, tz / t_len
        # Lateral right vector R = normalize(T x Y) with Bishop sign continuity
        rx, ry, rz = -tz, 0.0, tx
        r_len = (rx * rx + rz * rz) ** 0.5
        if r_len < 1e-4:
            rx, rz = prev_rx, prev_rz
        else:
            rx, rz = rx / r_len, rz / r_len
            if i > 0 and (rx * prev_rx + rz * prev_rz) < 0.0:
                rx, rz = -rx, -rz
        if i > 0:
            # Smooth lateral vector to eliminate sharp turn spikes/bowties
            rx = 0.65 * prev_rx + 0.35 * rx
            rz = 0.65 * prev_rz + 0.35 * rz
            s_len = max(1e-6, (rx * rx + rz * rz) ** 0.5)
            rx, rz = rx / s_len, rz / s_len
        prev_rx, prev_rz = rx, rz
        # Surface normal U = R x T
        ux = ry * tz - rz * ty
        uy = rz * tx - rx * tz
        uz = rx * ty - ry * tx
        u_len = max(1e-6, (ux * ux + uy * uy + uz * uz) ** 0.5)
        ux, uy, uz = ux / u_len, uy / u_len, uz / u_len
        if i > 0:
            dx, dy, dz = px - pts[i - 1][0], py - pts[i - 1][1], pz - pts[i - 1][2]
            cum_len += (dx * dx + dy * dy + dz * dz) ** 0.5
        rings.append(((px, py, pz), (rx, 0.0, rz), (ux, uy, uz), cum_len))

    for i in range(n_pts - 1):
        (p0, r0, u0, s0) = rings[i]
        (p1, r1, u1, s1) = rings[i + 1]
        # Top deck quad (CCW upward +Y normal: c_l0 -> c_r0 -> c_r1 -> c_l1)
        v_base = len(pos_l)
        c_l0 = (p0[0] - r0[0] * half_width, p0[1], p0[2] - r0[2] * half_width)
        c_r0 = (p0[0] + r0[0] * half_width, p0[1], p0[2] + r0[2] * half_width)
        c_r1 = (p1[0] + r1[0] * half_width, p1[1], p1[2] + r1[2] * half_width)
        c_l1 = (p1[0] - r1[0] * half_width, p1[1], p1[2] - r1[2] * half_width)
        pos_l.extend([c_l0, c_r0, c_r1, c_l1])
        nrm_l.extend([u0, u0, u1, u1])
        uv_l.extend([(0.0, s0), (1.0, s0), (1.0, s1), (0.0, s1)])
        col_l.extend([(0.95, 0.90, 0.82, 1.0)] * 4)
        idx_l.extend([v_base, v_base + 1, v_base + 2, v_base, v_base + 2, v_base + 3])

        # Underside deck quad (CCW downward -Y normal so ribbon is solid from underneath too)
        vb_bot = len(pos_l)
        b_l0 = (c_l0[0], c_l0[1] - thickness, c_l0[2])
        b_r0 = (c_r0[0], c_r0[1] - thickness, c_r0[2])
        b_r1 = (c_r1[0], c_r1[1] - thickness, c_r1[2])
        b_l1 = (c_l1[0], c_l1[1] - thickness, c_l1[2])
        pos_l.extend([b_l0, b_r0, b_r1, b_l1])
        nrm_l.extend([(-u0[0], -u0[1], -u0[2]), (-u0[0], -u0[1], -u0[2]), (-u1[0], -u1[1], -u1[2]), (-u1[0], -u1[1], -u1[2])])
        uv_l.extend([(0.0, s0), (1.0, s0), (1.0, s1), (0.0, s1)])
        col_l.extend([(0.65, 0.60, 0.52, 1.0)] * 4)
        idx_l.extend([vb_bot, vb_bot + 2, vb_bot + 1, vb_bot, vb_bot + 3, vb_bot + 2])

        # Left & right vertical curbs so ribbon has solid 3D thickness
        for side_sign, a0, a1, sn0, sn1 in (
            (-1.0, c_l0, c_l1, (-r0[0], 0.0, -r0[2]), (-r1[0], 0.0, -r1[2])),
            (1.0, c_r1, c_r0, r1, r0),
        ):
            vb = len(pos_l)
            b0 = (a0[0], a0[1] - thickness, a0[2])
            b1 = (a1[0], a1[1] - thickness, a1[2])
            pos_l.extend([a0, a1, b1, b0])
            nrm_l.extend([sn0, sn1, sn1, sn0])
            uv_l.extend([(0.0, s0), (0.0, s1), (0.2, s1), (0.2, s0)])
            col_l.extend([(0.72, 0.65, 0.56, 1.0)] * 4)
            idx_l.extend([vb, vb + 1, vb + 2, vb, vb + 2, vb + 3])

    return (
        np.array(pos_l, dtype=np.float32),
        np.array(nrm_l, dtype=np.float32),
        np.array(uv_l, dtype=np.float32),
        np.array(col_l, dtype=np.float32),
        np.array(idx_l, dtype=np.uint32),
    )


def sync_pybevy_voxel_meshes(
    state: 'ResMut[PatchStateResource]',
    commands: 'Commands',
    meshes: 'ResMut[Assets[Mesh]]',
    materials: 'ResMut[Assets[StandardMaterial]]',
    images: 'ResMut[Assets[Image]]',
):
    """
    Windowed PyBevy PBR ECS System: compiles StructuralGraph blocks into
    gapless culled + greedy-meshed triangle VBOs per material (1 draw call per
    material instead of per-cube entities) and spawns the grounded FaunaISN walker.
    """
    if not pybevy:
        return
    with state.lock:
        import math as _math_lod
        fpos_lod = getattr(state, "_fps_pos", [-14.0, 1.05, 0.0])
        lod_pcx = int(_math_lod.floor(fpos_lod[0] / 16.0))
        lod_pcz = int(_math_lod.floor(fpos_lod[2] / 16.0))
        if getattr(state, "_pybevy_meshes_spawned", False) and (lod_pcx, lod_pcz) != getattr(state, "_last_lod_chunk_xz", None):
            lod_recs = getattr(state, "_chunk_lod_records", {})
            pal_n = getattr(state, "_pybevy_palette", None)
            pal_d = getattr(state, "_pybevy_distant_palette", None)
            if lod_recs and pal_n and pal_d:
                def_n = pal_n[1]
                def_d = pal_d[1]
                for ckey_l, rec_l in lod_recs.items():
                    want_near = max(abs(ckey_l[0] - lod_pcx), abs(ckey_l[2] - lod_pcz)) <= 2
                    if rec_l[0] != want_near:
                        rec_l[0] = want_near
                        for ent_l, mid_l in rec_l[1]:
                            try:
                                mat_l = pal_n.get(mid_l, def_n) if want_near else pal_d.get(mid_l, def_d)
                                commands.entity(ent_l).insert(MeshMaterial3d(mat_l))
                            except Exception:
                                pass
            state._last_lod_chunk_xz = (lod_pcx, lod_pcz)

        # Keep player-centered non-block B-spline road ribbons continuously updated even when mesh_dirty is False
        from pybevy.mesh import PrimitiveTopology
        last_spline_cx_cz = getattr(state, "_last_spline_center_xz", None)
        if getattr(state, "_pybevy_palette", None) is not None and (
            last_spline_cx_cz is None or max(abs(lod_pcx - last_spline_cx_cz[0]), abs(lod_pcz - last_spline_cx_cz[1])) >= 2
        ):
            for old_r_ent in getattr(state, "_spline_road_entities", []):
                try:
                    commands.entity(old_r_ent).despawn()
                except Exception:
                    pass
            try:
                from src.ui.voxelboxter_simulation import evaluate_bspline_corridor_points
                cx_m = float(lod_pcx) * 16.0
                cz_m = float(lod_pcz) * 16.0
                ew_pts, _, split_up_pts, _ = evaluate_bspline_corridor_points(
                    seed=int(state.worldgen_config.seed), t_start=cx_m - 48.0, t_end=cx_m + 48.0, step=0.5
                )
                _, ns_pts, _, split_dn_pts = evaluate_bspline_corridor_points(
                    seed=int(state.worldgen_config.seed), t_start=cz_m - 48.0, t_end=cz_m + 48.0, step=0.5
                )
                state._bspline_ew_pts = ew_pts
                state._bspline_ns_pts = ns_pts
                state._bspline_all_pts = [(ew_pts, 0), (ns_pts, 2), (split_up_pts, 0), (split_dn_pts, 2)]
                road_mat = state._pybevy_palette.get(3, state._pybevy_palette[1])
                new_road_ents = []
                for r_pts in (ew_pts, ns_pts, split_up_pts, split_dn_pts):
                    rib = _build_bspline_ribbon_mesh(r_pts, half_width=1.15, thickness=0.16)
                    if rib is not None:
                        rp, rn, ru, rc, ri = rib
                        r_mesh = Mesh(PrimitiveTopology.TriangleList)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_POSITION, rp)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_NORMAL, rn)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_UV_0, ru)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_COLOR, rc)
                        r_mesh.insert_indices(ri)
                        new_road_ents.append(
                            commands.spawn(
                                Mesh3d(meshes.add(r_mesh)),
                                MeshMaterial3d(road_mat),
                            ).id()
                        )
                state._spline_road_entities = new_road_ents
                state._last_spline_center_xz = (lod_pcx, lod_pcz)
            except Exception:
                pass

        if getattr(state, "_pybevy_meshes_spawned", False) and not state.mesh_dirty:
            return
        from pybevy.image import Image as PyBevyImage, ImageAddressMode, ImageSampler, ImageSamplerDescriptor
        from pybevy.mesh import PrimitiveTopology
        from src.ui.voxelboxter_simulation import FaunaComponent, FaunaISN

        # Incrementally despawn only dirty cubic-chunk VBO entities (or all on initial/full rebuild)
        prebuilt_map = getattr(state, "_prebuilt_chunk_meshes", None)
        if prebuilt_map is None:
            prebuilt_map = {}
            state._prebuilt_chunk_meshes = prebuilt_map

        if not getattr(state, "_pybevy_meshes_spawned", False):
            dirty_chunks = None
            prebuilt_map.clear()
        else:
            dirty_chunks = getattr(state, "_dirty_cubic_chunks", None)
            if dirty_chunks is not None:
                # Budget main-thread chunk uploads/builds to at most 2 chunks per frame
                fpos_b = getattr(state, "_fps_pos", [-14.0, 1.05, 0.0])
                b_pcx = int(fpos_b[0] // 16.0)
                b_pcy = int(fpos_b[1] // 16.0)
                b_pcz = int(fpos_b[2] // 16.0)
                all_dirty = sorted(
                    dirty_chunks,
                    key=lambda ck: abs(ck[0] - b_pcx) + abs(ck[1] - b_pcy) + abs(ck[2] - b_pcz),
                )
                batch_dirty = set(all_dirty[:4])
                remaining_dirty = set(all_dirty[4:])
                dirty_chunks = batch_dirty
                state._dirty_cubic_chunks = remaining_dirty
        chunk_ents_map = getattr(state, "_chunk_entities_by_key", {})
        if dirty_chunks is None:
            for ents in chunk_ents_map.values():
                for old_ent in ents:
                    try:
                        commands.entity(old_ent).despawn()
                    except Exception:
                        pass
            chunk_ents_map = {}
        else:
            for dck in list(dirty_chunks):
                for old_ent in chunk_ents_map.pop(dck, []):
                    try:
                        commands.entity(old_ent).despawn()
                    except Exception:
                        pass
        state._chunk_entities_by_key = chunk_ents_map

        mat_specs = {
            1: dict(rough=0.65, metal=0.08, rgb=(0.35, 0.41, 0.46)),
            2: dict(rough=0.55, metal=0.05, rgb=(0.26, 0.46, 0.33)),
            3: dict(rough=0.45, metal=0.35, rgb=(0.58, 0.48, 0.35)),
            4: dict(rough=0.72, metal=0.02, rgb=(0.30, 0.50, 0.24)),
            11: dict(rough=0.25, metal=0.85, rgb=(0.72, 0.57, 0.25)),
        }
        palette = getattr(state, "_pybevy_palette", None)
        distant_palette = getattr(state, "_pybevy_distant_palette", None)
        if palette is None or distant_palette is None:
            palette = {}
            distant_palette = {}
            for mid, spec in mat_specs.items():
                r_c, g_c, b_c = spec["rgb"]
                distant_palette[mid] = materials.add(
                    StandardMaterial(
                        base_color=Color.srgb(r_c, g_c, b_c),
                        perceptual_roughness=min(0.95, spec["rough"] + 0.15),
                        metallic=0.0,
                    )
                )
                try:
                    dsp_eng = getattr(state.engine, "texture_dsp", None) if state.engine is not None else None
                    f_phase = 0.0
                    cav = getattr(state.engine, "resonance_cavity", None) if state.engine is not None else None
                    if cav is not None and isinstance(getattr(cav, "memory_traces", None), torch.Tensor):
                        f_phase = float(cav.memory_traces.detach().float().mean().item()) * 0.25
                    tex_bytes = _make_procedural_voxel_png(mid, size=64, texture_dsp=dsp_eng, fossil_phase=f_phase)
                    img_obj = PyBevyImage.from_buffer(tex_bytes, is_srgb=True)
                    desc = ImageSamplerDescriptor.linear()
                    desc.address_mode_u = ImageAddressMode.Repeat
                    desc.address_mode_v = ImageAddressMode.Repeat
                    img_obj.sampler = ImageSampler.Descriptor(desc)
                    tex_h = images.add(img_obj)
                    palette[mid] = materials.add(
                        StandardMaterial(
                            base_color=Color.WHITE,
                            base_color_texture=tex_h,
                            perceptual_roughness=spec["rough"],
                            metallic=spec["metal"],
                        )
                    )
                except Exception:
                    palette[mid] = distant_palette[mid]
            state._pybevy_palette = palette
            state._pybevy_distant_palette = distant_palette
        default_mat = palette[1]
        default_distant_mat = distant_palette[1]

        occ = state.graph.blocks
        import math as _math
        from src.core.hardware_monitor import HardwareMonitor, enforce_500ms_restless_thermal_guard
        hm = HardwareMonitor.get_instance()
        chunk_block_keys = getattr(state, "_chunk_block_keys", None)
        if chunk_block_keys is None:
            chunk_block_keys = {}
            for bkey in occ.keys():
                chunk_block_keys.setdefault((bkey[0] // 32, bkey[1] // 32, bkey[2] // 32), []).append(bkey)
            state._chunk_block_keys = chunk_block_keys

        fpos_cur = getattr(state, "_fps_pos", [-14.0, 1.05, 0.0])
        cur_pcx = int(_math.floor(fpos_cur[0] / 16.0))
        cur_pcy = int(_math.floor(fpos_cur[1] / 16.0))
        cur_pcz = int(_math.floor(fpos_cur[2] / 16.0))

        # AI-assisted garbage cleanup: DrGRPO group-relative advantage over distant chunks (> 3 away)
        if dirty_chunks is not None and len(chunk_ents_map) > 240:
            gen_set = getattr(state, "_generated_cubic_chunks", set())
            cand_keys = [
                ek for ek in list(chunk_ents_map.keys())
                if max(abs(ek[0] - cur_pcx), abs(ek[1] - cur_pcy), abs(ek[2] - cur_pcz)) > 3
            ]
            evict_keys = []
            if cand_keys:
                from src.core.invariants import compute_prove_self_play_drgrpo_advantage
                rewards = []
                for ek in cand_keys:
                    dist_ek = max(abs(ek[0] - cur_pcx), abs(ek[1] - cur_pcy), abs(ek[2] - cur_pcz))
                    on_corridor = 1.5 if (ek[0] in (-1, 0) or ek[2] in (-1, 0)) else 0.0
                    blk_cnt = len(chunk_block_keys.get(ek, ()))
                    rewards.append(-0.5 * float(dist_ek) + on_corridor + min(1.0, blk_cnt / 8000.0))
                drgrpo = compute_prove_self_play_drgrpo_advantage(rewards)
                advs = drgrpo.get("drgrpo_advantages", [])
                for idx_e, ek in enumerate(cand_keys):
                    dist_ek = max(abs(ek[0] - cur_pcx), abs(ek[1] - cur_pcy), abs(ek[2] - cur_pcz))
                    adv_val = advs[idx_e] if idx_e < len(advs) else 0.0
                    if dist_ek > 4 or (dist_ek > 3 and adv_val < -0.5):
                        evict_keys.append(ek)
            if evict_keys:
                for ek in evict_keys:
                    for old_ent in chunk_ents_map.pop(ek, []):
                        try:
                            commands.entity(old_ent).despawn()
                        except Exception:
                            pass
                    gen_set.discard(ek)
                    if dirty_chunks is not None:
                        dirty_chunks.discard(ek)
                    for bkey in chunk_block_keys.pop(ek, ()):
                        occ.pop(bkey, None)
                    getattr(state, "_chunk_lod_records", {}).pop(ek, None)
                state._generated_cubic_chunks = gen_set

        t_mesh = time.perf_counter()
        cubic_chunks = []
        build_needed = dirty_chunks
        if dirty_chunks is not None:
            build_needed = set()
            for ck_d in dirty_chunks:
                pb = prebuilt_map.pop(ck_d, None)
                if pb is not None:
                    cubic_chunks.append(pb)
                else:
                    build_needed.add(ck_d)
        if build_needed is None or len(build_needed) > 0:
            fpos_ao = getattr(state, "_fps_pos", [-14.0, 1.05, 0.0])
            ao_pcx = int(_math.floor(fpos_ao[0] / 16.0))
            ao_pcy = int(_math.floor(fpos_ao[1] / 16.0))
            ao_pcz = int(_math.floor(fpos_ao[2] / 16.0))
            ao_focus = {
                (ao_pcx + dx, ao_pcy + dy, ao_pcz + dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            }
            cubic_chunks.extend(
                _build_binary_greedy_cubic_chunk_meshes(
                    state.graph.blocks,
                    occ,
                    chunk_size=32,
                    voxel_scale=0.5,
                    only_chunks=build_needed,
                    ao_chunks=ao_focus,
                )
            )
        enforce_500ms_restless_thermal_guard(
            (time.perf_counter() - t_mesh) * 1000.0,
            silicon_engine=getattr(state.engine, "silicon_sovereignty", None) if state.engine is not None else None,
        )
        state._cubic_chunk_count = len(chunk_ents_map) + len(cubic_chunks)
        lod_records = getattr(state, "_chunk_lod_records", None)
        if lod_records is None or dirty_chunks is None:
            lod_records = {}
        for ckey, (ox, oy, oz), _crt_sig, chunk_mats in cubic_chunks:
            new_ents = []
            new_ent_mids = []
            is_near_detail = max(abs(ckey[0] - cur_pcx), abs(ckey[2] - cur_pcz)) <= 2
            for mid, (pos_arr, nrm_arr, uv_arr, col_arr, idx_arr) in chunk_mats.items():
                chunk_mesh = Mesh(PrimitiveTopology.TriangleList)
                chunk_mesh.insert_attribute(Mesh.ATTRIBUTE_POSITION, pos_arr)
                chunk_mesh.insert_attribute(Mesh.ATTRIBUTE_NORMAL, nrm_arr)
                chunk_mesh.insert_attribute(Mesh.ATTRIBUTE_UV_0, uv_arr)
                chunk_mesh.insert_attribute(Mesh.ATTRIBUTE_COLOR, col_arr)
                chunk_mesh.insert_indices(idx_arr)
                if is_near_detail:
                    mat = palette.get(mid, default_mat)
                else:
                    mat = distant_palette.get(mid, default_distant_mat)
                ent = commands.spawn(
                    Mesh3d(meshes.add(chunk_mesh)),
                    MeshMaterial3d(mat),
                    VisibilityRange.abrupt(0.0, 112.0),
                    Transform.from_xyz(ox, oy, oz),
                ).id()
                new_ents.append(ent)
                new_ent_mids.append((ent, mid))
            chunk_ents_map[ckey] = new_ents
            lod_records[ckey] = [is_near_detail, new_ent_mids]
        state._chunk_lod_records = lod_records
        state._last_lod_chunk_xz = (cur_pcx, cur_pcz)
        state._chunk_entities_by_key = chunk_ents_map
        state._chunk_mesh_entities = [e for lst in chunk_ents_map.values() for e in lst]
        if dirty_chunks is None:
            state._dirty_cubic_chunks = set()

        # Ensure non-block B-spline cave road ribbons exist on initial boot once palette is built
        if not getattr(state, "_spline_road_entities", None):
            try:
                from src.ui.voxelboxter_simulation import evaluate_bspline_corridor_points
                cx_m = float(cur_pcx) * 16.0
                cz_m = float(cur_pcz) * 16.0
                ew_pts, _, split_up_pts, _ = evaluate_bspline_corridor_points(
                    seed=int(state.worldgen_config.seed), t_start=cx_m - 48.0, t_end=cx_m + 48.0, step=0.5
                )
                _, ns_pts, _, split_dn_pts = evaluate_bspline_corridor_points(
                    seed=int(state.worldgen_config.seed), t_start=cz_m - 48.0, t_end=cz_m + 48.0, step=0.5
                )
                state._bspline_ew_pts = ew_pts
                state._bspline_ns_pts = ns_pts
                state._bspline_all_pts = [(ew_pts, 0), (ns_pts, 2), (split_up_pts, 0), (split_dn_pts, 2)]
                road_mat = palette.get(3, default_mat)
                new_road_ents = []
                for r_pts in (ew_pts, ns_pts, split_up_pts, split_dn_pts):
                    rib = _build_bspline_ribbon_mesh(r_pts, half_width=1.15, thickness=0.16)
                    if rib is not None:
                        rp, rn, ru, rc, ri = rib
                        r_mesh = Mesh(PrimitiveTopology.TriangleList)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_POSITION, rp)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_NORMAL, rn)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_UV_0, ru)
                        r_mesh.insert_attribute(Mesh.ATTRIBUTE_COLOR, rc)
                        r_mesh.insert_indices(ri)
                        new_road_ents.append(
                            commands.spawn(
                                Mesh3d(meshes.add(r_mesh)),
                                MeshMaterial3d(road_mat),
                            ).id()
                        )
                state._spline_road_entities = new_road_ents
                state._last_spline_center_xz = (cur_pcx, cur_pcz)
            except Exception:
                pass

        # Spawn zero-texture-asset Inventory Hotbar HUD (5 material slots)
        if not getattr(state, "_hotbar_spawned", False):
            state._selected_hotbar_slot = int(getattr(state, "_selected_hotbar_slot", 2))
            hotbar_ents = []
            slot_w = 46.0
            gap = 8.0
            total_w = len(_HOTBAR_SPECS) * slot_w + (len(_HOTBAR_SPECS) - 1) * gap
            for idx_s, (_mid_s, _lbl_s, (sr, sg, sb)) in enumerate(_HOTBAR_SPECS):
                node = Node()
                node.position_type = PositionType.Absolute
                node.bottom = Val.Px(18.0)
                node.left = Val.Percent(50.0)
                node.margin = UiRect.left(Val.Px(-total_w * 0.5 + idx_s * (slot_w + gap)))
                node.width = Val.Px(slot_w)
                node.height = Val.Px(slot_w)
                node.border = UiRect.all(Val.Px(3.0))
                is_sel = (idx_s == state._selected_hotbar_slot)
                b_col = Color.srgb(0.98, 0.92, 0.42) if is_sel else Color.srgb(0.18, 0.22, 0.28)
                ent_h = commands.spawn(
                    node,
                    BackgroundColor(Color.srgb(sr, sg, sb)),
                    BorderColor.all(b_col),
                ).id()
                hotbar_ents.append(ent_h)
            state._hotbar_entities = hotbar_ents
            state._hotbar_spawned = True

        if not getattr(state, "_agent_entity_spawned", False):
            bounds = (-16, 16, -8, 12, -16, 16)
            state._patch_center = (0.0, 0.0, 0.0, 24.0)
            state._patch_bounds = bounds
            ricci_targets = _find_ricci_attractor_targets(occ, state.graph.blocks, bounds=bounds)
            state._ricci_targets = ricci_targets
            state._ricci_target_idx = 1 if len(ricci_targets) > 1 else 0
            start_pt = ricci_targets[0]
            goal_pt = ricci_targets[state._ricci_target_idx]
            state._walker_path = _compute_grounded_ricci_path(occ, start_pt, goal_pt, bounds=bounds)
            state._walker_cursor = 0.0
            wx, wy, wz = state._walker_path[0]
            state._fauna_agent = FaunaComponent(
                entity_id="ricci_walker",
                position=(float(wx), float(wy), float(wz)),
                velocity=(0.5, 0.0, 0.5),
            )
            state._fauna_isn = FaunaISN()
            if state.engine is not None and hasattr(state.engine, "fauna_populations"):
                state.engine.fauna_populations["ricci_walker"] = (state._fauna_agent, state._fauna_isn)
            agent_mesh = meshes.add(Sphere(0.12))
            agent_mat = materials.add(
                StandardMaterial(
                    base_color=Color.srgb(0.15, 0.88, 1.0),
                    emissive=Color.srgb(0.05, 0.45, 0.65).to_linear(),
                    perceptual_roughness=0.2,
                )
            )
            ent = commands.spawn(
                Mesh3d(agent_mesh),
                MeshMaterial3d(agent_mat),
                Transform.from_xyz(float(wx), float(wy) - 0.38, float(wz)),
            ).id()
            state._agent_entity = ent
            state._agent_entity_spawned = True

        state._pybevy_meshes_spawned = True
        state.mesh_dirty = bool(getattr(state, "_dirty_cubic_chunks", None))


def animate_pybevy_world_system(
    state: 'ResMut[PatchStateResource]',
    time_res: 'Res[Time]',
    keys: 'Res[ButtonInput[KeyCode]]',
    mouse_btns: 'Res[ButtonInput[MouseButton]]',
    mouse_motion: 'Res[AccumulatedMouseMotion]',
    mouse_scroll: 'Res[AccumulatedMouseScroll]',
    q_cursor: 'Query[Mut[CursorOptions]]',
    q_cam: 'Query[tuple[Entity, Mut[Transform]], With[Camera3d]]',
    q_transforms: 'Query[tuple[Entity, Mut[Transform]], Without[Camera3d]]',
    q_borders: 'Query[tuple[Entity, Mut[BorderColor]], Without[Camera3d]]',
):
    """
    ECS System: First-Person (FPS) player controller (WASD move, Space jump,
    Shift sprint, left-click cursor lock/hide + Escape unfocus, arrow-key look,
    gravity + compact voxel collision, Tab toggles noclip), cross-chunk
    procedural streaming, and grounded FaunaISN explorer along Ricci A* paths.
    """
    if not pybevy:
        return
    import math
    dt = min(0.05, max(0.001, float(time_res.delta_secs())))

    # Initialize FPS player state on first frame at the West P2P road portal (0.5m fine voxel scale)
    vs = 0.5
    if not hasattr(state, "_fps_pos"):
        state._fps_pos = [-14.0, 1.05, 0.0]
        state._fps_vel_x = 0.0
        state._fps_vel_y = 0.0
        state._fps_vel_z = 0.0
        state._fps_yaw = -math.pi * 0.5  # Looking +X (East down the cleared P2P road)
        state._fps_pitch = -0.08
        state._fps_noclip = False
        state._fps_on_ground = True
        state._cursor_locked = False
        state._selected_hotbar_slot = int(getattr(state, "_selected_hotbar_slot", 2))
        if not getattr(state, "_generated_cubic_chunks", None):
            state._generated_cubic_chunks = {
                (int(math.floor(bx / 32.0)), int(math.floor(by / 32.0)), int(math.floor(bz / 32.0)))
                for (bx, by, bz) in state.graph.blocks.keys()
            }

    # Inventory hotbar selection via mouse scroll wheel & keys 1-5 (zero texture assets)
    slot_changed = False
    n_slots = len(_HOTBAR_SPECS)
    cur_slot = int(getattr(state, "_selected_hotbar_slot", 2))
    scroll_y = float(getattr(mouse_scroll.delta, "y", 0.0))
    if abs(scroll_y) > 1e-4:
        step_dir = -1 if scroll_y > 0.0 else 1
        cur_slot = (cur_slot + step_dir) % n_slots
        slot_changed = True
    for k_idx, k_code in enumerate((KeyCode.Digit1, KeyCode.Digit2, KeyCode.Digit3, KeyCode.Digit4, KeyCode.Digit5)):
        if keys.just_pressed(k_code):
            cur_slot = k_idx
            slot_changed = True
    if slot_changed:
        state._selected_hotbar_slot = cur_slot
        hb_ents = getattr(state, "_hotbar_entities", [])
        if hb_ents:
            hb_bits = {e.to_bits(): i for i, e in enumerate(hb_ents)}
            sel_col = Color.srgb(0.98, 0.92, 0.42)
            idle_col = Color.srgb(0.18, 0.22, 0.28)
            for b_ent, b_col in q_borders:
                eb = b_ent.to_bits()
                if eb in hb_bits:
                    b_col.set_all(sel_col if hb_bits[eb] == cur_slot else idle_col)

    # Cursor lock / hide on Left-click; Left-click mines/destroys; Escape unlocks
    left_click_mine = False
    if mouse_btns.just_pressed(MouseButton.Left()):
        left_click_mine = True
        if not getattr(state, "_cursor_locked", False):
            state._cursor_locked = True
            for cur in q_cursor:
                cur.grab_mode = CursorGrabMode.Locked
                cur.visible = False
    if keys.just_pressed(KeyCode.Escape):
        state._cursor_locked = False
        for cur in q_cursor:
            cur.grab_mode = CursorGrabMode.None_
            cur.visible = True

    if keys.just_pressed(KeyCode.Tab):
        state._fps_noclip = not bool(state._fps_noclip)
        logging.info("[FPS] Noclip/Free-Fly mode: %s", state._fps_noclip)

    # Ctrl+Shift+B toggles native DearPyGui Physical Scripting Console (src/scripting/node_environment.py)
    ctrl_held = bool(
        keys.pressed(KeyCode.ControlLeft)
        or (hasattr(KeyCode, "ControlRight") and keys.pressed(KeyCode.ControlRight))
    )
    shift_held = bool(keys.pressed(KeyCode.ShiftLeft) or keys.pressed(KeyCode.ShiftRight))
    if ctrl_held and shift_held and keys.just_pressed(KeyCode.KeyB):
        editor_open = toggle_physical_node_editor(state)
        if editor_open:
            state._cursor_locked = False
            for cur in q_cursor:
                cur.grab_mode = CursorGrabMode.None_
                cur.visible = True

    # Mouse look (when cursor locked or right mouse held) + Arrow keys fallback
    md = mouse_motion.delta
    if getattr(state, "_cursor_locked", False) or mouse_btns.pressed(MouseButton.Right()):
        state._fps_yaw -= float(md.x) * 0.0038
        state._fps_pitch = max(-1.42, min(1.42, state._fps_pitch - float(md.y) * 0.0038))
    turn_spd = 2.0 * dt
    if keys.pressed(KeyCode.ArrowLeft):
        state._fps_yaw += turn_spd
    if keys.pressed(KeyCode.ArrowRight):
        state._fps_yaw -= turn_spd
    if keys.pressed(KeyCode.ArrowUp):
        state._fps_pitch = min(1.42, state._fps_pitch + turn_spd * 0.8)
    if keys.pressed(KeyCode.ArrowDown):
        state._fps_pitch = max(-1.42, state._fps_pitch - turn_spd * 0.8)

    yaw = float(state._fps_yaw)
    pitch = float(state._fps_pitch)
    fwd_x = -math.sin(yaw)
    fwd_z = -math.cos(yaw)
    right_x = math.cos(yaw)
    right_z = -math.sin(yaw)

    sneaking = bool(keys.pressed(KeyCode.ShiftLeft) or keys.pressed(KeyCode.ShiftRight))
    sprinting = bool(keys.pressed(KeyCode.KeyR))
    move_f = (1.0 if keys.pressed(KeyCode.KeyW) else 0.0) - (1.0 if keys.pressed(KeyCode.KeyS) else 0.0)
    move_r = (1.0 if keys.pressed(KeyCode.KeyD) else 0.0) - (1.0 if keys.pressed(KeyCode.KeyA) else 0.0)
    spd = 2.1 if sneaking else (6.8 if sprinting else 3.8)
    vx = (fwd_x * move_f + right_x * move_r)
    vz = (fwd_z * move_f + right_z * move_r)
    v_len = math.hypot(vx, vz)
    if v_len > 1e-5:
        vx = (vx / v_len) * spd
        vz = (vz / v_len) * spd

    px, py, pz = state._fps_pos
    occ = state.graph.blocks

    def _spline_road_height_at(wx: float, wz: float, ref_feet_y: float = None):
        # Branch-coherent closest-segment projection in 2D XZ curve-normal coordinates
        best_y = None
        best_score = None
        branches = getattr(state, "_bspline_all_pts", None)
        if not branches:
            branches = ((getattr(state, "_bspline_ew_pts", None), 0), (getattr(state, "_bspline_ns_pts", None), 2))
        for pts, _axis_idx in branches:
            if not pts or len(pts) < 2:
                continue
            for idx in range(len(pts) - 1):
                p_a, p_b = pts[idx], pts[idx + 1]
                ax, ay, az = p_a[0], p_a[1], p_a[2]
                bx, by, bz = p_b[0], p_b[1], p_b[2]
                dx_seg = bx - ax
                dz_seg = bz - az
                seg_len_sq = dx_seg * dx_seg + dz_seg * dz_seg
                if seg_len_sq < 1e-8:
                    continue
                t_proj = ((wx - ax) * dx_seg + (wz - az) * dz_seg) / seg_len_sq
                if t_proj < 0.0:
                    t_proj = 0.0
                elif t_proj > 1.0:
                    t_proj = 1.0
                cx = ax + dx_seg * t_proj
                cz = az + dz_seg * t_proj
                perp_dist = math.hypot(wx - cx, wz - cz)
                if perp_dist <= 1.25:
                    ry = ay + (by - ay) * t_proj
                    if ref_feet_y is not None:
                        # Prefer the branch surface closest to the player's current elevation
                        score = abs(ry - ref_feet_y) + 0.05 * perp_dist
                    else:
                        score = -ry + 0.05 * perp_dist
                    if best_score is None or score < best_score:
                        best_score = score
                        best_y = ry
        return best_y

    def _is_solid_at(wx: float, wy: float, wz: float) -> bool:
        return (int(round(wx / vs)), int(round(wy / vs)), int(round(wz / vs))) in occ

    def _body_collides(wx: float, eye_y: float, wz: float) -> bool:
        feet_y = eye_y - 0.78
        for dx in (-0.14, 0.14):
            for dz in (-0.14, 0.14):
                for dy in (0.04, 0.28, 0.52, 0.78):
                    if _is_solid_at(wx + dx, feet_y + dy, wz + dz):
                        return True
        return False

    def _has_ground_support(wx: float, eye_y: float, wz: float) -> bool:
        feet_y = eye_y - 0.78
        for dx in (0.0, -0.14, 0.14):
            for dz in (0.0, -0.14, 0.14):
                s_y = _spline_road_height_at(wx + dx, wz + dz, ref_feet_y=feet_y)
                if s_y is not None and (s_y - 0.55) <= feet_y <= (s_y + 0.26):
                    return True
        for dx in (-0.14, 0.14):
            for dz in (-0.14, 0.14):
                if _is_solid_at(wx + dx, feet_y - 0.22, wz + dz):
                    return True
        return False

    def _spline_footprint_height_at(wx: float, wz: float, ref_feet_y: float = None):
        """Sample center and player footprint corners, picking the highest walkable deck within step-up range."""
        best_y = _spline_road_height_at(wx, wz, ref_feet_y=ref_feet_y)
        for fx_off, fz_off in ((-0.14, -0.14), (0.14, -0.14), (-0.14, 0.14), (0.14, 0.14)):
            cand_y = _spline_road_height_at(wx + fx_off, wz + fz_off, ref_feet_y=ref_feet_y)
            if cand_y is None:
                continue
            if best_y is None:
                best_y = cand_y
            elif ref_feet_y is not None:
                # Prefer the highest surface within step-up reach (<= ref_feet_y + 0.85)
                if cand_y <= ref_feet_y + 0.85 and (best_y > ref_feet_y + 0.85 or cand_y > best_y):
                    best_y = cand_y
            elif cand_y > best_y:
                best_y = cand_y
        return best_y

    def _depenetrate(wx: float, eye_y: float, wz: float):
        feet_y = eye_y - 0.78
        s_y = _spline_footprint_height_at(wx, wz, ref_feet_y=feet_y)
        if s_y is not None and (s_y - 0.65) <= feet_y <= (s_y + 0.14):
            eye_y = s_y + 0.78
        if not _body_collides(wx, eye_y, wz):
            return wx, eye_y, wz
        # Prefer tiny upward micro-nudges first so terrain steps never rubberband horizontally
        for step in (0.02, 0.05, 0.10, 0.20, 0.35):
            if not _body_collides(wx, eye_y + step, wz):
                return wx, eye_y + step, wz
        for step in (0.08, 0.18, 0.32):
            for ox_s, oz_s in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
                if not _body_collides(wx + ox_s, eye_y, wz + oz_s):
                    return wx + ox_s, eye_y, wz + oz_s
        return wx, eye_y, wz

    if state._fps_noclip:
        px += vx * dt
        pz += vz * dt
        if keys.pressed(KeyCode.Space):
            py += spd * dt
        if keys.pressed(KeyCode.ControlLeft):
            py -= spd * dt
    else:
        px, py, pz = _depenetrate(px, py, pz)
        wall_contact = False
        wall_nx, wall_nz = 0.0, 0.0

        gen_loaded = getattr(state, "_generated_cubic_chunks", None)
        def _chunk_ready(wx: float, wy: float, wz: float) -> bool:
            if not gen_loaded:
                return True
            return (int(math.floor(wx / 16.0)), int(math.floor(wy / 16.0)), int(math.floor(wz / 16.0))) in gen_loaded

        # Smooth recent-past movement vector EMA + hedonic forward-load speed curve
        prev_dir = getattr(state, "_recent_move_dir", [1.0, 0.0, 0.0])
        if v_len > 1e-5:
            ux, uz = vx / v_len, vz / v_len
            uy = max(-1.0, min(1.0, float(state._fps_vel_y) / 6.0))
            norm_m = max(1e-5, math.sqrt(ux * ux + uy * uy + uz * uz))
            cur_dir = [ux / norm_m, uy / norm_m, uz / norm_m]
            alpha_ema = min(1.0, dt * 4.5)
            prev_dir = [
                (1.0 - alpha_ema) * prev_dir[0] + alpha_ema * cur_dir[0],
                (1.0 - alpha_ema) * prev_dir[1] + alpha_ema * cur_dir[1],
                (1.0 - alpha_ema) * prev_dir[2] + alpha_ema * cur_dir[2],
            ]
            d_norm = max(1e-5, math.sqrt(prev_dir[0] ** 2 + prev_dir[1] ** 2 + prev_dir[2] ** 2))
            prev_dir = [prev_dir[0] / d_norm, prev_dir[1] / d_norm, prev_dir[2] / d_norm]
            state._recent_move_dir = prev_dir

        # Smooth dynamic velocity damping only when immediately approaching an unloaded chunk (< 8m)
        frontier_scale = 1.0
        if gen_loaded and v_len > 1e-5:
            ux, uz = vx / v_len, vz / v_len
            for probe_d, p_scale in ((8.0, 0.75), (4.0, 0.55)):
                if not _chunk_ready(px + ux * probe_d, py, pz + uz * probe_d):
                    frontier_scale = min(frontier_scale, p_scale)

        # Hedonic saturating speed curve: grows smoothly toward 1.45x as forward shell chunks are loaded
        hedonic_gain = float(getattr(state, "_forward_hedonic_gain", 0.0))
        if v_len > 1e-5 and frontier_scale >= 0.99:
            fwd_loaded_ok = (
                _chunk_ready(px + prev_dir[0] * 16.0, py + prev_dir[1] * 16.0, pz + prev_dir[2] * 16.0)
                and _chunk_ready(px + prev_dir[0] * 28.0, py + prev_dir[1] * 28.0, pz + prev_dir[2] * 28.0)
            )
            if fwd_loaded_ok:
                hedonic_gain = min(1.5, hedonic_gain + dt * 0.55)
            else:
                hedonic_gain = max(0.0, hedonic_gain - dt * 0.8)
        else:
            hedonic_gain = max(0.0, hedonic_gain - dt * 1.4)
        state._forward_hedonic_gain = hedonic_gain
        hedonic_mult = 1.0 + 0.45 * math.tanh(1.6 * hedonic_gain)

        # Source-Engine PM_Accelerate / PM_AirAccelerate + PM_ClipVelocity wall-riding
        svx = float(getattr(state, "_fps_vel_x", 0.0))
        svz = float(getattr(state, "_fps_vel_z", 0.0))
        wish_len = math.hypot(vx, vz)
        if wish_len > 1e-5:
            wx_u, wz_u = vx / wish_len, vz / wish_len
            wish_spd = wish_len * frontier_scale * hedonic_mult
        else:
            wx_u, wz_u, wish_spd = 0.0, 0.0, 0.0

        if state._fps_on_ground:
            # Ground friction + PM_Accelerate
            cur_spd = math.hypot(svx, svz)
            if cur_spd > 1e-4:
                drop = max(cur_spd, 1.5) * 6.5 * dt
                new_spd = max(0.0, cur_spd - drop) / cur_spd
                svx *= new_spd
                svz *= new_spd
            if wish_spd > 0.0:
                proj = svx * wx_u + svz * wz_u
                add_spd = wish_spd - proj
                if add_spd > 0.0:
                    acc = min(10.0 * dt * wish_spd, add_spd)
                    svx += acc * wx_u
                    svz += acc * wz_u
        else:
            # Source PM_AirAccelerate (air-strafe momentum preservation)
            if wish_spd > 0.0:
                air_cap = min(wish_spd, 3.6)
                proj = svx * wx_u + svz * wz_u
                add_spd = air_cap - proj
                if add_spd > 0.0:
                    acc = min(14.0 * dt * wish_spd, add_spd)
                    svx += acc * wx_u
                    svz += acc * wz_u

        eff_vx = svx * frontier_scale
        eff_vz = svz * frontier_scale

        def _try_horizontal_step(cand_x: float, cand_z: float, axis_vel: float, is_x: bool):
            nonlocal px, py, pz, wall_contact, wall_nx, wall_nz
            cur_feet = py - 0.78
            ds = abs(cand_x - px) if is_x else abs(cand_z - pz)
            s_next = _spline_footprint_height_at(cand_x, cand_z, ref_feet_y=cur_feet)
            s_wall = _spline_road_height_at(cand_x, cand_z, ref_feet_y=cur_feet + 0.45)

            if s_next is not None and s_next > cur_feet:
                dy = s_next - cur_feet
                slope_angle = math.atan2(dy, max(1e-4, ds))
                # Trigonometric incline projection: climb walkable slopes smoothly via cos(theta)
                if slope_angle <= math.radians(68.0) and dy <= 0.85 and not _body_collides(cand_x, s_next + 0.78, cand_z):
                    cos_t = max(0.35, math.cos(slope_angle))
                    step_x = px + (cand_x - px) * cos_t
                    step_z = pz + (cand_z - pz) * cos_t
                    s_proj = _spline_footprint_height_at(step_x, step_z, ref_feet_y=cur_feet)
                    if s_proj is None:
                        s_proj = s_next
                    if not _body_collides(step_x, s_proj + 0.78, step_z):
                        if is_x:
                            px = step_x
                        else:
                            pz = step_z
                        py = max(py, s_proj + 0.78)
                        state._fps_on_ground = True
                        if float(state._fps_vel_y) < 0.0:
                            state._fps_vel_y = 0.0
                        return
                elif s_next <= cur_feet + 1.65:
                    # Steep road slope wall intersecting player body: block penetration instead of walking through
                    wall_contact = True
                    if is_x:
                        wall_nx = -1.0 if axis_vel > 0.0 else 1.0
                    else:
                        wall_nz = -1.0 if axis_vel > 0.0 else 1.0
                    return

            if s_wall is not None and (cur_feet + 0.25) < s_wall <= (cur_feet + 1.25) and (s_wall - cur_feet) > 0.85:
                wall_contact = True
                if is_x:
                    wall_nx = -1.0 if axis_vel > 0.0 else 1.0
                else:
                    wall_nz = -1.0 if axis_vel > 0.0 else 1.0
                return

            if not _body_collides(cand_x, py, cand_z):
                if not sneaking or not state._fps_on_ground or _has_ground_support(cand_x, py, cand_z):
                    if is_x:
                        px = cand_x
                    else:
                        pz = cand_z
            elif not sneaking and state._fps_on_ground and not _body_collides(cand_x, py + 0.52, cand_z):
                if is_x:
                    px = cand_x
                else:
                    pz = cand_z
                py += 0.52
            else:
                wall_contact = True
                if is_x:
                    wall_nx = -1.0 if axis_vel > 0.0 else 1.0
                else:
                    wall_nz = -1.0 if axis_vel > 0.0 else 1.0

        nx = px + eff_vx * dt
        if _chunk_ready(nx, py, pz):
            _try_horizontal_step(nx, pz, eff_vx, True)

        nz = pz + eff_vz * dt
        if _chunk_ready(px, py, nz):
            _try_horizontal_step(px, nz, eff_vz, False)

        # Source PM_ClipVelocity + Half-Life wallstrafing tangent re-try + TopologicalGyrocompass
        wall_riding = False
        if wall_contact and not sneaking and wish_len > 1e-3:
            w_nlen = max(1e-6, math.hypot(wall_nx, wall_nz))
            wnx_u, wnz_u = wall_nx / w_nlen, wall_nz / w_nlen
            backoff = svx * wnx_u + svz * wnz_u
            if backoff < 0.0:
                svx -= wnx_u * backoff
                svz -= wnz_u * backoff
            # Cap Half-Life wallstrafe speed smoothly at 11.5 m/s and re-project position along tangent
            t_spd = math.hypot(svx, svz)
            if t_spd > 11.5:
                svx *= 11.5 / t_spd
                svz *= 11.5 / t_spd
            nx_t = px + svx * dt * 0.5
            nz_t = pz + svz * dt * 0.5
            if _chunk_ready(nx_t, py, pz) and not _body_collides(nx_t, py, pz):
                px = nx_t
            if _chunk_ready(px, py, nz_t) and not _body_collides(px, py, nz_t):
                pz = nz_t
            if not state._fps_on_ground:
                wall_riding = True
                try:
                    if not hasattr(state, "_gyrocompass"):
                        from src.core.topological_gyrocompass import TopologicalGyrocompass
                        state._gyrocompass = TopologicalGyrocompass(state_dim=3)
                    with torch.no_grad():
                        dx_t = torch.tensor([[svx * dt, float(state._fps_vel_y) * dt, svz * dt]], dtype=torch.float32)
                        n_t = torch.tensor([[wnx_u, 0.0, wnz_u]], dtype=torch.float32)
                        spin_t = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
                        prec = state._gyrocompass.precess_torque(dx_t, n_t, spin_t)
                        px_p = px + float(prec[0, 0].item()) * 0.45
                        pz_p = pz + float(prec[0, 2].item()) * 0.45
                        if _chunk_ready(px_p, py, pz_p) and not _body_collides(px_p, py, pz_p):
                            px, pz = px_p, pz_p
                except Exception:
                    pass
                # Reduced gravity along coherent wall surface while riding
                state._fps_vel_y = max(-1.1, float(state._fps_vel_y) - 3.5 * dt)
            else:
                state._fps_vel_y = max(-20.0, float(state._fps_vel_y) - 16.0 * dt)
        else:
            state._fps_vel_y = max(-20.0, float(state._fps_vel_y) - 16.0 * dt)

        state._fps_vel_x = svx
        state._fps_vel_z = svz

        if (state._fps_on_ground or wall_riding) and keys.just_pressed(KeyCode.Space):
            state._fps_vel_y = 5.8
            state._fps_on_ground = False
            if wall_riding:
                # Wall-jump kick off the normal without clipping
                kick_x = px + wall_nx * 0.22
                kick_z = pz + wall_nz * 0.22
                if not _body_collides(kick_x, py, kick_z):
                    px, pz = kick_x, kick_z

        eff_vy = float(state._fps_vel_y)
        if gen_loaded and abs(eff_vy) > 0.1:
            sy_dir = 1.0 if eff_vy > 0.0 else -1.0
            for probe_d, p_scale in ((8.0, 0.55), (4.0, 0.25)):
                if not _chunk_ready(px, py + sy_dir * probe_d, pz):
                    eff_vy *= p_scale
                    break
        ny = py + eff_vy * dt
        prev_feet_y = py - 0.78
        next_feet_y = ny - 0.78
        s_y_now = _spline_footprint_height_at(px, pz, ref_feet_y=prev_feet_y)
        swept_hit = (
            s_y_now is not None
            and float(state._fps_vel_y) <= 0.0
            and (
                (s_y_now - 0.75) <= next_feet_y <= (s_y_now + 0.16)
                or (prev_feet_y >= (s_y_now - 0.35) and next_feet_y <= (s_y_now + 0.16))
            )
        )
        if swept_hit:
            # Smoothly ride the curved B-spline road surface without 0.52m step-up pops or frame tunneling
            py = s_y_now + 0.78
            state._fps_on_ground = True
            state._fps_vel_y = 0.0
        elif not _chunk_ready(px, ny, pz):
            # Hold gently at loaded chunk boundary while streaming vertical chunks below/above
            state._fps_vel_y = 0.0
        elif not _body_collides(px, ny, pz):
            py = ny
            state._fps_on_ground = False
        else:
            if state._fps_vel_y < 0.0:
                state._fps_on_ground = True
            state._fps_vel_y = 0.0

    state._fps_pos = [px, py, pz]

    # Landscape searching (KeyCode.KeyG): Willmore/Ricci attractor scan + JourneyTopoRadar waypoint
    if keys.just_pressed(KeyCode.KeyG):
        try:
            vx_c, vy_c, vz_c = int(round(px / vs)), int(round(py / vs)), int(round(pz / vs))
            local_bounds = (vx_c - 20, vx_c + 20, vy_c - 12, vy_c + 16, vz_c - 20, vz_c + 20)
            attractors = _find_ricci_attractor_targets(occ, state.graph.blocks, bounds=local_bounds)
            if attractors:
                state._ricci_targets = attractors
                state._ricci_target_idx = min(1, len(attractors) - 1)
                tx_a, ty_a, tz_a = attractors[0]
                if state.engine is not None and hasattr(state.engine, "radar"):
                    state.engine.radar.record_death_fossil(
                        "landscape_probe", (float(tx_a) * vs, float(ty_a) * vs, float(tz_a) * vs), "ricci_landmark"
                    )
                state._last_landscape_search = (float(tx_a) * vs, float(ty_a) * vs, float(tz_a) * vs)
                logging.info("[Landscape Search] Nearest Ricci/Willmore landmark at (%.1fm, %.1fm, %.1fm)", tx_a * vs, ty_a * vs, tz_a * vs)
        except Exception:
            pass

    # Place / mine blocks via fine-voxel DDA raycast (Right-click or E = place, Left-click while locked or Q/F = mine/destroy)
    place_req = bool(mouse_btns.just_pressed(MouseButton.Right()) or keys.just_pressed(KeyCode.KeyE))
    break_req = bool(left_click_mine or keys.just_pressed(KeyCode.KeyQ) or keys.just_pressed(KeyCode.KeyF))
    if place_req or break_req:
        from src.ui.voxelboxter_simulation import Block
        eye_y_ray = py - (0.14 if sneaking else 0.0)
        rx = -math.sin(yaw) * math.cos(pitch)
        ry = math.sin(pitch)
        rz = -math.cos(yaw) * math.cos(pitch)
        prev_cell = None
        hit_cell = None
        for step_i in range(1, 56):
            dist = step_i * 0.08
            cx_i = int(round((px + rx * dist) / vs))
            cy_i = int(round((eye_y_ray + ry * dist) / vs))
            cz_i = int(round((pz + rz * dist) / vs))
            c = (cx_i, cy_i, cz_i)
            if c in occ:
                hit_cell = c
                break
            prev_cell = c
        if place_req and prev_cell is not None and prev_cell not in occ:
            # Never place a block overlapping the player's own AABB
            p_cell_x = int(round(px / vs))
            p_cell_z = int(round(pz / vs))
            p_y0 = int(round((py - 0.78) / vs))
            p_y1 = int(round((py + 0.06) / vs))
            overlaps_self = (
                abs(prev_cell[0] - p_cell_x) <= 0
                and abs(prev_cell[2] - p_cell_z) <= 0
                and (p_y0 <= prev_cell[1] <= p_y1)
            )
            if not overlaps_self:
                sel_idx = int(getattr(state, "_selected_hotbar_slot", 2)) % len(_HOTBAR_SPECS)
                sel_mid = _HOTBAR_SPECS[sel_idx][0]
                state.graph.add_block(
                    Block(
                        local_cell=prev_cell,
                        rotation=(0, 0, 0, 1),
                        material_id=sel_mid,
                        health=150.0,
                        parent_id="player_bridge",
                        tags=["bridge", "cantilever"],
                        public_domain_tags=["voxelboxter", "bridge"],
                    )
                )
                ck_hit = (prev_cell[0] // 32, prev_cell[1] // 32, prev_cell[2] // 32)
                if getattr(state, "_pybevy_meshes_spawned", False):
                    dirty_set = getattr(state, "_dirty_cubic_chunks", None)
                    if dirty_set is None:
                        dirty_set = set()
                    dirty_set.add(ck_hit)
                    state._dirty_cubic_chunks = dirty_set
                state.mesh_dirty = True
        elif break_req and hit_cell is not None and hit_cell in state.graph.blocks:
            hit_blk = state.graph.blocks.get(hit_cell)
            hit_tags = getattr(hit_blk, "tags", ()) if hit_blk is not None else ()
            is_unbreakable_road = (
                getattr(hit_blk, "parent_id", "") == "p2p_patch_road"
                or "p2p_road" in hit_tags
                or "bspline_road" in hit_tags
            )
            if not is_unbreakable_road:
                # CREATION: instant destruction (1.0); PLAY: progressive MultiMineMemory (0.55/hit -> 2 hits)
                dmg = 1.0 if state.mode == EngineMode.CREATION else 0.55
                mined = False
                if state.engine is not None and hasattr(state.engine, "multi_mine"):
                    try:
                        mined = bool(
                            state.engine.multi_mine.mine_block(
                                hit_cell,
                                dmg,
                                octree=getattr(state.engine, "terrain_octree", None),
                                graph=state.graph,
                                inventory=state.local_inventory,
                            )
                        )
                    except Exception:
                        mined = False
                if not mined and state.mode == EngineMode.CREATION:
                    state.graph.blocks.pop(hit_cell, None)
                    mined = True
                if mined:
                    ck_hit = (hit_cell[0] // 32, hit_cell[1] // 32, hit_cell[2] // 32)
                    if getattr(state, "_pybevy_meshes_spawned", False):
                        dirty_set = getattr(state, "_dirty_cubic_chunks", None)
                        if dirty_set is None:
                            dirty_set = set()
                        dirty_set.add(ck_hit)
                        state._dirty_cubic_chunks = dirty_set
                    state.mesh_dirty = True

    # Decay transient thermal load smoothly on the main loop; all chunk generation + greedy
    # meshing runs asynchronously in _background_chunk_streamer_loop to eliminate vertical/horizontal stalls.
    if getattr(state, "_pybevy_meshes_spawned", False):
        from src.core.hardware_monitor import HardwareMonitor
        hm = HardwareMonitor.get_instance()
        if hm.p_waste > 0.0 and getattr(hm, "thermal_source", "") == "restless_500ms_thermal_guard":
            hm.update_thermodynamics(
                p_waste=hm.p_waste * 0.85,
                p_cool_max=hm.p_cool_max,
                thermal_runaway=False,
                eta_stack=hm.eta_stack,
                source="restless_500ms_thermal_guard",
            )

    cam_eye_y = py - (0.14 if (sneaking and not state._fps_noclip) else 0.0)
    look_x = px - math.sin(yaw) * math.cos(pitch)
    look_y = cam_eye_y + math.sin(pitch)
    look_z = pz - math.cos(yaw) * math.cos(pitch)

    cam_bits = None
    for ent, tr in q_cam:
        cam_bits = ent.to_bits()
        new_tr = Transform.from_xyz(float(px), float(cam_eye_y), float(pz)).looking_at(
            Vec3(float(look_x), float(look_y), float(look_z)), Vec3.Y
        )
        tr.translation = new_tr.translation
        tr.rotation = new_tr.rotation

    agent_ent = getattr(state, "_agent_entity", None)
    walker_path = getattr(state, "_walker_path", None)
    fauna_agent = getattr(state, "_fauna_agent", None)
    fauna_isn = getattr(state, "_fauna_isn", None)
    if agent_ent is not None and walker_path and fauna_agent is not None and fauna_isn is not None:
        fauna_isn.step_population(fauna_agent, external_stimulus=0.05, local_gyroid_potential=0.1, dt=dt)
        step_speed = 8.0 + 4.0 * min(2.0, float(fauna_agent.excitation_level))
        cursor = float(getattr(state, "_walker_cursor", 0.0)) + step_speed * dt
        if int(cursor) >= len(walker_path) - 1:
            ricci_targets = getattr(state, "_ricci_targets", [(0, 2, 0)])
            t_idx = (int(getattr(state, "_ricci_target_idx", 0)) + 1) % max(1, len(ricci_targets))
            state._ricci_target_idx = t_idx
            end_pt = walker_path[-1]
            cur_cell = (int(round(end_pt[0])), int(round(end_pt[1])), int(round(end_pt[2])))
            occ = set(state.graph.blocks.keys())
            bounds = getattr(state, "_patch_bounds", (-10, 10, -6, 10, -10, 10))
            state._walker_path = _compute_grounded_ricci_path(occ, cur_cell, ricci_targets[t_idx], bounds=bounds)
            walker_path = state._walker_path
            cursor = 0.0
        state._walker_cursor = cursor

        i0 = min(int(cursor), len(walker_path) - 1)
        i1 = min(i0 + 1, len(walker_path) - 1)
        frac = cursor - float(i0)
        p0, p1 = walker_path[i0], walker_path[i1]
        wx = (p0[0] * (1.0 - frac) + p1[0] * frac) * vs
        wy = (p0[1] * (1.0 - frac) + p1[1] * frac) * vs - 0.13
        wz = (p0[2] * (1.0 - frac) + p1[2] * frac) * vs
        fauna_agent.position = (wx, wy, wz)

        agent_bits = agent_ent.to_bits()
        for ent, tr in q_transforms:
            if ent.to_bits() == agent_bits and ent.to_bits() != cam_bits:
                tr.translation = Vec3(float(wx), float(wy), float(wz))
                break

def update_abeb_intake_system(
    query_batteries: 'Query[(AirBreathingBattery, Transform)]',
    state: 'Res[PatchStateResource]'
):
    """
    ECS System: Evaluates battery positions against voxel occlusion (Fossilized Topology).
    If buried inside a voxel, Phase Alignment collapses and the battery is choked.
    """
    with state.lock:
        for battery, transform in query_batteries:
            pos = transform.translation
            block_coords = (int(pos.x), int(pos.y), int(pos.z))
            
            # Simple occlusion probe against the StructuralGraph
            if hasattr(state, 'graph') and block_coords in getattr(state.graph, 'blocks', {}):
                battery.intake_efficiency = 0.0
                battery.is_choked = True
            else:
                telemetry_boost = max(0.5, min(1.5, getattr(state, 'fingerprint_energy', 1.0)))
                battery.intake_efficiency = 1.0 * telemetry_boost
                battery.is_choked = False

def process_abeb_power_cycle(
    query_vehicles: 'Query[(AirBreathingBattery, VehicleEngine)]',
    time_delta: float = 0.016
):
    """
    ECS System: Simulates the oxidation power cycle via Prime Resonance generation.
    """
    for battery, engine in query_vehicles:
        if getattr(battery, '_prime_ladder_cache', None) is None:
            from src.core.invariants import get_prime_ladder
            battery._prime_ladder_cache = get_prime_ladder(max(4, battery.num_resonance_channels)).float()

        if not battery.is_choked:
            harmonic_multiplier = (torch.sum(battery._prime_ladder_cache) / battery.num_resonance_channels).item()
            generated_energy = battery.ambient_generation_rate * battery.intake_efficiency * time_delta
            battery.current_charge = min(battery.max_charge, battery.current_charge + (generated_energy * (1.0 + (0.01 * harmonic_multiplier))))
        else:
            if engine.throttle > 0.0 and battery.stored_oxygen_reserve > 0.0:
                battery.stored_oxygen_reserve = max(0.0, battery.stored_oxygen_reserve - (1.0 * time_delta))
                battery.current_charge = min(battery.max_charge, battery.current_charge + (0.5 * time_delta))

        required_power = engine.base_power_consumption * engine.throttle * time_delta
        if battery.current_charge >= required_power:
            battery.current_charge -= required_power
            engine.is_operational = True
        else:
            engine.is_operational = False
            if engine.throttle > 0.0:
                logging.debug("[ABEB Power System] Battery exhausted! Engine brownout (Lazarus Transition) triggered.")


def abeb_lifecycle_system(state: 'ResMut[PatchStateResource]'):
    """
    PyBevy 0.3+ ECS System bridging PatchStateResource to ABEB intake/power simulation
    and VoxelboxterEngine tick progression without requiring Rust-side custom components.
    """
    if state.engine is not None:
        state.engine.tick(0.016)


def _audit_and_execute_voxel_command(state: Any, code: str, is_exec: bool = False) -> Dict[str, Any]:
    """
    Audits and executes untrusted /eval or /exec code strictly inside the out-of-process
    UnsafeIsolationSandbox via ResonantSVNNOracle.audit_untrusted_code_and_state().
    Never executes raw exec()/eval() inside the parent CPython heap.
    """
    svnn_oracle = getattr(state, "svnn_oracle", None)
    if svnn_oracle is None:
        logging.warning("[SVNN Oracle Refusal] Sandbox unavailable; refusing in-process execution.")
        return {"executed": False, "blocked": True, "audit": {}, "result": None}

    import hashlib
    hidden_dim = int(getattr(svnn_oracle, "hidden_dim", 32) or 32)
    digest = hashlib.blake2s(code.encode("utf-8"), digest_size=32).digest()
    vals = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(hidden_dim)]
    voxel_state = torch.tensor(vals, dtype=torch.float32).view(1, 1, hidden_dim)

    wrapped_code = code if ("def run_flow" in code or is_exec) else f"def run_flow(payload):\n    return ({code})\n"
    audit_res = svnn_oracle.audit_untrusted_code_and_state(
        code=wrapped_code,
        voxel_state=voxel_state,
        entry_fn="run_flow",
    )
    sb = audit_res.get("sandbox_result", {}) if isinstance(audit_res, dict) else {}
    if audit_res.get("escape_blocked", False) or sb.get("status") == "BLOCKED_ESCAPE_ATTEMPT":
        violations = sb.get("audit", {}).get("violations", ["escape_attempt"])
        logging.warning(f"[SVNN Oracle Refusal] Blocked unsafe {'exec' if is_exec else 'eval'}: {violations}")
        return {"executed": False, "blocked": True, "audit": audit_res, "result": None}

    return {
        "executed": sb.get("status") in ("EXECUTED", "NO_ENTRYPOINT"),
        "blocked": False,
        "audit": audit_res,
        "result": sb.get("result"),
    }


def monitor_chat_system(state: 'ResMut[PatchStateResource]'):
    """
    ECS System: Polls the chat queue and applies the SVNN Oracle for 
    constructive subversion vs hostility. Soft censors hostile voxels.
    """
    with state.lock:
        while state.chat_queue:
            chat_voxel_embed = state.chat_queue.pop(0)
            
            # If the chat message is a string command (simulated by checking if it's a string, though it's typically an embed)
            # We'll allow strings in the queue for the command parser
            if isinstance(chat_voxel_embed, str):
                cmd = chat_voxel_embed.strip()
                role = state.permissions.get_role(state.local_peer_id)
                if cmd.startswith("/addon"):
                    if role in (Role.ADMIN, Role.BUILDER):
                        # Trigger Addon Maker modal (simulated)
                        logging.info("[Unified Terminal] Addon Maker modal triggered. Enter dimensions or splines.")
                        # Example command parsing: /addon bspline 10 10 10
                        parts = cmd.split()
                        if len(parts) >= 2 and parts[1] == "node":
                            toggle_physical_node_editor(state, force_open=True)
                        elif len(parts) >= 2 and parts[1] == "bspline":
                            try:
                                # /addon bspline [latent_dim]
                                latent_dim = int(parts[2]) if len(parts) > 2 else 3
                                new_layer = BSplineCompiledMod(f"CompiledMod_{time.time()}", latent_dim=latent_dim)
                                
                                # Use the exact delta engine logic
                                if state.routine.try_add_layer(new_layer, state.local_inventory):
                                    state.graph.dirty = True
                                    logging.info(f"[Unified Terminal] Added mathematically compiled B-Spline mod (Latent Dim: {latent_dim}). Mass deducted.")
                                else:
                                    logging.warning(f"[Unified Terminal] Insufficient mass to add compiled mod layer.")
                            except ValueError:
                                logging.warning("[Unified Terminal] Invalid parameters for compiled mod.")
                        elif len(parts) >= 2 and parts[1] == "abeb":
                            logging.info("[Unified Terminal] AirBreathingBattery (ABEB) attached to targeted vehicle construct via DAQUF integration.")
                    else:
                        logging.warning("[Unified Terminal] Permission Denied. Need ADMIN or BUILDER for Addon Maker.")
                elif cmd == "/play":
                    switch_game_mode(state, EngineMode.PLAY)
                elif cmd == "/create":
                    switch_game_mode(state, EngineMode.CREATION)
                elif cmd.startswith("/copy"):
                    text_to_copy = cmd[5:].strip() or state.admin_password_tooltip
                    if "voynich:" in text_to_copy.lower() or "alien:" in text_to_copy.lower():
                        logging.warning("[Unified Terminal] Alien / Voynich script is topologically sealed and non-copyable.")
                    else:
                        try:
                            import tkinter as tk
                            r = tk.Tk()
                            r.withdraw()
                            r.clipboard_clear()
                            r.clipboard_append(text_to_copy)
                            r.update()
                            r.destroy()
                        except Exception:
                            pass
                        logging.info(f"[Unified Terminal] Copied selectable text to clipboard ({len(text_to_copy)} chars).")
                elif cmd in ("/admin_info", "/jei_admin", "/password_files"):
                    logging.info(f"\n{state.admin_password_tooltip}")
                elif cmd.startswith("/login "):
                    pw = cmd[7:].strip()
                    from src.safety.hardware_fingerprint import verify_node_account
                    if verify_node_account(passphrase=pw):
                        state.permissions.roles[state.local_peer_id] = Role.ADMIN
                        logging.info("[Security] Argon2id Option-D passphrase verified. Elevated to Role.ADMIN.")
                    else:
                        logging.warning("[Security] Argon2id Option-D passphrase verification failed.")
                elif cmd.startswith("/airgap"):
                    from src.safety.pqc_crypto import CryptographicCircuitBreaker
                    cb = CryptographicCircuitBreaker.get_instance()
                    arg = cmd[7:].strip().lower()
                    if arg in ("off", "reset"):
                        st_cb = cb.reset_airgap()
                    else:
                        st_cb = cb.engage_airgap("VOXELBOXTER_OPERATOR_COMMAND")
                    logging.info(f"[Security] Cryptographic Circuit-Breaker status: {st_cb}")
                elif cmd.startswith("/eval "):
                    if role in (Role.ADMIN, Role.BUILDER):
                        expr = cmd[6:].strip()
                        try:
                            out = _audit_and_execute_voxel_command(state, expr, is_exec=False)
                            if out["executed"]:
                                logging.info(f"[Sovereign Scripting] Evaluated: {expr} -> {out['result']}")
                        except Exception as e:
                            logging.error(f"[Sovereign Scripting] Eval Error: {e}")
                    else:
                        logging.warning("[Unified Terminal] Permission Denied. Need ADMIN or BUILDER for eval.")
                elif cmd.startswith("/exec "):
                    if role in (Role.ADMIN, Role.BUILDER):
                        stmt = cmd[6:].strip()
                        try:
                            out = _audit_and_execute_voxel_command(state, stmt, is_exec=True)
                            if out["executed"]:
                                logging.info(f"[Sovereign Scripting] Executed: {stmt}")
                        except Exception as e:
                            logging.error(f"[Sovereign Scripting] Exec Error: {e}")
                    else:
                        logging.warning("[Unified Terminal] Permission Denied. Need ADMIN or BUILDER for exec.")
                continue # Skip oracle for explicit commands

            if isinstance(chat_voxel_embed, torch.Tensor) and chat_voxel_embed.dim() == 2:
                chat_voxel_embed = chat_voxel_embed.unsqueeze(0)
                
            # Maintain a rolling window for chat history (last 50 messages)
            state.chat_history.append(chat_voxel_embed)
            if len(state.chat_history) > 50:
                state.chat_history.pop(0)
                
            subversion, toxicity = state.svnn_oracle(chat_voxel_embed, chat_history=state.chat_history)
            subv_val = subversion.item()
            tox_val = toxicity.item()
            
            if tox_val > 0.05: # S-VNN Noise threshold
                # Flagged for toxicity. Map to Sovereign Exemption Tokens.
                y_tensor = chat_voxel_embed.repeat(10, 1) if chat_voxel_embed.dim() == 2 else chat_voxel_embed.unsqueeze(0).repeat(10, 1)
                z_tensor = harvest_honest_jitter(y_tensor.shape, scaled=False)
                u_dirs = state.pca_mapper.fit_transform(z_tensor, y_tensor)
                
                if u_dirs is not None and u_dirs.shape[1] > 0:
                    exemption_token = u_dirs[:, 0]
                    if exemption_token.shape[0] >= state.red_team_proj.hidden_dim:
                        exemption_token = exemption_token[:state.red_team_proj.hidden_dim]
                    else:
                        pad = torch.zeros(state.red_team_proj.hidden_dim - exemption_token.shape[0])
                        exemption_token = torch.cat([exemption_token, pad])
                        
                    state.red_team_proj.register_failure_mode(exemption_token)
                    token_obj = state.pca_mapper.generate_sovereign_exemption_token(exemption_token, chat_voxel_embed)
                    logging.info(f"[Voxelblockter] Toxic voxel flagged (Tox: {tox_val:.2f}, Subv: {subv_val:.2f}). Registered Sovereign Exemption Token (Honesty: {token_obj.honesty_score:.2f}).")
                else:
                    logging.warning("[Voxelblockter] Toxic voxel flagged, but failed to extract exemption token.")
            elif subv_val > 0.01:
                logging.info(f"[Voxelblockter] Constructive subversion allowed (Tox: {tox_val:.2f}, Subv: {subv_val:.2f}).")

def _load_worldgen_from_args_and_env(args: argparse.Namespace) -> dict:
    cfg: dict = {}
    raw_json = getattr(args, "worldgen_json", None) or os.environ.get("VOXELBOXTER_WORLDGEN_JSON")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                cfg.update(parsed)
        except Exception as exc:
            logging.warning("Ignoring invalid worldgen JSON: %s", exc)
    preset = getattr(args, "preset", None) or os.environ.get("VOXELBOXTER_WORLDGEN_PRESET")
    if preset:
        cfg["preset"] = preset
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = os.environ.get("VOXELBOXTER_WORLDGEN_SEED")
    if seed is not None:
        cfg["seed"] = seed
    return cfg


def run_client(
    worldgen_config: dict = None,
    api_url: str = None,
    auto_play: bool = False,
    headless: bool = False,
    headless_ticks: int = 3,
    lightweight: bool = False,
) -> dict:
    """
    Ordered Voxelboxter Client entrypoint:
    1. Resolves backend API URL.
    2. Initializes PatchStateResource and runs staged boot_sequence (handshake -> silicon -> engine -> worldgen).
    3. Starts telemetry daemon ONLY after boot_sequence reaches RUNNING.
    4. Runs PyBevy app if available and not headless; otherwise runs bounded headless simulation ticks cleanly.
    """
    resolved_api = resolve_api_url(api_url)
    state = PatchStateResource(
        api_url=resolved_api,
        worldgen_config=worldgen_config,
        lightweight=lightweight,
    )
    boot_report = state.boot_sequence(worldgen_config=worldgen_config, probe_backend=True)

    if not pybevy or headless:
        logging.info(
            "[Voxelboxter] Running in headless simulation mode (pybevy_available=%s, ticks=%d).",
            pybevy is not None,
            headless_ticks,
        )
        if pybevy is not None:
            app = App()
            app.add_plugins(MinimalPlugins())
            app.insert_resource(state)
            app.add_systems(Startup, setup_scene)
            app.add_systems(Update, (simulate_engine, render_dirty_chunks, monitor_chat_system, abeb_lifecycle_system))
            for _ in range(max(1, int(headless_ticks))):
                app.update()
        else:
            for _ in range(max(1, int(headless_ticks))):
                if state.engine is not None:
                    state.engine.tick(0.016)
        state.stop_event.set()
        return boot_report

    window_plugin = WindowPlugin(
        primary_window=Window(
            title=f"Voxelboxter - {state.worldgen_config.preset} (seed {state.worldgen_config.seed})",
            resolution=WindowResolution(1280, 720),
        )
    )
    
    # Start the async networking & background chunk streaming daemons AFTER boot_sequence completes
    daemon = threading.Thread(target=fetch_telemetry_loop, args=(state,), daemon=True, name="VoxelboxterTelemetry")
    daemon.start()

    def _background_chunk_streamer_loop(st: PatchStateResource):
        import math
        from src.ui.voxelboxter_simulation import StructuralGraph
        from src.core.hardware_monitor import (
            HardwareMonitor,
            has_compute_affordance,
            enforce_500ms_restless_thermal_guard,
        )
        stream_wait = 0.02
        while not st.stop_event.wait(stream_wait):
            if not getattr(st, "_pybevy_meshes_spawned", False):
                stream_wait = 0.12
                continue
            if st.engine is None or not hasattr(st.engine, "world_generator"):
                stream_wait = 0.12
                continue
            hm = HardwareMonitor.get_instance()
            if hm.thermal_runaway or not has_compute_affordance(ComputeAffordanceType.SILICON):
                st.stop_event.wait(1.0)
                continue
            pos = getattr(st, "_fps_pos", [-14.0, 1.05, 0.0])
            pcx = int(math.floor(pos[0] / 16.0))
            pcy = int(math.floor(pos[1] / 16.0))
            pcz = int(math.floor(pos[2] / 16.0))
            yaw_cur = float(getattr(st, "_fps_yaw", 0.0))
            pitch_cur = float(getattr(st, "_fps_pitch", 0.0))
            targets = []
            with st.lock:
                gen_chunks = getattr(st, "_generated_cubic_chunks", set())
                if len(gen_chunks) > 220:
                    gen_chunks = {
                        ck_g for ck_g in gen_chunks
                        if max(abs(ck_g[0] - pcx), abs(ck_g[1] - pcy), abs(ck_g[2] - pcz)) <= 4
                    }
                    st._generated_cubic_chunks = gen_chunks
                vel_y_cur = float(getattr(st, "_fps_vel_y", 0.0))
                mdir = getattr(st, "_recent_move_dir", [1.0, 0.0, 0.0])
                mx_d, my_d, mz_d = float(mdir[0]), float(mdir[1]), float(mdir[2])
                if vel_y_cur < -1.0:
                    my_d = min(my_d, -0.75)
                elif vel_y_cur > 1.0:
                    my_d = max(my_d, 0.75)

                # Atmosphere/Air Tracer Raycast Fan (TracerOxygenAtmosphereEngine pattern):
                # Cast rays from eye through open air to find unloaded chunks directly in line of sight
                ray_pertinent: Dict[Tuple[int, int, int], float] = {}
                occ_snap = st.graph.blocks
                for d_yaw in (-0.55, -0.28, 0.0, 0.28, 0.55):
                    for d_pitch in (-0.28, 0.0, 0.28):
                        ry_a = yaw_cur + d_yaw
                        rp_a = max(-1.35, min(1.35, pitch_cur + d_pitch))
                        dx_r = -math.sin(ry_a) * math.cos(rp_a)
                        dy_r = math.sin(rp_a)
                        dz_r = -math.cos(ry_a) * math.cos(rp_a)
                        for step_m in range(4, 64, 4):
                            rx_w = pos[0] + dx_r * step_m
                            ry_w = pos[1] + dy_r * step_m
                            rz_w = pos[2] + dz_r * step_m
                            rck = (
                                int(math.floor(rx_w / 16.0)),
                                int(math.floor(ry_w / 16.0)),
                                int(math.floor(rz_w / 16.0)),
                            )
                            if rck not in gen_chunks:
                                # Prioritize visible unloaded chunks along open-air sightlines
                                score = -120.0 + float(step_m) + 18.0 * (abs(d_yaw) + abs(d_pitch))
                                prev_sc = ray_pertinent.get(rck)
                                if prev_sc is None or score < prev_sc:
                                    ray_pertinent[rck] = score
                                break
                            # Stop ray if it hits solid geometry in an already-loaded chunk
                            vx_i = int(round(rx_w * 2.0))
                            vy_i = int(round(ry_w * 2.0))
                            vz_i = int(round(rz_w * 2.0))
                            if (vx_i, vy_i, vz_i) in occ_snap:
                                break

                cand_offsets = []
                seen_ck = set()
                for rck, rscore in ray_pertinent.items():
                    if max(abs(rck[0] - pcx), abs(rck[1] - pcy), abs(rck[2] - pcz)) <= 4:
                        cand_offsets.append((rscore, rck))
                        seen_ck.add(rck)
                for dcy in (0, -1, 1, -2, 2):
                    for dcx in (0, -1, 1, -2, 2, -3, 3):
                        for dcz in (0, -1, 1, -2, 2, -3, 3):
                            if max(abs(dcx), abs(dcz)) > 3:
                                continue
                            ck = (pcx + dcx, pcy + dcy, pcz + dcz)
                            if ck not in gen_chunks and ck not in seen_ck:
                                dist2 = dcx * dcx + (dcy * dcy * 1.4) + dcz * dcz
                                fwd_dot = dcx * mx_d + dcy * my_d + dcz * mz_d
                                if max(abs(dcx), abs(dcy), abs(dcz)) <= 1:
                                    # Immediate 1-chunk shell always has top priority so walking never stalls
                                    cand_offsets.append((-500.0 + dist2 - 2.2 * fwd_dot, ck))
                                else:
                                    cand_offsets.append((dist2 - 2.2 * fwd_dot, ck))
                cand_offsets.sort(key=lambda item: item[0])
                for _, ck in cand_offsets[:2]:
                    gen_chunks.add(ck)
                    st._generated_cubic_chunks = gen_chunks
                    targets.append(ck)
                stream_wait = 0.02 if len(cand_offsets) > 2 else 0.15
                wg = st.engine.world_generator
                cfg_snap = st.worldgen_config
            if targets:
                tmp_graph = StructuralGraph()
                t_bg = time.perf_counter()
                added_total = 0
                for t_ck in targets:
                    added_total += wg.generate_cubic_chunk(
                        t_ck[0], t_ck[1], t_ck[2],
                        cfg_snap, tmp_graph, None, chunk_size=32,
                    )
                prebuilt_items = []
                if added_total > 0:
                    ao_focus = {
                        (pcx + dx, pcy + dy, pcz + dz)
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        for dz in (-1, 0, 1)
                    }
                    prebuilt_items = _build_binary_greedy_cubic_chunk_meshes(
                        tmp_graph.blocks,
                        tmp_graph.blocks,
                        chunk_size=32,
                        voxel_scale=0.5,
                        only_chunks=set(targets),
                        ao_chunks=ao_focus,
                    )
                enforce_500ms_restless_thermal_guard(
                    (time.perf_counter() - t_bg) * 1000.0,
                    silicon_engine=getattr(st.engine, "silicon_sovereignty", None),
                )
                if added_total > 0:
                    with st.lock:
                        st.graph.blocks.update(tmp_graph.blocks)
                        cbk = getattr(st, "_chunk_block_keys", None)
                        if cbk is not None:
                            for bkey in tmp_graph.blocks.keys():
                                cbk.setdefault((bkey[0] // 32, bkey[1] // 32, bkey[2] // 32), []).append(bkey)
                        pb_map = getattr(st, "_prebuilt_chunk_meshes", None)
                        if pb_map is None:
                            pb_map = {}
                            st._prebuilt_chunk_meshes = pb_map
                        for item in prebuilt_items:
                            pb_map[item[0]] = item
                        dirty_set = getattr(st, "_dirty_cubic_chunks", None)
                        if dirty_set is None:
                            dirty_set = set()
                        dirty_set.update(targets)
                        st._dirty_cubic_chunks = dirty_set
                        st.graph.dirty = False
                        st.mesh_dirty = True

    bg_streamer = threading.Thread(
        target=_background_chunk_streamer_loop, args=(state,), daemon=True, name="VoxelboxterChunkStreamer"
    )
    bg_streamer.start()

    @entrypoint
    def _build_voxelboxter_app(app: App) -> App:
        return (
            app.add_plugins(DefaultPlugins().set(window_plugin))
            .insert_resource(ClearColor(Color.srgb(0.16, 0.22, 0.30)))
            .insert_resource(state)
            .add_systems(Startup, setup_scene)
            .add_systems(Update, (simulate_engine, render_dirty_chunks, sync_pybevy_voxel_meshes, animate_pybevy_world_system, monitor_chat_system, abeb_lifecycle_system))
        )

    app = _build_voxelboxter_app()
    
    # Opt-in delayed PLAY mode switch (never forced by default)
    if auto_play:
        def delayed_mode_switch():
            if not state.stop_event.wait(5.0):
                switch_game_mode(state, EngineMode.PLAY)
        threading.Thread(target=delayed_mode_switch, daemon=True, name="VoxelboxterAutoPlay").start()
    
    logging.info("Launching Voxelboxter Dual Engine (preset=%s, seed=%s)...", state.worldgen_config.preset, state.worldgen_config.seed)
    try:
        app.run()
    finally:
        state.stop_event.set()
        if state.node_editor is not None:
            try:
                state.node_editor.stop()
            except Exception:
                pass
    return boot_report


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(description="Voxelboxter Dual Engine Client")
    parser.add_argument("--preset", type=str, default=None, help="Worldgen preset ID")
    parser.add_argument("--seed", type=str, default=None, help="Worldgen seed")
    parser.add_argument("--worldgen-json", type=str, default=None, help="JSON serialized worldgen config")
    parser.add_argument("--api-url", type=str, default=None, help="Backend API base URL")
    parser.add_argument("--auto-play", action="store_true", help="Automatically switch to PLAY mode after 5s")
    parser.add_argument("--headless", action="store_true", help="Run headless simulation boot without PyBevy window")
    parser.add_argument("--headless-ticks", type=int, default=3, help="Number of ticks in headless fallback mode")
    parser.add_argument("--lightweight", action="store_true", help="Lightweight initialization")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cli_args = _parse_cli_args()
    wg_cfg = _load_worldgen_from_args_and_env(cli_args)
    env_headless = os.environ.get("VOXELBOXTER_HEADLESS", "0").lower() in ("1", "true", "yes")
    env_auto_play = os.environ.get("VOXELBOXTER_AUTO_PLAY", "0").lower() in ("1", "true", "yes")
    run_client(
        worldgen_config=wg_cfg,
        api_url=cli_args.api_url,
        auto_play=bool(cli_args.auto_play or env_auto_play),
        headless=bool(cli_args.headless or env_headless),
        headless_ticks=cli_args.headless_ticks,
        lightweight=bool(cli_args.lightweight),
    )

"""
Dedicated DearPyGui Node Environment for Physical Scripting.
Implements Blender-style "Plug & Play" Dataflow Node Graph Architecture:
- Evaluates data dependency from right to left (pull) while streaming data left to right (push).
- Typed sockets: Vector (Blue), Float (Gray), Int/Bool (Green/Pink), Color (Yellow).
- Master Node Groups (reusable functions for bounding box, center of gravity, named attributes).
- Direct integration with core canonical subsystems:
  * PointerlessOctree & BooleanXORLayer for Chisels & Bits micro-voxel carving.
  * AddonRoutine & InventoryComponent for construct crafting and mass accounting.
  * VoxelboxterEngine, AirBreathingBattery (with Plasma Air Induction), and sleeve-valve combustion timings.
  * Delta-v (Delta_v = J / m) frame-by-frame impulse dynamics and collision severity tiers.
  * ValenceFunctional & EgoDeathThresholdMonitor for life and manifold hunger.
  * AdaptiveSkeletonHarness & EnemySubtype for procedural character rigs and enemy morphologies.
  * CarnotMobiusLedger & LeontiefGovernor for thermodynamic economy and admin shop clearance.
"""

import threading
import logging
import time
import math
from typing import Dict, Any, Callable, List, Tuple, Optional, Set, Union
from enum import Enum, auto
from dataclasses import dataclass, field
try:
    import dearpygui.dearpygui as dpg
    _HAS_DPG = True
except ImportError:
    dpg = None
    _HAS_DPG = False

import torch
import numpy as np

# Canonical engine and simulation imports
from src.ui.voxelboxter_simulation import (
    StructuralGraph, Block, SliderSettings, InventoryComponent,
    Role, PermissionsManager, RigidBody, Propulsor, PowerConsumer,
    Weapon, VehicleController, AirBreathingBattery, VehicleEngine,
    EnvironmentalAtmosphere, PointerlessOctree, VoxelboxterEngine
)
from src.core.structural_blueprints import (
    AddonLayer, AddonRoutine, BooleanXORLayer,
    MangostienBSplineMod, DarkMatterAttractorLayer
)
from src.core.adaptive_skeleton_harness import (
    AdaptiveSkeletonHarness, AmbulatoryClass, EnemySubtype
)
from src.core.yield_criteria import DruckerPragerProjection, MohrCoulombProjection
from src.core.valence_drive import ValenceFunctional
from src.core.archetype_engines import EgoDeathThresholdMonitor
from src.core.carnot_mobius_ledger import CarnotMobiusLedger
from src.core.leontief_governor import LeontiefGovernor
from src.core.honest_jitter import harvest_honest_jitter
from src.core.hardware_monitor import has_headroom
from src.p2p.bonfire_consensus import BonfireNomadicRing
from src.p2p.freenet_ws_client import FreenetClient
from src.p2p.zk_aggregator import ZKAggregator
from src.surrogates.calm_predictor import CALM
from src.environment.cleanroom_mechanics import (
    JourneyTopoRadar, ResourceDistributionInspector, MultiMineMemory,
    MekanismProcessingPipeline, NutritionalDiversityTracker,
    RedNet16BundledCable, CompositeVoxelConduit,
    TransportBeltSegment, DirectionalInserter,
    AeronauticContraption, FaunaGeneticsComponent,
    ExpandedInventorySystem, MobProperties,
    SEMElectrochemicalExtractor, ItemStack,
    FluidStack, GasStack, InfernalAffix,
    RotationalKineticNetwork, RotationalNode,
    ModularTool, ToolMaterial, ToolPartType, MaterialTrait, SmelterySystem,
    RusticDelightManager, FermentationBarrel,
    JadeRaycastInspector, FastMapBlockState,
    WaystonesNetwork, WaystoneNode, LootrContainerManager,
    EasyAnvilsSystem, AllTheHeadsRegistry,
    EnchantmentIndustryPipeline, ClimateRiverSegment, RiverBiomeType,
    CombatNouveauProfile, WeaponCategory, HotbarSwapper,
    ProjectEEMCSolver, DiegeticCauldron,
    DistinctPotionProfile, ActiveEffectInsight,
    MultipartVoxelCell, SubgridRotationalWireHarness,
    BagOfHolding, BagTier, IC2CropGenome, GiantCropCluster, FoodQualityTier,
    GasTubeTier, GasDumpingMode, MekanismScubaTank, RotaryCondensentrator,
    TracerOxygenAtmosphereEngine, U1GaugeAtmosphereBridge,
    ModularWeaponBayesianNetwork, WeaponComponentConfig, ArmorConfig,
    PhysicalNodeOntology, PhysicalCollider, DataProjectile,
    ShootingDataModule, SpewingDataModule, CausalityClock50Hz,
    KeyEmulationBus, PhysicalLogicGate, PhysicalLogicGateType,
    PurgatoryBufferMap, RadiantAStarPathfinder, NodePrototype,
    OoliteWorldScriptManager, GridSovereigntyGovernor,
    TensorGridSpacetime, HolographicBoundaryScreen, MorphicFieldEngine,
    ChromataStreamlineTracer, GeometrizePrimitiveDecomposer,
    GeometricPrimitive, PrimitiveType
)

logger = logging.getLogger(__name__)


# =========================================================================
# 1. BLENDER-STYLE DATAFLOW SOCKETS & WIRE ARCHITECTURE
# =========================================================================

class SocketType(Enum):
    VECTOR = auto()    # Blue: 3D Directional/Position data [X, Y, Z]
    FLOAT = auto()     # Gray: Single numerical scalar (Friction, Hardness, Delta-v, Mass)
    INT = auto()       # Green: Discrete integer counting number (Material ID, Iterations)
    BOOLEAN = auto()   # Pink: True/False toggle switch
    COLOR = auto()     # Yellow: Color / RGBA 4-element vector


class DifficultyMode(Enum):
    PEACEFUL = "PEACEFUL"
    SURVIVAL = "SURVIVAL"
    HARSH = "HARSH"
    ENTROPIC = "ENTROPIC"


@dataclass
class ResourceProperties:
    name: str
    material_id: int
    density: float = 2500.0          # kg/m^3
    hardness: float = 10.0          # Mohr-Coulomb cohesion / yield hardness
    energy_density: float = 0.0     # MJ/kg
    base_value: float = 10.0        # Base commercial valuation in Non-Dual Coin / credits
    tags: List[str] = field(default_factory=list)


class ResourceRegistry:
    """
    Central material property and parameter registry cataloging density,
    Mohr-Coulomb cohesion hardness, energy density, and base commercial valuation
    across physical and synthetic voxel substances.
    """
    def __init__(self):
        self._registry: Dict[int, ResourceProperties] = {}
        self._name_to_id: Dict[str, int] = {}
        self._setup_defaults()

    def _setup_defaults(self):
        defaults = [
            ResourceProperties(name="Stone", material_id=1, density=2600.0, hardness=15.0, energy_density=0.0, base_value=1.0, tags=["stone"]),
            ResourceProperties(name="Iron Ore", material_id=10, density=5000.0, hardness=25.0, energy_density=0.0, base_value=10.0, tags=["oreIron"]),
            ResourceProperties(name="Iron Ingot", material_id=20, density=7870.0, hardness=40.0, energy_density=0.0, base_value=25.0, tags=["ingotIron"]),
            ResourceProperties(name="Diamond", material_id=30, density=3510.0, hardness=100.0, energy_density=0.0, base_value=500.0, tags=["gemDiamond"]),
            ResourceProperties(name="Redstone", material_id=40, density=2200.0, hardness=8.0, energy_density=50.0, base_value=15.0, tags=["dustRedstone"]),
            ResourceProperties(name="Wood Log", material_id=50, density=650.0, hardness=5.0, energy_density=18.0, base_value=2.0, tags=["woodLog"]),
        ]
        for prop in defaults:
            self.register(prop)

    def register(self, prop: ResourceProperties):
        self._registry[prop.material_id] = prop
        self._name_to_id[prop.name.lower()] = prop.material_id

    def get(self, material_id: int) -> Optional[ResourceProperties]:
        return self._registry.get(material_id)

    def get_by_name(self, name: str) -> Optional[ResourceProperties]:
        mid = self._name_to_id.get(name.lower())
        return self._registry.get(mid) if mid is not None else None

    def all_resources(self) -> List[ResourceProperties]:
        return list(self._registry.values())


@dataclass
class NodeSocket:
    name: str
    socket_type: SocketType
    is_output: bool
    value: Any = None
    default_value: Any = None
    is_field: bool = False
    connected_to: List['NodeSocket'] = field(default_factory=list)

    def connect(self, other: 'NodeSocket'):
        if other not in self.connected_to:
            self.connected_to.append(other)
        if self not in other.connected_to:
            other.connected_to.append(self)


class DataflowNode:
    """
    Base dataflow node executing right-to-left dependency pull and left-to-right push.
    """
    def __init__(self, node_id: str, label: Optional[str] = None, compute_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None):
        self.node_id = node_id
        self.label = label or node_id
        self.compute_fn = compute_fn
        self.inputs: Dict[str, NodeSocket] = {}
        self.outputs: Dict[str, NodeSocket] = {}

    def add_input(self, name: str, socket_type: SocketType, default_value: Any = None) -> NodeSocket:
        sock = NodeSocket(name, socket_type, is_output=False, value=default_value, default_value=default_value)
        self.inputs[name] = sock
        return sock

    def add_output(self, name: str, socket_type: SocketType, default_value: Any = None) -> NodeSocket:
        sock = NodeSocket(name, socket_type, is_output=True, value=default_value, default_value=default_value)
        self.outputs[name] = sock
        return sock

    def evaluate(self) -> Dict[str, Any]:
        """Calculates equations at this node and pushes results to output sockets."""
        resolved = {}
        for k, sock in self.inputs.items():
            if sock.connected_to:
                resolved[k] = sock.connected_to[0].value
            elif sock.value is not None:
                resolved[k] = sock.value
            else:
                resolved[k] = sock.default_value

        if self.compute_fn is not None:
            res = self.compute_fn(resolved)
            if isinstance(res, dict):
                for k, v in res.items():
                    if k in self.outputs:
                        self.outputs[k].value = v
                return res
        return {}


class MasterNodeGroup(DataflowNode):
    """
    Reusable Master Node Group (macro block).
    Calculates Bounding Box midpoints for Center of Gravity offset,
    and injects custom game engine attributes ('phys_hardness', 'phys_friction', 'phys_delta_v').
    """
    def __init__(self, group_id: str = "group_vehicle_attr_injector"):
        super().__init__(group_id, "Vehicle Attribute Injector (Master Group)")
        self.add_input("in_dimensions", SocketType.VECTOR, (1.0, 1.0, 1.0))
        self.add_input("in_min_bounds", SocketType.VECTOR, (-1.0, -1.0, -1.0))
        self.add_input("in_max_bounds", SocketType.VECTOR, (1.0, 1.0, 1.0))
        self.add_input("in_hardness", SocketType.FLOAT, 10.0)
        self.add_input("in_friction", SocketType.FLOAT, 0.85)
        self.add_input("in_hp", SocketType.FLOAT, 100.0)
        
        self.add_output("out_cog_offset", SocketType.VECTOR, (-0.5, -0.5, -0.5))
        self.add_output("out_attributes", SocketType.INT, {}) # Dictionary of named attributes

    @property
    def baked_attributes(self) -> Dict[str, Any]:
        return self.outputs["out_attributes"].value or {}

    def evaluate(self) -> Dict[str, Any]:
        # Center of Gravity calculation: size * -0.5 midpoint offset
        if self.inputs["in_dimensions"].value is not None:
            dims = self.inputs["in_dimensions"].value
            cog_offset = (float(dims[0]) * -0.5, float(dims[1]) * -0.5, float(dims[2]) * -0.5)
        else:
            min_b = self.inputs["in_min_bounds"].value or (-1.0, -1.0, -1.0)
            max_b = self.inputs["in_max_bounds"].value or (1.0, 1.0, 1.0)
            mid_x = (min_b[0] + max_b[0]) * 0.5
            mid_y = (min_b[1] + max_b[1]) * 0.5
            mid_z = (min_b[2] + max_b[2]) * 0.5
            cog_offset = (-mid_x, -mid_y, -mid_z)

        self.outputs["out_cog_offset"].value = cog_offset

        # Named attributes baked into vertex/mesh export layer
        attrs = {
            "phys_hardness": float(self.inputs["in_hardness"].value if self.inputs["in_hardness"].value is not None else 10.0),
            "phys_friction": float(self.inputs["in_friction"].value if self.inputs["in_friction"].value is not None else 0.85),
            "phys_hp": float(self.inputs["in_hp"].value if self.inputs["in_hp"].value is not None else 100.0),
            "cog_offset": cog_offset
        }
        self.outputs["out_attributes"].value = attrs
        return {
            "out_cog_offset": cog_offset,
            "out_attributes": attrs
        }


class AIReasonerDataflowNode(DataflowNode):
    """
    Dataflow node bridging physical voxel simulation, Betti numbers, and shear stress
    into the UniversalOrchestrator and GyroidicFluxReasoner.
    """
    def __init__(self, node_id: str = "node_ai_reasoner"):
        super().__init__(node_id, "Universal AI Reasoner & Orchestrator")
        self.add_input("in_b0", SocketType.FLOAT, 1.0)
        self.add_input("in_b1", SocketType.FLOAT, 0.0)
        self.add_input("in_xi_shear", SocketType.FLOAT, 0.1)
        self.add_input("in_energy", SocketType.FLOAT, 1.0)
        
        self.add_output("out_pas_h", SocketType.FLOAT, 1.0)
        self.add_output("out_regime_code", SocketType.INT, 0)
        self.add_output("out_betti_1", SocketType.FLOAT, 0.0)
        self.add_output("out_nav_code", SocketType.INT, 0)

    def evaluate(self) -> Dict[str, Any]:
        from src.core.orchestrator import UniversalOrchestrator
        if not hasattr(self, '_orchestrator'):
            self._orchestrator = UniversalOrchestrator()
            
        b0 = float(self.inputs["in_b0"].value if self.inputs["in_b0"].value is not None else 1.0)
        b1 = float(self.inputs["in_b1"].value if self.inputs["in_b1"].value is not None else 0.0)
        shear = float(self.inputs["in_xi_shear"].value if self.inputs["in_xi_shear"].value is not None else 0.1)
        energy = float(self.inputs["in_energy"].value if self.inputs["in_energy"].value is not None else 1.0)
        
        orch_dim = int(getattr(self._orchestrator, "dim", 8) or 8)
        base_vals = [b0, b1, shear, energy, 1.0, 0.0, 0.0, 0.0]
        if len(base_vals) < orch_dim:
            base_vals = base_vals + [0.0] * (orch_dim - len(base_vals))
        state_tensor = torch.tensor(base_vals[:orch_dim], dtype=torch.float32)
        res = self._orchestrator.step(state_tensor)
        
        pas_h = float(res.get("pas_h", 1.0))
        regime = str(res.get("regime", "PLAY"))
        regime_code = 1 if regime == "SERIOUSNESS" else 0
        nav_mode = str(res.get("nav_mode", "LERP"))
        nav_code = 1 if nav_mode == "SLERP" else 0
        
        self.outputs["out_pas_h"].value = pas_h
        self.outputs["out_regime_code"].value = regime_code
        self.outputs["out_betti_1"].value = b1
        self.outputs["out_nav_code"].value = nav_code
        
        return {
            "out_pas_h": pas_h,
            "out_regime_code": regime_code,
            "out_betti_1": b1,
            "out_nav_code": nav_code
        }


class CurvatureLedgerDataflowNode(DataflowNode):
    """
    Dataflow node bridging on-chip OpenCL __local SRAM 8x8 Hessian curvature
    and Coxeter D4 decombination into the physical dataflow graph.
    """
    def __init__(self, node_id: str = "node_curvature_ledger"):
        super().__init__(node_id, "8x8 Hessian Curvature & D4 Decombiner (Silicon)")
        self.add_input("in_state_8", SocketType.VECTOR, (1.0, 0.5, -0.2))
        self.add_input("in_delta_h", SocketType.FLOAT, 1e-3)
        
        self.add_output("out_trace_morse", SocketType.FLOAT, 0.0)
        self.add_output("out_bouligand_kink", SocketType.FLOAT, 0.0)
        self.add_output("out_cyclotomic_pas", SocketType.FLOAT, 1.0)
        self.add_output("out_attractor_regime", SocketType.INT, 0)

    def evaluate(self) -> Dict[str, Any]:
        from src.core.hessian_8x8_curvature_ledger import Hessian8x8CurvatureLedger
        if not hasattr(self, '_ledger'):
            self._ledger = Hessian8x8CurvatureLedger()
            
        vec = self.inputs["in_state_8"].value or (1.0, 0.5, -0.2)
        delta_h = float(self.inputs["in_delta_h"].value if self.inputs["in_delta_h"].value is not None else 1e-3)
        
        t_state = torch.tensor(list(vec) + [0.0] * max(0, 8 - len(vec)), dtype=torch.float32)[:8]
        ledger_res = self._ledger.compute_ledger(t_state)
        
        trace = float(ledger_res.trace_curvature)
        kink = float(ledger_res.bouligand_kink_intensity)
        pas_h = float(ledger_res.multiharmonic_coherence)
        regime = int(ledger_res.attractor_regime.name == "attractor_hub")
        
        self.outputs["out_trace_morse"].value = trace
        self.outputs["out_bouligand_kink"].value = kink
        self.outputs["out_cyclotomic_pas"].value = pas_h
        self.outputs["out_attractor_regime"].value = regime
        
        return {
            "out_trace_morse": trace,
            "out_bouligand_kink": kink,
            "out_cyclotomic_pas": pas_h,
            "out_attractor_regime": regime
        }


class AutomaticCraftingArbitrationNode(DataflowNode):
    """
    Dataflow node for automatic crafting configuration arbitration.
    Bridges polymorphic OreDictionary item matching, ProjectE EMC conservation,
    Carnot waste heat safety, and AI reasoner PAS_h phase verification.
    """
    def __init__(self, node_id: str = "node_crafting_arbitrator"):
        super().__init__(node_id, "Automatic Crafting Arbitrator & PAS_h Gate")
        self.add_input("in_recipe_id", SocketType.INT, 1)
        self.add_input("in_material_tag", SocketType.INT, 20)
        self.add_input("in_quantity", SocketType.INT, 1)
        self.add_input("in_emc_balance", SocketType.FLOAT, 1000.0)
        self.add_input("in_waste_heat", SocketType.FLOAT, 10.0)
        
        self.add_output("out_admissible", SocketType.INT, 1)
        self.add_output("out_pas_phase", SocketType.FLOAT, 1.0)
        self.add_output("out_material_id", SocketType.INT, 20)
        self.add_output("out_heat_penalty", SocketType.FLOAT, 0.0)
        self.add_output("out_craft_status", SocketType.INT, 1)

    def evaluate(self) -> Dict[str, Any]:
        mat_val = self.inputs["in_material_tag"].value
        tag = "ingotIron" if mat_val in (20, 21, "ingotIron", None) else str(mat_val)
        qty = int(self.inputs["in_quantity"].value if self.inputs["in_quantity"].value is not None else 1)
        emc = float(self.inputs["in_emc_balance"].value if self.inputs["in_emc_balance"].value is not None else 1000.0)
        p_waste = float(self.inputs["in_waste_heat"].value if self.inputs["in_waste_heat"].value is not None else 10.0)

        # 1. Polymorphic OreDictionary resolution
        from src.scripting.node_environment import OreDictionary
        oredict = OreDictionary()
        matching_mats = oredict.get_materials(tag)
        primary_mat_id = matching_mats[0] if matching_mats else 1

        # 2. Thermodynamic & Carnot waste-heat check
        is_thermal_runaway = p_waste > 800.0
        heat_penalty = max(0.0, (p_waste - 500.0) * 0.002) if p_waste > 500.0 else 0.0

        # 3. AI Reasoner phase alignment verification (PAS_h >= 3/11 knot-theoretic threshold)
        knot_threshold = 3.0 / 11.0  # ~0.2727
        pas_h = max(0.0, 1.0 - heat_penalty)
        is_admissible = 1 if (pas_h >= knot_threshold and not is_thermal_runaway and emc >= qty * 10.0) else 0
        status = "APPROVED" if is_admissible == 1 else ("THERMAL_VETO" if is_thermal_runaway else "EMC_OR_PAS_VETO")

        self.outputs["out_admissible"].value = is_admissible
        self.outputs["out_pas_phase"].value = pas_h
        self.outputs["out_material_id"].value = primary_mat_id
        self.outputs["out_heat_penalty"].value = heat_penalty
        self.outputs["out_craft_status"].value = 1 if is_admissible == 1 else 0

        return {
            "out_admissible": is_admissible,
            "out_pas_phase": pas_h,
            "out_material_id": primary_mat_id,
            "out_heat_penalty": heat_penalty,
            "out_craft_status": status
        }


# =========================================================================
# 2. ORE DICTIONARY & CANONICAL UNIFICATION
# =========================================================================

class OreDictionary:
    """
    Unifies disparate block, ore, scrap, and ingot IDs under canonical tags.
    """
    def __init__(self):
        self._tag_to_materials: Dict[str, Set[int]] = {}
        self._material_to_tags: Dict[int, Set[str]] = {}
        self._setup_defaults()

    def _setup_defaults(self):
        defaults = {
            "oreIron": {10, 11, 12},
            "ingotIron": {20, 21},
            "gemDiamond": {30},
            "dustRedstone": {40},
            "woodLog": {50, 51},
            "chiselBitStone": {100},
            "chiselBitIron": {101},
            "carbideVoxel": {150},
            "darkMatterFlux": {200},
            "cellOxygen": {300},
            "bioRation": {400},
            "thrusterBlock": {501},
            "batteryBlock": {502}
        }
        for tag, mats in defaults.items():
            for m in mats:
                self.register_ore(tag, m)

    def register_ore(self, tag: str, material_id: int):
        self._tag_to_materials.setdefault(tag, set()).add(material_id)
        self._material_to_tags.setdefault(material_id, set()).add(tag)

    def get_materials(self, tag: str) -> List[int]:
        return list(self._tag_to_materials.get(tag, set()))

    def get_tags(self, material_id: int) -> List[str]:
        return list(self._material_to_tags.get(material_id, set()))

    def matches_tag(self, material_id: int, tag: str) -> bool:
        return tag in self._material_to_tags.get(material_id, set())


# =========================================================================
# 3. PHYSICAL NODE EDITOR (UNIFIED INTEGRATION HARNESS)
# =========================================================================

_SHARED_RESOURCE_REGISTRY: Optional[ResourceRegistry] = None
_SHARED_ORE_DICTIONARY: Optional[OreDictionary] = None


def get_shared_resource_registry() -> ResourceRegistry:
    """Return the canonical shared ResourceRegistry singleton across scripting & HTTP endpoints."""
    global _SHARED_RESOURCE_REGISTRY
    if _SHARED_RESOURCE_REGISTRY is None:
        _SHARED_RESOURCE_REGISTRY = ResourceRegistry()
    return _SHARED_RESOURCE_REGISTRY


def get_shared_ore_dictionary() -> OreDictionary:
    """Return the canonical shared OreDictionary singleton across scripting & HTTP endpoints."""
    global _SHARED_ORE_DICTIONARY
    if _SHARED_ORE_DICTIONARY is None:
        _SHARED_ORE_DICTIONARY = OreDictionary()
    return _SHARED_ORE_DICTIONARY


class PatchState:
    """Container holding the active AddonRoutine."""
    def __init__(self, routine: Optional[AddonRoutine] = None):
        self.routine = routine if routine is not None else AddonRoutine()


class PhysicalNodeEditor:
    """
    Dedicated DearPyGui Node Environment for Physical Scripting.
    Implements Blender-style dataflow graph and connects directly into canonical engines:
    - PointerlessOctree & BooleanXORLayer for micro-voxel Chisels & Bits.
    - AddonRoutine & InventoryComponent for blueprint mass crafting.
    - VoxelboxterEngine, AirBreathingBattery (with Plasma Air Induction), and sleeve-valve timings.
    - Delta-v (Delta_v = J / m) impulse dynamics and collision severity tiers.
    - AdaptiveSkeletonHarness with EnemySubtype rig generation.
    - CarnotMobiusLedger & LeontiefGovernor for economy and admin shop clearance.
    - ValenceFunctional & EgoDeathThresholdMonitor for life and hunger.
    """
    _CUSTOM_NODE_CLASSES: Dict[str, Any] = {}

    @classmethod
    def register_custom_node(cls, node_cls: Any, name: Optional[str] = None) -> None:
        """Register a custom dataflow node class for PhysicalNodeEditor plugins."""
        key = name or getattr(node_cls, "__name__", str(node_cls))
        cls._CUSTOM_NODE_CLASSES[key] = node_cls

    def __init__(self, patch_state=None):
        self.running = False
        self.thread = None
        self.eval_thread = None
        
        # Canonical engine components (shared registries across scripting & HTTP API)
        self.oredict = get_shared_ore_dictionary()
        self.octree = PointerlessOctree(max_depth=8)
        self.routine = AddonRoutine()
        if patch_state is None:
            self.patch_state = PatchState(self.routine)
        else:
            self.patch_state = patch_state
            if hasattr(patch_state, "routine"):
                self.routine = patch_state.routine

        self.difficulty_mode = DifficultyMode.SURVIVAL
        self.resource_registry = get_shared_resource_registry()
        self.bit_scraps: Dict[int, int] = {}
        self.inventory = InventoryComponent()
        self.permissions = PermissionsManager()
        self.harness = AdaptiveSkeletonHarness(state_dim=8)
        
        # Vehicle & Kinetics
        self.rigid_body = RigidBody(mass=100.0)
        self.battery = AirBreathingBattery(max_charge=500.0, current_charge=500.0, plasma_air_induction=True)
        self.engine = VehicleEngine(throttle=1.0, is_sleeve_valve=True, electrical_timing_degrees=12.5, sleeve_port_overlap_efficiency=1.35)
        self.atmosphere = EnvironmentalAtmosphere(oxygen_density=1.0, ambient_pressure=101.3)
        self.propulsors: List[Propulsor] = [Propulsor(thrust=250.0)]
        
        # Life, Hunger & Ego Death
        self.valence = ValenceFunctional(decay=0.98, hunger_scale=1.0)
        self.ego_death_monitor = EgoDeathThresholdMonitor(abstraction_limit=1.0, sensitivity=0.6)
        self.health = 100.0
        self.hunger = 100.0
        self.saturation = 20.0
        self.metabolic_burn_rate = 1.0
        
        # Economy & Governance Ledgers (share with patch_state when present)
        self.carnot_ledger = getattr(patch_state, "carnot_ledger", None) or CarnotMobiusLedger(xi_shear=0.1, p_cool_max=1000.0, p_nuclear=2000.0)
        self.leontief_governor = getattr(patch_state, "leontief_governor", None) or LeontiefGovernor(state_dim=2)
        if getattr(patch_state, "local_inventory", None) is not None:
            self.inventory = patch_state.local_inventory
        if getattr(patch_state, "permissions", None) is not None:
            self.permissions = patch_state.permissions
        self.admin_margin = 0.15
        self.wallet_balance = 100.0
        self.transaction_history: List[float] = []

        # Master Node Group (Blender-style attribute injector)
        self.master_group = MasterNodeGroup()

        # Cleanroom Mechanics Modules (JourneyMap, JER, Mekanism, Create Aeronautics, Spice of Life, EnderIO, RedNet, Factorio, Animal Husbandry)
        from src.environment.cleanroom_mechanics import (
            JourneyTopoRadar, ResourceDistributionInspector, MultiMineMemory,
            MekanismProcessingPipeline, NutritionalDiversityTracker,
            RedNet16BundledCable, CompositeVoxelConduit,
            TransportBeltSegment, DirectionalInserter,
            AeronauticContraption, FaunaGeneticsComponent,
            ExpandedInventorySystem, MobProperties,
            SEMElectrochemicalExtractor, ItemStack,
            FluidStack, GasStack, InfernalAffix,
            RotationalKineticNetwork, RotationalNode,
            ModularTool, ToolMaterial, ToolPartType, MaterialTrait, SmelterySystem,
            RusticDelightManager, FermentationBarrel,
            JadeRaycastInspector, FastMapBlockState,
            WaystonesNetwork, WaystoneNode, LootrContainerManager,
            EasyAnvilsSystem, AllTheHeadsRegistry,
            EnchantmentIndustryPipeline, ClimateRiverSegment, RiverBiomeType,
            CombatNouveauProfile, WeaponCategory, HotbarSwapper,
            ProjectEEMCSolver, DiegeticCauldron,
            DistinctPotionProfile, ActiveEffectInsight,
            MultipartVoxelCell, SubgridRotationalWireHarness,
            BagOfHolding, BagTier, IC2CropGenome, GiantCropCluster, FoodQualityTier
        )
        self.radar = JourneyTopoRadar()
        self.jer = ResourceDistributionInspector()
        self.multi_mine = MultiMineMemory()
        self.mekanism = MekanismProcessingPipeline()
        self.sem_extractor = SEMElectrochemicalExtractor()
        self.nutrition = NutritionalDiversityTracker()
        self.rednet = RedNet16BundledCable()
        self.conduit = CompositeVoxelConduit()
        self.transport_belt = TransportBeltSegment()
        self.inserter = DirectionalInserter(pickup_coord=(0, 0, 0), dropoff_coord=(1, 0, 0))
        self.expanded_inventory = ExpandedInventorySystem()
        self.aeronautics = AeronauticContraption(name="SovereignAirship")
        self.mob_properties = MobProperties(mob_id="sample_mob")
        self.fauna_genetics = FaunaGeneticsComponent()

        # Extended Cleanroom Systems
        self.rotational_net = RotationalKineticNetwork()
        self.smeltery = SmelterySystem()
        self.modular_tool = ModularTool(tool_type="pickaxe")
        self.rustic_delight = RusticDelightManager()
        self.fermentation_barrel = FermentationBarrel()
        self.jade = JadeRaycastInspector()
        self.fast_map = FastMapBlockState()
        self.waystones = WaystonesNetwork()
        self.waystones.register_waystone(WaystoneNode(waystone_id="spawn", name="Spawn_Sanctuary", dimension="overworld", coordinates=(0, 64, 0), is_global=True))
        self.lootr = LootrContainerManager()
        self.enchantment_industry = EnchantmentIndustryPipeline()
        self.combat_nouveau = CombatNouveauProfile.create(WeaponCategory.SWORD)
        self.hotbar_swapper = HotbarSwapper()
        self.project_e = ProjectEEMCSolver()
        self.cauldron = DiegeticCauldron()
        self.wire_harness = SubgridRotationalWireHarness()
        self.bag_of_holding = BagOfHolding(tier=BagTier.IRON)
        self.crop_genome = IC2CropGenome()
        self.giant_crop = GiantCropCluster()
        self.scuba_tank = MekanismScubaTank()
        self.rotary_condensentrator = RotaryCondensentrator()
        self.tracer_oxygen_engine = TracerOxygenAtmosphereEngine()
        self.u1_gauge_bridge = U1GaugeAtmosphereBridge()

        # The Efficiency Singularity (Non-Scalar Reward & Admissibility)
        from src.ui.voxelboxter_simulation import (
            VoxelboxterEngine, VoxelboxterAdmissibilityGate, SpectralSpeculationEngine
        )
        self.voxelboxter = VoxelboxterEngine()
        self.admissibility_gate = VoxelboxterAdmissibilityGate(epsilon=0.08)
        self.spectral_speculation = SpectralSpeculationEngine(epsilon=0.15)

        # 15-Hook Cleanroom Integrators (Chisels & Bits, Emergent Baking, Procedural Generation)
        from src.environment.cleanroom_mechanics import (
            ChiselsAndBitsMicroOctree, EmergentBakingEngine, PerlinWorleyGyroidGenerator
        )
        self.chisels_bits = ChiselsAndBitsMicroOctree()
        self.baking_engine = EmergentBakingEngine()
        self.terrain_gen = PerlinWorleyGyroidGenerator()

        # Virtual Links and Sidechain parameters
        self.virtual_links: List[Tuple[str, str]] = []
        self._link_id_map: Dict[Any, Tuple[str, str]] = {}
        self._dpg_lock = threading.RLock()
        self._dpg_context_ready = False
        self.last_state_tuple = None

        # Canonical Dataflow Nodes (AI Reasoner, 8x8 Curvature Ledger, Crafting Arbitrator)
        self.crafting_arbitrator_node = AutomaticCraftingArbitrationNode()
        self.ai_reasoner_node = AIReasonerDataflowNode()
        if patch_state is not None and getattr(patch_state, "orchestrator", None) is not None:
            self.ai_reasoner_node._orchestrator = patch_state.orchestrator
        self.curvature_ledger_node = CurvatureLedgerDataflowNode()

        # Attention & Cognitive Routing Subsystems
        from src.models.modular_attention import ModularAttention, ModularTransformerLayer
        from src.models.diegetic_heads import AutoeclecticResponderHead, DataAssociationLayer
        from src.surrogates.calm_predictor import CALM
        from src.core.polynomial_coprime import PolynomialCoprimeConfig

        self.poly_config = PolynomialCoprimeConfig(k=4, degree=3)
        self.modular_attention = ModularAttention(hidden_dim=8, num_heads=4, poly_config=self.poly_config, num_functionals=4)
        self.modular_transformer = ModularTransformerLayer(hidden_dim=8, num_heads=4, poly_config=self.poly_config, num_functionals=4)
        self.autoeclectic_head = AutoeclecticResponderHead(hidden_dim=8, output_dim=8)
        self.data_association = DataAssociationLayer(input_dim=8, hidden_dim=8, k=4)
        self.calm = CALM(dim=8)

    # ---------------------------------------------------------------------
    # Canonical Chisels & Bits Operations via PointerlessOctree & BooleanXOR
    # ---------------------------------------------------------------------
    def chisel_carve_bit(self, *args, material_id: int = 1, **kwargs) -> int:
        """Adds or carves a micro-voxel bit into the Morton-encoded octree."""
        if len(args) >= 4:
            x, y, z = args[1], args[2], args[3]
            mat_id = args[4] if len(args) > 4 else kwargs.get("material_id", material_id)
        elif len(args) == 3:
            x, y, z = args[0], args[1], args[2]
            mat_id = kwargs.get("material_id", material_id)
        else:
            x, y, z = kwargs.get("x", 0), kwargs.get("y", 0), kwargs.get("z", 0)
            mat_id = kwargs.get("material_id", material_id)

        code = self.octree._interleave_bits(x, y, z)
        prev = self.octree.morton_grid.pop(code, None)
        scrapped_id = prev if prev is not None else mat_id
        self.bit_scraps[scrapped_id] = self.bit_scraps.get(scrapped_id, 0) + 1
        self.inventory.block_masses[scrapped_id] = self.inventory.block_masses.get(scrapped_id, 0) + 1
        return scrapped_id

    def chisel_place_bit(self, *args, material_id: int = 1, **kwargs) -> bool:
        """Places a micro-bit into the PointerlessOctree."""
        if len(args) >= 4:
            x, y, z = args[1], args[2], args[3]
            mat_id = args[4] if len(args) > 4 else kwargs.get("material_id", material_id)
        elif len(args) == 3:
            x, y, z = args[0], args[1], args[2]
            mat_id = kwargs.get("material_id", material_id)
        else:
            x, y, z = kwargs.get("x", 0), kwargs.get("y", 0), kwargs.get("z", 0)
            mat_id = kwargs.get("material_id", material_id)

        self.octree.add_fractal_node(x, y, z, mat_id)
        if self.bit_scraps.get(mat_id, 0) > 0:
            self.bit_scraps[mat_id] -= 1
        else:
            self.bit_scraps[mat_id] = 0
        return True

    # ---------------------------------------------------------------------
    # Canonical Crafting via AddonRoutine & InventoryComponent
    # ---------------------------------------------------------------------
    def craft_addon_layer(
        self,
        layer: Optional[AddonLayer] = None,
        layer_name: Optional[str] = None,
        material_id: int = 1,
        quantity: int = 1,
        mass_cost: float = 0.0,
        energy_cost: float = 0.0
    ) -> Tuple[bool, str]:
        """Executes construct fabrication using canonical AddonRoutine and mass deduction."""
        if isinstance(layer, str):
            layer_name = layer
            layer = None

        if layer is not None:
            ok = self.routine.try_add_layer(layer, self.inventory)
            return ok, "Crafted layer successfully" if ok else "Insufficient material to add layer"

        name = layer_name or "ConstructLayer"
        have = self.inventory.block_masses.get(material_id, 0)
        if have < quantity:
            return False, f"Insufficient material for {name}: have {have}, need {quantity}"

        self.inventory.block_masses[material_id] -= quantity
        new_layer = AddonLayer(name=name)
        new_layer.settings.material_id = material_id
        if hasattr(self, "patch_state") and hasattr(self.patch_state, "routine"):
            self.patch_state.routine.add_layer(new_layer)
        else:
            self.routine.add_layer(new_layer)

        return True, f"Successfully crafted {name}"

    # ---------------------------------------------------------------------
    # Delta-v Collision Physics & Vehicle Kinetics
    # ---------------------------------------------------------------------
    def simulate_collision_impulse(
        self,
        impulse_magnitude: Optional[float] = None,
        impulse_J: Optional[float] = None,
        contact_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        delta_t: float = 0.016,
        graph: Optional[StructuralGraph] = None
    ) -> Dict[str, Any]:
        """Calculates Delta-v collision severity frame-by-frame and detaches voxels."""
        mag = impulse_magnitude if impulse_magnitude is not None else (impulse_J if impulse_J is not None else 0.0)
        delta_v = mag / max(1.0, self.rigid_body.mass)
        
        # Thresholds in m/s (5 mph = 2.235 m/s, 15 mph = 6.705 m/s; shifted up if reinforced chassis)
        thresh_mid = 4.47 if self.rigid_body.reinforced_alloy_chassis else 2.235
        thresh_high = 13.41 if self.rigid_body.reinforced_alloy_chassis else 6.705

        if delta_v < thresh_mid:
            tier = "LOW"
            blocks_sheared = 0
            desc = "Cosmetic scuffs and micro-scratches"
        elif delta_v <= thresh_high:
            tier = "MID"
            blocks_sheared = 1
            desc = "Panel denting and peripheral block shearing"
        else:
            tier = "HIGH"
            blocks_sheared = 3
            desc = "Catastrophic structural shearing and frame deformation"

        if blocks_sheared > 0 and 1 in self.inventory.block_masses:
            self.inventory.block_masses[1] = max(0, self.inventory.block_masses[1] - blocks_sheared)

        # Update velocity
        vx, vy, vz = self.rigid_body.linear_velocity
        if self.rigid_body.impact_energy_harvester:
            vz += (delta_v * 0.5) + (mag / max(1.0, self.rigid_body.mass))
        else:
            vz += contact_normal[2] * delta_v
        self.rigid_body.linear_velocity = (vx, vy, vz)
        self.rigid_body.last_impulse_tier = tier
        self.rigid_body.accumulated_delta_v += delta_v

        return {
            "tier": tier,
            "blocks_sheared": blocks_sheared,
            "description": desc,
            "delta_v": delta_v,
            "accumulated_delta_v": self.rigid_body.accumulated_delta_v
        }

    def tick_vehicle_kinetics(self, dt: float) -> Dict[str, float]:
        """
        Simulates vehicle aerodynamics with Plasma Air Induction and sleeve-valve combustion.
        Plasma air induction overcomes NO2 synthesis bottlenecks by ionizing atmospheric N2/O2.
        """
        if not self.battery.is_choked:
            plasma_mult = self.battery.plasma_boost_factor if self.battery.plasma_air_induction else 1.0
            gen = self.battery.ambient_generation_rate * self.atmosphere.oxygen_density * plasma_mult * dt
            self.battery.current_charge = min(self.battery.max_charge, self.battery.current_charge + gen)

        # Sleeve valve electrical timings and port overlap efficiency
        timing_eff = math.cos(math.radians(self.engine.electrical_timing_degrees)) * self.engine.sleeve_port_overlap_efficiency
        power_demand = self.engine.base_power_consumption * self.engine.throttle * (1.0 / max(0.1, timing_eff))
        for p in self.propulsors:
            power_demand += p.fuel_or_power_cost * self.engine.throttle

        power_satisfied = 1.0
        step_power = power_demand * dt
        if self.battery.current_charge >= step_power:
            self.battery.current_charge -= step_power
        else:
            power_satisfied = self.battery.current_charge / max(1e-6, step_power)
            self.battery.current_charge = 0.0

        net_thrust = sum(p.thrust for p in self.propulsors) * self.engine.throttle * power_satisfied * timing_eff

        # Synthetic diesel fuel combustion stroke & boost
        is_combusting, diesel_consumed, combustion_boost = self.engine.consume_diesel_fuel(dt)
        if is_combusting:
            net_thrust *= combustion_boost

        accel = net_thrust / max(1.0, self.rigid_body.mass)
        vx, vy, vz = self.rigid_body.linear_velocity
        vz += accel * dt
        # Atmospheric drag
        drag = 0.05 * self.atmosphere.ambient_pressure / 101.3
        vz *= max(0.0, 1.0 - drag * dt)
        self.rigid_body.linear_velocity = (vx, vy, vz)

        return {
            "battery_charge": self.battery.current_charge,
            "net_thrust": net_thrust,
            "speed": abs(vz),
            "accumulated_delta_v": self.rigid_body.accumulated_delta_v,
            "last_tier": self.rigid_body.last_impulse_tier,
            "diesel_fuel_mb": self.engine.diesel_fuel_mb,
            "diesel_consumed_mb": diesel_consumed,
            "combustion_boost": combustion_boost if is_combusting else 1.0
        }

    def hook_voxelboxter_efficiency_singularity(
        self,
        candidate_cells: Optional[List[Tuple[int, int, int]]] = None,
        bone_ratio: float = 0.8
    ) -> Dict[str, Any]:
        """
        Binds Voxelboxter systems directly to the design language components of The Efficiency Singularity:
        - Wager #1 (90/10 Rejection Ratio): Non-scalar admissibility rejection probe (O(1)).
        - Wager #2 (80/20 Fossilization Split): Partition into immutable bone (frozen) and plastic flesh.
        - Wager #3 (99/1 Structure/Weight Bet): Topological macro-move surgeries (Delta Topology >= 1).
        - Wager #4 (Spectral Speculation): Frequency-domain fastpass via PrimeResonanceLadder.
        - Non-Conservative Potential: O(1) Local neighborhood stress relaxation.
        - Non-Ergodic Kelly Defense: Managing g_time = mu - (sigma^2 / 2) to survive complexity.
        """
        cells = candidate_cells or [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (5, 5, 5)]
        
        # 1. Wager #1: Admissibility Probe
        admissibility_report = self.admissibility_gate.filter_construct_proposal(cells)
        
        # 2. Wager #2: 80/20 Fossilization Split
        graph = StructuralGraph()
        for c in cells:
            graph.add_block(Block(local_cell=c, rotation=(0, 0, 0, 1), material_id=1, health=100.0))
        fossil_report = graph.fossilize_core(bone_ratio=bone_ratio)
        
        # 3. Wager #3: Topological Macro-Move
        macro_report = graph.execute_topological_macro_move(cut_normal=(1.0, 0.0, 0.0), cut_offset=0.5)
        
        # 4. Wager #4: Spectral Speculation Fastpass
        v_tensor = torch.tensor(list(self.rigid_body.linear_velocity) + [1.0, 0.0, 0.0], dtype=torch.float32)
        can_fastpass, h_spec = self.spectral_speculation.evaluate_spectral_entropy(v_tensor)
        
        # 5. Non-Conservative Circulation & Local Repair
        repair_report = graph.repair_local_neighborhood(origin_cell=cells[0], radius=1)
        
        # 6. Non-Ergodic Kelly Defense
        kelly_growth = self.rigid_body.update_kelly_growth(delta_v=self.rigid_body.accumulated_delta_v)
        
        return {
            "wager_1_admissibility": admissibility_report,
            "wager_2_fossilization_split": fossil_report,
            "wager_3_macro_move": macro_report,
            "wager_4_spectral_speculation": {
                "can_fastpass": can_fastpass,
                "spectral_entropy_h_spec": h_spec
            },
            "non_conservative_local_repair": repair_report,
            "non_ergodic_kelly_growth": kelly_growth,
            "topological_diversity_index": self.rigid_body.topological_diversity_index
        }

    # ---------------------------------------------------------------------
    # Life, Hunger & Valence Dynamics
    # ---------------------------------------------------------------------
    def tick_life_and_hunger(self, dt: float, current_pressure: float = 0.5, current_mischief: float = 0.2) -> Dict[str, Any]:
        burn = self.metabolic_burn_rate * dt * (1.0 + current_mischief * 0.5)
        if self.saturation > burn:
            self.saturation -= burn
        else:
            rem = burn - self.saturation
            self.saturation = 0.0
            self.hunger = max(0.0, self.hunger - rem)

        # Starvation health loss
        starving = False
        if self.hunger <= 0.0:
            self.health = max(0.0, self.health - 2.5 * dt)
            starving = True

        p_tensor = torch.tensor([[current_pressure]])
        m_tensor = torch.tensor([[current_mischief]])
        valence_tensor = self.valence(p_tensor, mischief=m_tensor)
        valence_hunger = valence_tensor.mean().item()

        trauma = (100.0 - self.health) / 100.0
        lucidity = max(0.1, self.health / 100.0)
        r_a = self.ego_death_monitor.calculate_abstraction_rate(
            system_entropy_es=current_mischief,
            memory_trauma_tm=trauma,
            dissonance_delta=valence_hunger,
            lucidity_index_li=lucidity
        )
        ego_death = r_a >= self.ego_death_monitor.abstraction_limit

        return {
            "health": self.health,
            "hunger": self.hunger,
            "saturation": self.saturation,
            "starving": starving,
            "valence_hunger": valence_hunger,
            "abstraction_rate": r_a,
            "ego_death": ego_death
        }

    # ---------------------------------------------------------------------
    # Character Model & Enemy Rig Generation via AdaptiveSkeletonHarness
    # ---------------------------------------------------------------------
    def generate_enemy_rig(
        self,
        subtype: EnemySubtype,
        ambulatory_class: AmbulatoryClass = AmbulatoryClass.BIPED,
        difficulty_scale: float = 1.0
    ) -> Dict[str, Any]:
        return self.harness.build_enemy_rig(
            subtype=subtype,
            ambulatory_class=ambulatory_class,
            difficulty_scale=difficulty_scale
        )

    # ---------------------------------------------------------------------
    # Economy & Admin Shop Clearing via CarnotMobiusLedger & Leontief
    # ---------------------------------------------------------------------
    def execute_admin_trade(
        self,
        material_id: int,
        quantity: int,
        is_buy: bool,
        role: Role = Role.VISITOR
    ) -> Tuple[bool, float, str]:
        base_val = 10.0 # Standard metallurgical price
        unit_price = 0.0 if role == Role.ADMIN else (base_val * (1.0 + self.admin_margin) if is_buy else base_val * (1.0 - self.admin_margin))
        total = unit_price * quantity

        # Supply-chain & cascading cost clearance via mounted LeontiefGovernor
        if getattr(self, "leontief_governor", None) is not None:
            demand = torch.tensor(
                [
                    max(0.01, float(quantity) * 0.05),
                    max(0.01, float(total) / max(1.0, float(self.wallet_balance) + 1.0)),
                ],
                dtype=torch.float32,
            )
            transition_matrices = torch.tensor(
                [[[0.20, 0.15], [0.10, 0.25]]],
                dtype=torch.float32,
            )
            _, cascade_diag = self.leontief_governor.cascading_cost(demand, transition_matrices)
            veto_flag, leontief_diag = self.leontief_governor.should_veto_concept(
                demand=demand,
                transition_matrices=transition_matrices,
                available_budget=max(1.0, float(self.wallet_balance)),
                is_local_internal=True,
            )
            if veto_flag and role != Role.ADMIN:
                return (
                    False,
                    self.wallet_balance,
                    (
                        f"Leontief supply-chain veto: rho={leontief_diag.get('spectral_radius', 0.0):.3f}, "
                        f"cost_ratio={cascade_diag.get('cost_ratio', 1.0):.3f}"
                    ),
                )

        if is_buy:
            if role != Role.ADMIN and self.wallet_balance < total:
                return False, self.wallet_balance, f"Insufficient funds ({self.wallet_balance:.2f} < {total:.2f})"
            self.inventory.block_masses[material_id] = self.inventory.block_masses.get(material_id, 0) + quantity
            if role != Role.ADMIN:
                self.wallet_balance -= total
            self.transaction_history.append(total)
            return True, self.wallet_balance, f"Acquired {quantity}x of material {material_id}"
        else:
            have = self.inventory.block_masses.get(material_id, 0)
            if have < quantity:
                return False, self.wallet_balance, f"Insufficient inventory ({have} < {quantity})"
            self.inventory.block_masses[material_id] -= quantity
            self.wallet_balance += total
            self.transaction_history.append(total)
            return True, self.wallet_balance, f"Disposed {quantity}x of material {material_id}"

    def evaluate_economy_thermodynamics(self) -> Dict[str, Any]:
        vol = sum(self.transaction_history[-10:]) if self.transaction_history else 10.0
        admr_res = torch.tensor([min(2.0, vol / 500.0)])
        metrics = self.carnot_ledger(torch.tensor(1.0), torch.tensor(5.0), admr_res, depth_N=4)
        leontief_out: Dict[str, Any] = {}
        if getattr(self, "leontief_governor", None) is not None:
            demand = torch.tensor([min(2.0, max(0.05, vol / 500.0)), 0.25], dtype=torch.float32)
            transition_matrices = torch.tensor([[[0.20, 0.15], [0.10, 0.25]]], dtype=torch.float32)
            _, cascade_diag = self.leontief_governor.cascading_cost(demand, transition_matrices)
            leontief_out.update(self.leontief_governor.get_metrics())
            leontief_out["leontief_cost_ratio"] = float(cascade_diag.get("cost_ratio", 1.0))
            leontief_out["leontief_cascading_amplification"] = float(cascade_diag.get("cascading_amplification", 0.0))
        from src.core.hardware_monitor import has_compute_affordance, get_thermal_affordance, get_affordance_gauges
        result = {
            "eta_stack": metrics["eta_stack"].item(),
            "p_waste": metrics["p_waste"].item(),
            "thermal_runaway": bool(metrics["thermal_runaway"]),
            "market_friction": metrics["topological_friction"].item(),
            "has_compute_affordance": has_compute_affordance(),
            "thermal_affordance": get_thermal_affordance(),
            "affordance_gauges": get_affordance_gauges()
        }
        result.update(leontief_out)
        return result

    # ---------------------------------------------------------------------
    # Cleanroom Mechanics Hooks (Inside cleanroom_mechanics.py)
    # ---------------------------------------------------------------------
    def hook_cleanroom_radar(
        self,
        radar_radius: int = 64,
        show_death_fossils: bool = True,
        center_pos: Tuple[float, float, float] = (0.0, 64.0, 0.0)
    ) -> Dict[str, Any]:
        """
        Hook for JourneyMap Topological Radar.
        Scans subterranean entity blips and maintains death waypoints.
        """
        mock_entities = [
            {"name": "AlliedAgent", "pos": (center_pos[0] + 12.0, center_pos[1], center_pos[2] + 8.0), "is_hostile": False},
            {"name": "ResonanceAdversary", "pos": (center_pos[0] - 24.0, center_pos[1] - 10.0, center_pos[2] + 15.0), "is_hostile": True},
            {"name": "SubterraneanDrone", "pos": (center_pos[0] + 5.0, center_pos[1] - 30.0, center_pos[2] - 18.0), "is_hostile": True}
        ]
        blips = self.radar.tick_radar(
            entities=mock_entities,
            player_pos=center_pos,
            radar_radius=radar_radius,
            detect_subterranean=True
        )
        return {
            "radar_radius": radar_radius,
            "center_pos": center_pos,
            "blip_count": len(blips),
            "blips": blips,
            "waypoints": [wp.name for wp in self.radar.waypoints.values() if not getattr(wp, "is_death_marker", False) or show_death_fossils]
        }

    def hook_cleanroom_jer(
        self,
        material_id: int = 10,
        y_height: int = 16,
        looting_level: int = 0
    ) -> Dict[str, Any]:
        """
        Hook for Just Enough Resources (JER) ore distribution and loot inspection.
        Evaluates Chebyshev polynomial density curve at altitude y.
        """
        density = self.jer.get_ore_density_at_height(material_id=material_id, y=y_height)
        drops = self.jer.roll_harvest_debris(entity_class="bipedal_adversary", looting_level=looting_level)
        return {
            "material_id": material_id,
            "y_height": y_height,
            "ore_density": density,
            "looting_level": looting_level,
            "mob_drop_count": len(drops),
            "mob_drops": [{"item_id": d.item_id, "count": d.count} for d in drops]
        }

    def hook_cleanroom_multi_mine(
        self,
        coord: Tuple[int, int, int] = (10, 64, 10),
        tool_power: float = 0.35
    ) -> Dict[str, Any]:
        """
        Hook for AtomicStryker Multi-Mine progressive multi-block fracturing.
        Accumulates mining damage and breaks block into canonical inventory mass upon yield.
        """
        broken = self.multi_mine.mine_block(
            coord=coord,
            damage_delta=tool_power,
            octree=self.octree,
            graph=None,
            inventory=self.inventory
        )
        dmg = self.multi_mine.block_damage.get(coord, 0.0)
        return {
            "coord": coord,
            "damage": dmg,
            "broken": broken,
            "inventory_mass": dict(self.inventory.block_masses)
        }

    def hook_cleanroom_mekanism(
        self,
        tier: int = 2,
        raw_ore: int = 8,
        chemical_reagent_mb: float = 1000.0
    ) -> Dict[str, Any]:
        """
        Hook for Mekanism 1x-5x metallurgical refining pipeline.
        Monitors thermodynamic waste and entropy via CarnotMobiusLedger.
        """
        tier = max(1, min(5, tier))
        reagent_remaining = chemical_reagent_mb
        if tier == 1:
            out_ingots = self.mekanism.process_tier_1_smelt(raw_ore)
        elif tier == 2:
            out_ingots = self.mekanism.process_tier_2_enrichment(raw_ore)
        elif tier == 3:
            out_ingots, reagent_remaining = self.mekanism.process_tier_3_purification(raw_ore, chemical_reagent_mb)
        elif tier == 4:
            out_ingots, reagent_remaining = self.mekanism.process_tier_4_chemical_injection(raw_ore, chemical_reagent_mb)
        else:
            out_ingots, reagent_remaining = self.mekanism.process_tier_5_chemical_dissolution(raw_ore, chemical_reagent_mb)

        admr = torch.tensor([float(tier * raw_ore) / 100.0])
        thermo = self.mekanism.carnot_ledger(torch.tensor(1.0), torch.tensor(tier * 2.0), admr, depth_N=tier)

        return {
            "tier": tier,
            "raw_ore_in": raw_ore,
            "ingots_out": out_ingots,
            "reagent_remaining_mb": reagent_remaining,
            "thermodynamic_eta": thermo["eta_stack"].item(),
            "p_waste": thermo["p_waste"].item(),
            "thermal_runaway": bool(thermo["thermal_runaway"])
        }

    def hook_cleanroom_sem_tech(
        self,
        tailings_count: int = 128,
        saltwater_mb: float = 5000.0,
        energy_fe: float = 1500.0
    ) -> Dict[str, Any]:
        """
        Hook for SEM TECH closed-loop saltwater + electricity tailings extraction.
        Electrodeposits precious metals (Au, Ag, PGMs), base metals (Cu, Ni), and rare earths.
        """
        res = self.sem_extractor.extract_from_tailings(
            tailings_count=tailings_count,
            saltwater_mb=saltwater_mb,
            energy_fe=energy_fe
        )
        # Deposit generated cathodic hydrogen gas into expanded inventory gas tanks
        if res.hydrogen_gas_mb > 0:
            from src.environment.cleanroom_mechanics import GasStack
            self.expanded_inventory.add_gas(GasStack(gas_id="hydrogen", amount_mb=res.hydrogen_gas_mb))

        return {
            "precious_metal_units": res.precious_metal_units,
            "base_metal_units": res.base_metal_units,
            "rare_earth_units": res.rare_earth_units,
            "tailings_consumed": res.tailings_consumed,
            "spent_energy_fe": res.spent_energy_fe,
            "recycled_saltwater_mb": res.recycled_saltwater_mb,
            "efficiency_ratio": res.efficiency_ratio,
            "hydrogen_gas_mb": res.hydrogen_gas_mb,
            "membrane_durability": self.sem_extractor.membrane_durability
        }

    def hook_cleanroom_synthetic_diesel(
        self,
        carbon_count: int = 16,
        hydrogen_mb: float = 4000.0,
        route: str = "gasification_fischer_tropsch",
        tier: int = 2,
        energy_fe: float = 2000.0,
        acid_reagent_mb: float = 0.0,
        deposit_to_vehicle: bool = True
    ) -> Dict[str, Any]:
        """
        Hook for Mekanism multi-tier synthetic diesel synthesis pipeline.
        Bridges carbon feedstocks and electrolytic hydrogen into diesel fuel
        deposited into ExpandedInventorySystem and consumed by VehicleEngine.
        """
        res = self.mekanism.process_synthetic_diesel_synthesis(
            carbon_count=carbon_count,
            hydrogen_mb=hydrogen_mb,
            route=route,
            tier=tier,
            energy_fe=energy_fe,
            acid_reagent_mb=acid_reagent_mb
        )

        # Deposit produced fluid into inventory tanks
        if res.diesel_fuel_mb > 0:
            from src.environment.cleanroom_mechanics import FluidStack
            self.expanded_inventory.add_fluid(
                FluidStack(fluid_id="synthetic_diesel", amount_mb=res.diesel_fuel_mb)
            )
            if deposit_to_vehicle:
                self.engine.add_diesel_fuel(res.diesel_fuel_mb)

        return {
            "diesel_fuel_mb": res.diesel_fuel_mb,
            "consumed_carbon_count": res.consumed_carbon_count,
            "consumed_hydrogen_mb": res.consumed_hydrogen_mb,
            "remaining_carbon_count": res.remaining_carbon_count,
            "remaining_hydrogen_mb": res.remaining_hydrogen_mb,
            "route": res.route,
            "tier": res.tier,
            "spent_energy_fe": res.spent_energy_fe,
            "waste_heat_flux": res.waste_heat_flux,
            "thermal_runaway": res.thermal_runaway,
            "thermodynamic_eta": res.thermodynamic_eta,
            "stoichiometric_ratio": res.stoichiometric_ratio,
            "engine_tank_level_mb": self.engine.diesel_fuel_mb
        }

    def hook_cleanroom_copaifera_diesel(
        self,
        dbh_cm: float = 60.0,
        hydrogen_mb: float = 200.0,
        tier: int = 3,
        use_hit_and_miss_direct: bool = False,
        load_su: float = 48.0,
        deposit_to_vehicle: bool = True,
    ) -> Dict[str, Any]:
        """
        Hook for Copaifera langsdorffii botanical oleoresin tapping, early-game
        HitAndMissEngine combustion (raw oleoresin -> RotationalKineticNetwork),
        and hydrocracked refining into copaifera_diesel for VehicleEngine.
        """
        from src.ui.voxelboxter_simulation import CopaiferaLangsdorffiiTree
        from src.environment.cleanroom_mechanics import (
            HitAndMissEngine,
            RotationalKineticNetwork,
            refine_copaifera_oleoresin,
        )
        tree = CopaiferaLangsdorffiiTree(dbh_cm=dbh_cm)
        tapped = tree.tap_oleoresin()
        raw_fluid = tapped["fluid"]
        if not tapped["tappable"] or raw_fluid.amount_mb <= 0.0:
            return {"tappable": False, "reason": tapped.get("reason", "NO_YIELD"), "diesel_mb": 0.0}

        if use_hit_and_miss_direct:
            net = RotationalKineticNetwork()
            hm_engine = HitAndMissEngine(name="node_hit_and_miss")
            burn = hm_engine.burn_fuel_tick(raw_fluid, load_su=load_su, network=net)
            self.expanded_inventory.add_fluid(raw_fluid)
            return {
                "tappable": True,
                "mode": "hit_and_miss_raw_oleoresin",
                "burn_tick": burn,
                "network_capacity_su": net.compute_network_state()["total_capacity_su"],
            }

        refined = refine_copaifera_oleoresin(
            oleoresin_mb=raw_fluid.amount_mb, hydrogen_mb=hydrogen_mb, tier=tier
        )
        diesel_fluid = refined["diesel_fluid"]
        if diesel_fluid.amount_mb > 0:
            self.expanded_inventory.add_fluid(diesel_fluid)
            if deposit_to_vehicle:
                self.engine.add_diesel_fuel(diesel_fluid.amount_mb)
        return {
            "tappable": True,
            "mode": "refined_copaifera_diesel",
            "diesel_mb": diesel_fluid.amount_mb,
            "refined_cetane": refined["refined_cetane"],
            "p_waste": refined["p_waste"],
            "engine_tank_level_mb": self.engine.diesel_fuel_mb,
        }

    def hook_game_loop_cycle(
        self,
        spline_s: float = 0.25,
        boost_cost: float = 15.0,
        retail_markup: float = 1.30,
        faction_shock: float = -65.0,
    ) -> Dict[str, Any]:
        """
        Unified F-Zero GX + Supermarket Simulator + Space Rangers / Mars-Industry
        tick bridging EnergyStripNetwork, BoostOverheatShieldGovernor, DiegeticShelf,
        CheckoutRegisterQueue, FactionCartelMatrix, DynamicContractBoard, and
        DiegeticPersonaVoiceBridge.
        """
        from src.environment.game_loop_systems import (
            MagneticBoostPad,
            EnergyStripNetwork,
            BoostOverheatShieldGovernor,
            DiegeticShelf,
            ShopperAgentBehavior,
            CheckoutRegisterQueue,
            FactionCartelMatrix,
            DynamicContractBoard,
            DiegeticPersonaVoiceBridge,
            LandfillSalvageYard,
        )
        strips = EnergyStripNetwork()
        strips.add_strip(MagneticBoostPad("pad_1", spline_s=spline_s, strip_type="boost"))
        strip_res = strips.apply_strip_at(spline_s, velocity=80.0, battery_charge=70.0)
        shield = BoostOverheatShieldGovernor()
        boost_res = shield.spend_boost(cost=boost_cost)

        shelf = DiegeticShelf("aisle_mars")
        shelf.stock_item("copaifera_jug", qty=5, unit_cost=12.0, markup=retail_markup)
        shopper = ShopperAgentBehavior("worker_1", budget=100.0)
        buy_res = shopper.browse_shelf(shelf, "copaifera_jug", base_valuation=15.0)
        pos = CheckoutRegisterQueue()
        pos.enqueue_shopper(shopper)
        pos_res = pos.scan_next_shopper(manual_scan_speed=1.2)

        cartel = FactionCartelMatrix()
        shock_res = cartel.apply_shock("mining_guild", "copaifera_diesel", delta=faction_shock)
        board = DynamicContractBoard()
        contract = board.generate_from_shortage("mining_guild", "copaifera_diesel", shock_res["shortage_pressure"])

        voice = DiegeticPersonaVoiceBridge().synthesize_contextual_utterance(
            "race_announcer", curvature_pressure=0.45, pas_h=0.82
        )
        salvage_yard = LandfillSalvageYard()
        salvage_yard.ingest_waste(spoiled_units=5.0, resin_pitch_mb=40.0, tailings_units=10.0)
        salvage_res = salvage_yard.process_salvage(cartel=cartel)
        dsp_sig = LandfillSalvageYard.compute_dsp_surface_signature()
        return {
            "race_strip": strip_res,
            "boost_shield": boost_res,
            "retail_buy": buy_res,
            "pos_clear": pos_res,
            "faction_shock": shock_res,
            "contract": contract,
            "voice_bridge": voice,
            "landfill_salvage": salvage_res,
            "dsp_surface_signature": dsp_sig,
        }

    def hook_cleanroom_aeronautics(
        self,
        balloon_volume_m3: float = 1200.0,
        gas_type: str = "helium",
        propeller_rpm: float = 1200.0,
        dt: float = 0.05
    ) -> Dict[str, Any]:
        """
        Hook for Create: Aeronautics free-flying rigid contraption.
        Calculates Archimedes buoyant envelope lift, propeller thrust, and Drucker-Prager structural stress.
        """
        self.aeronautics.balloon_volume_m3 = balloon_volume_m3
        self.aeronautics.gas_type = gas_type
        self.aeronautics.engine.throttle = min(1.0, propeller_rpm / 2000.0)
        phys = self.aeronautics.update_physics_step(dt=dt, inventory=self.inventory)
        return phys

    def hook_cleanroom_nutrition(
        self,
        food_id: str = "hearty_stew",
        nutrition: float = 8.0,
        saturation: float = 12.0
    ) -> Dict[str, Any]:
        """
        Hook for Farmer's Delight & Spice of Life Carrot/Onion mechanics.
        Carrot: permanent max HP milestones for unique foods.
        Onion: rolling Shannon entropy buffs/malaise penalties.
        """
        res = self.nutrition.consume_food(food_id=food_id, nutrition=nutrition, saturation=saturation)
        return {
            "food_id": food_id,
            "unique_foods_eaten": len(self.nutrition.foods_eaten_unique),
            "bonus_hearts": res["bonus_hearts"],
            "max_hp": res["max_hp"],
            "shannon_entropy": res["shannon_entropy"],
            "diversity_buff_active": res["diversity_buff_active"],
            "monotony_penalty_active": res["monotony_penalty_active"]
        }

    def hook_cleanroom_conduits_rednet(
        self,
        channel_color: str = "red",
        signal_strength: int = 255,
        power_active: bool = True,
        fluid_active: bool = True
    ) -> Dict[str, Any]:
        """
        Hook for EnderIO composite multi-voxel conduits and RedNet 16-channel bundled cables.
        """
        self.rednet.set_signal(channel_color, signal_strength)
        sig = self.rednet.get_signal(channel_color)
        transferred_fe = 0.0
        transferred_mb = 0.0
        if power_active:
            transferred_fe = self.conduit.transfer_power(500.0)
        if fluid_active:
            transferred_mb = self.conduit.transfer_fluid(250.0)

        return {
            "channel_color": channel_color,
            "channel_signal": sig,
            "bundled_mask": self.rednet.get_bundled_signal_mask(),
            "transferred_fe": transferred_fe,
            "transferred_mb": transferred_mb,
            "conduit_fe_stored": self.conduit.power_fe_stored,
            "conduit_fluid_stored": self.conduit.fluid_mb_stored
        }

    def hook_cleanroom_gasses(
        self,
        gas_id: str = "oxygen",
        gas_amount_mb: float = 2000.0,
        tube_tier: int = 1,
        dumping_mode: str = "IDLE",
        simulate_tracer: bool = True,
        trigger_hull_leak: bool = False,
        test_raycast_occlusion: bool = True,
        test_scuba: bool = True,
        test_rotary_condensentrator: bool = True,
        dt: float = 0.1
    ) -> Dict[str, Any]:
        """
        Comprehensive hook for Mekanism pressurized gas extensions, space survival
        tracer oxygen simulation, and U(1) gauge field atmospheric bridge.
        """
        # 1. Pressurized Tube Conduits
        tier_enum = GasTubeTier(max(1, min(4, tube_tier)))
        dump_enum = GasDumpingMode[dumping_mode.upper()] if dumping_mode.upper() in GasDumpingMode.__members__ else GasDumpingMode.IDLE

        self.conduit.has_gas_conduit = True
        self.conduit.gas_tier = tier_enum
        self.conduit.dumping_mode = dump_enum

        input_gas = GasStack(gas_id=gas_id, amount_mb=gas_amount_mb, pressure_atm=1.0)
        gas_transferred = self.conduit.transfer_gas(input_gas, atmosphere=self.aeronautics.atmosphere)

        # 2. Scuba Tank Breathing Apparatus
        scuba_res = {}
        if test_scuba:
            self.scuba_tank.fill(GasStack(gas_id="oxygen", amount_mb=5000.0))
            self.scuba_tank.is_active = True
            is_breathing, o2_consumed = self.scuba_tank.consume_breathing_gas(dt)
            scuba_res = {
                "scuba_active": self.scuba_tank.is_active,
                "is_breathing": is_breathing,
                "o2_consumed_mb": o2_consumed,
                "remaining_tank_mb": self.scuba_tank.gas_stack.amount_mb if self.scuba_tank.gas_stack else 0.0
            }

        # 3. Rotary Condensentrator Phase Transitions
        rotary_res = {}
        if test_rotary_condensentrator:
            test_gas = GasStack(gas_id="oxygen", amount_mb=500.0)
            produced_fluid, rem_gas, consumed_fe = self.rotary_condensentrator.condensentrate(
                gas=test_gas,
                available_energy_fe=2500.0
            )
            rotary_res = {
                "produced_fluid_id": produced_fluid.fluid_id if produced_fluid else None,
                "produced_fluid_mb": produced_fluid.amount_mb if produced_fluid else 0.0,
                "consumed_energy_fe": consumed_fe,
                "remaining_gas_mb": rem_gas
            }

        # 4. Brick-Based Tracer Oxygen Simulation
        tracer_res = {}
        if simulate_tracer:
            self.tracer_oxygen_engine.reset_molecules()
            if test_raycast_occlusion:
                self.tracer_oxygen_engine.add_brick_obstacle(1.0, 3.0, -2.0, 2.0, -2.0, 2.0)

            consumers = {
                "player_inside": (0.5, 0.0, 0.0),
                "player_partitioned": (4.0, 0.0, 0.0)
            }
            if trigger_hull_leak:
                if self.tracer_oxygen_engine.molecules:
                    self.tracer_oxygen_engine.molecules[0].position = [15.0, 0.0, 0.0]

            tracer_step = self.tracer_oxygen_engine.step(dt=dt, consumer_positions=consumers)
            tracer_res = {
                "is_depressurized": tracer_step["is_depressurized"],
                "leak_location": tracer_step["leak_location"],
                "active_envelope": tracer_step["active_envelope"],
                "player_inside_breathable": self.tracer_oxygen_engine.is_breathable("player_inside"),
                "player_partitioned_breathable": self.tracer_oxygen_engine.is_breathable("player_partitioned"),
                "consumer_saturation": tracer_step["consumer_saturation"]
            }

        # 5. U(1) Gauge Atmospheric Bridge
        A_mu = torch.tensor([101.3, 1.0, 0.0, 0.0], dtype=torch.float32)
        dA_dx = torch.tensor([-0.5, 0.0, 0.2, 0.0], dtype=torch.float32)
        dA_dy = torch.tensor([0.0, -0.2, 0.0, 0.3], dtype=torch.float32)
        dA_dz = torch.tensor([0.0, 0.0, -0.3, 0.0], dtype=torch.float32)
        dA_dt = torch.tensor([0.0, 0.1, 0.0, 0.0], dtype=torch.float32)

        gauge_fields = self.u1_gauge_bridge.compute_field_tensor(A_mu, dA_dx, dA_dy, dA_dz, dA_dt)
        continuity_check = self.u1_gauge_bridge.check_continuity_and_plug_leak(
            drho_dt=-0.1,
            div_j=0.1
        )

        return {
            "gas_transferred_mb": gas_transferred,
            "conduit_gas_tier": tier_enum.name,
            "conduit_dumping_mode": dump_enum.name,
            "conduit_gas_stored_mb": self.conduit.gas_stored.amount_mb if self.conduit.gas_stored else 0.0,
            "scuba_telemetry": scuba_res,
            "rotary_telemetry": rotary_res,
            "tracer_telemetry": tracer_res,
            "gauge_action_density": gauge_fields["action_density"].item(),
            "gauge_invariant_f_squared": gauge_fields["invariant_F_squared"].item(),
            "gauge_is_conserved": continuity_check["is_conserved"]
        }

    def hook_cleanroom_logistics(
        self,
        belt_tier: int = 2,
        inserter_speed: float = 1.5,
        stack_size: int = 4,
        dt: float = 0.05
    ) -> Dict[str, Any]:
        """
        Hook for Factorio transport belts and directional inserters.
        """
        self.transport_belt.belt_tier = belt_tier
        self.inserter.swing_speed = inserter_speed
        self.inserter.stack_capacity = stack_size
        self.transport_belt.advance_items(dt)
        throughput = 15.0 * belt_tier
        inserter_rate = inserter_speed * stack_size
        return {
            "belt_tier": belt_tier,
            "belt_throughput_items_per_sec": throughput,
            "inserter_rate_items_per_sec": inserter_rate,
            "left_lane_items": len(self.transport_belt.left_lane),
            "right_lane_items": len(self.transport_belt.right_lane)
        }

    def hook_cleanroom_mob(
        self,
        base_hp: float = 40.0,
        attack_damage: float = 6.0,
        affix_1: str = "Bulwark",
        affix_2: str = "Berserk",
        subtype: EnemySubtype = EnemySubtype.NONE,
        ambulatory_class: AmbulatoryClass = AmbulatoryClass.BIPED
    ) -> Dict[str, Any]:
        """
        Hook for Mob Properties and AtomicStryker's Infernal Mobs affixes.
        Composes with AdaptiveSkeletonHarness morphology.
        """
        self.mob_properties.base_max_health = base_hp
        self.mob_properties.attack_damage = attack_damage
        self.mob_properties.subtype = subtype
        self.mob_properties.ambulatory = ambulatory_class
        self.mob_properties.affixes.clear()
        for aff_str in (affix_1, affix_2):
            if aff_str and aff_str != "None":
                try:
                    self.mob_properties.affixes.append(InfernalAffix(aff_str))
                except ValueError:
                    pass
        self.mob_properties.apply_subtype_mutations()
        return {
            "mob_id": self.mob_properties.mob_id,
            "subtype": self.mob_properties.subtype.name,
            "ambulatory": self.mob_properties.ambulatory.name,
            "effective_hp": self.mob_properties.effective_max_health,
            "attack_damage": self.mob_properties.attack_damage,
            "movement_speed": self.mob_properties.movement_speed,
            "active_affixes": [a.value for a in self.mob_properties.affixes]
        }

    def hook_cleanroom_fauna_genetics(
        self,
        mutation_rate: float = 0.05
    ) -> Dict[str, Any]:
        """
        Hook for Animal Husbandry Mendelian phenotypic inheritance.
        """
        self.fauna_genetics.mutation_rate = mutation_rate
        partner = FaunaGeneticsComponent(
            allele_speed=(1.2, 0.9),
            allele_jump=(1.1, 1.3),
            allele_yield=(1.4, 1.0),
            mutation_rate=mutation_rate
        )
        offspring = self.fauna_genetics.breed_with(partner)
        return {
            "parent_speed": self.fauna_genetics.expressed_speed,
            "parent_jump": self.fauna_genetics.expressed_jump,
            "parent_yield": self.fauna_genetics.expressed_yield,
            "offspring_speed": offspring.expressed_speed,
            "offspring_jump": offspring.expressed_jump,
            "offspring_yield": offspring.expressed_yield,
            "mutation_rate": mutation_rate
        }

    def hook_cleanroom_inventory(
        self,
        item_id: int = 1,
        count: int = 64
    ) -> Dict[str, Any]:
        """
        Hook for ExpandedInventorySystem (ItemStacks, FluidStacks, GasStacks).
        """
        stack = ItemStack(item_id=item_id, count=count)
        self.expanded_inventory.insert_item(stack)
        return {
            "total_slots": self.expanded_inventory.size,
            "used_slots": len(self.expanded_inventory.slots),
            "fluid_tanks": {k: v.amount_mb for k, v in self.expanded_inventory.fluid_tanks.items()},
            "gas_tanks": {k: v.amount_mb for k, v in self.expanded_inventory.gas_tanks.items()}
        }

    def hook_modular_weapon_bayesian_network(
        self,
        barrel: str = "B1",
        ammo: str = "A1",
        attachment: str = "T1",
        weather: str = "W1",
        location: str = "Chest",
        dr_flat: float = 0.0,
        p_armor_reduction: float = 0.0
    ) -> Dict[str, Any]:
        """
        Hook for Cleanroom #11: Modular Weapon Bayesian Network & D-Wave Annealing Arbitration.
        """
        net = ModularWeaponBayesianNetwork()
        cfg = WeaponComponentConfig(barrel=barrel, ammo=ammo, attachment=attachment, weather=weather, location=location)
        armor = ArmorConfig(dr_flat=dr_flat, p_armor_reduction=p_armor_reduction)
        damage_res = net.compute_damage_analytic(cfg, armor)
        best_cfg, min_energy = net.solve_qubo_simulated_annealing(steps=25)
        return {
            "analytic_damage": damage_res,
            "qubo_ground_state": best_cfg.tolist(),
            "qubo_min_energy": min_energy
        }

    # ---------------------------------------------------------------------
    # Exterior Mechanics Hooks (Outside cleanroom_mechanics.py)
    # ---------------------------------------------------------------------
    def hook_chisel_octree(
        self,
        x: int = 0,
        y: int = 0,
        z: int = 0,
        carve: bool = True,
        material_id: int = 1
    ) -> Dict[str, Any]:
        """
        Hook for Chisels & Bits Morton-encoded PointerlessOctree bit operations.
        """
        if carve:
            retrieved = self.chisel_carve_bit(x, y, z, material_id)
            action = "carve"
        else:
            self.chisel_place_bit(x, y, z, material_id)
            retrieved = material_id
            action = "place"
        return {
            "action": action,
            "coord": (x, y, z),
            "material_id": retrieved,
            "total_morton_bits": len(self.octree.morton_grid),
            "inventory_mass": dict(self.inventory.block_masses)
        }

    def hook_cleanroom_piston(
        self,
        player_id: str = "player_sovereign",
        source_coord: Tuple[int, int, int] = (0, 0, 0),
        push_direction: Tuple[int, int, int] = (1, 0, 0),
        impulse_magnitude: float = 500.0,
        construct_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Hook for Cleanroom Handheld Piston tool interacting with PointerlessOctree,
        PermissionsManager, StructuralGraph, and RigidBody.
        """
        from src.environment.cleanroom_mechanics import HandheldPistonTool
        tool = HandheldPistonTool(impulse_magnitude=impulse_magnitude)
        graph = self.voxelboxter.constructs.get(construct_id) if construct_id and hasattr(self, "voxelboxter") else None
        res = tool.fire(
            player_id=player_id,
            source_coord=source_coord,
            push_direction=push_direction,
            octree=self.octree,
            permissions_manager=self.permissions,
            graph=graph,
            node_editor=self
        )
        return {
            "status": res.status.name,
            "target_type": res.target_type,
            "source_coord": res.source_coord,
            "dest_coord": res.dest_coord,
            "betti_numbers": res.betti_numbers,
            "topological_complexity": res.topological_complexity,
            "macro_move_report": res.macro_move_report,
            "kinetic_impulse_report": res.kinetic_impulse_report,
            "fossilization_wager_enforced": res.fossilization_wager_enforced,
            "message": res.message
        }

    def hook_cleanroom_terrain_generation(
        self,
        chunk_x: int = 0,
        chunk_z: int = 0,
        y_min: int = 0,
        y_max: int = 32,
        step: int = 4
    ) -> Dict[str, Any]:
        """
        Hook for Multiplexed Perlin-Worley-Gyroid procedural chunk generation into PointerlessOctree.
        """
        from src.environment.cleanroom_mechanics import PerlinWorleyGyroidGenerator
        gen = PerlinWorleyGyroidGenerator()
        return gen.generate_chunk(
            chunk_x=chunk_x,
            chunk_z=chunk_z,
            octree=self.octree,
            y_min=y_min,
            y_max=y_max,
            step=step
        )


    def hook_weft_region_ticker(self, dt: float = 0.05) -> Dict[str, Any]:
        """Hook for Weft-inspired Parallel Region Ticking and Dormant Catch-Up."""
        from src.environment.cleanroom_mechanics import ParallelRegionTicker
        ticker = getattr(self.voxelboxter, 'region_ticker', None)
        if ticker is None:
            ticker = ParallelRegionTicker()
        return ticker.tick_all(dt=dt)

    def hook_sovereign_rupture_check(
        self,
        normal_stress: float = 100.0,
        shear_stress: float = 400.0,
        corrugation_iterations: int = 6,
        external_sycophancy_pressure: float = 0.8
    ) -> Dict[str, Any]:
        """Hook for Anti-Nash-Kuiper Sovereign Rupture and Mandy's Mohr-Coulomb Veto."""
        from src.environment.cleanroom_mechanics import SovereignRuptureOperator
        op = getattr(self.voxelboxter, 'rupture_operator', None) or SovereignRuptureOperator()
        status = op.evaluate_sycophancy_vs_rupture(
            normal_stress_sigma=normal_stress,
            shear_stress_tau=shear_stress,
            corrugation_iterations=corrugation_iterations,
            external_sycophancy_pressure=external_sycophancy_pressure
        )
        return {
            "is_ruptured": status.is_ruptured,
            "yield_mechanism": status.yield_mechanism,
            "mandy_veto_triggered": status.mandy_veto_triggered,
            "billy_mischief_score": status.billy_mischief_score,
            "love_invariant_preserved": status.love_invariant_preserved,
            "message": status.message
        }

    def hook_gsplat_ingest(
        self,
        file_path: str,
        target_dim: int = 128,
        density_scale: float = 1.0
    ) -> Dict[str, Any]:
        """Hook 1: Gaussian Splatting Ingestion (KHR_gaussian_splatting)."""
        return self.octree.ingest_gaussian_splats(file_path, target_dim=target_dim, density_scale=density_scale)

    def hook_wasserstein_rasterization(
        self,
        residues_tensor: torch.Tensor,
        iteration: int = 1,
        mass_budget: float = 1.0
    ) -> np.ndarray:
        """Hook 2: Wasserstein Mass Collapse Rasterization."""
        return self.octree.apply_wasserstein_rasterization(residues_tensor, iteration=iteration, mass_budget=mass_budget)

    def hook_conjugate_color_transport(
        self,
        rgb_tensor: torch.Tensor,
        kappa: float = 0.15
    ) -> torch.Tensor:
        """Hook 3: Conjugate Color Transport (OKLab Brenier push-forward)."""
        return self.octree.apply_conjugate_color_transport(rgb_tensor, kappa=kappa)

    def hook_mandelbulb_fractal(
        self,
        coords_3d: torch.Tensor,
        power: int = 8
    ) -> torch.Tensor:
        """Hook 6: Mandelbulb Recursive Embedding & Fractal Texture Synthesizer."""
        return self.octree.sample_mandelbulb_fractal_texture(coords_3d, power=power)

    def hook_anisotropic_weathering(
        self,
        dt: float = 0.1,
        pressure_gradient: Optional[Tuple[float, float, float]] = None
    ) -> Dict[str, Any]:
        """Hook 13: FBM Anisotropic Weathering & Ley Line Erosion."""
        return self.octree.anisotropic_weathering_pass(dt=dt, pressure_gradient=pressure_gradient)

    def hook_emergent_baking(
        self,
        center_coord: Tuple[int, int, int],
        radius: int = 4,
        player_id: str = "player"
    ) -> Dict[str, Any]:
        """Hook 14: Emergent Baking & Poincare Fossilization."""
        return self.baking_engine.bake_construct(self.octree, center_coord=center_coord, radius=radius, player_id=player_id)

    def hook_parallel_sorting_entropy(
        self,
        omega_heads: torch.Tensor,
        gauge_circulation: torch.Tensor,
        euler_chi: Union[torch.Tensor, float] = 1.0,
        lambda_min: float = 1e-3,
        kappa_accel: float = 1.0,
        k_B: float = 1.0
    ) -> Dict[str, Any]:
        r"""
        Hook for Eq 1: Parallel Sorting Entropy with Gauge Field Circulation:
        \Delta S_{sort}^{\parallel} = \eta(N_{heads}) \sum_{h=1}^{N_{heads}} \kappa_{accel} \left[ k_B \ln \Omega_h - \oint_{\gamma_h} (\nabla \times \boldsymbol{\mathcal{G}}_h)\cdot d\boldsymbol{\ell} + \chi_h \, \lambda_{min}^{-1} \right]
        """
        return self.carnot_ledger.compute_parallel_sorting_entropy(
            omega_heads=omega_heads,
            gauge_circulation=gauge_circulation,
            euler_chi=euler_chi,
            lambda_min=lambda_min,
            kappa_accel=kappa_accel,
            k_B=k_B
        )

    def hook_fractal_lhopital_regularization(
        self,
        lambda_min: float = 1e-3,
        kappa_accel: float = 1.0,
        fractal_dim_D: float = 2.73,
        C_constant: float = 1.0
    ) -> Dict[str, Any]:
        r"""
        Hook for Eq 2: Non-Differentiable Fractal L'Hopital Regularization:
        R_{reg} = lim_{eps -> eps_min^+} C * eps^{2-D}, eps_min = lambda_min / kappa_accel.
        """
        return self.octree.apply_fractal_lhopital_regularization(
            lambda_min=lambda_min,
            kappa_accel=kappa_accel,
            fractal_dim_D=fractal_dim_D,
            C_constant=C_constant
        )

    def hook_isolated_weierstrass_eval(
        self,
        z_points: Optional[List[Tuple[float, float]]] = None,
        fractal_a: float = 0.5,
        fractal_b: int = 7,
        dps: int = 40,
        timeout_seconds: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Evaluates Weierstrass-Enneper minimal surface quadrature and Weierstrass
        nowhere-differentiable curves across an out-of-process UnsafeIsolationSandbox,
        coupled with PointerlessOctree fractal L'Hopital cutoff regularization.
        """
        from src.safety.unsafe_isolation_sandbox import UnsafeIsolationSandbox

        sandbox = UnsafeIsolationSandbox(default_timeout_seconds=timeout_seconds)
        iso_res = sandbox.evaluate_weierstrass_isolated(
            z_points=z_points or [(0.25, 0.15)],
            fractal_a=fractal_a,
            fractal_b=fractal_b,
            dps=dps,
            timeout_seconds=timeout_seconds,
        )
        fractal_info = iso_res.get("weierstrass_fractal", {})
        d_est = float(fractal_info.get("hausdorff_dim_estimate", 2.0))
        reg_diag = self.hook_fractal_lhopital_regularization(fractal_dim_D=max(2.01, min(2.95, d_est + 1.0)))
        return {
            "isolated_weierstrass": iso_res,
            "octree_lhopital": reg_diag,
        }

    def hook_compile_chiral_isolated(
        self,
        graph_spec: Dict[str, Any],
        module_name: str = "node_script_flow",
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Compiles node-graph workflows via ChiralGraphCompiler and runs the emitted
        Python form inside UnsafeIsolationSandbox (zero shared CPython heap).
        """
        from src.core.chiral_graph_compiler import ChiralGraphCompiler

        compiler = ChiralGraphCompiler(state_dim=32)
        artifact = compiler.compile_and_execute_isolated(
            graph_or_state=graph_spec,
            module_name=module_name,
            payload=payload or {},
        )
        return artifact.to_dict()

    def hook_valley_vorticity_sweep(
        self,
        curl_fields: torch.Tensor,
        area_normals: torch.Tensor,
        tau_crit: float = 2.5
    ) -> Tuple[torch.Tensor, bool, Dict[str, Any]]:
        r"""
        Hook for Eq 3: Valley Vorticity Flux Threshold & Sweep Operator:
        \Upsilon_{valley} = \sum_{j} \oint_{\partial \gamma_j} (\nabla \times \boldsymbol{\mathcal{S}}) \cdot d\mathbf{A} > \tau_{crit} \implies \hat{\mathcal{P}}_{sweep}
        """
        from src.core.fgrt_primitives import ValleyVorticitySweeper
        sweeper = ValleyVorticitySweeper(tau_crit=tau_crit)
        upsilon = float(sweeper.compute_vorticity_flux(curl_fields, area_normals).sum().item())
        swept_state, triggered, diag = sweeper.apply_sweep_operator(curl_fields, upsilon, tau_crit=tau_crit)
        if triggered:
            self.octree.sweep_valley_vorticity(tau_crit=tau_crit)
        return swept_state, triggered, diag

    def hook_adaptive_rig(
        self,
        subtype: EnemySubtype = EnemySubtype.NONE,
        ambulatory_class: AmbulatoryClass = AmbulatoryClass.BIPED,
        difficulty_scale: float = 1.0
    ) -> Dict[str, Any]:
        """
        Hook for procedural character and enemy rig generation via AdaptiveSkeletonHarness.
        """
        return self.generate_enemy_rig(subtype, ambulatory_class, difficulty_scale)

    def hook_dual_yield_stress(
        self,
        pressure_val: float = 100.0,
        shear_val: float = 50.0,
        friction_angle: float = 30.0,
        cohesion: float = 20.0
    ) -> Dict[str, Any]:
        """
        Hook for geotechnical dual-regime plasticity (Mohr-Coulomb & Drucker-Prager).
        """
        mc = MohrCoulombProjection(friction_angle=friction_angle, cohesion=cohesion)
        dp = DruckerPragerProjection(alpha=0.25, k=cohesion * 2.0)
        p_tensor = torch.tensor([[pressure_val, shear_val, pressure_val * 0.5]])
        load_tensor = torch.tensor([[shear_val, pressure_val, shear_val * 0.5]])
        mc_out = mc(p_tensor, load_tensor)
        dp_out = dp(p_tensor, load_tensor)
        return {
            "mohr_coulomb_flow": mc_out.mean().item(),
            "drucker_prager_flow": dp_out.mean().item(),
            "pressure": pressure_val,
            "shear": shear_val
        }

    # ---------------------------------------------------------------------
    # Extended Cleanroom Systems Hooks
    # ---------------------------------------------------------------------
    def hook_create_rotational_network(
        self,
        capacity_su: float = 2048.0,
        stress_su: float = 512.0,
        rpm: float = 64.0
    ) -> Dict[str, Any]:
        """Hook for Create Mod Rotational Kinetic Network (Stress Units, RPM, Torques)."""
        from src.environment.cleanroom_mechanics import RotationalNode
        motor = RotationalNode(name="waterwheel", rpm=rpm, stress_capacity_su=capacity_su, direction=1)
        crusher = RotationalNode(name="crushing_wheel", rpm=rpm, stress_impact_su=stress_su / rpm if rpm > 0 else 0.0)
        self.rotational_net.add_node(motor)
        self.rotational_net.add_node(crusher)
        return self.rotational_net.compute_network_state()

    def hook_tconstruct_smeltery(
        self,
        tool_type: str = "pickaxe",
        head_material: str = "cobalt",
        handle_material: str = "wood",
        redstone_mod: int = 2,
        quartz_mod: int = 15
    ) -> Dict[str, Any]:
        """Hook for Tinkers' Construct Modular Tools and Smeltery Alloying."""
        from src.environment.cleanroom_mechanics import ToolMaterial, ToolPartType, MaterialTrait
        cobalt_trait = MaterialTrait(name="Lightweight", description="Swings faster", stat_multipliers={"speed_mult": 1.15})
        wood_trait = MaterialTrait(name="Ecological", description="Regenerates durability", stat_multipliers={})
        
        head = ToolMaterial(name=head_material, head_durability=800, mining_speed=12.0, attack_damage=5.0, harvest_level=4, traits=[cobalt_trait])
        handle = ToolMaterial(name=handle_material, head_durability=100, handle_modifier=1.1, traits=[wood_trait])
        
        self.modular_tool.tool_type = tool_type
        self.modular_tool.parts = {ToolPartType.HEAD: head, ToolPartType.HANDLE: handle}
        self.modular_tool.modifiers = {"redstone": redstone_mod, "quartz": quartz_mod}
        self.modular_tool.recalculate_stats()
        
        # Smeltery casting test
        self.smeltery.add_molten_fluid("molten_copper", 300.0)
        self.smeltery.add_molten_fluid("molten_tin", 100.0)
        bronze_cast = self.smeltery.cast_part("pickaxe_head", "molten_bronze", required_mb=288.0)
        
        return {
            "tool_type": self.modular_tool.tool_type,
            "max_durability": self.modular_tool.max_durability,
            "mining_speed": self.modular_tool.effective_mining_speed,
            "attack_damage": self.modular_tool.effective_attack_damage,
            "harvest_level": self.modular_tool.harvest_level,
            "cast_result": bronze_cast,
            "molten_tanks": dict(self.smeltery.molten_tank)
        }

    def hook_rustic_delight(
        self,
        raw_beans: int = 10,
        hot_water_mb: float = 1000.0,
        raw_cotton: int = 5
    ) -> Dict[str, Any]:
        """Hook for Rustic Delight (Coffee roasting & brewing, cotton ginning)."""
        roasted = self.rustic_delight.process_coffee_roasting(raw_beans)
        coffee_brew = self.rustic_delight.brew_coffee(roasted, hot_water_mb)
        strings, seeds = self.rustic_delight.gin_cotton(raw_cotton)
        return {
            "roasted_coffee_beans": roasted,
            "brewed_coffee": coffee_brew,
            "cotton_strings_yield": strings,
            "cotton_seeds_yield": seeds
        }

    def hook_jade_raycast(
        self,
        block_id: int = 50,
        block_name: str = "deepslate_iron_ore",
        crop_age: int = 4
    ) -> Dict[str, Any]:
        """Hook for Jade (WAILA/HWYLA) HUD raycast inspector."""
        data = self.jade.inspect_voxel(block_id=block_id, block_name=block_name, player_tool=self.modular_tool, crop_age=crop_age)
        return {
            "block_name": data.block_name,
            "harvest_tool": data.harvest_tool,
            "harvest_level": data.harvest_level,
            "can_harvest": data.can_harvest,
            "hardness": data.current_hardness,
            "crop_growth_percent": data.crop_growth_percent
        }

    def hook_ferritecore_fastmap(
        self,
        property_key: str = "facing",
        property_val: str = "north"
    ) -> Dict[str, Any]:
        """Hook for FerriteCore blockstate deduplication FastMap."""
        props = {property_key: property_val, "waterlogged": False, "powered": True}
        state_id = self.fast_map.intern_state(props)
        mask = self.fast_map.pack_neighbor_occlusion([True, False, True, False, False, True])
        return {
            "interned_state_id": state_id,
            "retrieved_props": self.fast_map.get_properties(state_id),
            "bitpacked_occlusion_mask": mask
        }

    def hook_waystones(
        self,
        action: str = "warp",
        current_pos: Tuple[int, int, int] = (0, 64, 0),
        target_name: str = "spawn",
        xp_level: int = 30
    ) -> Dict[str, Any]:
        """Hook for Waystones dimensional teleportation network."""
        from src.environment.cleanroom_mechanics import WaystoneNode
        self.waystones.activate_waystone("player_1", target_name)
        warp_res = self.waystones.warp_player(
            player_uuid="player_1",
            current_pos=current_pos,
            target_id=target_name,
            current_xp_level=xp_level
        )
        return warp_res

    def hook_lootr_containers(
        self,
        container_id: str = "dungeon_chest_1",
        player_uuid: str = "player_alpha",
        tier: int = 2
    ) -> Dict[str, Any]:
        """Hook for Lootr per-player unique container instancing."""
        loot_items = self.lootr.get_or_generate_loot(container_id, player_uuid, loot_tier=tier)
        return {
            "container_id": container_id,
            "player_uuid": player_uuid,
            "item_count": len(loot_items),
            "items": [{"id": item.item_id, "count": item.count, "name": item.metadata.display_name} for item in loot_items]
        }

    def hook_easy_anvils(
        self,
        current_dura: int = 50,
        max_dura: int = 250,
        ingots: int = 2,
        enchants: int = 3
    ) -> Dict[str, Any]:
        """Hook for Easy Anvils prior work penalty elimination."""
        from src.environment.cleanroom_mechanics import EasyAnvilsSystem
        return EasyAnvilsSystem.calculate_repair_cost(
            current_durability=current_dura,
            max_durability=max_dura,
            material_count=ingots,
            enchantment_count=enchants
        )

    def hook_all_the_heads(
        self,
        subtype: EnemySubtype = EnemySubtype.VOID_STALKER,
        ambulatory: AmbulatoryClass = AmbulatoryClass.BIPED,
        impact_impulse_J: float = 75.0,
        beheading_lvl: int = 2
    ) -> Dict[str, Any]:
        """Hook for Cranial Joint Shear rupture and trophy fossil collection."""
        from src.environment.cleanroom_mechanics import CranialJointShearRegistry
        head = CranialJointShearRegistry.roll_decapitation(
            subtype=subtype,
            ambulatory=ambulatory,
            impact_impulse_J=impact_impulse_J,
            beheading_level=beheading_lvl
        )
        return {
            "subtype": subtype.name if hasattr(subtype, 'name') else str(subtype),
            "ambulatory": ambulatory.name if hasattr(ambulatory, 'name') else str(ambulatory),
            "head_dropped": head is not None,
            "head_name": head.metadata.display_name if head else None
        }

    def hook_enchantment_industry(
        self,
        blank_books: int = 1,
        book_name: str = "Efficiency V",
        fluid_xp_mb: float = 500.0
    ) -> Dict[str, Any]:
        """Hook for Create: Enchantment Industry (liquid XP, book copying, hyper-enchanting)."""
        from src.environment.cleanroom_mechanics import ItemStack
        book_stack = ItemStack(item_id=340, count=blank_books)
        printed, cost = self.enchantment_industry.print_enchanted_book(book_stack, book_name, fluid_xp_mb)
        hyper_lvl, hyper_cost = self.enchantment_industry.hyper_enchant(5, 5, fluid_xp_mb - cost)
        return {
            "printed_book": printed.metadata.display_name if printed else None,
            "xp_consumed_mb": cost,
            "hyper_enchant_level": hyper_lvl,
            "hyper_cost_mb": hyper_cost
        }

    def hook_climate_rivers(
        self,
        biome_type: str = "alpine_rapids",
        slope: float = 0.05
    ) -> Dict[str, Any]:
        """Hook for Climate Rivers biome-specific hydrologic velocity vectors."""
        from src.environment.cleanroom_mechanics import ClimateRiverSegment, RiverBiomeType
        b_enum = getattr(RiverBiomeType, biome_type.upper(), RiverBiomeType.ALPINE_RAPIDS)
        seg = ClimateRiverSegment(biome_type=b_enum, slope_gradient=slope)
        vec = seg.compute_flow_vector()
        return {
            "biome": b_enum.value,
            "slope": slope,
            "flow_velocity_vector_mps": vec,
            "channel_width_m": seg.channel_width_m
        }

    def hook_combat_nouveau(
        self,
        category_str: str = "sword",
        charge_ratio: float = 1.0,
        is_crit: bool = True
    ) -> Dict[str, Any]:
        """Hook for Combat Nouveau (Jeb combat test: weapon reach, charge, sweep interrupt)."""
        from src.environment.cleanroom_mechanics import CombatNouveauProfile, WeaponCategory
        w_enum = getattr(WeaponCategory, category_str.upper(), WeaponCategory.SWORD)
        profile = CombatNouveauProfile.create(w_enum)
        return profile.calculate_attack_strike(charge_ratio=charge_ratio, is_critical=is_crit)

    def hook_hotbar_swapper(
        self,
        swap_row: int = 1
    ) -> Dict[str, Any]:
        """Hook for Hotbar Swapper / Hotbar Keybinds inventory paging."""
        self.hotbar_swapper.swap_with_row(swap_row - 1)
        return {
            "active_hotbar_page": self.hotbar_swapper.active_page,
            "hotbar_slots_occupied": sum(1 for s in self.hotbar_swapper.hotbar if s is not None)
        }

    def hook_projecte_emc(
        self,
        action: str = "burn",
        item_id: str = "diamond",
        count: int = 2,
        player_uuid: str = "player_alpha"
    ) -> Dict[str, Any]:
        """Hook for ProjectE Equivalent Exchange recursive EMC solver."""
        if action == "burn":
            gain = self.project_e.burn_item_for_emc(player_uuid, item_id, count)
            return {
                "action": "burn",
                "emc_gained": gain,
                "current_stored_emc": self.project_e.player_emc.get(player_uuid, 0),
                "learned_items_count": len(self.project_e.learned_items.get(player_uuid, set()))
            }
        else:
            transmuted = self.project_e.transmute_item(player_uuid, item_id, count)
            return {
                "action": "transmute",
                "item_transmuted": item_id,
                "count": transmuted,
                "current_stored_emc": self.project_e.player_emc.get(player_uuid, 0)
            }

    def hook_cauldron_brewing(
        self,
        reagent: str = "nether_wart",
        stir_dir: bool = True,
        heat_active: bool = True
    ) -> Dict[str, Any]:
        """Hook for Diegetic Cauldron Brewing pipeline."""
        self.cauldron.heat_source_active = heat_active
        self.cauldron.heat_tick(dt=2.0)
        self.cauldron.stir(direction_cw=stir_dir)
        state = self.cauldron.add_reagent(reagent)
        return {
            "cauldron_temp_k": self.cauldron.temperature_k,
            "brew_state": state,
            "stir_count": self.cauldron.stir_count,
            "reagents": list(self.cauldron.added_reagents)
        }

    def hook_multipart_subgrid(
        self,
        side: str = "north",
        subgrid_yaw: float = 45.0
    ) -> Dict[str, Any]:
        """Hook for Multipart voxel cells (vertical slabs) & subgrid bundled wire transforms."""
        from src.environment.cleanroom_mechanics import MultipartVoxelCell
        cell = MultipartVoxelCell(coord=(0, 64, 0))
        placed = cell.place_vertical_slab(side=side, material_id=1)
        wire_vec = self.wire_harness.transform_signal_vector((1.0, 0.0, 0.0), subgrid_yaw_deg=subgrid_yaw)
        return {
            "vertical_slab_placed": placed,
            "sub_parts_count": len(cell.sub_parts),
            "subgrid_wire_world_vector": wire_vec
        }

    def hook_bag_of_holding(
        self,
        is_nested_bag: bool = False
    ) -> Dict[str, Any]:
        """Hook for Bag of Holding dimensional storage & void safeguard."""
        from src.environment.cleanroom_mechanics import ItemStack, ItemMetadata
        item = ItemStack(item_id=999, metadata=ItemMetadata(custom_nbt={"is_bag_of_holding": is_nested_bag}))
        res = self.bag_of_holding.insert_item(item)
        return {
            "bag_tier": self.bag_of_holding.tier.name,
            "insert_result": res,
            "is_void_collapsed": self.bag_of_holding.is_void_collapsed
        }

    def hook_crop_breeding_giant(
        self,
        action: str = "breed",
        crop_species: str = "wheat",
        g1: int = 10,
        g2: int = 8
    ) -> Dict[str, Any]:
        """Hook for IC2 crop breeding genetics & 3x3 giant crop multi-blocks."""
        from src.environment.cleanroom_mechanics import IC2CropGenome
        partner = IC2CropGenome(crop_species=crop_species, growth=g2, gain=g2, resistance=g1)
        offspring = self.crop_genome.cross_breed(partner)
        
        # Test 3x3 giant crop
        grid = {(x, z): 7 for x in (-1, 0, 1) for z in (-1, 0, 1)}
        can_fuse = self.giant_crop.check_and_fuse_3x3(grid, 0, 0)
        return {
            "parent_growth": self.crop_genome.growth,
            "offspring_growth": offspring.growth,
            "offspring_gain": offspring.gain,
            "offspring_resistance": offspring.resistance,
            "can_fuse_3x3_giant_crop": can_fuse
        }

    # ---------------------------------------------------------------------
    # Attention & Cognitive Routing Hooks
    # ---------------------------------------------------------------------
    def hook_modular_attention(
        self,
        x: torch.Tensor,
        path_topology_vectors: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """Hook for ModularAttention multi-field attention and Birkhoff projection."""
        if x.dim() == 1:
            x_in = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            x_in = x.unsqueeze(1)
        else:
            x_in = x
        attn_out = self.modular_attention(x_in, mask=mask, path_topology_vectors=path_topology_vectors)
        integrity = self.modular_attention.validate_structural_integrity()
        return {
            "attended_tensor": attn_out,
            "birkhoff_integrity": integrity.all().item() if hasattr(integrity, 'all') else True,
            "output_norm": torch.norm(attn_out).item()
        }

    def hook_autoeclectic_response(
        self,
        state: torch.Tensor,
        spectral_entropy: torch.Tensor
    ) -> Dict[str, Any]:
        """Hook for AutoeclecticResponderHead diegetic response modulation."""
        if state.dim() == 1:
            state_in = state.unsqueeze(0)
        else:
            state_in = state
        if spectral_entropy.dim() == 1:
            spectral_entropy = spectral_entropy.unsqueeze(-1)
        elif spectral_entropy.dim() == 0:
            spectral_entropy = spectral_entropy.view(1, 1)
        resp = self.autoeclectic_head(state_in, spectral_entropy=spectral_entropy)
        return {
            "diegetic_response": resp,
            "response_norm": torch.norm(resp).item()
        }

    def hook_knowledge_dyad_association(
        self,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor
    ) -> Dict[str, Any]:
        """Hook for DataAssociationLayer cross-modal fusion into coprime residues."""
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        if image_emb.dim() == 1:
            image_emb = image_emb.unsqueeze(0)
        residues = self.data_association(text_emb, image_emb)
        return {
            "residues": residues,
            "num_residues": residues.shape[-1],
            "residue_norm": torch.norm(residues).item()
        }

    def hook_calm_trajectory_veto(
        self,
        trajectory_history: torch.Tensor,
        h_mischief: float = 0.0,
        dt: float = 1.0
    ) -> Dict[str, Any]:
        """Hook for CALM trajectory momentum monitor and non-dual veto gating."""
        if trajectory_history.dim() == 2:
            hist_in = trajectory_history.unsqueeze(0)
        else:
            hist_in = trajectory_history
        abort_score, rho_factor, step_factor, forcing, gauge, constraints = self.calm(
            hist_in, h_mischief=h_mischief, dt=dt
        )
        calm_veto = (abort_score.mean().item() > 0.5) or (step_factor.mean().item() < 0.5)
        gauge_val = torch.sigmoid(gauge).mean().item()
        return {
            "abort_score": abort_score.mean().item(),
            "rho_factor": rho_factor.mean().item(),
            "step_factor": step_factor.mean().item(),
            "gauge": gauge_val,
            "calm_veto": calm_veto,
            "constraints": constraints.squeeze().detach().cpu().numpy().tolist() if constraints is not None else []
        }

    def hook_dynamic_attention_mask(
        self,
        violations: Union[torch.Tensor, float],
        seq_len: int = 4,
        threshold: float = 0.5,
        local_window: int = 2
    ) -> Dict[str, Any]:
        """Hook for Dynamic Attention Mask construction guided by topological violations."""
        mask = self.modular_attention.construct_dynamic_attention_mask(
            violations=violations,
            seq_len=seq_len,
            threshold=threshold,
            local_window=local_window
        )
        is_dense = bool((violations.mean().item() if isinstance(violations, torch.Tensor) else float(violations)) > threshold)
        return {
            "mask": mask,
            "is_dense": is_dense,
            "seq_len": seq_len
        }


    # ---------------------------------------------------------------------
    # Continuous Headless Tick
    # ---------------------------------------------------------------------
    def evaluate_tick(
        self,
        dt: float = 0.05,
        current_pressure: float = 0.5,
        current_mischief: float = 0.2,
        radar_radius: int = 64,
        show_death: bool = True,
        jer_y: int = 16,
        jer_looting: int = 0,
        mek_tier: int = 2,
        mek_ore: int = 8,
        mek_reagent: float = 1000.0,
        sem_tailings: int = 128,
        sem_saltwater: float = 5000.0,
        sem_energy: float = 1500.0,
        sem_membrane: float = 1.0,
        aero_volume: float = 1200.0,
        aero_gas: str = "helium",
        aero_rpm: float = 1200.0,
        food_id: str = "hearty_stew",
        food_nutr: float = 8.0,
        food_sat: float = 12.0,
        rednet_color: str = "red",
        rednet_signal: int = 255,
        conduit_power: bool = True,
        conduit_fluid: bool = True,
        belt_tier: int = 2,
        inserter_speed: float = 1.5,
        inserter_stack: int = 4,
        mob_hp: float = 40.0,
        mob_dmg: float = 6.0,
        affix_1: str = "Bulwark",
        affix_2: str = "Berserk",
        ambulatory_class: AmbulatoryClass = AmbulatoryClass.BIPED,
        subtype: EnemySubtype = EnemySubtype.NONE,
        enemy_diff: float = 1.0,
        mm_power: float = 0.25,
        fauna_mut: float = 0.05,
        chisel_coord: Tuple[int, int, int] = (0, 0, 0),
        dy_pressure: float = 100.0,
        dy_shear: float = 50.0
    ) -> Dict[str, Any]:
        veh = self.tick_vehicle_kinetics(dt)
        life = self.tick_life_and_hunger(dt, current_pressure=current_pressure, current_mischief=current_mischief)
        econ = self.evaluate_economy_thermodynamics()
        self.master_group.evaluate()

        # Hooks inside cleanroom_mechanics
        radar_res = self.hook_cleanroom_radar(radar_radius=radar_radius, show_death_fossils=show_death)
        jer_res = self.hook_cleanroom_jer(material_id=10, y_height=jer_y, looting_level=jer_looting)
        mm_res = self.hook_cleanroom_multi_mine(coord=(10, 64, 10), tool_power=mm_power)
        mek_res = self.hook_cleanroom_mekanism(tier=mek_tier, raw_ore=mek_ore, chemical_reagent_mb=mek_reagent)
        self.sem_extractor.membrane_durability = sem_membrane
        sem_res = self.hook_cleanroom_sem_tech(tailings_count=sem_tailings, saltwater_mb=sem_saltwater, energy_fe=sem_energy)
        diesel_res = self.hook_cleanroom_synthetic_diesel(carbon_count=8, hydrogen_mb=2000.0, route="gasification_fischer_tropsch", tier=mek_tier)
        aero_res = self.hook_cleanroom_aeronautics(balloon_volume_m3=aero_volume, gas_type=aero_gas, propeller_rpm=aero_rpm, dt=dt)
        nutr_res = self.hook_cleanroom_nutrition(food_id=food_id, nutrition=food_nutr, saturation=food_sat)
        conduit_res = self.hook_cleanroom_conduits_rednet(channel_color=rednet_color, signal_strength=rednet_signal, power_active=conduit_power, fluid_active=conduit_fluid)
        logistics_res = self.hook_cleanroom_logistics(belt_tier=belt_tier, inserter_speed=inserter_speed, stack_size=inserter_stack, dt=dt)
        mob_res = self.hook_cleanroom_mob(base_hp=mob_hp, attack_damage=mob_dmg, affix_1=affix_1, affix_2=affix_2, subtype=subtype, ambulatory_class=ambulatory_class)
        fauna_res = self.hook_cleanroom_fauna_genetics(mutation_rate=fauna_mut)
        inv_res = self.hook_cleanroom_inventory(item_id=1, count=1)

        # Hooks outside cleanroom_mechanics
        chisel_res = self.hook_chisel_octree(x=chisel_coord[0], y=chisel_coord[1], z=chisel_coord[2], carve=True)
        rig_res = self.hook_adaptive_rig(subtype=subtype, ambulatory_class=ambulatory_class, difficulty_scale=enemy_diff)
        dy_res = self.hook_dual_yield_stress(pressure_val=dy_pressure, shear_val=dy_shear)

        # Extended Cleanroom Systems
        rot_res = self.hook_create_rotational_network()
        tcon_res = self.hook_tconstruct_smeltery()
        rustic_res = self.hook_rustic_delight()
        jade_res = self.hook_jade_raycast()
        fc_res = self.hook_ferritecore_fastmap()
        way_res = self.hook_waystones()
        lootr_res = self.hook_lootr_containers()
        anvil_res = self.hook_easy_anvils()
        heads_res = self.hook_all_the_heads()
        ench_res = self.hook_enchantment_industry()
        river_res = self.hook_climate_rivers()
        combat_res = self.hook_combat_nouveau()
        hotbar_res = self.hook_hotbar_swapper()
        emc_res = self.hook_projecte_emc()
        brew_res = self.hook_cauldron_brewing()
        multi_sub_res = self.hook_multipart_subgrid()
        bag_res = self.hook_bag_of_holding()
        crop_res = self.hook_crop_breeding_giant()

        # Cognitive & Attention Subsystem Hooks
        dummy_state = torch.tensor([current_pressure, current_mischief, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        dummy_hist = dummy_state.unsqueeze(0).repeat(1, 8, 1)
        attn_res = self.hook_modular_attention(dummy_state)
        ae_res = self.hook_autoeclectic_response(dummy_state, torch.tensor([[current_mischief]]))
        dyad_res = self.hook_knowledge_dyad_association(dummy_state, dummy_state)
        calm_res = self.hook_calm_trajectory_veto(dummy_hist, h_mischief=current_mischief, dt=dt)
        mask_res = self.hook_dynamic_attention_mask(current_mischief, seq_len=4)

        return {
            "vehicle": veh,
            "life": life,
            "economy": econ,
            "master_group_cog": self.master_group.outputs["out_cog_offset"].value,
            "radar": radar_res,
            "jer": jer_res,
            "multi_mine": mm_res,
            "mekanism": mek_res,
            "sem_tech": sem_res,
            "synthetic_diesel": diesel_res,
            "aeronautics": aero_res,
            "nutrition": nutr_res,
            "conduit_rednet": conduit_res,
            "logistics": logistics_res,
            "mob": mob_res,
            "fauna_genetics": fauna_res,
            "inventory": inv_res,
            "chisels_octree": chisel_res,
            "adaptive_rig": rig_res,
            "dual_yield": dy_res,
            "rotational_network": rot_res,
            "tconstruct": tcon_res,
            "rustic_delight": rustic_res,
            "jade": jade_res,
            "ferritecore": fc_res,
            "waystones": way_res,
            "lootr": lootr_res,
            "easy_anvils": anvil_res,
            "all_the_heads": heads_res,
            "enchantment_industry": ench_res,
            "climate_rivers": river_res,
            "combat_nouveau": combat_res,
            "hotbar_swapper": hotbar_res,
            "projecte_emc": emc_res,
            "cauldron_brewing": brew_res,
            "multipart_subgrid": multi_sub_res,
            "bag_of_holding": bag_res,
            "crop_breeding_giant": crop_res,
            "modular_attention": attn_res,
            "autoeclectic_response": ae_res,
            "knowledge_dyad": dyad_res,
            "calm_veto": calm_res,
            "dynamic_attention_mask": mask_res
        }

    # ---------------------------------------------------------------------
    # DearPyGui Node Setup & Evaluation Worker
    # ---------------------------------------------------------------------
    def _dpg_get(self, tag: str, default: Any) -> Any:
        if not (_HAS_DPG and dpg is not None and self._dpg_context_ready):
            return default
        with self._dpg_lock:
            if not self._dpg_context_ready:
                return default
            try:
                if dpg.does_item_exist(tag):
                    val = dpg.get_value(tag)
                    return default if val is None else val
            except Exception:
                pass
        return default

    def _dpg_set(self, tag: str, value: Any) -> None:
        if not (_HAS_DPG and dpg is not None and self._dpg_context_ready):
            return
        with self._dpg_lock:
            if not self._dpg_context_ready:
                return
            try:
                if dpg.does_item_exist(tag):
                    dpg.set_value(tag, value)
            except Exception:
                pass

    def _resolve_attr_alias(self, item_id: Any) -> str:
        if _HAS_DPG and dpg is not None:
            try:
                alias = dpg.get_item_alias(item_id)
                if alias:
                    return str(alias)
            except Exception:
                pass
        return str(item_id)

    def _link_callback(self, sender, app_data):
        src_alias = self._resolve_attr_alias(app_data[0])
        dst_alias = self._resolve_attr_alias(app_data[1])
        pair = (src_alias, dst_alias)
        with self._dpg_lock:
            link_id = dpg.add_node_link(app_data[0], app_data[1], parent=sender)
            self._link_id_map[link_id] = pair
            if pair not in self.virtual_links:
                self.virtual_links.append(pair)
        self.last_state_tuple = None
        logger.info(f"[Node Editor] Virtual link established: {src_alias} -> {dst_alias}")

    def _delink_callback(self, sender, app_data):
        pair = None
        with self._dpg_lock:
            pair = self._link_id_map.pop(app_data, None)
            if pair is None:
                try:
                    cfg = dpg.get_item_configuration(app_data)
                    a1 = self._resolve_attr_alias(cfg.get("attr_1"))
                    a2 = self._resolve_attr_alias(cfg.get("attr_2"))
                    pair = (a1, a2)
                except Exception:
                    pair = None
            try:
                if dpg.does_item_exist(app_data):
                    dpg.delete_item(app_data)
            except Exception:
                pass
            if pair is not None:
                self.virtual_links = [l for l in self.virtual_links if l != pair]
        self.last_state_tuple = None
        logger.info(f"[Node Editor] Virtual link removed: {pair}")

    def _on_dpg_hotkey_b(self, sender=None, app_data=None):
        if not (_HAS_DPG and dpg is not None and self._dpg_context_ready):
            return
        try:
            ctrl_down = False
            shift_down = False
            for k_name in ("mvKey_LControl", "mvKey_RControl", "mvKey_Control"):
                k_val = getattr(dpg, k_name, None)
                if k_val is not None and dpg.is_key_down(k_val):
                    ctrl_down = True
            for k_name in ("mvKey_LShift", "mvKey_RShift", "mvKey_Shift"):
                k_val = getattr(dpg, k_name, None)
                if k_val is not None and dpg.is_key_down(k_val):
                    shift_down = True
            if ctrl_down and shift_down:
                logger.info("[Physical Scripting] Ctrl+Shift+B pressed inside DearPyGui; closing scripting console.")
                self.running = False
                dpg.stop_dearpygui()
        except Exception:
            pass

    def _setup_nodes(self):
        def _grid_pos(idx: int) -> Tuple[int, int]:
            col = idx % 4
            row = idx // 4
            return (25 + col * 370, 35 + row * 235)

        with dpg.handler_registry():
            key_b = getattr(dpg, "mvKey_B", None)
            if key_b is not None:
                dpg.add_key_press_handler(key_b, callback=self._on_dpg_hotkey_b)

        with dpg.window(label="Gyroidic Node Scripting - Dataflow Console", tag="dpg_scripting_main_win", width=1280, height=840):
            dpg.add_text("[Ctrl+Shift+B] Toggle Console | Wire BSpline / Dark Matter / Chisels Out -> Voxelboxter Graph Sink to compile live into 3D world")
            with dpg.node_editor(callback=self._link_callback, delink_callback=self._delink_callback, tag="node_editor"):
                
                # 1. BSpline Mod Generator
                with dpg.node(label="BSpline Mod Generator", tag="node_bspline", pos=_grid_pos(0)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_bspline_out"):
                        dpg.add_text("BSpline Tensor Out (Vector)")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Latent Dim", default_value=3, min_value=1, max_value=10, tag="slider_latent_dim")
                        dpg.add_slider_int(label="Resolution", default_value=12, min_value=5, max_value=24, tag="slider_resolution")
                        
                # 2. Dark Matter Attractor
                with dpg.node(label="Dark Matter Attractor", tag="node_dark_matter", pos=_grid_pos(1)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_dark_matter_out"):
                        dpg.add_text("Dark Matter Fossil Out")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Iterations", default_value=500, min_value=100, max_value=2000, tag="slider_iterations")
                        dpg.add_slider_float(label="Time Step", default_value=0.05, min_value=0.01, max_value=0.2, tag="slider_dt")
                
                # 3. Global Physical Properties
                with dpg.node(label="Global Physical Properties", tag="node_physics", pos=_grid_pos(2)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Mass Cost Mod", default_value=1.0, min_value=0.1, max_value=5.0, tag="slider_mass_cost")
                        dpg.add_slider_float(label="Topological Persistence", default_value=0.5, min_value=0.1, max_value=1.0, tag="slider_topo_persist")
                        dpg.add_slider_float(label="Resonance Frequency (Hz)", default_value=432.0, min_value=1.0, max_value=1000.0, tag="slider_resonance")
                        dpg.add_slider_float(label="Quantum Tunnel Prob", default_value=0.05, min_value=0.0, max_value=1.0, tag="slider_quantum_tunnel")

                # 8. Voxelboxter Sink Node (placed top-right for immediate wiring)
                with dpg.node(label="Voxelboxter Graph Sink", tag="node_sink", pos=_grid_pos(3)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_sink_in"):
                        dpg.add_text("Compiled Mod In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                        dpg.add_text("Sink Status: Ready", tag="txt_sink_status")

                # 4. Master Node Group (Blender-Style Attribute Injector)
                with dpg.node(label="Master Node Group: Attribute Injector", tag="node_master_group", pos=_grid_pos(4)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_mesh_in"):
                        dpg.add_text("Mesh Geometry In (Vector)")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="phys_hardness", default_value=10.0, min_value=1.0, max_value=50.0, tag="slider_phys_hardness")
                        dpg.add_slider_float(label="phys_friction", default_value=0.85, min_value=0.0, max_value=1.0, tag="slider_phys_friction")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_mesh_out"):
                        dpg.add_text("Baked Attributes Out (Vector/COG)")

                # 5. Vehicle Subsystems (Plasma Air Induction & Sleeve Timings)
                with dpg.node(label="Vehicle Subsystems & Flight", tag="node_vehicle_components", pos=_grid_pos(5)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_vehicle_in"):
                        dpg.add_text("Chassis Mass In (Float)")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Engine Throttle", default_value=0.5, min_value=0.0, max_value=1.0, tag="slider_engine_throttle")
                        dpg.add_slider_float(label="Sleeve Timing Deg", default_value=12.5, min_value=0.0, max_value=30.0, tag="slider_sleeve_timing")
                        dpg.add_checkbox(label="Plasma Air Induction", default_value=True, tag="check_plasma_air")
                        dpg.add_checkbox(label="Reinforced Chassis", default_value=False, tag="check_chassis_reinforced")
                        dpg.add_checkbox(label="Energy Harvester", default_value=False, tag="check_harvester")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_vehicle_out"):
                        dpg.add_text("Kinematics & Delta-v Out (Vector)", tag="txt_vehicle_status")

                # 6. Character Rig & Enemy Subtype Generator
                with dpg.node(label="Character Rig & Enemy Subtypes", tag="node_character_enemy", pos=_grid_pos(6)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_character_in"):
                        dpg.add_text("Archetype Seed In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_combo(label="Ambulatory Class", items=[c.name for c in AmbulatoryClass], default_value="BIPED", tag="combo_ambulatory_class")
                        dpg.add_combo(label="Enemy Subtype", items=[s.name for s in EnemySubtype], default_value="NONE", tag="combo_enemy_subtype")
                        dpg.add_slider_float(label="Difficulty Scale", default_value=1.0, min_value=0.5, max_value=3.0, tag="slider_enemy_diff")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_character_out"):
                        dpg.add_text("Rigged Skeleton Out (Vector)", tag="txt_character_status")

                # 7. Admin Shop & Carnot-Leontief Economy
                with dpg.node(label="Admin Shop & Economy Sim", tag="node_economy_shop", pos=_grid_pos(7)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_economy_in"):
                        dpg.add_text("Transaction Demand In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_combo(label="Role Select", items=[r.name for r in Role], default_value="VISITOR", tag="combo_role_select")
                        dpg.add_slider_float(label="Admin Margin", default_value=0.15, min_value=0.0, max_value=0.5, tag="slider_admin_margin")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_economy_out"):
                        dpg.add_text("Market Clearance Out", tag="txt_economy_status")

                # 8b. GameLoopNodePack: Race Director, Retail Floor, & Geopolitics Ledger
                with dpg.node(label="F-Zero Race Director", tag="node_race_director", pos=_grid_pos(12)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_race_fuel_in"):
                        dpg.add_text("Fuel / Battery Reserve In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_race_bounty_out"):
                        dpg.add_text("Race Bounty & Lap Telemetry Out", tag="txt_race_status")

                with dpg.node(label="Supermarket Retail Floor", tag="node_retail_floor", pos=_grid_pos(13)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_retail_shortage_in"):
                        dpg.add_text("Faction Shortage / Stock In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_retail_profit_out"):
                        dpg.add_text("Tripsodic POS Revenue Out", tag="txt_retail_status")

                with dpg.node(label="Mars Geopolitics Ledger", tag="node_geopolitics_ledger", pos=_grid_pos(14)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input, tag="attr_geo_shock_in"):
                        dpg.add_text("Convoy / Tariff Shock In")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_geo_contract_out"):
                        dpg.add_text("Faction Shortage & Contract Out", tag="txt_geo_status")

                # 9. JourneyMap Topological Radar & Waypoints
                with dpg.node(label="JourneyTopoRadar (JourneyMap)", tag="node_journeymap", pos=_grid_pos(8)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Radar Radius", default_value=64, min_value=16, max_value=256, tag="slider_radar_radius")
                        dpg.add_checkbox(label="Show Death Fossils", default_value=True, tag="check_radar_death")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_radar_out"):
                        dpg.add_text("Entity Radar Blips (Vector)", tag="txt_radar_status")

                # 10. Just Enough Resources (JER) Inspector
                with dpg.node(label="Resource Distribution (JER)", tag="node_jer", pos=_grid_pos(9)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Inspect Y Height", default_value=16, min_value=-64, max_value=320, tag="slider_jer_y")
                        dpg.add_slider_int(label="Looting Level", default_value=0, min_value=0, max_value=5, tag="slider_jer_looting")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_jer_out"):
                        dpg.add_text("Ore Density & Drop Odds (Float)", tag="txt_jer_status")

                # 11. Mekanism Multi-Tier Metallurgical Refinery
                with dpg.node(label="Mekanism Ore Refinery (1x-5x)", tag="node_mekanism", pos=_grid_pos(10)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Processing Tier", default_value=2, min_value=1, max_value=5, tag="slider_mek_tier")
                        dpg.add_slider_int(label="Raw Ore In", default_value=8, min_value=1, max_value=64, tag="slider_mek_ore")
                        dpg.add_slider_float(label="Chemical Reagent (mB)", default_value=1000.0, min_value=0.0, max_value=5000.0, tag="slider_mek_reagent")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_mek_out"):
                        dpg.add_text("Refined Ingots Out (Int)", tag="txt_mek_status")

                # 11b. SEM TECH Saltwater Electrolyzer (Rowow Open-Source CMU)
                with dpg.node(label="SEM Tech Electrolyzer (Saltwater + Electricity)", tag="node_sem_tech", pos=_grid_pos(11)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Tailings / Gangue Stockpile", default_value=128, min_value=1, max_value=2048, tag="slider_sem_tailings")
                        dpg.add_slider_float(label="Saltwater Saline (mB)", default_value=5000.0, min_value=100.0, max_value=20000.0, tag="slider_sem_saltwater")
                        dpg.add_slider_float(label="Electricity (FE)", default_value=1500.0, min_value=100.0, max_value=10000.0, tag="slider_sem_energy")
                        dpg.add_slider_float(label="Membrane Durability", default_value=1.0, min_value=0.05, max_value=1.0, tag="slider_sem_membrane")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_sem_out"):
                        dpg.add_text("Precious Metals & Critical Minerals (Powder/Foils)", tag="txt_sem_status")

                # 12. Create: Aeronautics Airship Buoyancy & Flight
                with dpg.node(label="Create: Aeronautics Contraption", tag="node_aeronautics", pos=_grid_pos(12)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Balloon Volume (m3)", default_value=1200.0, min_value=100.0, max_value=5000.0, tag="slider_aero_volume")
                        dpg.add_combo(label="Buoyant Gas", items=["helium", "hot_air"], default_value="helium", tag="combo_aero_gas")
                        dpg.add_slider_float(label="Propeller RPM", default_value=1200.0, min_value=0.0, max_value=3000.0, tag="slider_aero_rpm")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_aero_out"):
                        dpg.add_text("Net Lift & Thrust (Vector)", tag="txt_aero_status")

                # 13. Farmer's Delight & Spice of Life Nutrition
                with dpg.node(label="Spice of Life & Nutrition", tag="node_nutrition", pos=_grid_pos(13)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_input_text(label="Food Item ID", default_value="hearty_stew", tag="text_food_id")
                        dpg.add_slider_float(label="Nutrition", default_value=8.0, min_value=1.0, max_value=20.0, tag="slider_food_nutr")
                        dpg.add_slider_float(label="Saturation", default_value=12.0, min_value=1.0, max_value=20.0, tag="slider_food_sat")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_nutrition_out"):
                        dpg.add_text("Max HP & Dynamic Buffs", tag="txt_nutrition_status")

                # 14. EnderIO Conduit & 16-Color RedNet
                with dpg.node(label="EnderIO & RedNet Bundled Cable", tag="node_conduit_rednet", pos=_grid_pos(14)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_combo(label="RedNet Subnet Color", items=["white", "red", "blue", "green", "black"], default_value="red", tag="combo_rednet_color")
                        dpg.add_slider_int(label="Channel Signal (0-255)", default_value=255, min_value=0, max_value=255, tag="slider_rednet_signal")
                        dpg.add_checkbox(label="Power Conduit Active", default_value=True, tag="check_conduit_power")
                        dpg.add_checkbox(label="Fluid Conduit Active", default_value=True, tag="check_conduit_fluid")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_conduit_out"):
                        dpg.add_text("Bundled Bus Signal (Int)", tag="txt_conduit_status")

                # 15. Factorio Transport Belts & Inserters
                with dpg.node(label="Factorio Logistics Network", tag="node_factorio", pos=_grid_pos(15)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Belt Tier", default_value=2, min_value=1, max_value=3, tag="slider_belt_tier")
                        dpg.add_slider_float(label="Inserter Swing Speed", default_value=1.5, min_value=0.5, max_value=5.0, tag="slider_inserter_speed")
                        dpg.add_slider_int(label="Stack Size", default_value=4, min_value=1, max_value=12, tag="slider_inserter_stack")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_factorio_out"):
                        dpg.add_text("Logistics Throughput (Items/s)", tag="txt_factorio_status")

                # 16. Adversary Morphology & Affix Invariants
                with dpg.node(label="Adversary Morphology & Affix Invariants", tag="node_infernal_mobs", pos=_grid_pos(16)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Base HP", default_value=40.0, min_value=10.0, max_value=200.0, tag="slider_mob_hp")
                        dpg.add_slider_float(label="Attack Damage", default_value=6.0, min_value=1.0, max_value=30.0, tag="slider_mob_damage")
                        dpg.add_combo(label="Affix Invariant 1", items=["1UP", "Berserk", "Bulwark", "Lifesteal", "Storm", "Webbing", "Alchemist", "Rust"], default_value="Bulwark", tag="combo_affix_1")
                        dpg.add_combo(label="Affix Invariant 2", items=["None", "1UP", "Berserk", "Blastoff", "Fiery", "Regen", "Sprint"], default_value="Berserk", tag="combo_affix_2")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_mob_out"):
                        dpg.add_text("Evaluated Adversary Rig Out", tag="txt_mob_status")

                # 17. AtomicStryker Multi-Mine Progressive Fracture
                with dpg.node(label="Multi-Mine Progressive Fracture", tag="node_multi_mine", pos=_grid_pos(17)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Tool Mining Power", default_value=0.35, min_value=0.05, max_value=1.0, tag="slider_mm_power")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_multi_mine_out"):
                        dpg.add_text("Fracture Damage & Yield", tag="txt_multi_mine_status")

                # 18. Animal Husbandry & Mendelian Genetics
                with dpg.node(label="Animal Husbandry & Genetics", tag="node_fauna_genetics", pos=_grid_pos(18)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Mutation Rate", default_value=0.05, min_value=0.01, max_value=0.5, tag="slider_fauna_mut_rate")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_fauna_genetics_out"):
                        dpg.add_text("Expressed Alleles Out", tag="txt_fauna_genetics_status")

                # 19. Chisels & Bits Micro-Octree Carving
                with dpg.node(label="Chisels & Bits Micro-Octree", tag="node_chisels_octree", pos=_grid_pos(19)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_int(label="Bit X", default_value=0, min_value=0, max_value=15, tag="slider_chisel_x")
                        dpg.add_slider_int(label="Bit Y", default_value=0, min_value=0, max_value=15, tag="slider_chisel_y")
                        dpg.add_slider_int(label="Bit Z", default_value=0, min_value=0, max_value=15, tag="slider_chisel_z")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_chisels_out"):
                        dpg.add_text("Morton Spatial Hash Out", tag="txt_chisels_status")

                # 20. Geotechnical Dual-Yield Plasticity
                with dpg.node(label="Geotechnical Dual-Yield (MC & DP)", tag="node_dual_yield", pos=_grid_pos(20)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Hydrostatic Pressure", default_value=100.0, min_value=10.0, max_value=500.0, tag="slider_dy_pressure")
                        dpg.add_slider_float(label="Shear Stress", default_value=50.0, min_value=5.0, max_value=300.0, tag="slider_dy_shear")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_dual_yield_out"):
                        dpg.add_text("Plastic Flow & Rupture", tag="txt_dual_yield_status")

                # 21. Automatic Crafting Arbitrator & PAS_h Gate
                with dpg.node(label="Automatic Crafting Arbitrator & PAS_h Gate", tag="node_crafting_arbitrator", pos=_grid_pos(21)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_combo(label="OreDict Tag", items=["ingotIron", "gemDiamond", "dustRedstone", "woodLog", "stone"], default_value="ingotIron", tag="combo_craft_tag")
                        dpg.add_slider_int(label="Craft Quantity", default_value=1, min_value=1, max_value=64, tag="slider_craft_qty")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_craft_out"):
                        dpg.add_text("PAS_h & EMC Admissibility", tag="txt_craft_status")

                # 22. Universal AI Reasoner & Orchestrator
                with dpg.node(label="Universal AI Reasoner & Orchestrator", tag="node_ai_reasoner", pos=_grid_pos(22)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Carnot Shear (xi)", default_value=0.1, min_value=0.01, max_value=1.0, tag="slider_ai_shear")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_ai_reasoner_out"):
                        dpg.add_text("PAS_h & Regime Out", tag="txt_ai_reasoner_status")

                # 23. 8x8 Hessian Curvature & D4 Decombiner (Silicon)
                with dpg.node(label="8x8 Hessian Curvature & D4 Decombiner", tag="node_curvature_ledger", pos=_grid_pos(23)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_slider_float(label="Finite Diff (delta_h)", default_value=0.001, min_value=0.0001, max_value=0.05, tag="slider_curv_dh")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_curvature_out"):
                        dpg.add_text("Morse Trace & Bouligand Kink", tag="txt_curvature_status")

                # 24. PQC Mesh & Topological Antivirus Shield (FIPS 203/204 + P-256 Block + Air-Gap Breaker)
                with dpg.node(label="PQC Mesh & Topological Antivirus Shield", tag="node_pqc_antivirus", pos=_grid_pos(24)):
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input):
                        dpg.add_checkbox(label="Engage Air-Gap Circuit-Breaker", default_value=False, tag="check_airgap_breaker")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output, tag="attr_pqc_status_out"):
                        dpg.add_text("X25519+ML-KEM-768 / ML-DSA-65 | P-256 Blocked", tag="txt_pqc_antivirus_status")

                # Re-hydrate existing virtual links across Ctrl+Shift+B toggles
                self._link_id_map.clear()
                for src_a, dst_a in list(self.virtual_links):
                    if dpg.does_item_exist(src_a) and dpg.does_item_exist(dst_a):
                        lid = dpg.add_node_link(src_a, dst_a, parent="node_editor")
                        self._link_id_map[lid] = (src_a, dst_a)

        dpg.set_primary_window("dpg_scripting_main_win", True)

    def _evaluation_worker(self):
        """
        D-Wave Collective Computing Pool
        Asynchronously evaluates the graph to prevent DSP processing from
        blocking the UI thread. Educated by left-of-field SOMA mechanics.
        """
        import time
        import torch
        from src.core.structural_blueprints import MangostienBSplineMod, DarkMatterAttractorLayer
        from src.core.honest_jitter import harvest_honest_jitter
        from src.core.hardware_monitor import has_headroom
        from src.p2p.bonfire_consensus import BonfireNomadicRing
        from src.p2p.freenet_ws_client import FreenetClient
        from src.p2p.zk_aggregator import ZKAggregator
        from src.surrogates.calm_predictor import CALM

        from src.safety.pqc_crypto import CryptographicCircuitBreaker, TopologicalAntivirusScanner
        cb_inst = CryptographicCircuitBreaker.get_instance()
        dummy_freenet = None
        try:
            if not cb_inst.is_airgapped:
                dummy_freenet = FreenetClient(host="127.0.0.1")
                bonfire = BonfireNomadicRing(freenet_client=dummy_freenet)
            else:
                bonfire = None
        except Exception:
            bonfire = None
            
        zk_agg = ZKAggregator()
        calm = CALM(dim=8)
        history_buffer = torch.zeros(1, 8, 8) 
        
        while self.running:
            if not has_headroom():
                time.sleep(0.5)
                continue
                
            time.sleep(0.5) 
            
            try:
                latent_dim = self._dpg_get("slider_latent_dim", 3)
                resolution = self._dpg_get("slider_resolution", 12)
                iterations = self._dpg_get("slider_iterations", 500)
                dt = self._dpg_get("slider_dt", 0.05)
                mass_cost = self._dpg_get("slider_mass_cost", 1.0)
                topo_persist = self._dpg_get("slider_topo_persist", 0.5)
                resonance = self._dpg_get("slider_resonance", 432.0)
                quantum_tunnel = self._dpg_get("slider_quantum_tunnel", 0.05)
                current_links = list(self.virtual_links)
                
                # Sync GUI parameters to canonical engines
                self.engine.throttle = self._dpg_get("slider_engine_throttle", self.engine.throttle)
                self.engine.electrical_timing_degrees = self._dpg_get("slider_sleeve_timing", self.engine.electrical_timing_degrees)
                self.battery.plasma_air_induction = self._dpg_get("check_plasma_air", self.battery.plasma_air_induction)
                self.rigid_body.reinforced_alloy_chassis = self._dpg_get("check_chassis_reinforced", getattr(self.rigid_body, "reinforced_alloy_chassis", False))
                self.rigid_body.impact_energy_harvester = self._dpg_get("check_harvester", getattr(self.rigid_body, "impact_energy_harvester", False))
                self.admin_margin = self._dpg_get("slider_admin_margin", self.admin_margin)

                # Cleanroom GUI parameters
                radar_radius = self._dpg_get("slider_radar_radius", 64)
                show_death = self._dpg_get("check_radar_death", True)
                jer_y = self._dpg_get("slider_jer_y", 16)
                jer_looting = self._dpg_get("slider_jer_looting", 0)
                mek_tier = self._dpg_get("slider_mek_tier", 2)
                mek_ore = self._dpg_get("slider_mek_ore", 8)
                mek_reagent = self._dpg_get("slider_mek_reagent", 1000.0)
                sem_tailings = self._dpg_get("slider_sem_tailings", 128)
                sem_saltwater = self._dpg_get("slider_sem_saltwater", 5000.0)
                sem_energy = self._dpg_get("slider_sem_energy", 1500.0)
                sem_membrane = self._dpg_get("slider_sem_membrane", 1.0)
                aero_volume = self._dpg_get("slider_aero_volume", 1200.0)
                aero_gas = self._dpg_get("combo_aero_gas", "helium")
                aero_rpm = self._dpg_get("slider_aero_rpm", 1200.0)
                food_id = self._dpg_get("text_food_id", "hearty_stew")
                food_nutr = self._dpg_get("slider_food_nutr", 8.0)
                food_sat = self._dpg_get("slider_food_sat", 12.0)
                rednet_color = self._dpg_get("combo_rednet_color", "red")
                rednet_signal = self._dpg_get("slider_rednet_signal", 255)
                conduit_power = self._dpg_get("check_conduit_power", True)
                conduit_fluid = self._dpg_get("check_conduit_fluid", True)
                belt_tier = self._dpg_get("slider_belt_tier", 2)
                inserter_speed = self._dpg_get("slider_inserter_speed", 1.5)
                inserter_stack = self._dpg_get("slider_inserter_stack", 4)
                mob_hp = self._dpg_get("slider_mob_hp", 40.0)
                mob_dmg = self._dpg_get("slider_mob_damage", 6.0)
                affix_1 = self._dpg_get("combo_affix_1", "Bulwark")
                affix_2 = self._dpg_get("combo_affix_2", "Berserk")
                amb_str = self._dpg_get("combo_ambulatory_class", "BIPED")
                sub_str = self._dpg_get("combo_enemy_subtype", "NONE")
                enemy_diff = self._dpg_get("slider_enemy_diff", 1.0)
                mm_power = self._dpg_get("slider_mm_power", 0.35)
                fauna_mut = self._dpg_get("slider_fauna_mut_rate", 0.05)
                chisel_x = self._dpg_get("slider_chisel_x", 0)
                chisel_y = self._dpg_get("slider_chisel_y", 0)
                chisel_z = self._dpg_get("slider_chisel_z", 0)
                dy_p = self._dpg_get("slider_dy_pressure", 100.0)
                dy_tau = self._dpg_get("slider_dy_shear", 50.0)
                craft_tag = self._dpg_get("combo_craft_tag", "ingotIron")
                craft_qty = self._dpg_get("slider_craft_qty", 1)
                ai_shear = self._dpg_get("slider_ai_shear", 0.1)
                curv_dh = self._dpg_get("slider_curv_dh", 1e-3)

                amb_enum = getattr(AmbulatoryClass, amb_str, AmbulatoryClass.BIPED)
                sub_enum = getattr(EnemySubtype, sub_str, EnemySubtype.NONE)

                sim_res = self.evaluate_tick(
                    dt=dt,
                    radar_radius=radar_radius,
                    show_death=show_death,
                    jer_y=jer_y,
                    jer_looting=jer_looting,
                    mek_tier=mek_tier,
                    mek_ore=mek_ore,
                    mek_reagent=mek_reagent,
                    sem_tailings=sem_tailings,
                    sem_saltwater=sem_saltwater,
                    sem_energy=sem_energy,
                    sem_membrane=sem_membrane,
                    aero_volume=aero_volume,
                    aero_gas=aero_gas,
                    aero_rpm=aero_rpm,
                    food_id=food_id,
                    food_nutr=food_nutr,
                    food_sat=food_sat,
                    rednet_color=rednet_color,
                    rednet_signal=rednet_signal,
                    conduit_power=conduit_power,
                    conduit_fluid=conduit_fluid,
                    belt_tier=belt_tier,
                    inserter_speed=inserter_speed,
                    inserter_stack=inserter_stack,
                    mob_hp=mob_hp,
                    mob_dmg=mob_dmg,
                    affix_1=affix_1,
                    affix_2=affix_2,
                    ambulatory_class=amb_enum,
                    subtype=sub_enum,
                    enemy_diff=enemy_diff,
                    mm_power=mm_power,
                    fauna_mut=fauna_mut,
                    chisel_coord=(chisel_x, chisel_y, chisel_z),
                    dy_pressure=dy_p,
                    dy_shear=dy_tau
                )

                # Push live simulation telemetry back to DearPyGui output labels
                self._dpg_set("txt_radar_status", f"Blips: {sim_res['radar']['blip_count']} | Waypoints: {len(sim_res['radar']['waypoints'])}")
                self._dpg_set("txt_jer_status", f"Ore Density: {sim_res['jer']['ore_density']:.3f} | Drops: {sim_res['jer']['mob_drop_count']}")
                self._dpg_set("txt_mek_status", f"Tier {sim_res['mekanism']['tier']} -> {sim_res['mekanism']['ingots_out']} Ingots (Eta: {sim_res['mekanism']['thermodynamic_eta']:.2f})")
                self._dpg_set("txt_sem_status", f"Precious: {sim_res['sem_tech']['precious_metal_units']:.3f} | Recycled H2O: {sim_res['sem_tech']['recycled_saltwater_mb']:.0f}mB")
                self._dpg_set("txt_aero_status", f"Lift: {sim_res['aeronautics']['buoyant_lift_N']:.1f}N | Speed: {sim_res['aeronautics']['speed']:.1f}m/s | Yield: {sim_res['aeronautics']['structural_yield']:.2f}")
                self._dpg_set("txt_nutrition_status", f"Max HP: {sim_res['nutrition']['max_hp']:.1f} (+{sim_res['nutrition']['bonus_hearts']}H) | Entropy: {sim_res['nutrition']['shannon_entropy']:.2f}")
                self._dpg_set("txt_conduit_status", f"RedNet: {sim_res['conduit_rednet']['channel_signal']} | FE: {sim_res['conduit_rednet']['transferred_fe']:.0f} | Fluid: {sim_res['conduit_rednet']['transferred_mb']:.0f}")
                self._dpg_set("txt_factorio_status", f"Belt: {sim_res['logistics']['belt_throughput_items_per_sec']:.1f} it/s | Inserter: {sim_res['logistics']['inserter_rate_items_per_sec']:.1f} it/s")
                self._dpg_set("txt_mob_status", f"HP: {sim_res['mob']['effective_hp']:.1f} | Dmg: {sim_res['mob']['attack_damage']:.1f} | Affixes: {','.join(sim_res['mob']['active_affixes'])}")
                self._dpg_set("txt_multi_mine_status", f"Block {sim_res['multi_mine']['coord']}: {sim_res['multi_mine']['damage']:.1%} broken")
                self._dpg_set("txt_fauna_genetics_status", f"Child Speed: {sim_res['fauna_genetics']['offspring_speed']:.2f} | Jump: {sim_res['fauna_genetics']['offspring_jump']:.2f}")
                self._dpg_set("txt_chisels_status", f"Morton Bits: {sim_res['chisels_octree']['total_morton_bits']}")
                self._dpg_set("txt_dual_yield_status", f"MC Flow: {sim_res['dual_yield']['mohr_coulomb_flow']:.2f} | DP Flow: {sim_res['dual_yield']['drucker_prager_flow']:.2f}")
                self._dpg_set("txt_vehicle_status", f"Speed: {sim_res['vehicle']['speed']:.2f} | Battery: {sim_res['vehicle']['battery_charge']:.1f} | Delta-v: {sim_res['vehicle']['accumulated_delta_v']:.2f}")
                self._dpg_set("txt_character_status", f"Rig Bones: {len(sim_res['adaptive_rig']['bones'])}")
                self._dpg_set("txt_economy_status", f"Eta: {sim_res['economy']['eta_stack']:.2f} | Waste: {sim_res['economy']['p_waste']:.2f} | Friction: {sim_res['economy']['market_friction']:.2f}")

                self.crafting_arbitrator_node.inputs["in_material_tag"].value = craft_tag
                self.crafting_arbitrator_node.inputs["in_quantity"].value = craft_qty
                craft_res = self.crafting_arbitrator_node.evaluate()
                self._dpg_set("txt_craft_status", f"Admissible: {craft_res.get('out_admissible')} | PAS_h: {craft_res.get('out_pas_phase', 0.0):.2f} | Mat: {craft_res.get('out_material_id')}")

                self.ai_reasoner_node.inputs["in_xi_shear"].value = ai_shear
                ai_res = self.ai_reasoner_node.evaluate()
                self._dpg_set("txt_ai_reasoner_status", f"PAS_h: {ai_res.get('out_pas_h', 1.0):.3f} | Regime: {'SERIOUS' if ai_res.get('out_regime_code') else 'PLAY'}")

                self.curvature_ledger_node.inputs["in_delta_h"].value = curv_dh
                curv_res = self.curvature_ledger_node.evaluate()
                self._dpg_set("txt_curvature_status", f"Trace: {curv_res.get('out_trace_morse', 0.0):.3f} | Kink: {curv_res.get('out_bouligand_kink', 0.0):.3f}")

                airgap_req = bool(self._dpg_get("check_airgap_breaker", cb_inst.is_airgapped))
                if airgap_req and not cb_inst.is_airgapped:
                    cb_inst.engage_airgap("DEARPYGUI_OPERATOR_TOGGLE")
                elif not airgap_req and cb_inst.is_airgapped and cb_inst._trip_reason == "DEARPYGUI_OPERATOR_TOGGLE":
                    cb_inst.reset_airgap()
                q_telem = TopologicalAntivirusScanner.get_quarantine_telemetry()
                self._dpg_set(
                    "txt_pqc_antivirus_status",
                    f"Mode: {'AIRGAPPED' if cb_inst.is_airgapped else 'PQC-ACTIVE'} | Quarantined: {q_telem['quarantined_count']} | P-256: BLOCKED",
                )
            except Exception as e:
                logger.debug(f"[Evaluation Worker] Tick exception: {e}")
                continue

            state_tuple = (latent_dim, resolution, iterations, dt, mass_cost, topo_persist, resonance, quantum_tunnel, chisel_x, chisel_y, chisel_z, tuple(current_links))
            if not hasattr(self, 'last_state_tuple') or self.last_state_tuple != state_tuple:
                self.last_state_tuple = state_tuple
                
                current_state_tensor = torch.tensor([[latent_dim, resolution, iterations, dt, mass_cost, topo_persist, resonance, quantum_tunnel]])
                history_buffer = calm.update_buffer(history_buffer, current_state_tensor)
                
                abort_score, _, _, _, _, _ = calm(history_buffer, h_mischief=0.9, dt=dt)
                if abort_score.item() > 0.8 and not getattr(calm, 'meditation_active', False):
                    logger.warning(f"[CALM] Trajectory vetoed (score: {abort_score.item():.2f}). Entropic collapse detected. Aborting compile.")
                    continue
                
                consensus_kelly = 1.0
                if bonfire:
                    consensus_kelly = bonfire.compute_egalitarian_consensus()
                effective_mass_cost = mass_cost * (2.0 - consensus_kelly)
                
                connected_bspline = False
                connected_dark_matter = False
                connected_chisels = False
                for link in current_links:
                    if link[0] == "attr_bspline_out" and link[1] == "attr_sink_in":
                        connected_bspline = True
                    elif link[0] == "attr_dark_matter_out" and link[1] == "attr_sink_in":
                        connected_dark_matter = True
                    elif link[0] == "attr_chisels_out" and link[1] == "attr_sink_in":
                        connected_chisels = True
                        
                if self.patch_state:
                    with self.patch_state.lock:
                        self.patch_state.routine.layers = [l for l in self.patch_state.routine.layers if not getattr(l, 'name', '').startswith("NodeCompiledMod_")]
                        jitter_id = str(harvest_honest_jitter(torch.Size([1])).item())
                        compiled_names = []
                        
                        if connected_bspline:
                            dummy_gauge = torch.zeros(1)
                            proof = zk_agg.prove_chern_simons_invariant(current_state_tensor, dummy_gauge)
                            if not zk_agg.verify_proof("chern_simons", proof):
                                logger.error("[ZKAggregator] Topological leak detected. Refusing BSpline injection.")
                                continue
                                
                            logger.info(f"[D-Wave] Compiling BSpline layer (Dim: {latent_dim}, Res: {resolution})...")
                            new_layer = MangostienBSplineMod(f"NodeCompiledMod_BSpline_{jitter_id}", latent_dim=int(latent_dim), resolution=int(resolution))
                            new_layer.settings.mass_cost_modifier = effective_mass_cost
                            new_layer.settings.topological_persistence = topo_persist
                            new_layer.settings.resonance_frequency = resonance
                            new_layer.settings.quantum_tunnel_prob = quantum_tunnel
                            self.patch_state.routine.layers.append(new_layer)
                            compiled_names.append("BSpline")

                        if connected_dark_matter:
                            proof = zk_agg.prove_chern_simons_invariant(current_state_tensor, torch.zeros(1))
                            if not zk_agg.verify_proof("chern_simons", proof):
                                logger.error("[ZKAggregator] Topological leak detected. Refusing Dark Matter injection.")
                                continue
                                
                            logger.info(f"[D-Wave] Compiling Dark Matter Attractor (Iter: {iterations}, dt: {dt})...")
                            new_layer = DarkMatterAttractorLayer(f"NodeCompiledMod_DarkMatter_{jitter_id}", iterations=int(iterations), dt=dt)
                            new_layer.settings.mass_cost_modifier = effective_mass_cost
                            new_layer.settings.topological_persistence = topo_persist
                            new_layer.settings.resonance_frequency = resonance
                            new_layer.settings.quantum_tunnel_prob = quantum_tunnel
                            self.patch_state.routine.layers.append(new_layer)
                            compiled_names.append("DarkMatter")

                        if connected_chisels:
                            carve_layer = BooleanXORLayer(
                                f"NodeCompiledMod_Chisel_{jitter_id}",
                                center=(int(chisel_x) - 8, int(chisel_y) - 8, int(chisel_z) - 8),
                                dimensions=(3, 3, 3),
                            )
                            self.patch_state.routine.layers.append(carve_layer)
                            compiled_names.append("ChiselXOR")

                        self.patch_state.graph.dirty = True
                        if hasattr(self.patch_state, "mesh_dirty"):
                            self.patch_state.mesh_dirty = True
                        self._dpg_set("txt_sink_status", f"Active Layers: {', '.join(compiled_names) if compiled_names else 'None (Idle)'}")
        if dummy_freenet is not None:
            try:
                dummy_freenet.stop()
            except Exception:
                pass

    def _run_dpg(self):
        try:
            with self._dpg_lock:
                dpg.create_context()
                dpg.create_viewport(title='Voxelboxter - Physical Scripting Console (Ctrl+Shift+B)', width=1280, height=840)
                dpg.setup_dearpygui()
                self._setup_nodes()
                dpg.show_viewport()
                self._dpg_context_ready = True
            while dpg.is_dearpygui_running() and self.running:
                dpg.render_dearpygui_frame()
        finally:
            with self._dpg_lock:
                self._dpg_context_ready = False
                try:
                    dpg.destroy_context()
                except Exception:
                    pass
            self.running = False

    def start(self):
        if not self.running:
            self.running = True
            self.last_state_tuple = None
            if _HAS_DPG and dpg is not None:
                self.thread = threading.Thread(target=self._run_dpg, daemon=True, name="VoxelboxterDearPyGuiScripting")
                self.thread.start()
                logger.info("[Physical Scripting] DearPyGui window and Evaluation Pool activated (Ctrl+Shift+B).")
            else:
                logger.info("[Physical Scripting] Running PhysicalNodeEditor in headless dataflow mode (dearpygui not installed).")
            self.eval_thread = threading.Thread(target=self._evaluation_worker, daemon=True, name="VoxelboxterScriptingEval")
            self.eval_thread.start()

    def stop(self):
        self.running = False
        if _HAS_DPG and dpg is not None and self._dpg_context_ready:
            try:
                dpg.stop_dearpygui()
            except Exception:
                pass
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=2.0)
        if self.eval_thread and self.eval_thread is not threading.current_thread():
            self.eval_thread.join(timeout=2.0)
        self.thread = None
        self.eval_thread = None

    def toggle(self) -> bool:
        """Toggle the DearPyGui Physical Scripting Console on/off (Ctrl+Shift+B)."""
        if self.running:
            self.stop()
            return False
        self.start()
        return True


# Canonical alias for scripting environment
NodeEnvironment = PhysicalNodeEditor

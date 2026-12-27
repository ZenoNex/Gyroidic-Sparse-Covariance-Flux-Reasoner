"""
Unified F-Zero GX + Supermarket Simulator + Space Rangers / Mars-Industry Game Loop.

Composes existing Cleanroom, Voxelboxter, CarnotMobiusLedger, TripsodicLedger,
LeontiefGovernor, and ResonanceLarynx primitives into 13 core runtime components
(paired with the 3 DearPyGui GameLoopNodePack nodes in node_environment.py).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import math
import torch

from src.core.carnot_mobius_ledger import CarnotMobiusLedger
from src.core.non_dual_coin import TripsodicLedger


# =========================================================================
# A. F-ZERO GX-INSPIRED RACING & TRACK PHYSICS
# =========================================================================

@dataclass
class MagneticBoostPad:
    pad_id: str
    spline_s: float
    boost_thrust: float = 42.0
    waste_heat_cost: float = 18.0
    speed_cap_override: float = 1.45
    strip_type: str = "boost"  # 'boost', 'recharge', 'ice_hazard'


class EnergyStripNetwork:
    """Spline-mounted boost plates, recharge strips, and hazard/ice strips."""
    def __init__(self):
        self.strips: List[MagneticBoostPad] = []
        self.ledger = CarnotMobiusLedger()

    def add_strip(self, strip: MagneticBoostPad) -> None:
        self.strips.append(strip)

    def apply_strip_at(
        self,
        spline_s: float,
        velocity: float,
        battery_charge: float,
        max_battery: float = 100.0,
        tolerance: float = 0.05,
    ) -> Dict[str, Any]:
        for st in self.strips:
            if abs(float(spline_s) - st.spline_s) <= tolerance:
                if st.strip_type == "boost":
                    return {
                        "triggered": True,
                        "strip_type": "boost",
                        "new_velocity": float(velocity) * st.speed_cap_override + st.boost_thrust * 0.25,
                        "battery_charge": float(battery_charge),
                        "p_waste_delta": float(st.waste_heat_cost),
                    }
                elif st.strip_type == "recharge":
                    new_bat = min(float(max_battery), float(battery_charge) + 25.0)
                    return {
                        "triggered": True,
                        "strip_type": "recharge",
                        "new_velocity": float(velocity),
                        "battery_charge": new_bat,
                        "p_waste_delta": 2.0,
                    }
                elif st.strip_type == "ice_hazard":
                    return {
                        "triggered": True,
                        "strip_type": "ice_hazard",
                        "new_velocity": float(velocity) * 0.88,
                        "battery_charge": float(battery_charge),
                        "p_waste_delta": 0.5,
                    }
        return {
            "triggered": False,
            "strip_type": "none",
            "new_velocity": float(velocity),
            "battery_charge": float(battery_charge),
            "p_waste_delta": 0.0,
        }


class BoostOverheatShieldGovernor:
    """F-Zero 'Energy = Health + Boost' shared capacitor/shield bar."""
    def __init__(self, max_energy: float = 100.0, overheat_threshold: float = 85.0):
        self.max_energy = float(max_energy)
        self.energy = float(max_energy)
        self.thermal_load = 0.0
        self.overheat_threshold = float(overheat_threshold)

    def spend_boost(self, cost: float = 15.0) -> Dict[str, Any]:
        c = max(0.0, float(cost))
        if self.energy < c:
            return {"boost_granted": False, "energy": self.energy, "thermal_runaway": False, "reason": "SHIELD_DEPLETED"}
        self.energy -= c
        self.thermal_load = min(100.0, self.thermal_load + 0.8 * c)
        runaway = self.thermal_load >= self.overheat_threshold
        return {
            "boost_granted": True,
            "energy": float(self.energy),
            "thermal_load": float(self.thermal_load),
            "thermal_runaway": bool(runaway),
        }

    def absorb_collision_or_recharge(self, delta_v_impact: float = 0.0, recharge_amount: float = 0.0) -> Dict[str, Any]:
        self.energy = min(self.max_energy, max(0.0, self.energy - abs(float(delta_v_impact)) + float(recharge_amount)))
        self.thermal_load = max(0.0, self.thermal_load - 0.5 * float(recharge_amount))
        return {
            "energy": float(self.energy),
            "chassis_compromised": self.energy <= 0.0,
            "thermal_load": float(self.thermal_load),
        }


class SlipstreamDrafting:
    """Aerodynamic draft cones behind rival racers + lateral side-attack impulse."""
    @staticmethod
    def compute_draft_and_side_attack(
        racer_pos: Tuple[float, float],
        rival_pos: Tuple[float, float],
        racer_mass: float = 1200.0,
        side_attack_impulse: float = 0.0,
    ) -> Dict[str, Any]:
        dx = float(rival_pos[0]) - float(racer_pos[0])
        dy = float(rival_pos[1]) - float(racer_pos[1])
        dist = math.sqrt(dx * dx + dy * dy)
        in_draft = 1.0 <= dist <= 18.0 and dx > 0.0
        draft_boost = (1.0 - dist / 20.0) * 14.0 if in_draft else 0.0
        delta_v_attack = float(side_attack_impulse) / max(1.0, float(racer_mass))
        return {
            "in_slipstream": bool(in_draft),
            "draft_velocity_bonus": float(draft_boost),
            "side_attack_delta_v": float(delta_v_attack),
        }


class SplineLapGate:
    """Non-commutative checkpoint gates + lightweight trajectory ghost recorder."""
    def __init__(self, num_gates: int = 4):
        self.num_gates = max(2, int(num_gates))
        self.passed_gates: List[int] = []
        self.laps_completed = 0
        self.ghost_samples: List[Tuple[float, float, float]] = []

    def cross_gate(self, gate_idx: int, pos_x: float = 0.0, pos_y: float = 0.0, vel: float = 0.0) -> Dict[str, Any]:
        g = int(gate_idx) % self.num_gates
        self.ghost_samples.append((float(pos_x), float(pos_y), float(vel)))
        expected = len(self.passed_gates) % self.num_gates
        if g == expected:
            self.passed_gates.append(g)
            if len(self.passed_gates) == self.num_gates:
                self.laps_completed += 1
                self.passed_gates = []
                return {"lap_completed": True, "laps_completed": self.laps_completed, "ghost_len": len(self.ghost_samples)}
        return {"lap_completed": False, "gates_cleared": len(self.passed_gates), "laps_completed": self.laps_completed}


# =========================================================================
# B. SUPERMARKET SIMULATOR-INSPIRED RETAIL & LOGISTICS
# =========================================================================

@dataclass
class ShelfSlot:
    item_id: str
    quantity: int = 0
    unit_cost: float = 5.0
    markup: float = 1.25
    perishable: bool = False
    freshness: float = 1.0  # 1.0 = fresh, 0.0 = spoiled


class DiegeticShelf:
    """Interactive voxel shelf rack for stocking & per-slot retail markups."""
    def __init__(self, shelf_id: str = "aisle_1"):
        self.shelf_id = shelf_id
        self.slots: Dict[str, ShelfSlot] = {}

    def stock_item(self, item_id: str, qty: int, unit_cost: float = 5.0, markup: float = 1.25, perishable: bool = False) -> None:
        if item_id in self.slots:
            self.slots[item_id].quantity += int(qty)
            self.slots[item_id].markup = float(markup)
        else:
            self.slots[item_id] = ShelfSlot(
                item_id=item_id, quantity=int(qty), unit_cost=float(unit_cost), markup=float(markup), perishable=perishable
            )

    def get_retail_price(self, item_id: str) -> float:
        slot = self.slots.get(item_id)
        if not slot:
            return 0.0
        return round(slot.unit_cost * slot.markup * (0.5 + 0.5 * slot.freshness), 2)


class ShopperAgentBehavior:
    """Autonomous shopper evaluating shelf price vs base valuation & queue patience."""
    def __init__(self, agent_id: str, budget: float = 100.0):
        self.agent_id = agent_id
        self.budget = float(budget)
        self.impatience = 0.0
        self.basket: List[Tuple[str, float]] = []

    def browse_shelf(self, shelf: DiegeticShelf, desired_item: str, base_valuation: float) -> Dict[str, Any]:
        slot = shelf.slots.get(desired_item)
        if slot is None or slot.quantity <= 0:
            self.impatience = min(1.0, self.impatience + 0.3)
            return {"purchased": False, "reason": "OUT_OF_STOCK", "impatience": self.impatience}
        price = shelf.get_retail_price(desired_item)
        if price > base_valuation * 1.6 or price > self.budget:
            self.impatience = min(1.0, self.impatience + 0.2)
            return {"purchased": False, "reason": "OVERPRICED", "price": price, "impatience": self.impatience}
        slot.quantity -= 1
        self.budget -= price
        self.basket.append((desired_item, price))
        return {"purchased": True, "item_id": desired_item, "price": price, "basket_size": len(self.basket)}


class CheckoutRegisterQueue:
    """Tactile POS minigame clearing shopper baskets into TripsodicLedger."""
    def __init__(self, ledger: Optional[TripsodicLedger] = None):
        self.ledger = ledger or TripsodicLedger()
        self.queue: List[ShopperAgentBehavior] = []
        self.total_revenue = 0.0

    def enqueue_shopper(self, shopper: ShopperAgentBehavior) -> None:
        if shopper.basket:
            self.queue.append(shopper)

    def scan_next_shopper(self, manual_scan_speed: float = 1.0) -> Dict[str, Any]:
        if not self.queue:
            return {"cleared": False, "revenue": 0.0, "queue_len": 0}
        shopper = self.queue.pop(0)
        subtotal = sum(p for _, p in shopper.basket)
        self.total_revenue += subtotal
        shopper.basket.clear()
        return {
            "cleared": True,
            "agent_id": shopper.agent_id,
            "revenue": round(subtotal, 2),
            "total_revenue": round(self.total_revenue, 2),
            "liquidity_bonus": round(subtotal * 0.05 * float(manual_scan_speed), 3),
            "queue_len": len(self.queue),
        }


class WholesaleOrderTerminal:
    """Bulk pallet ordering + ColdChainSpoilage freshness decay."""
    def __init__(self, chilled_cooling_active: bool = False):
        self.chilled_cooling_active = bool(chilled_cooling_active)

    def tick_spoilage(self, shelf: DiegeticShelf, dt_hours: float = 1.0) -> Dict[str, float]:
        decay_rate = 0.015 if self.chilled_cooling_active else 0.08
        min_freshness = 1.0
        for slot in shelf.slots.values():
            if slot.perishable:
                slot.freshness = max(0.0, slot.freshness - decay_rate * float(dt_hours))
                min_freshness = min(min_freshness, slot.freshness)
        return {"min_freshness": float(min_freshness), "chilled": self.chilled_cooling_active}


# =========================================================================
# C. SPACE RANGERS / MARS-INDUSTRY GEOPOLITICS & SECTOR ECONOMY
# =========================================================================

class FactionCartelMatrix:
    """Rival industrial syndicates running Leontief-style input-output deficits."""
    def __init__(self):
        self.factions: Dict[str, Dict[str, float]] = {
            "mining_guild": {"copaifera_diesel": 100.0, "ore_refined": 80.0},
            "racing_league": {"alloys": 60.0, "battery_cores": 40.0},
            "colony_coop": {"bio_rations": 120.0, "oxygen": 100.0},
        }
        self.embargoes: Dict[Tuple[str, str], bool] = {}

    def apply_shock(self, faction: str, resource: str, delta: float) -> Dict[str, Any]:
        if faction not in self.factions:
            self.factions[faction] = {}
        cur = self.factions[faction].get(resource, 0.0)
        new_val = max(0.0, cur + float(delta))
        self.factions[faction][resource] = new_val
        shortage = max(0.0, 50.0 - new_val) / 50.0
        return {"faction": faction, "resource": resource, "level": new_val, "shortage_pressure": round(shortage, 4)}


class DynamicContractBoard:
    """Spawns world-state-driven courier/escort/bounty contracts from shortages."""
    def __init__(self):
        self.active_contracts: List[Dict[str, Any]] = []

    def generate_from_shortage(self, faction: str, resource: str, shortage_pressure: float) -> Optional[Dict[str, Any]]:
        if float(shortage_pressure) <= 0.1:
            return None
        contract = {
            "contract_id": f"ctr_{faction}_{resource}_{len(self.active_contracts) + 1}",
            "faction": faction,
            "resource": resource,
            "reward_credits": round(250.0 * (1.0 + float(shortage_pressure)), 2),
            "mission_type": "emergency_fuel_courier" if "diesel" in resource else "supply_run",
        }
        self.active_contracts.append(contract)
        return contract


class TradeRouteConvoy:
    """Autonomous frontier cargo convoy subject to piracy interdiction."""
    def __init__(self, convoy_id: str, cargo_value: float = 500.0):
        self.convoy_id = convoy_id
        self.cargo_value = float(cargo_value)
        self.intercepted = False

    def step_route(self, piracy_risk: float = 0.15, escort_strength: float = 0.5) -> Dict[str, Any]:
        self.intercepted = float(piracy_risk) > float(escort_strength)
        return {
            "convoy_id": self.convoy_id,
            "intercepted": self.intercepted,
            "cargo_value": 0.0 if self.intercepted else self.cargo_value,
        }


class PlanetaryPatentTariff:
    """Faction-level customs toll & blueprint licensing gate."""
    def __init__(self, tariff_rate: float = 0.15):
        self.tariff_rate = float(tariff_rate)
        self.licensed_entities: set = set()

    def evaluate_customs(self, entity_id: str, cargo_value: float) -> Dict[str, Any]:
        if entity_id in self.licensed_entities:
            return {"licensed": True, "tariff_due": 0.0, "smuggle_required": False}
        return {
            "licensed": False,
            "tariff_due": round(float(cargo_value) * self.tariff_rate, 2),
            "smuggle_required": self.tariff_rate > 0.35,
        }


# =========================================================================
# D. RESONANCELARYNX DIEGETIC PERSONA VOICE BRIDGE
# =========================================================================

class DiegeticPersonaVoiceBridge:
    """
    Routes ResonanceLarynx / AudienceProjection registers across Race Announcer,
    Shopkeeper/Shopper, and Faction Diplomat contexts driven by live manifold
    curvature & neuromodulator telemetry (zero scripted bark tables).
    """
    REGISTERS = ("race_announcer", "retail_floor", "faction_diplomat")

    def synthesize_contextual_utterance(
        self,
        register: str,
        curvature_pressure: float = 0.3,
        pas_h: float = 0.8,
        state_vec: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        reg = register if register in self.REGISTERS else "race_announcer"
        # Modulate tone/urgency directly from live manifold curvature & PAS_h
        urgency = max(0.0, min(1.0, float(curvature_pressure) * (1.2 - 0.5 * float(pas_h))))
        vec_norm = float(state_vec.norm().item()) if isinstance(state_vec, torch.Tensor) else 1.0
        return {
            "register": reg,
            "urgency": round(urgency, 4),
            "pas_h": float(pas_h),
            "manifold_norm": round(vec_norm, 4),
            "larynx_ready": True,
        }


class LandfillSalvageYard:
    """
    Persistent Garbage Dump / Landfill Salvage system converting:
      - Spoiled perishables from WholesaleOrderTerminal / DiegeticShelf
      - Heavy resin pitch (resin_pitch_mb) from refine_copaifera_oleoresin
      - Mining tailings (SEMElectrochemicalExtractor)
    into salvageable feedstocks (recovered_carbon, recovered_alloy, bio_compost)
    for MekanismProcessingPipeline and FactionCartelMatrix salvage contracts.
    """
    def __init__(self):
        self.spoiled_units: float = 0.0
        self.resin_pitch_mb: float = 0.0
        self.tailings_units: float = 0.0
        self.salvaged_stock: Dict[str, float] = {
            "recovered_carbon": 0.0,
            "recovered_alloy": 0.0,
            "bio_compost": 0.0,
        }

    def ingest_waste(
        self,
        spoiled_units: float = 0.0,
        resin_pitch_mb: float = 0.0,
        tailings_units: float = 0.0,
    ) -> Dict[str, float]:
        self.spoiled_units += max(0.0, float(spoiled_units))
        self.resin_pitch_mb += max(0.0, float(resin_pitch_mb))
        self.tailings_units += max(0.0, float(tailings_units))
        return {
            "spoiled_units": self.spoiled_units,
            "resin_pitch_mb": self.resin_pitch_mb,
            "tailings_units": self.tailings_units,
        }

    def process_salvage(self, cartel: Optional[FactionCartelMatrix] = None) -> Dict[str, Any]:
        compost = self.spoiled_units * 0.60
        carbon = self.resin_pitch_mb * 0.05
        alloy = self.tailings_units * 0.35
        self.spoiled_units = 0.0
        self.resin_pitch_mb = 0.0
        self.tailings_units = 0.0
        self.salvaged_stock["bio_compost"] += compost
        self.salvaged_stock["recovered_carbon"] += carbon
        self.salvaged_stock["recovered_alloy"] += alloy

        if cartel is not None and alloy > 0.0:
            cartel.apply_shock("mining_guild", "ore_refined", delta=alloy)

        return {
            "recovered_carbon": round(carbon, 3),
            "recovered_alloy": round(alloy, 3),
            "bio_compost": round(compost, 3),
            "total_stock": dict(self.salvaged_stock),
        }

    @staticmethod
    def compute_dsp_surface_signature(
        seed_vec: Optional[torch.Tensor] = None,
        size: int = 16,
    ) -> Dict[str, Any]:
        """
        Integrates TextureDSPEngine (image learning & collective P2P spectral
        signature) for EnergyStripNetwork / DiegeticShelf / Landfill surface states.
        """
        from src.core.texture_dsp import TextureDSPEngine
        dsp = TextureDSPEngine(device="cpu")
        if seed_vec is None:
            grid = torch.linspace(-1.0, 1.0, size * size).view(size, size)
        else:
            flat = seed_vec.detach().float().reshape(-1)
            need = size * size
            if flat.numel() < need:
                flat = torch.nn.functional.pad(flat, (0, need - flat.numel()))
            grid = flat[:need].view(size, size)
        tapered, _ = dsp.apply_cyclotomic_taper_window(grid)
        return {
            "signature_norm": round(float(tapered.norm().item()), 4),
            "shape": list(tapered.shape),
            "texture_dsp_active": True,
        }

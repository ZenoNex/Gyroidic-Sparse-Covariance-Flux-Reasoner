"""Tests for the 14-component F-Zero GX + Supermarket + Space Rangers/Mars-Industry loop."""

import torch
from src.environment.game_loop_systems import (
    MagneticBoostPad,
    EnergyStripNetwork,
    BoostOverheatShieldGovernor,
    SlipstreamDrafting,
    SplineLapGate,
    DiegeticShelf,
    ShopperAgentBehavior,
    CheckoutRegisterQueue,
    WholesaleOrderTerminal,
    FactionCartelMatrix,
    DynamicContractBoard,
    TradeRouteConvoy,
    PlanetaryPatentTariff,
    DiegeticPersonaVoiceBridge,
)


def test_fzero_racing_physics_and_lap_director():
    strips = EnergyStripNetwork()
    strips.add_strip(MagneticBoostPad("b1", spline_s=0.25, strip_type="boost"))
    strips.add_strip(MagneticBoostPad("r1", spline_s=0.50, strip_type="recharge"))
    strips.add_strip(MagneticBoostPad("i1", spline_s=0.75, strip_type="ice_hazard"))

    b = strips.apply_strip_at(0.25, velocity=100.0, battery_charge=60.0)
    assert b["triggered"] and b["new_velocity"] > 100.0 and b["p_waste_delta"] > 0.0
    r = strips.apply_strip_at(0.50, velocity=100.0, battery_charge=60.0)
    assert r["battery_charge"] == 85.0
    ih = strips.apply_strip_at(0.75, velocity=100.0, battery_charge=60.0)
    assert ih["new_velocity"] < 100.0

    shield = BoostOverheatShieldGovernor(max_energy=100.0, overheat_threshold=85.0)
    assert shield.spend_boost(20.0)["boost_granted"] is True
    assert shield.absorb_collision_or_recharge(delta_v_impact=10.0, recharge_amount=5.0)["chassis_compromised"] is False

    draft = SlipstreamDrafting.compute_draft_and_side_attack((0.0, 0.0), (10.0, 0.0), side_attack_impulse=600.0)
    assert draft["in_slipstream"] is True and draft["draft_velocity_bonus"] > 0.0 and draft["side_attack_delta_v"] == 0.5

    gates = SplineLapGate(num_gates=3)
    assert gates.cross_gate(0)["lap_completed"] is False
    assert gates.cross_gate(1)["lap_completed"] is False
    assert gates.cross_gate(2)["lap_completed"] is True


def test_supermarket_retail_and_cold_chain():
    shelf = DiegeticShelf("aisle_1")
    shelf.stock_item("bio_ration", qty=3, unit_cost=10.0, markup=1.2, perishable=True)
    cold = WholesaleOrderTerminal(chilled_cooling_active=False)
    spoil = cold.tick_spoilage(shelf, dt_hours=2.0)
    assert spoil["min_freshness"] < 1.0

    shopper = ShopperAgentBehavior("s1", budget=50.0)
    buy = shopper.browse_shelf(shelf, "bio_ration", base_valuation=12.0)
    assert buy["purchased"] is True

    pos = CheckoutRegisterQueue()
    pos.enqueue_shopper(shopper)
    cleared = pos.scan_next_shopper(manual_scan_speed=1.5)
    assert cleared["cleared"] is True and cleared["revenue"] > 0.0


def test_mars_geopolitics_voice_bridge_and_node_editor():
    cartel = FactionCartelMatrix()
    shock = cartel.apply_shock("mining_guild", "copaifera_diesel", delta=-70.0)
    assert shock["shortage_pressure"] > 0.1

    board = DynamicContractBoard()
    ctr = board.generate_from_shortage("mining_guild", "copaifera_diesel", shock["shortage_pressure"])
    assert ctr is not None and ctr["mission_type"] == "emergency_fuel_courier"

    convoy = TradeRouteConvoy("c1", cargo_value=400.0)
    assert convoy.step_route(piracy_risk=0.1, escort_strength=0.6)["intercepted"] is False

    tariff = PlanetaryPatentTariff(tariff_rate=0.40)
    assert tariff.evaluate_customs("smuggler_1", 100.0)["smuggle_required"] is True

    voice = DiegeticPersonaVoiceBridge().synthesize_contextual_utterance(
        "faction_diplomat", curvature_pressure=0.6, pas_h=0.8, state_vec=torch.ones(8)
    )
    assert voice["larynx_ready"] is True and voice["register"] == "faction_diplomat"

    from src.scripting.node_environment import PhysicalNodeEditor
    pne = PhysicalNodeEditor()
    loop_res = pne.hook_game_loop_cycle()
    assert loop_res["race_strip"]["triggered"] is True
    assert loop_res["boost_shield"]["boost_granted"] is True
    assert loop_res["pos_clear"]["cleared"] is True
    assert loop_res["contract"] is not None
    assert loop_res["landfill_salvage"]["recovered_alloy"] > 0.0
    assert loop_res["dsp_surface_signature"]["texture_dsp_active"] is True

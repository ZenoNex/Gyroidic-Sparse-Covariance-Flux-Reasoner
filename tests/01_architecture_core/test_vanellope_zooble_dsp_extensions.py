"""Unit tests for Vanellope/Zooble CRT accountability, tetra-pinning, and TagStacker->DSP bridge."""

import torch

from src.core.neuromodulatory_bus import NeuromodulatoryBus
from src.core.superposed_tag_stacker import FractionalQuotientTagStacker
from src.governance.causative.vanellope_first_causative import VanellopeFirstCausativeAgent
from src.governance.ultrafast.zooble_autonomy import ZoobleAutonomy


def test_vanellope_scout_drift_doorway_and_tetra_pinning():
    v = VanellopeFirstCausativeAgent(state_dim=16)
    c_probe = v.evaluate_scout_drift_cadence(step=27, branch_count=2)
    assert c_probe["is_probe_tick"] is True
    assert c_probe["branch_floor_ok"] is True

    c_low = v.evaluate_scout_drift_cadence(step=10, branch_count=1)
    assert c_low["branch_floor_ok"] is False

    imp = torch.randn(16)
    d_ok = v.evaluate_bridge_rule26_doorway(imp, branch_count=2, mandy_failsafe_triggered=False)
    assert d_ok["admitted_to_persistence"] is True
    assert d_ok["doorway_anchor"] == 46

    d_block = v.evaluate_bridge_rule26_doorway(imp, branch_count=2, mandy_failsafe_triggered=True)
    assert d_block["admitted_to_persistence"] is False

    tp = v.evaluate_lagrangian_tetra_pinning(imp, torch.randn(16), mandy_margin=0.4, doorway_admitted=True)
    assert tp["tetra_pin_balanced"] is True


def test_zooble_crt_cycle_unit_separation_and_baseline():
    z = ZoobleAutonomy(state_dim=8, max_autonomy_limit=0.82)
    bus = NeuromodulatoryBus()

    ok = z.step_crt_accountability_cycle(
        step=34, compression_ratio=0.3, nesting_depth=5, energy_margin=0.6, doorway_46_committed=True, bus=bus
    )
    assert ok["crt_phase"] == 34
    assert ok["is_quorum_tick"] is True
    assert ok["refusal"].is_refused is False

    bad_nest = z.step_crt_accountability_cycle(
        step=35, compression_ratio=0.3, nesting_depth=43, energy_margin=0.6, doorway_46_committed=True, bus=bus
    )
    assert bad_nest["refusal"].is_refused is True

    bad_comp = z.step_crt_accountability_cycle(
        step=10, compression_ratio=0.95, nesting_depth=2, energy_margin=0.6, doorway_46_committed=True, bus=bus
    )
    assert bad_comp["refusal"].is_refused is True

    u = z.validate_unit_separation({"temp": (22.0, "degC"), "battery": (80.0, "%")})
    assert u["mixed_units_rejected"] is True

    ab = z.compare_against_random_baseline([0.8, 0.9, 0.85], [0.5, 0.6, 0.55])
    assert ab["promote_to_anchor"] is True


def test_superposed_tag_stacker_dsp_bridge():
    stacker = FractionalQuotientTagStacker(dim=16)
    base = torch.randn(16)
    res = stacker.synthesize_dsp_material_signature(base, tag_labels=["obsidian", "moss"])
    assert res["auto_label"] == "obsidian + moss"
    assert res["frequency_hint"] >= 1.0

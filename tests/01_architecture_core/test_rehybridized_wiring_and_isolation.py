"""
Black-box acceptance and regression tests for Milestone M5 (R1, R2, R3 Wiring, R4 Isolation).

Covers:
  - R1: PDF reader package imports (fitz, pypdf, PyPDF2, pdfplumber, pdfminer).
  - R2: Documentation synchronization structural contracts across all 13 named docs/.
  - R3: Core/UI/HTTP/Orchestrator/Voxelboxter/Minecraft/SiliconDie/NodeEnv/HTML wiring.
  - R4: Pertinent isolation (HeritableTrustVault HMAC key & _hash_salt scrubbing,
        zero-parameter VetoSubspace & FailureGaslightSycophancyGate, Vanellope legal_separation).
"""

import io
import math
import os
import re
import struct
import gzip
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("Sovereign_Disable_Background", "1")

ROOT = Path(__file__).resolve().parents[2]


def _make_nbt_string(name: str, val: str) -> bytes:
    nb = name.encode("utf-8")
    vb = val.encode("utf-8")
    return b"\x08" + struct.pack(">H", len(nb)) + nb + struct.pack(">H", len(vb)) + vb


def _make_nbt_byte(name: str, val: int) -> bytes:
    nb = name.encode("utf-8")
    return b"\x01" + struct.pack(">H", len(nb)) + nb + struct.pack(">b", val)


def _make_nbt_int(name: str, val: int) -> bytes:
    nb = name.encode("utf-8")
    return b"\x03" + struct.pack(">H", len(nb)) + nb + struct.pack(">i", val)


def _make_nbt_double(name: str, val: float) -> bytes:
    nb = name.encode("utf-8")
    return b"\x06" + struct.pack(">H", len(nb)) + nb + struct.pack(">d", val)


def _make_nbt_compound(name: str, payload: bytes) -> bytes:
    nb = name.encode("utf-8")
    return b"\x0a" + struct.pack(">H", len(nb)) + nb + payload + b"\x00"


def _make_nbt_list(name: str, elem_type: int, elems: list[bytes]) -> bytes:
    nb = name.encode("utf-8")
    return (
        b"\x09"
        + struct.pack(">H", len(nb))
        + nb
        + struct.pack(">Bi", elem_type, len(elems))
        + b"".join(elems)
    )


# ==============================================================================
# R1: PDF Package Imports
# ==============================================================================

def test_r1_pdf_packages_importable():
    import fitz
    import pypdf
    import PyPDF2
    import pdfplumber
    import pdfminer

    assert fitz is not None
    assert pypdf is not None
    assert PyPDF2 is not None
    assert pdfplumber is not None
    assert pdfminer is not None


# ==============================================================================
# R2: Documentation Synchronization Structural Contracts
# ==============================================================================

def test_r2_docs_sync_structural_contracts():
    doc_paths = {
        "MODULE_INVENTORY.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/01_architecture_core/MODULE_INVENTORY.md",
        "STRUCTURAL_MONITORS.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/STRUCTURAL_MONITORS.md",
        "GYROID_REASONER.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/01_architecture_core/GYROID_REASONER.md",
        "RESONANCE_CAVITY.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/RESONANCE_CAVITY.md",
        "SYSTEM_ARCHITECTURE.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/01_architecture_core/SYSTEM_ARCHITECTURE.md",
        "ZEITGEIST_ROUTER.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/ZEITGEIST_ROUTER.md",
        "OPEN_QUESTIONS.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/05_implementation_and_guides/OPEN_QUESTIONS.md",
        "VOXELBOXTER_NONDUAL_ECOLOGY.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/VOXELBOXTER_NONDUAL_ECOLOGY.md",
        "DATA_PIPELINE.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/01_architecture_core/DATA_PIPELINE.md",
        "collage_of_inspirations_4_15_2026.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/06_reports_and_inspirations/collage_of_inspirations_4_15_2026.md",
        "DIEGETIC_ENGINE.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/04_components_and_mechanics/DIEGETIC_ENGINE.md",
        "VETO_SUBSPACE_ARCHITECTURE.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/01_architecture_core/VETO_SUBSPACE_ARCHITECTURE.md",
        "CROSS_MODULE_AUDIT_AND_INSPIRATION.md": ROOT / "docs/stepping_stairs_tier_0_vestibule/stepping_stairs_tier_1_mezzanine/stepping_stairs_tier_2_crypt/05_implementation_and_guides/CROSS_MODULE_AUDIT_AND_INSPIRATION.md",
    }
    texts = {}
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for name, path in doc_paths.items():
        assert path.exists(), f"Missing doc file: {path}"
        content = path.read_text(encoding="utf-8")
        assert not emoji_re.search(content), f"Emoji detected in {name}"
        texts[name] = content

    # Zero vault_docs/ in DIEGETIC_ENGINE, VETO_SUBSPACE_ARCHITECTURE, CROSS_MODULE_AUDIT_AND_INSPIRATION
    for name in ("DIEGETIC_ENGINE.md", "VETO_SUBSPACE_ARCHITECTURE.md", "CROSS_MODULE_AUDIT_AND_INSPIRATION.md"):
        assert "vault_docs/" not in texts[name], f"Retired vault_docs/ path remains in {name}"

    assert "HybridPhysicsBackend" in texts["DIEGETIC_ENGINE.md"]
    assert "quarantine_residue" in texts["VETO_SUBSPACE_ARCHITECTURE.md"]
    assert "recalibrate_threat_vs_inconvenience" in texts["VETO_SUBSPACE_ARCHITECTURE.md"]
    assert "HybridPhysicsBackend" in texts["CROSS_MODULE_AUDIT_AND_INSPIRATION.md"]
    assert "quarantine_residue" in texts["CROSS_MODULE_AUDIT_AND_INSPIRATION.md"]
    assert "recalibrate_threat_vs_inconvenience" in texts["CROSS_MODULE_AUDIT_AND_INSPIRATION.md"]

    # VOXELBOXTER_NONDUAL_ECOLOGY.md checks
    vne = texts["VOXELBOXTER_NONDUAL_ECOLOGY.md"]
    assert len(re.findall(r"^##\s+21\.", vne, flags=re.MULTILINE)) <= 1, "Duplicate ## 21. heading in VOXELBOXTER_NONDUAL_ECOLOGY.md"
    assert "carnot_mobius_ledger.py" in vne
    assert "PirangiCashewTree" in vne
    assert "CashewTreeFlora" not in vne
    assert "morton_encode_3d" in vne
    assert "0.95" in vne and "-0.7" in vne

    # GYROID_REASONER.md checks
    gr = texts["GYROID_REASONER.md"]
    assert "output_proj" not in gr, "Removed output_proj still referenced in GYROID_REASONER.md"
    assert "1194" in gr
    assert "forced to 13" not in gr

    # RESONANCE_CAVITY.md & SYSTEM_ARCHITECTURE.md checks
    rc = texts["RESONANCE_CAVITY.md"]
    assert "_vault_hmac_key" in rc
    assert "_hash_salt (stored in state_dict)" not in rc
    sa = texts["SYSTEM_ARCHITECTURE.md"]
    assert "currently disconnected systems like legibility_audit.py and narrative_collapse.py" not in sa
    assert "_vault_hmac_key" in sa or "salt_id" in sa

    # MODULE_INVENTORY.md checks
    mi = texts["MODULE_INVENTORY.md"]
    assert "does not take a softmax temperature parameter" not in mi
    assert "temperature: float = 1.0" in mi
    assert "compute_bounded_correlation" in mi
    for mode in ("interior", "grazing", "switching", "undefined"):
        assert mode in mi
    assert "GeneralUserAliasTracker" in mi
    assert "Fenwick" in mi or "select_fossil_by_weighted_rank" in mi
    assert "silicon_die_ingestor.py" in mi
    assert "_vault_hmac_key" in mi
    assert "morton_encode_3d" in mi

    # STRUCTURAL_MONITORS.md checks
    sm = texts["STRUCTURAL_MONITORS.md"]
    for cls_name in ("AntiScalingMonitor", "MetaInfraIntraMonitor", "FailureGaslightSycophancyGate"):
        assert cls_name in sm
    assert "evaluate_gomboc_monostatic_potential" in sm
    assert "163" in sm

    # ZEITGEIST_ROUTER.md & OPEN_QUESTIONS.md checks
    for doc_name in ("ZEITGEIST_ROUTER.md", "OPEN_QUESTIONS.md"):
        txt = texts[doc_name]
        assert "compute_affordance_dwell_gibbs_routing" in txt
        assert "rp4_void_lazarus_play" in txt
        assert "step_isogeny_kummer_walk" in txt
        assert "slerp" in txt and "lerp" in txt and "void" in txt

    # DATA_PIPELINE.md & collage_of_inspirations_4_15_2026.md checks
    dp = texts["DATA_PIPELINE.md"]
    assert "ExpandedInventorySystem" in dp
    assert "JourneyTopoRadar" in dp
    assert "137" in dp and "Pusafiliacrimonto" in dp
    col = texts["collage_of_inspirations_4_15_2026.md"]
    assert "137" in col and "Pusafiliacrimonto" in col


# ==============================================================================
# R3: Core/UI Engine, Orchestrator, HTTP Handler, & Subsystems Wiring
# ==============================================================================

def test_r3_core_diegetic_engine_bind_parent_backend():
    from src.core.diegetic_physics_engine import DiegeticPhysicsEngine as CoreEngine
    from src.ui.diegetic_backend import DiegeticPhysicsEngine as UIEngine, HybridPhysicsBackend
    from src.core.orchestrator import UniversalOrchestrator

    orch = UniversalOrchestrator(dim=16, device="cpu")
    hybrid_backend = HybridPhysicsBackend(state_dim=16, device="cpu")
    orch.hybrid_backend = hybrid_backend

    ui_backend = UIEngine(dim=16, k=4, lightweight=True, orchestrator=orch)
    core_eng = CoreEngine(device="cpu", state_dim=16)
    core_eng.bind_parent_backend(ui_backend)

    assert core_eng.parent_backend is ui_backend
    assert core_eng.veto_subspace is ui_backend.veto_subspace
    assert core_eng.resonance_cavity is ui_backend.resonance_cavity
    assert core_eng.fossilizer is ui_backend.fossilizer
    assert core_eng.orchestrator is orch
    assert core_eng.hybrid_backend is hybrid_backend

    out = core_eng.process_input(
        vehicle_state={"velocity": 1.0, "position": [0.0, 0.0, 0.0]},
        track_state={"curvature": 0.1},
        controller_input={"throttle": 0.5, "steer": 0.0},
    )
    assert isinstance(out, dict)
    if hasattr(core_eng, "forward"):
        fwd_out = core_eng(
            vehicle_state={"velocity": 1.0, "position": [0.0, 0.0, 0.0]},
            track_state={"curvature": 0.1},
            controller_input={"throttle": 0.5, "steer": 0.0},
        )
        assert isinstance(fwd_out, dict)


def test_r3_ui_diegetic_backend_wiring_and_no_duplicate_trust_scalars():
    from src.ui.diegetic_backend import DiegeticPhysicsEngine as UIEngine, HybridPhysicsBackend
    from src.core.orchestrator import UniversalOrchestrator
    from src.core.veto_subspace import VetoSubspace
    from src.core.relational_kappa import RelationalKappa
    from src.safety.subversive_oracle import ResonantSVNNOracle

    # Lightweight mode without explicit orchestrator must not stall or eagerly spin heavy background threads
    light_eng = UIEngine(dim=16, k=4, lightweight=True)
    buffer_names = [name for name, _ in light_eng.named_buffers()]
    assert buffer_names.count("trust_scalars") == 1
    assert light_eng.trust_scalars.shape == (4,)

    assert isinstance(light_eng.veto_subspace, VetoSubspace)
    assert isinstance(light_eng.relational_kappa, RelationalKappa)
    assert isinstance(light_eng.svnn_oracle, ResonantSVNNOracle)
    assert getattr(light_eng, "cs_validator", None) is not None

    orch = UniversalOrchestrator(dim=16, device="cpu")
    orch.hybrid_backend = HybridPhysicsBackend(state_dim=16, device="cpu")
    eng = UIEngine(dim=16, k=4, lightweight=True, orchestrator=orch)
    assert eng.orchestrator is orch

    # Verify fossilizer reads work with real DyadFossilizer (fossil_index)
    if hasattr(eng, "fossilizer") and eng.fossilizer is not None:
        assert hasattr(eng.fossilizer, "fossil_index")

    x = torch.randn(2, 16)
    res = eng.forward(x)
    assert isinstance(res, dict)
    assert "output" in res
    assert torch.isfinite(res["output"]).all()


def test_r3_orchestrator_tag_stacker_ley_line_bonfire_and_tripsodic():
    from src.core.orchestrator import UniversalOrchestrator
    from src.core.ley_line_tracker import LeyLineTracker

    orch = UniversalOrchestrator(dim=16, device="cpu")

    # 1. SuperposedTagStacker split-brain unified
    assert orch.memory_palace.tag_stacker is orch.tag_stacker
    assert orch.archetype_governor.tag_stacker is orch.tag_stacker
    assert orch.fractional_tag_stacker is not None

    # 2. LeyLineTracker.resize_samples() grow-preserving semantics & alias integrity
    tracker = LeyLineTracker(num_samples=4)
    with torch.no_grad():
        tracker.V.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        tracker.ley_energies.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
    tracker.resize_samples(8)
    assert tracker.num_samples == 8
    assert tracker.V.shape == (8,)
    assert torch.allclose(tracker.V[:4], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.allclose(tracker.ley_energies[:4], torch.tensor([10.0, 20.0, 30.0, 40.0]))

    # Transient smaller batch must NOT truncate accumulated history
    tracker.resize_samples(2)
    assert tracker.num_samples == 8
    assert tracker.V.shape == (8,)
    assert torch.allclose(tracker.V[:4], torch.tensor([1.0, 2.0, 3.0, 4.0]))

    # Orchestrator alias preservation across varying batch sizes
    initial_tracker = orch.ley_line_tracker
    assert initial_tracker is orch.ley_line_metric.tracker
    for bsz in (2, 6, 3):
        out = orch(torch.randn(bsz, 16), torch.zeros(bsz, 16), 0.75, torch.ones(bsz))
        assert isinstance(out, dict) or isinstance(out, tuple)
        assert orch.ley_line_tracker is initial_tracker
        assert orch.ley_line_tracker is orch.ley_line_metric.tracker

    # 3. Sycophancy & anti-scaling attribute reads
    assert isinstance(float(orch.sycophancy_gate.sycophancy_score), float)
    paradox = orch.anti_scaling_monitor.check_paradox()
    assert "paradox_score" in paradox
    assert isinstance(float(orch.anti_scaling_monitor.scaling_entropy), float)

    # 4. TripsodicLedger modulators
    lr_mod = orch.tripsodic_ledger.get_learning_rate_modulator()
    ego_mod = orch.tripsodic_ledger.get_ego_death_limit_modulator()
    assert isinstance(float(lr_mod), float)
    assert isinstance(float(ego_mod), float)

    # 5. Leontief should_veto_concept accepts bonfire_ring
    veto_flag, l_metrics = orch.leontief.should_veto_concept(
        demand=torch.ones(16) * 0.1,
        transition_matrices=torch.eye(16).unsqueeze(0) * 0.2,
        available_budget=1.0,
        bonfire_ring=getattr(orch, "bonfire_ring", None),
    )
    assert isinstance(veto_flag, bool)
    assert isinstance(l_metrics, dict)


def test_r3_http_handler_and_shamir_attributes():
    from src.p2p.bonfire_consensus import NonEulerShamirTopologySharing
    from src.ui.diegetic_http_handler import build_live_mindmap_tree
    from src.core.knowledge_dyad_fossilizer import DyadFossilizer

    nes = NonEulerShamirTopologySharing()
    assert isinstance(nes.threshold, int)
    assert isinstance(nes.num_shares, int)

    cycle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.3]]
    shares = nes.split_closed_topology_sequence(
        cycle, threshold=2, num_shares=4, enforce_selective_puncture=False
    )
    assert len(shares) == 4
    assert nes.threshold == 2
    assert nes.num_shares == 4

    mock_engine = SimpleNamespace(
        last_pas=0.81,
        fossilizer=DyadFossilizer(feature_dim=16),
        bonfire_nomadic_ring=SimpleNamespace(non_euler_shamir=nes),
        orchestrator=None,
    )
    tree = build_live_mindmap_tree(mock_engine, max_fossils=8)
    assert tree["name"] == "Gyroidic Reasoner"
    # Ensure concrete threshold/shares appear without falling back to placeholders
    tree_str = repr(tree)
    assert "threshold=2" in tree_str and "shares=4" in tree_str


def test_r3_voxelboxter_client_pirangi_and_svnn_eval_exec_audit():
    from src.ui.voxelboxter_simulation import PirangiCashewTree
    from src.safety.subversive_oracle import ResonantSVNNOracle

    tree = PirangiCashewTree(root_cell=(0, 0, 3), ground_z=0)
    assert tree.root_cell == (0, 0, 3)

    oracle = ResonantSVNNOracle(hidden_dim=16)
    state = torch.randn(1, 1, 16)

    blocked = oracle.audit_untrusted_code_and_state("__import__('os').system('echo x')", state)
    assert blocked.get("escape_blocked") is True or blocked.get("audit_passed") is False

    allowed = oracle.audit_untrusted_code_and_state("1 + 2", state)
    assert allowed.get("escape_blocked", False) is False

    client_path = ROOT / "src/ui/voxelboxter_client.py"
    client_src = client_path.read_text(encoding="utf-8")
    assert "CashewTreeOfPirangi" not in client_src
    assert "PirangiCashewTree" in client_src
    assert "audit_untrusted_code_and_state" in client_src


def test_r3_minecraft_ingestor_poly_config_zip_and_cleanroom(tmp_path):
    from src.codec.gyroidic_codec import CodecConfig
    from src.core.polynomial_coprime import PolynomialCoprimeConfig
    from src.data.minecraft_ingestor import MinecraftIngestionPipeline, JarModExtractor
    from src.environment.cleanroom_mechanics import ExpandedInventorySystem, JourneyTopoRadar

    codec_cfg = CodecConfig(K=3, n=4, gyroid_resolution=8, device="cpu")
    poly_cfg = PolynomialCoprimeConfig(k=3, degree=4, basis_type="chebyshev", learnable=False)

    pipeline = MinecraftIngestionPipeline(codec_cfg, poly_cfg)
    assert pipeline.poly_config is poly_cfg
    assert pipeline.voxel_projector.poly_config is poly_cfg

    # Synthetic jar/zip containing .class, .lua, .txt, .json
    jar_path = tmp_path / "test_mod.jar"
    with zipfile.ZipFile(jar_path, "w") as zf:
        zf.writestr("net/mod/Main.class", b"\xca\xfe\xba\xbe\x00\x00\x00\x34")
        zf.writestr("assets/mod/scripts/init.lua", "print('gyroid_lua_ok')")
        zf.writestr("assets/mod/notes.txt", "gyroid_notes_ok")
        zf.writestr("fabric.mod.json", '{"id": "gyroid_mod", "version": "1.0.0"}')

    extractor = JarModExtractor(tmp_path)
    parsed = extractor._parse_zip(jar_path)
    filenames = {entry.get("filename") for entry in parsed}
    contents = "\n".join(str(entry.get("content", "")) for entry in parsed)
    assert "MOD_SIGNATURE" in filenames
    assert "gyroid_lua_ok" in contents
    assert "gyroid_notes_ok" in contents
    assert "gyroid_mod" in contents

    # Synthetic Minecraft world with level.dat (Player Pos) and chest/sign NBT
    world_dir = tmp_path / "test_world"
    world_dir.mkdir()
    (world_dir / "region").mkdir()

    player_pos = _make_nbt_list("Pos", 6, [struct.pack(">d", 12.5), struct.pack(">d", 64.0), struct.pack(">d", -8.5)])
    player_comp = _make_nbt_compound("Player", player_pos)
    item_comp = (
        _make_nbt_string("id", "minecraft:iron_ingot")
        + _make_nbt_byte("Count", 16)
        + _make_nbt_byte("Slot", 0)
    )
    items_list = _make_nbt_list("Items", 10, [item_comp + b"\x00"])
    chest_te = (
        _make_nbt_string("id", "minecraft:chest")
        + _make_nbt_int("x", 10)
        + _make_nbt_int("y", 64)
        + _make_nbt_int("z", -5)
        + items_list
    )
    sign_te = (
        _make_nbt_string("id", "minecraft:sign")
        + _make_nbt_int("x", 14)
        + _make_nbt_int("y", 65)
        + _make_nbt_int("z", -9)
        + _make_nbt_string("Text1", '{"text":"Gyroid Waypoint"}')
    )
    te_list = _make_nbt_list("TileEntities", 10, [chest_te + b"\x00", sign_te + b"\x00"])
    data_comp = _make_nbt_compound("Data", player_comp + te_list)
    root_nbt = _make_nbt_compound("", data_comp)
    (world_dir / "level.dat").write_bytes(gzip.compress(root_nbt))

    res = pipeline.ingest_minecraft_world(world_dir, max_chunks=4)
    assert "expanded_inventory" in res
    assert "topo_radar" in res
    inv = res["expanded_inventory"]
    radar = res["topo_radar"]
    if isinstance(inv, ExpandedInventorySystem):
        assert any(s is not None for s in inv.slots)
    else:
        assert inv.get("populated_slots", 0) >= 1 or inv.get("total_items", 0) >= 1
    if isinstance(radar, JourneyTopoRadar):
        assert len(radar.waypoints) >= 1
    else:
        assert radar.get("waypoint_count", 0) >= 1


def test_r3_silicon_die_ingestor_url_manifest_and_node_env_leontief():
    from src.data.silicon_die_ingestor import SiliconDieImageIngestor
    from src.scripting.node_environment import PhysicalNodeEditor, Role

    ingestor = SiliconDieImageIngestor(device="cpu", lightweight=True)
    manifest = ingestor.build_discovery_manifest(vendor="intel", chipname="4004")
    assert isinstance(manifest, dict)
    manifest_text = repr(manifest)
    assert "siliconprawn.org" in manifest_text
    assert "commons.wikimedia.org" in manifest_text

    editor = PhysicalNodeEditor()
    econ = editor.evaluate_economy_thermodynamics()
    assert any(k.startswith("leontief_") for k in econ.keys())

    ok, bal, msg = editor.execute_admin_trade(material_id=1, quantity=1, is_buy=True, role=Role.VISITOR)
    assert isinstance(ok, bool)
    assert isinstance(bal, float)
    assert isinstance(msg, str)


def test_r3_diegetic_terminal_html_137_bin_spectral_ribbon():
    html_path = ROOT / "src/ui/diegetic_terminal.html"
    html = html_path.read_text(encoding="utf-8")

    # Static placeholder replaced
    assert ">L: 3.127<" not in html
    assert 'id="love-display"' in html

    # 137-bin Pusafiliacrimonto spectral ribbon
    assert "137" in html
    assert "Pusafiliacrimonto" in html

    # Preserve required interactive DOM IDs
    for dom_id in (
        "btn-mindmap-toggle",
        "btn-graph-home",
        "hud-void-beacon",
        "graph-hub-select",
        "jei-tooltip-box",
        "spectral-ribbon",
    ):
        assert dom_id in html, f"Missing preserved DOM ID: {dom_id}"


# ==============================================================================
# R4: Pertinent Isolation & Legal Separation Checks
# ==============================================================================

def test_r4_heritable_trust_vault_isolation():
    from src.models.resonance_cavity import HeritableTrustVault

    vault = HeritableTrustVault(table_size=32, k_dim=4, salt=b"unit-test-salt-16")
    sd = vault.state_dict()
    assert "_vault_hmac_key" not in sd
    assert "_previous_vault_hmac_key" not in sd
    assert "_hash_salt" not in sd
    assert hasattr(vault, "salt_id") and vault.salt_id

    # Legacy checkpoint containing _hash_salt must scrub cleanly on load
    legacy_sd = dict(sd)
    legacy_sd["_hash_salt"] = torch.zeros(4)
    vault.load_state_dict(legacy_sd, strict=False)
    assert "_hash_salt" not in vault.state_dict()
    assert "_vault_hmac_key" not in vault.state_dict()


def test_r4_veto_subspace_and_sycophancy_gate_zero_parameters():
    from src.core.veto_subspace import VetoSubspace
    from src.core.structural_monitors import FailureGaslightSycophancyGate

    veto = VetoSubspace()
    assert list(veto.parameters()) == []

    recal = veto.recalibrate_threat_vs_inconvenience(
        instability_severity=0.7,
        pas_h=0.82,
        chiral_score=0.75,
        wobble_sigma=0.01,
        wobble_threshold=0.05,
    )
    assert isinstance(recal, dict)
    assert recal["is_high_entropy_inconvenience"] is True
    assert recal["is_structural_danger"] is False
    for val in recal.values():
        assert not isinstance(val, torch.Tensor) or not val.requires_grad

    gate = FailureGaslightSycophancyGate()
    assert list(gate.parameters()) == []
    assert gate.check_sycophancy(0.9, 0.001, True) is False
    assert gate.check_sycophancy(0.9, 0.25, True) is True


def test_r4_vanellope_legal_separation_telemetry():
    from src.governance.causative.vanellope_first_causative import VanellopeFirstCausativeAgent

    agent = VanellopeFirstCausativeAgent(state_dim=12)
    mutated, telemetry = agent(torch.ones(12), context_text="glitch spark")
    assert mutated.shape == (12,)
    assert "legal_separation" in telemetry
    legal = telemetry["legal_separation"]
    legal_str = repr(legal)
    assert "107" in legal_str
    assert "202.1" in legal_str
    assert "1051" in legal_str
    assert "V.A.N.E.L.L.O.P.E." in legal_str


def test_regression_ui_diegetic_engine_forward_3d_sequence_shape():
    """Regression: UI DiegeticPhysicsEngine.forward must handle [1, D], [3, D], and 3D [2, 4, D] tensors."""
    from src.ui.diegetic_backend import DiegeticPhysicsEngine as UIEngine, HybridPhysicsBackend
    from src.core.orchestrator import UniversalOrchestrator

    orch = UniversalOrchestrator(dim=16, device="cpu")
    orch.hybrid_backend = HybridPhysicsBackend(state_dim=16, device="cpu")
    eng = UIEngine(dim=16, k=4, lightweight=True, orchestrator=orch)

    for shape in ((1, 16), (3, 16), (2, 4, 16)):
        res = eng.forward(torch.randn(*shape))
        assert isinstance(res, dict)
        assert "output" in res
        assert torch.isfinite(res["output"]).all()


def test_regression_minecraft_ingestor_noncommutative_residue_and_summaries(tmp_path):
    """Regression: ingest_minecraft_world must reach Step 5 and populate combined_residue, extracted_text, and summaries."""
    from src.codec.gyroidic_codec import CodecConfig
    from src.core.polynomial_coprime import PolynomialCoprimeConfig
    from src.data.minecraft_ingestor import MinecraftIngestionPipeline

    codec_cfg = CodecConfig(K=3, n=4, gyroid_resolution=8, device="cpu")
    poly_cfg = PolynomialCoprimeConfig(k=3, degree=4, basis_type="chebyshev", learnable=False)
    pipeline = MinecraftIngestionPipeline(codec_cfg, poly_cfg)

    world_dir = tmp_path / "reg_world"
    world_dir.mkdir()
    (world_dir / "region").mkdir()

    player_pos = _make_nbt_list("Pos", 6, [struct.pack(">d", 10.0), struct.pack(">d", 70.0), struct.pack(">d", -5.0)])
    player_comp = _make_nbt_compound("Player", player_pos)
    item_comp = _make_nbt_string("id", "minecraft:diamond") + _make_nbt_byte("Count", 3) + _make_nbt_byte("Slot", 0)
    chest_te = (
        _make_nbt_string("id", "minecraft:chest")
        + _make_nbt_int("x", 1)
        + _make_nbt_int("y", 64)
        + _make_nbt_int("z", 1)
        + _make_nbt_list("Items", 10, [item_comp + b"\x00"])
    )
    sign_te = (
        _make_nbt_string("id", "minecraft:sign")
        + _make_nbt_int("x", 2)
        + _make_nbt_int("y", 64)
        + _make_nbt_int("z", 2)
        + _make_nbt_string("Text1", '{"text":"Gyroid Waypoint"}')
    )
    te_list = _make_nbt_list("TileEntities", 10, [chest_te + b"\x00", sign_te + b"\x00"])
    root_nbt = _make_nbt_compound("", _make_nbt_compound("Data", player_comp + te_list))
    (world_dir / "level.dat").write_bytes(gzip.compress(root_nbt))

    res = pipeline.ingest_minecraft_world(world_dir, max_chunks=4)
    assert isinstance(res.get("combined_residue"), torch.Tensor)
    assert res["combined_residue"].shape == (3, 4, 4)
    assert torch.isfinite(res["combined_residue"]).all()
    assert len(res.get("extracted_text", [])) >= 1
    assert res.get("expanded_inventory_summary", {}).get("total_items") == 3
    assert res.get("topo_radar_summary", {}).get("waypoint_count", 0) >= 1


def test_regression_diegetic_engine_trainer_train_step():
    """Regression: DiegeticPhysicsEngine.trainer.train_step must run without TypeError and return finite metrics."""
    from src.ui.diegetic_backend import DiegeticPhysicsEngine as UIEngine

    eng = UIEngine(dim=16, k=4, lightweight=True)
    metrics = eng.trainer.train_step(torch.randn(2, 16))
    assert isinstance(metrics, dict)
    assert len(metrics) >= 1
    for v in metrics.values():
        if isinstance(v, (int, float)):
            assert math.isfinite(v)
        elif isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all()

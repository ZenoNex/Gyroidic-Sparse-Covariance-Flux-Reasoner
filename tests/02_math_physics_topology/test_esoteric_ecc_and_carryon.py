import os
import sys

os.environ.setdefault("Sovereign_Disable_Background", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.safety.esoteric_elliptic_crypto import (
    SupersingularIsogenyWalker,
    OptimalAtePairingSeal,
    HyperellipticCantorJacobian,
    MumfordDivisor,
    SEAModuliGuard,
    PAdicFormalGroupLog,
    TwistedEdwardsElligator2,
)
from src.core.zeitgeist_router import ZeitgeistRouter
from src.core.global_pas_api import GlobalPASAPI
from src.core.enhanced_bezout_crt import EnhancedBezoutCRT
from src.core.admr_solver import PolynomialADMRSolver
from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.honest_jitter import map_jitter_to_edwards_elligator2
from src.environment.cleanroom_mechanics import CarryOnOperator, CarryMeConsentGovernor
from src.ui.voxelboxter_simulation import VoxelboxterEngine


def test_supersingular_isogeny_noncommutativity():
    walker = SupersingularIsogenyWalker(p=431, A=0)
    w_ab = walker.ramanujan_walk(seed_x=7, path_ells=[3, 5])
    w_ba = walker.ramanujan_walk(seed_x=7, path_ells=[5, 3])
    assert w_ab["final_x"] != w_ba["final_x"] or w_ab["final_A"] != w_ba["final_A"]

    router = ZeitgeistRouter(dim=16)
    routed = router.step_isogeny_kummer_walk(seed_x=7, path_ells=[3, 5])
    assert routed["final_x"] == w_ab["final_x"]


def test_optimal_ate_pairing_and_sea_guard():
    seal = OptimalAtePairingSeal(p=103, r=13, k=2, a=1, b=0)
    ok, prod = seal.verify_glyphlock_pairing((5, 11), (5, 11), (5, 11), (5, 11))
    assert ok is True
    assert prod == 1

    pas_api = GlobalPASAPI()
    ok2, prod2 = pas_api.verify_ate_pairing_seal((5, 11), (5, 11), (5, 11), (5, 11))
    assert ok2 is True and prod2 == 1

    sea_ok = SEAModuliGuard.frobenius_trace(p=97, a=1, b=1)
    assert sea_ok["within_hasse_weil"] is True
    assert sea_ok["order"] > 0


def test_hyperelliptic_cantor_jacobian_and_padic_admr():
    jac = HyperellipticCantorJacobian(p=97)
    # y^2 = x^5 + x + 1: at x = 0, y = 1 => <x, 1>; at x = 2, y^2 = 35 mod 97; check x=0 & identity <1, 0>
    d1 = MumfordDivisor(u=[0, 1], v=[1])       # <x, 1>
    d_id = MumfordDivisor(u=[1], v=[0])        # identity <1, 0>
    sum_d = jac.add_divisors(d1, d_id)
    assert sum_d.u == [0, 1] and sum_d.v == [1]

    crt = EnhancedBezoutCRT(state_dim=16, num_moduli=3)
    u_out, v_out = crt.cantor_compose_divisors([0, 1], [1], [1], [0], p=97)
    assert u_out == [0, 1] and v_out == [1]

    sea = crt.audit_moduli_sea(p=97, a=1, b=1)
    assert "trace_t" in sea

    padic = PAdicFormalGroupLog(a1=0.1, a2=0.05)
    f_val = padic.formal_addition(0.1, 0.2)
    assert abs(f_val - 0.3) < 0.05
    log_val = padic.elliptic_log(0.25)
    assert abs(log_val) > 0.2

    poly_cfg = PolynomialCoprimeConfig(k=3, degree=3)
    admr = PolynomialADMRSolver(poly_config=poly_cfg, state_dim=16)
    assert abs(admr.lubricate_padic_formal_log(0.25) - PAdicFormalGroupLog().elliptic_log(0.25)) < 1e-6


def test_twisted_edwards_and_elligator2():
    te = TwistedEdwardsElligator2()
    pt_sum = te.add_points((0, 1), (0, 1))
    assert pt_sum == (0, 1)

    u, v, e = map_jitter_to_edwards_elligator2(123456789)
    assert e in (-1, 0, 1)
    p = te.p
    # Verify point lies on Montgomery curve v^2 == u^3 + A*u^2 + u mod p
    lhs = (v * v) % p
    rhs = (pow(u, 3, p) + te.A * pow(u, 2, p) + u) % p
    assert lhs == rhs


def test_carry_on_and_carry_me_cleanroom():
    op = CarryOnOperator()
    # Must have empty hands and sneak
    denied_tool = op.pickup_block_entity("player1", (1, 2, 3), "chest", {"items": ["iron"]}, main_hand="pickaxe", is_sneaking=True)
    assert denied_tool["status"] == "DENIED" and denied_tool["reason"] == "HANDS_NOT_EMPTY"

    denied_stand = op.pickup_block_entity("player1", (1, 2, 3), "chest", {"items": ["iron"]}, is_sneaking=False)
    assert denied_stand["status"] == "DENIED" and denied_stand["reason"] == "SNEAK_REQUIRED"

    denied_bl = op.pickup_block_entity("player1", (1, 2, 3), "spawner", {}, is_sneaking=True)
    assert denied_bl["status"] == "BLACKLISTED"

    ok_pick = op.pickup_block_entity(
        "player1", (1, 2, 3), "furnace", {"smelt_progress": 0.65, "fuel": 12},
        is_sneaking=True, mass_kg=2.0, inventory_fill_ratio=0.5, orientation="east",
    )
    assert ok_pick["status"] == "CARRYING"
    assert ok_pick["slowness_factor"] < 1.0
    assert op.can_use_item_or_gui("player1") is False

    placed = op.place_block_entity("player1", (4, 2, 5), valid_surface=True)
    assert placed["status"] == "PLACED"
    assert placed["nbt_state"] == {"smelt_progress": 0.65, "fuel": 12}
    assert placed["orientation"] == "east"
    assert op.can_use_item_or_gui("player1") is True

    # Carry Me consent handshake
    gov = CarryMeConsentGovernor()
    gov.set_consent("player2", False)
    vetoed = gov.request_carry("player1", "player2")
    assert vetoed["status"] == "VETOED"

    gov.set_consent("player3", False)
    gov.allow_carry.pop("player3")  # neutral / ask-first
    pending = gov.request_carry("player1", "player3")
    assert pending["status"] == "PENDING_CONSENT"
    accepted = gov.respond_carry("player3", accepted=True)
    assert accepted["status"] == "CARRYING"
    dismounted = gov.dismount("player3")
    assert dismounted["status"] == "DISMOUNTED"

    # VoxelboxterEngine integration
    vb = VoxelboxterEngine(device="cpu", lightweight=True)
    assert isinstance(vb.carry_on, CarryOnOperator)
    assert isinstance(vb.carry_me, CarryMeConsentGovernor)

import os
import sys
import tempfile
import time
import unittest
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class TestPQCSaltV2AndNoperthedron(unittest.TestCase):
    """
    Verifies Option-D Salt Envelope v2, HKDF domain separation, non-leaking checkpoints,
    Grover-safe digests/PASLock replay guards, hybrid X25519+ML-KEM-768 & ML-DSA-65 P2P
    transport with F_{M_521} Shamir VSS, and Noperthedron/Rupert/Gomboc math.
    """

    def test_salt_envelope_v2_lossless_hkdf_and_argon2_auth(self):
        from src.safety.pqc_crypto import (
            DOMAIN_PAS_LOCK,
            DOMAIN_TEXT_PROJECTION,
            DOMAIN_TRUST_VAULT,
            SALT_SCHEMA_V2,
            load_or_create_salt_envelope,
            rotate_salt_envelope,
        )
        from src.safety.hardware_fingerprint import verify_node_account

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Lossless binary legacy keyfile with whitespace prefix/suffix bytes (no .strip() bug)
            legacy_path = os.path.join(tmp, ".node_secret_legacy")
            raw_legacy = b"\n\t " + os.urandom(27) + b"\r "
            self.assertEqual(len(raw_legacy), 32)
            with open(legacy_path, "wb") as f:
                f.write(raw_legacy)

            env = load_or_create_salt_envelope(legacy_path, account="alice")
            self.assertEqual(env.schema, SALT_SCHEMA_V2)
            self.assertEqual(env.master_seed(), raw_legacy)

            # 2. HKDF domain separation yields distinct 256-bit keys
            k_text = env.derive_subkey(DOMAIN_TEXT_PROJECTION)
            k_vault = env.derive_subkey(DOMAIN_TRUST_VAULT)
            k_pas = env.derive_subkey(DOMAIN_PAS_LOCK)
            self.assertEqual(len(k_text), 32)
            self.assertEqual(len(k_vault), 32)
            self.assertNotEqual(k_text, k_vault)
            self.assertNotEqual(k_vault, k_pas)

            # 3. Real Argon2id passphrase enrollment & rejection of wrong/empty passphrases
            v2_path = os.path.join(tmp, "usb_key.v2.json")
            self.assertTrue(verify_node_account(account="alice", passphrase="correct-horse-battery", salt_path=v2_path))
            self.assertTrue(verify_node_account(account="alice", passphrase="correct-horse-battery", salt_path=v2_path))
            self.assertFalse(verify_node_account(account="alice", passphrase="wrong-password", salt_path=v2_path))
            self.assertFalse(verify_node_account(account="alice", passphrase="", salt_path=v2_path))

            # 4. Salt rotation updates epoch and retains previous_salt_id
            old_id = load_or_create_salt_envelope(v2_path, account="alice").salt_id
            rotated = rotate_salt_envelope(v2_path, account="alice")
            self.assertEqual(rotated.epoch, 2)
            self.assertEqual(rotated.previous_salt_id, old_id)
            self.assertNotEqual(rotated.salt_id, old_id)

            # 5. Fail-closed ephemeral fallback when path is unwritable directory
            bad_dir_path = os.path.join(tmp, "blocked_dir")
            os.makedirs(bad_dir_path, exist_ok=True)
            eph1 = load_or_create_salt_envelope(bad_dir_path, account="alice")
            eph2 = load_or_create_salt_envelope(bad_dir_path, account="alice")
            self.assertTrue(eph1.is_ephemeral)
            self.assertNotEqual(eph1.master_seed(), b"gyroidic_canonical_node_secret_")
            self.assertNotEqual(eph1.master_seed(), eph2.master_seed())

    def test_trust_vault_no_secret_leak_and_rotation_reindex(self):
        from src.models.resonance_cavity import HeritableTrustVault

        vault = HeritableTrustVault(table_size=64, k_dim=4, salt=b"initial-vault-seed-material-32bt")
        sd = vault.state_dict()
        self.assertFalse(any(k.endswith("_hash_salt") or k.endswith("_hmac_key") for k in sd.keys()))

        row = torch.tensor([[0.25, -0.5, 0.75, 1.0]])
        old_idx = int(vault._hash(row).item())
        vault.trust_table[old_idx] = row[0]
        vault.trust_scores[old_idx] = 0.9
        vault.longevity[old_idx] = 5

        # Legacy checkpoint with leaked _hash_salt buffer must scrub cleanly without breaking load
        legacy_sd = dict(sd)
        legacy_sd["_hash_salt"] = torch.zeros(16, dtype=torch.uint8)
        vault.load_state_dict(legacy_sd, strict=False)

        old_salt_id = vault.salt_id
        new_id = vault.rotate_salt_and_reindex(os.urandom(32), account="alice")
        self.assertEqual(vault.previous_salt_id, old_salt_id)
        self.assertEqual(vault.salt_id, new_id)
        new_idx = int(vault._hash(row).item())
        self.assertEqual(vault.longevity[new_idx].item(), 5)

    def test_grover_glyphlock_and_zk_commitment(self):
        from src.core.global_pas_api import GLYPHLOCKHandshake
        from src.p2p.freenet_ws_client import RoguePredictorDefense
        from src.p2p.zk_aggregator import ZKAggregator

        hs = GLYPHLOCKHandshake()
        tok = hs.create_handshake("edge_node_1")
        self.assertEqual(len(tok.session_id), 64)
        self.assertEqual(tok.mac_alg, "HMAC-SHA3-512")
        self.assertTrue(hs.verify(tok))
        # Replay nonce rejected
        self.assertFalse(hs.verify(tok))

        # Future clock skew rejected
        tok2 = hs.create_handshake("edge_node_1")
        tok2.timestamp = time.time() + 300.0
        tok2.signature = tok2._compute_signature(hs._secret_key)
        self.assertFalse(hs.verify(tok2))

        shield = RoguePredictorDefense()
        c1 = shield.compute_zk_commitment({"x": 1})
        c2 = shield.compute_zk_commitment({"x": 1})
        self.assertEqual(len(c1), 64)
        self.assertNotEqual(c1, c2)

        with tempfile.TemporaryDirectory() as tmp:
            zk = ZKAggregator(workspace_dir=tmp)
            proof = zk.generate_proof("chern_simons", {"state_commitment": 1.0, "is_valid": True})
            self.assertEqual(proof["proof"]["protocol"], "STARK-SHA3-256-COMMIT")
            self.assertTrue(proof["proof"]["shor_vulnerable_bn128_retired"])
            self.assertTrue(zk.verify_proof("chern_simons", proof))
            lean = zk.export_lean_certificate_obligation("cs_pqc", {"is_valid": True})
            self.assertIn("witnessCommitment.length = 64", lean)

    def test_hybrid_pqc_kem_mldsa_and_shamir_vss(self):
        from src.safety.pqc_crypto import HybridPQCKEM, PQCSignatureIdentity
        from src.p2p.bonfire_consensus import NonEulerShamirTopologySharing

        alice_kem = HybridPQCKEM()
        bob_kem = HybridPQCKEM()
        signer = PQCSignatureIdentity()

        msg = b"gyroid-pqc-secret-payload"
        env = HybridPQCKEM.encrypt_for_recipient(msg, bob_kem.export_public_bundle())
        self.assertEqual(bob_kem.decrypt_envelope(env), msg)

        # ML-DSA-65 signature check
        sig_block = signer.sign_json({"epoch": 2, "ok": True})
        self.assertTrue(PQCSignatureIdentity.verify_json({"epoch": 2, "ok": True}, sig_block))
        self.assertFalse(PQCSignatureIdentity.verify_json({"epoch": 3, "ok": True}, sig_block))

        # Shamir F_{M_521} + SHA3-256 VSS + Hybrid KEM + ML-DSA-65 round-trip
        sharing = NonEulerShamirTopologySharing()
        cycle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.5]]
        bundles = [alice_kem.export_public_bundle(), bob_kem.export_public_bundle()]
        dist = sharing.distribute_pqc_shares(cycle, bundles, threshold=2, signer=signer)
        recovered = sharing.reconstruct_pqc_shares(
            dist["sealed_shares"],
            [alice_kem, bob_kem],
            dist["vss_manifest"],
        )
        self.assertTrue(recovered["closure"]["is_nontrivial"])
        self.assertEqual(len(recovered["coords"]), 3)

    def test_noperthedron_rupert_friendship_and_gomboc_monostatic(self):
        from src.core.invariants import (
            compute_noperthedron_tunnel_certificate,
            compute_rupert_passage_matrix,
            evaluate_gomboc_monostatic_potential,
        )
        from src.core.valence_drive import ValenceFunctional
        from src.core.energy_monitor import StructuralEnergyMonitor

        # 1. Construct C_15 x C_2 point-symmetric 90-vertex Noperthedron-type shell
        pts_list = []
        angles_15 = torch.linspace(0.0, 2.0 * torch.pi, 16)[:-1]
        for z_val, r_val, phase in ((0.65, 0.72, 0.0), (0.35, 0.94, 0.14), (0.05, 1.0, 0.28)):
            for ang in angles_15:
                v = [float(r_val * torch.cos(ang + phase)), float(r_val * torch.sin(ang + phase)), float(z_val)]
                pts_list.append(v)
                pts_list.append([-v[0], -v[1], -v[2]])
        nopert_pts = torch.tensor(pts_list, dtype=torch.float32)
        cert = compute_noperthedron_tunnel_certificate(nopert_pts, num_orientations=16, num_dirs=24)
        self.assertLess(cert["mean_centrosymmetry_residual"], 1e-4)
        self.assertGreater(cert["active_triads"], 0)
        self.assertTrue(cert["is_non_rupert_blocked"])

        # 2. Rupert friendship graph: isotropic spheres are lonely (degree 0), anisotropic boxes bond
        widths = torch.tensor([
            [1.0, 1.0, 1.0],     # Lonely sphere (constant width)
            [0.4, 1.2, 2.0],     # Anisotropic container 1
            [0.3, 1.0, 2.5],     # Long thin box friend
        ])
        rupert = compute_rupert_passage_matrix(widths, widths=widths)
        self.assertTrue(rupert["lonely_sphere_mask"][0].item())
        self.assertEqual(int(rupert["friendship_degrees"][0].item()), 0)
        self.assertGreater(int(rupert["friendship_degrees"][1].item()), 0)

        # 3. Monostatic Gomboc downhill gravitation & EBM multi-stable trap detection
        state = torch.tensor([[0.1, -0.3, 0.2, 0.4]])
        g = evaluate_gomboc_monostatic_potential(
            state,
            candidate_energies=torch.tensor([0.2, 0.201, 0.8]),
        )
        self.assertEqual(g["monostatic_s"], 1)
        self.assertEqual(g["monostatic_u"], 1)
        self.assertGreater(float(g["downhill_slope_mag"].mean().item()), 0.04)
        self.assertTrue(g["is_multistable_trap"])

        val = ValenceFunctional(hunger_scale=1.0)
        hunger = val(torch.tensor([0.1, 0.1]), entropy=torch.tensor([0.01]))
        self.assertGreater(float(hunger.mean().item()), 0.0)

        mon = StructuralEnergyMonitor(device="cpu")
        ebm_losses = mon.compute_ebm_loss_functionals(
            torch.tensor([0.2]),
            torch.tensor([0.202]),
            all_energies=torch.tensor([[0.2, 0.202, 0.9]]),
        )
        self.assertEqual(ebm_losses["monostatic_s"], 1)
        self.assertTrue(ebm_losses["is_multistable_trap"])


if __name__ == "__main__":
    unittest.main()

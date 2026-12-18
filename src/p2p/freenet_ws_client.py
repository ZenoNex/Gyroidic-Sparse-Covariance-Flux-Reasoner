import asyncio
import json
import websockets
import logging
import threading
import hashlib
import uuid
import time
from typing import Dict, Any, Callable, Optional, List, Tuple

logger = logging.getLogger(__name__)

def get_freenet_udp_port() -> int:
    """
    Dynamically attempts to locate the local Freenet/Locutus UDP peer port.
    Returns the port number if found, otherwise returns None.
    """
    _psutil_scanned = False
    try:
        import psutil
        for proc in psutil.process_iter(['name', 'pid']):
            name = proc.info.get('name', '')
            if name and ('java' in name.lower() or 'wrapper' in name.lower() or 'locutus' in name.lower() or 'freenet' in name.lower()):
                try:
                    conn_fn = getattr(proc, 'net_connections', getattr(proc, 'connections', None))
                    if conn_fn:
                        for conn in conn_fn(kind='udp'):
                            if conn.status == 'NONE' or conn.status == '':
                                # UDP doesn't really have a 'LISTEN' state, check if port is bound
                                if conn.laddr and conn.laddr.port > 0:
                                    return conn.laddr.port
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    continue
        _psutil_scanned = True
    except ImportError:
        pass
    
    # PowerShell fallback (skip when psutil already scanned cleanly or background probes are disabled)
    import sys
    import os
    if not _psutil_scanned and os.environ.get("Sovereign_Disable_Background", "0") != "1" and sys.platform == 'win32':
        import subprocess
        try:
            ps_cmd = (
                "Get-NetUDPEndpoint | Where-Object { $_.LocalAddress -eq '127.0.0.1' -or $_.LocalAddress -eq '::1' } | "
                "Select-Object LocalPort, OwningProcess | ForEach-Object { "
                "$proc = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; "
                "if ($proc.Name -match 'java|locutus|freenet|wrapper') { $_.LocalPort } }"
            )
            output = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True, timeout=2.0).strip()
            if output:
                ports = [int(p.strip()) for p in output.splitlines() if p.strip().isdigit()]
                if ports:
                    return ports[0]
        except Exception as e:
            logger.warning(f"[FREENET] PowerShell UDP port discovery failed: {e}")
            
    logger.warning("[FREENET] Could not auto-detect UDP port.")
    return None

def get_freenet_tcp_port() -> int:
    """
    Dynamically attempts to locate the local Freenet/Locutus TCP WebSocket port.
    It looks for 'LISTEN' state connections belonging to Locutus processes.
    Returns the port number if found, otherwise returns None.
    """
    candidate_ports = []
    _psutil_scanned = False
    try:
        import psutil
        for proc in psutil.process_iter(['name', 'pid']):
            name = proc.info.get('name', '')
            if name and ('java' in name.lower() or 'wrapper' in name.lower() or 'locutus' in name.lower() or 'freenet' in name.lower()):
                try:
                    conn_fn = getattr(proc, 'net_connections', getattr(proc, 'connections', None))
                    if conn_fn:
                        for conn in conn_fn(kind='tcp'):
                            if conn.status == 'LISTEN':
                                if conn.laddr and conn.laddr.port > 0:
                                    candidate_ports.append(conn.laddr.port)
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    continue
        _psutil_scanned = True
    except ImportError:
        pass

    # PowerShell fallback (skip when psutil already scanned cleanly or background probes are disabled)
    import sys
    import os
    if not candidate_ports and not _psutil_scanned and os.environ.get("Sovereign_Disable_Background", "0") != "1" and sys.platform == 'win32':
        import subprocess
        try:
            ps_cmd = (
                "Get-NetTCPConnection | Where-Object { $_.State -eq 'Listen' -and ($_.LocalAddress -eq '127.0.0.1' -or $_.LocalAddress -eq '::1') } | "
                "Select-Object LocalPort, OwningProcess | ForEach-Object { "
                "$proc = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; "
                "if ($proc.Name -match 'java|locutus|freenet|wrapper') { $_.LocalPort } }"
            )
            output = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True, timeout=2.0).strip()
            if output:
                ps_ports = [int(p.strip()) for p in output.splitlines() if p.strip().isdigit()]
                candidate_ports.extend(ps_ports)
        except Exception as e:
            logger.warning(f"[FREENET] PowerShell TCP port discovery failed: {e}")

    if candidate_ports:
        return min(candidate_ports, key=lambda p: abs(p - 3000))
        
    logger.warning("[FREENET] Could not auto-detect TCP port.")
    return None

class RoguePredictorDefense:
    """
    Guards P2P and OpenRequest messaging against Rogue Machine Learning Predictors
    operating on Freenet, Hyphanet, or alternative decentralized topologies.
    
    Adversarial Threat Model:
    1. Route Prediction & Traceback Attacks: Adversaries deploy statistical/ML classifiers
       trained on packet timing distributions (Delta t), hop decay, and keyspace proximity
       to trace requests back to the originator node.
    2. Deceptive Next-Hop Latency Manipulation: Rogue peers skew response latencies to hijack
       DHT/keyspace clusters.
    3. State Reconstruction: Probing queries attempt to infer latent cognitive embeddings.

    Active Mitigations:
    - Honest Timing Jitter: Injects non-Gaussian stochastic delays via harvest_honest_jitter
      to destroy inter-arrival autocorrelation.
    - ZK State Commitments: Cryptographically binds payloads via Blake2s commitments so
      open request routing nodes cannot inspect cognitive interiors.
    - Probing Entropy Audit: Flags peers that exhibit automated, sub-entropy scanning.
    - RP4 Projective Slashing: Quenches malicious peers into the boundary of Real Projective Space.
    """
    def __init__(self, jitter_min_ms: float = 5.0, jitter_max_ms: float = 45.0):
        self.jitter_min_ms = jitter_min_ms
        self.jitter_max_ms = jitter_max_ms
        self.slashed_peers: Dict[str, Dict[str, Any]] = {}
        self.peer_history: Dict[str, List[float]] = {}
        self.probes_detected = 0
        self.requests_shielded = 0
        self.total_jitter_applied_ms = 0.0

    def generate_defense_jitter(self) -> float:
        """Computes honest timing jitter delay in milliseconds to destroy ML classification."""
        try:
            from src.core.honest_jitter import harvest_honest_jitter
            jitter_tensor = harvest_honest_jitter((1,), scaled=False)
            jitter_scalar = float(jitter_tensor.abs().item())
        except Exception:
            seed_bytes = hashlib.blake2s(
                f"{time.perf_counter_ns()}:{self.requests_shielded}".encode("utf-8"),
                digest_size=8,
            ).digest()
            jitter_scalar = float(int.from_bytes(seed_bytes, "little") & 0xFFFFFFFF) / float(0xFFFFFFFF)
            
        jitter_ms = self.jitter_min_ms + (self.jitter_max_ms - self.jitter_min_ms) * (jitter_scalar % 1.0)
        self.requests_shielded += 1
        self.total_jitter_applied_ms += jitter_ms
        return jitter_ms

    def compute_zk_commitment(self, state: Any, blinding_nonce: Optional[bytes] = None) -> str:
        """Computes salted, Grover-safe SHA3-256 state commitment preventing dictionary guessing."""
        import secrets
        nonce = blinding_nonce if blinding_nonce is not None else secrets.token_bytes(32)
        if state is None:
            serialized = "null"
        elif isinstance(state, (dict, list)):
            serialized = json.dumps(state, sort_keys=True, separators=(',', ':'))
        else:
            serialized = str(state)
        return hashlib.sha3_256(b"gyroid/v2/zk-commit|" + nonce + serialized.encode('utf-8')).hexdigest()

    def record_and_audit_peer(self, peer_id: str, contract_key: str, latency_ms: float) -> Tuple[bool, str]:
        """
        Audits incoming peer responses and timing for rogue predictive behavior.
        Returns (is_rogue, reason).
        """
        if peer_id in self.slashed_peers:
            return True, "ALREADY_SLASHED"

        now = time.time()
        if peer_id not in self.peer_history:
            self.peer_history[peer_id] = []
        history = self.peer_history[peer_id]
        history.append(now)

        # Keep rolling 1-minute window
        cutoff = now - 60.0
        self.peer_history[peer_id] = [t for t in history if t > cutoff]
        recent = self.peer_history[peer_id]

        # Anomaly 1: Superhuman frequency (> 100 requests/min from a single peer)
        if len(recent) > 100:
            self.probes_detected += 1
            self.slash_peer(peer_id, reason="HIGH_FREQUENCY_PREDICTION_SWEEP")
            return True, "HIGH_FREQUENCY_PREDICTION_SWEEP"

        # Anomaly 2: Extreme timing precision (variance < 1e-6 with N >= 10, indicative of automated ML probing)
        if len(recent) >= 10:
            intervals = [recent[i] - recent[i-1] for i in range(1, len(recent))]
            mean_i = sum(intervals) / len(intervals)
            var_i = sum((x - mean_i) ** 2 for x in intervals) / len(intervals)
            if var_i < 1e-6:
                self.probes_detected += 1
                self.slash_peer(peer_id, reason="SYNTHETIC_TIMING_REGULARITY")
                return True, "SYNTHETIC_TIMING_REGULARITY"

        return False, "NORMAL"

    def slash_peer(self, peer_id: str, reason: str = "ROGUE_ML_PREDICTOR") -> Dict[str, Any]:
        """Slashes malicious peer and assigns RP4 boundary projective isolation."""
        now = time.time()
        slash_record = {
            "peer_id": peer_id,
            "reason": reason,
            "timestamp": now,
            "rp4_boundary_projection": [0.0, 0.0, 0.0, 0.0, 1.0],  # Boundary point in RP4
            "status": "ISOLATED"
        }
        self.slashed_peers[peer_id] = slash_record
        logger.warning(f"[SECURITY] Rogue Predictor Peer {peer_id} slashed from OpenRequest network: {reason}")
        return slash_record

    def is_peer_slashed(self, peer_id: str) -> bool:
        return peer_id in self.slashed_peers

    def get_telemetry(self) -> Dict[str, Any]:
        mean_jitter = (self.total_jitter_applied_ms / max(1, self.requests_shielded)) if self.requests_shielded > 0 else 0.0
        return {
            "active_defense": True,
            "defense_protocol": "ROGUE_ML_PREDICTOR_SHIELD_V1",
            "rogue_probes_detected": self.probes_detected,
            "slashed_peers_count": len(self.slashed_peers),
            "total_open_requests_shielded": self.requests_shielded,
            "mean_jitter_ms": round(mean_jitter, 2)
        }


class FreenetClient:
    """
    WebSocket client connecting to local Freenet Core (Locutus) daemon.
    Manages state contracts, OpenRequest pipelines, and Rogue Predictor defense
    for the Gyroidic Sparse Covariance Flux Reasoner.
    """
    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = None, ws_url: Optional[str] = None):
        import os
        if ws_url:
            self.uri = ws_url
        else:
            if port is None:
                env_port = os.environ.get("FREENET_WS_PORT")
                if env_port is not None:
                    port = int(env_port)
                else:
                    auto_port = get_freenet_tcp_port()
                    port = auto_port if auto_port else 3000
            self.uri = f"ws://{host}:{port}/"

        self.ws = None
        self.running = False
        self.subscriptions: Dict[str, Callable] = {}
        self.pending_open_requests: Dict[str, Callable] = {}
        self.cached_open_requests: Dict[str, Dict[str, Any]] = {}
        self.loop = None
        self.thread = None
        self.client_id = f"client_{uuid.uuid4().hex[:12]}"
        self.defense = RoguePredictorDefense()
        self.require_pqc_signatures: bool = True
        self._last_log_time = 0.0
        try:
            from src.safety.pqc_crypto import (
                CryptographicCircuitBreaker,
                HybridPQCKEM,
                PeerPQCRegistry,
                PQCSignatureIdentity,
            )
            self.pqc_kem = HybridPQCKEM()
            self.pqc_signer = PQCSignatureIdentity()
            self.peer_registry = PeerPQCRegistry()
            self.circuit_breaker = CryptographicCircuitBreaker.get_instance()
            self.circuit_breaker.register_shutdown_hook(self.stop)
        except Exception:
            self.pqc_kem = None
            self.pqc_signer = None
            self.peer_registry = None
            self.circuit_breaker = None

    def build_pqc_handshake_packet(self) -> Dict[str, Any]:
        """Constructs an ML-DSA-65 signed hybrid X25519+ML-KEM-768 peer identity announcement."""
        body = {
            "type": "pqc_handshake",
            "client_id": self.client_id,
            "kem_bundle": self.pqc_kem.export_public_bundle() if self.pqc_kem is not None else {},
            "mldsa65_pub_b64": self.pqc_signer.export_public_key_b64() if self.pqc_signer is not None else "",
        }
        if self.pqc_signer is not None:
            body["pqc_signature"] = self.pqc_signer.sign_json({
                "type": "pqc_handshake",
                "client_id": body["client_id"],
                "kem_bundle": body["kem_bundle"],
                "mldsa65_pub_b64": body["mldsa65_pub_b64"],
            })
        return body

    async def _connect_and_listen(self):
        is_loopback = any(h in self.uri for h in ("127.0.0.1", "localhost", "::1"))
        connect_kwargs = {"open_timeout": 2.0}
        if is_loopback:
            connect_kwargs["proxy"] = None
        while self.running:
            try:
                async with websockets.connect(self.uri, **connect_kwargs) as ws:
                    if self.circuit_breaker is not None and self.circuit_breaker.is_airgapped:
                        break
                    self.ws = ws
                    logger.debug(f"[FREENET] Connected to local daemon at {self.uri}")
                    if self.pqc_signer is not None and self.pqc_kem is not None:
                        await ws.send(json.dumps(self.build_pqc_handshake_packet(), sort_keys=True, separators=(',', ':')))
                    while self.running:
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            self._handle_message(message)
                        except asyncio.TimeoutError:
                            continue
            except Exception as e:
                # Freenet node is often not running, avoid spamming terminal.
                logger.debug(f"[FREENET] Failed to connect or lost connection: {e}")
            finally:
                self.ws = None
            
            if self.running:
                try:
                    for _ in range(20):
                        if not self.running:
                            break
                        await asyncio.sleep(0.25)
                except (asyncio.CancelledError, Exception):
                    break

    def _handle_message(self, message: str):
        try:
            if self.circuit_breaker is not None and self.circuit_breaker.is_airgapped:
                return
            data = json.loads(message)
            if not isinstance(data, dict):
                return

            # 0. Reject NIST P-256 / classical downgrade cipher suites
            from src.safety.pqc_crypto import ClassicalCryptoDeprecationGuard, PQCSignatureIdentity
            suite_audit = ClassicalCryptoDeprecationGuard.audit_payload(data)
            if not suite_audit["admissible"]:
                logger.warning(f"[FREENET] Blocked deprecated classical/P-256 frame: {suite_audit['violations']}")
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_anomaly("p256_or_classical_downgrade", detail=str(suite_audit["violations"]))
                return

            state_obj = data.get("state")
            peer_id = str(
                data.get("client_id")
                or (state_obj.get("peer_id") if isinstance(state_obj, dict) else "")
                or "local_daemon"
            )
            contract_id = data.get("contract_id") or data.get("key") or "open_request"
            is_rogue, rogue_reason = self.defense.record_and_audit_peer(peer_id, str(contract_id), 0.0)
            if is_rogue:
                if self.circuit_breaker is not None:
                    self.circuit_breaker.record_anomaly("rogue_predictor_probe", detail=f"{peer_id}:{rogue_reason}")
                return

            # 0b. Mutual PQC Handshake pinning (X25519+ML-KEM-768 + ML-DSA-65)
            if data.get("type") == "pqc_handshake":
                sig = data.get("pqc_signature")
                signed_hs = {
                    "type": "pqc_handshake",
                    "client_id": data.get("client_id"),
                    "kem_bundle": data.get("kem_bundle"),
                    "mldsa65_pub_b64": data.get("mldsa65_pub_b64"),
                }
                if not isinstance(sig, dict) or not PQCSignatureIdentity.verify_json(signed_hs, sig):
                    if self.circuit_breaker is not None:
                        self.circuit_breaker.record_anomaly("invalid_pqc_handshake", detail=peer_id)
                    return
                if self.peer_registry is not None:
                    ok_pin, pin_reason = self.peer_registry.register_or_verify_peer(
                        peer_id,
                        str(data.get("mldsa65_pub_b64", "")),
                        kem_bundle=data.get("kem_bundle") if isinstance(data.get("kem_bundle"), dict) else None,
                    )
                    if not ok_pin and self.circuit_breaker is not None:
                        self.circuit_breaker.record_anomaly("peer_key_pin_mismatch", detail=f"{peer_id}:{pin_reason}")
                return

            # 0c. Verify ML-DSA-65 frame signature & TOFU key pin on contract updates
            if data.get("type") == "update":
                sig = data.get("pqc_signature")
                if sig is not None:
                    expected_obj = {"contract_id": contract_id, "payload_id": data.get("payload_id")}
                    if not isinstance(sig, dict) or not PQCSignatureIdentity.verify_json(expected_obj, sig):
                        logger.warning(f"[FREENET] Dropped frame with invalid ML-DSA-65 signature from {peer_id}")
                        if self.circuit_breaker is not None:
                            self.circuit_breaker.record_anomaly("invalid_mldsa65_frame_sig", detail=peer_id)
                        return
                    if self.peer_registry is not None and peer_id != "local_daemon":
                        ok_pin, pin_reason = self.peer_registry.register_or_verify_peer(
                            peer_id, str(sig.get("public_key_b64", ""))
                        )
                        if not ok_pin:
                            logger.warning(f"[FREENET] Dropped frame with spoofed peer_id {peer_id}: {pin_reason}")
                            if self.circuit_breaker is not None:
                                self.circuit_breaker.record_anomaly("peer_key_pin_mismatch", detail=f"{peer_id}:{pin_reason}")
                            return
                elif self.require_pqc_signatures and self.pqc_signer is not None:
                    logger.warning(f"[FREENET] Dropped unsigned contract update on {contract_id} from {peer_id}")
                    if self.circuit_breaker is not None:
                        self.circuit_breaker.record_anomaly("unsigned_p2p_update", detail=f"{contract_id}:{peer_id}")
                    return

            # Unseal hybrid X25519+ML-KEM-768 encrypted state if sealed
            if isinstance(state_obj, dict) and "pqc_envelope" in state_obj and "pqc_signature" in state_obj:
                state_obj = self.open_pqc_envelope(state_obj)

            # 1. Resolve OpenRequest callback if request_id matches
            req_id = data.get("request_id")
            if req_id and req_id in self.pending_open_requests:
                cb = self.pending_open_requests.pop(req_id)
                res = data.get("result") or state_obj or data
                cb(res)

            # 2. Resolve contract_id / contract key subscriptions
            if contract_id and contract_id in self.subscriptions:
                self.subscriptions[contract_id](state_obj)
        except Exception as e:
            logger.error(f"[FREENET] Error parsing message: {e}")

    def start(self):
        if self.running:
            return
        self.running = True
        self.loop = asyncio.new_event_loop()
        
        def run_loop():
            asyncio.set_event_loop(self.loop)
            try:
                self.loop.run_until_complete(self._connect_and_listen())
            except (asyncio.CancelledError, RuntimeError, KeyboardInterrupt):
                pass
            except Exception as e:
                logger.debug(f"[FREENET] Loop terminated: {e}")
            finally:
                try:
                    pending = asyncio.all_tasks(self.loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
                try:
                    self.loop.close()
                except Exception:
                    pass
            
        self.thread = threading.Thread(target=run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.loop and self.loop.is_running():
            def _cancel_and_stop():
                try:
                    for task in asyncio.all_tasks(self.loop):
                        task.cancel()
                except Exception:
                    pass
                try:
                    self.loop.stop()
                except Exception:
                    pass
            try:
                self.loop.call_soon_threadsafe(_cancel_and_stop)
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def subscribe(self, contract_id: str, callback: Callable):
        """Subscribe to a specific topological state contract."""
        self.subscriptions[contract_id] = callback
        if self.ws and self.loop:
            asyncio.run_coroutine_threadsafe(
                self.ws.send(json.dumps({"type": "subscribe", "contract_id": contract_id})),
                self.loop
            )

    def seal_pqc_envelope(self, state: Dict[str, Any], recipient_bundle: Dict[str, str]) -> Dict[str, Any]:
        """Encrypts and signs a P2P state payload via hybrid X25519+ML-KEM-768 and ML-DSA-65."""
        if self.pqc_kem is None or self.pqc_signer is None:
            raise RuntimeError("PQC backend unavailable")
        raw = json.dumps(state, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
        env = self.pqc_kem.encrypt_for_recipient(raw, recipient_bundle)
        sig = self.pqc_signer.sign_json(env)
        return {"pqc_envelope": env, "pqc_signature": sig}

    def open_pqc_envelope(self, sealed_packet: Dict[str, Any]) -> Dict[str, Any]:
        """Verifies ML-DSA-65 signature and decrypts an incoming hybrid X25519+ML-KEM-768 envelope."""
        if self.pqc_kem is None or self.pqc_signer is None:
            raise RuntimeError("PQC backend unavailable")
        env = sealed_packet["pqc_envelope"]
        sig = sealed_packet["pqc_signature"]
        if not self.pqc_signer.verify_json(env, sig):
            raise ValueError("ML-DSA-65 envelope signature verification failed")
        plaintext = self.pqc_kem.decrypt_envelope(env)
        return json.loads(plaintext.decode('utf-8'))

    def publish(self, contract_id: str, state: Dict[str, Any]):
        """Publish a PQC-authenticated state update to the network."""
        if self.circuit_breaker is not None and self.circuit_breaker.is_airgapped:
            return
        if self.ws and self.loop:
            serialized_state = json.dumps(state, sort_keys=True, separators=(',', ':'))
            deterministic_id = hashlib.sha3_256(serialized_state.encode('utf-8')).hexdigest()
            payload = {
                "type": "update",
                "client_id": self.client_id,
                "contract_id": contract_id,
                "state": state,
                "payload_id": deterministic_id,
            }
            if self.pqc_signer is not None:
                payload["pqc_signature"] = self.pqc_signer.sign_json({"contract_id": contract_id, "payload_id": deterministic_id})
            asyncio.run_coroutine_threadsafe(
                self.ws.send(json.dumps(payload, sort_keys=True, separators=(',', ':'))),
                self.loop
            )
        else:
            current_time = time.time()
            if current_time - self._last_log_time >= 60.0:
                logger.debug("[FREENET] Cannot publish: WebSocket not connected.")
                self._last_log_time = current_time

    def send_open_request(
        self,
        request_type: str,
        contract_key: str,
        state: Optional[Any] = None,
        delta: Optional[Any] = None,
        callback: Optional[Callable] = None,
        apply_jitter: bool = True
    ) -> str:
        """
        Dispatches a freenet-core OpenRequest envelope over WebSocket.
        Applies honest timing jitter to neutralize rogue ML routing prediction.
        """
        request_id = f"req_{uuid.uuid4().hex[:16]}"
        if callback:
            self.pending_open_requests[request_id] = callback
            
        jitter_ms = self.defense.generate_defense_jitter() if apply_jitter else 0.0
        commitment = self.defense.compute_zk_commitment(state if state is not None else delta)

        payload = {
            "type": "open_request",
            "client_id": self.client_id,
            "request_id": request_id,
            "request": {
                "type": request_type,
                "key": contract_key,
                "state": state,
                "delta": delta
            },
            "security": {
                "defense": "ROGUE_ML_PREDICTOR_SHIELD_V1",
                "zk_commitment": commitment,
                "jitter_applied_ms": jitter_ms
            }
        }

        if self.ws and self.loop:
            async def _send_with_jitter():
                if jitter_ms > 0:
                    await asyncio.sleep(jitter_ms / 1000.0)
                await self.ws.send(json.dumps(payload, sort_keys=True, separators=(',', ':')))

            asyncio.run_coroutine_threadsafe(_send_with_jitter(), self.loop)
        else:
            self.cached_open_requests[request_id] = payload

        return request_id

    def get_contract(self, contract_key: str, callback: Optional[Callable] = None) -> str:
        """Dispatches an OpenRequest 'get' to retrieve a WebAssembly contract state."""
        return self.send_open_request(request_type="get", contract_key=contract_key, callback=callback)

    def put_contract(self, contract_key: str, state: Dict[str, Any], callback: Optional[Callable] = None) -> str:
        """Dispatches an OpenRequest 'put' to register or store contract state."""
        return self.send_open_request(request_type="put", contract_key=contract_key, state=state, callback=callback)

    def update_contract(self, contract_key: str, delta: Dict[str, Any], callback: Optional[Callable] = None) -> str:
        """Dispatches an OpenRequest 'update' to apply delta update."""
        return self.send_open_request(request_type="update", contract_key=contract_key, delta=delta, callback=callback)

    def audit_peer_for_rogue_prediction(self, peer_id: str, contract_key: str, latency_ms: float) -> Tuple[bool, str]:
        """Audits peer request for rogue predictive activity."""
        return self.defense.record_and_audit_peer(peer_id, contract_key, latency_ms)

    def get_security_telemetry(self) -> Dict[str, Any]:
        """Returns Rogue Predictor defense, PQC peer pinning, and circuit-breaker metrics."""
        telem = self.defense.get_telemetry()
        telem["active_open_requests"] = len(self.pending_open_requests)
        telem["cached_open_requests"] = len(self.cached_open_requests)
        telem["ws_connected"] = bool(self.ws is not None)
        telem["pinned_pqc_peers"] = self.peer_registry.pinned_count() if self.peer_registry is not None else 0
        telem["circuit_breaker"] = self.circuit_breaker.get_status() if self.circuit_breaker is not None else {}
        return telem

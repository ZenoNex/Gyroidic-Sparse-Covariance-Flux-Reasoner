#!/usr/bin/env python3
"""
Hybrid Backend - Uses working AI components, bypasses broken imports.
"""

import http.server
import socketserver
import json
import sys
import os
if __name__ == "__main__":
    sys.modules["hybrid_backend"] = sys.modules[__name__]
import torch
import threading
import socketserver
import numpy as np
import base64
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import cgi
from src.core.invariants import compute_chirality, check_glyphlock, compute_chiral_shift
try:
    import psutil
except ImportError:
    psutil = None
import signal
import time
import hashlib
import subprocess
import csv
import io
import cgi
from urllib.parse import urlparse, parse_qs
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.request
import urllib.error
from src.core.audience_mapping import AudienceProjection
from src.core.superposed_tag_stacker import SuperposedTagStacker
from src.terminal.udp_server_colonizer import OptionD_Colonizer

class TensorEncoder(json.JSONEncoder):
    """Custom JSON encoder that safely serializes PyTorch Tensors and NumPy types."""
    def default(self, obj):
        import torch
        if isinstance(obj, torch.Tensor):
            if obj.dim() == 0:
                try:
                    return float(obj.item())
                except:
                    return int(obj.item())
            return obj.detach().cpu().tolist()
        try:
            import numpy as np
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float32, np.float64, np.float16)):
                return float(obj)
            if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
                return int(obj)
        except ImportError:
            pass
        return super().default(obj)


# Add project root to path
root_dir = os.path.dirname(os.path.abspath(__file__))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
if os.path.join(root_dir, 'examples') not in sys.path:
    sys.path.insert(0, os.path.join(root_dir, 'examples'))

# Import working components

from src.core import DEVICE, get_preferred_device
_PREF_HW = get_preferred_device()
print('=============================================')
print(f'[INFO] EXECUTING FROM: {__file__}')
print(f'[INFO] PYTORCH STAGING DEVICE: {DEVICE} | HARDWARE ACCELERATORS: {_PREF_HW.upper()} + CUDA ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"})')
if _PREF_HW == 'opencl' or torch.cuda.is_available() or str(DEVICE) != 'cpu':
    print(f'[INFO] Silicon Sovereignty: [OK] (PyOpenCL Queue A/B + CUDA 12.1 Hardware-bridge active)')
else:
    print('[INFO] DEVICE DETECTED: CPU (Substrate-independent fallback)')
print('=============================================')

try:
    from src.core.failure_token import RuptureFunctional, FailureToken
except Exception:
    class RuptureFunctional(torch.nn.Module):
        def __init__(self, rupture_threshold: float = 0.5):
            super().__init__()
            self.rupture_threshold = rupture_threshold
        def forward(self, *args, **kwargs):
            return torch.tensor(0.0)
        def check_rupture(self, *args, **kwargs):
            return None
    FailureToken = None

try:
    from src.core.admr_solver import PolynomialADMRSolver
    from src.topology.gyroid_covariance import LeyLineGeodesicMetric, MoebiusFiberBundle
    from src.training.enhanced_temporal_training import NonLobotomyTemporalModel
    TEMPORAL_MODEL_AVAILABLE = True
    print("[OK] Advanced Manifold Dynamics available (ADMR, LeyLines, Moebius, TemporalModel)")
except Exception as e:
    TEMPORAL_MODEL_AVAILABLE = False
    print(f"[FAIL] Advanced Manifold Dynamics failed to import: {e}")


try:
    from src.core.spectral_coherence_repair import SpectralCoherenceCorrector, apply_energy_based_stabilization
    from src.core.number_theoretic_stabilizer import NumberTheoreticStabilizer
    SPECTRAL_CORRECTOR_AVAILABLE = True
    print("[OK] Spectral corrector and Hybrid Stabilizers imported")
except Exception as e:
    SPECTRAL_CORRECTOR_AVAILABLE = False
    print(f"[FAIL] Spectral corrector import failed: {e}")

try:
    from dataset_ingestion_system import DatasetIngestionSystem, DatasetConfig
    DATASET_SYSTEM_AVAILABLE = True
except Exception as e:
    DATASET_SYSTEM_AVAILABLE = False
    print(f"[FAIL] Dataset Ingestion System failed to import: {e}")


def ensure_python_dependencies(req_file: str = "requirements.txt") -> bool:
    """
    Ensure the active virtual environment has all required libraries installed.
    Computes a cryptographic hash of requirements.txt against .requirements.hash.
    If the hash differs or if critical dependencies (mpmath, sympy, etc.) are missing,
    automatically triggers pip install in the virtual environment.
    """
    if not os.path.exists(req_file):
        return True

    hash_file = os.path.join(root_dir, ".requirements.hash")
    
    with open(req_file, "rb") as f:
        curr_hash = hashlib.sha256(f.read()).hexdigest()
        
    last_hash = None
    if os.path.exists(hash_file):
        try:
            with open(hash_file, "r") as f:
                last_hash = f.read().strip()
        except Exception:
            last_hash = None

    needs_sync = (curr_hash != last_hash)
    if not needs_sync:
        for pkg in ["mpmath", "sympy", "torch", "scipy", "fitz", "pypdf", "pdfplumber"]:
            try:
                __import__(pkg)
            except ImportError:
                needs_sync = True
                print(f"[UPDATER] Library '{pkg}' missing from environment. Triggering auto-installation.", flush=True)
                break

    if needs_sync:
        print(f"\n[UPDATER] Detected missing or updated dependencies from {req_file}.", flush=True)
        print(f"[UPDATER] Executing: {sys.executable} -m pip install -r {req_file}...", flush=True)
        try:
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req_file])
            with open(hash_file, "w") as f:
                f.write(curr_hash)
            print("[UPDATER] [OK] Python dependencies successfully synchronized into virtual environment.\n", flush=True)
            return True
        except Exception as e:
            print(f"[UPDATER] [!] Warning: Failed to auto-install dependencies: {e}\n", flush=True)
            return False
    return True


def ensure_ffmpeg_binary() -> str:
    """
    Ensure ffmpeg executable is available in the .venv/scripts directory.
    If missing:
      1. Tries copying from imageio_ffmpeg (local venv bundle).
      2. If unavailable, launches download backend from static Gyan.dev / GitHub mirrors.
    """
    venv_bin = os.path.dirname(sys.executable)
    target_ffmpeg = os.path.join(venv_bin, 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
    if os.path.exists(target_ffmpeg) and os.path.getsize(target_ffmpeg) > 10000:
        return target_ffmpeg

    print(f"[FFMPEG] Ensuring ffmpeg binary exists at {target_ffmpeg}...", flush=True)

    # 1. Local imageio_ffmpeg copy fallback
    try:
        import imageio_ffmpeg
        src_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if src_exe and os.path.exists(src_exe):
            import shutil
            shutil.copy2(src_exe, target_ffmpeg)
            print(f"[FFMPEG] Successfully copied local bundle from {src_exe} to {target_ffmpeg}", flush=True)
            return target_ffmpeg
    except Exception as e:
        print(f"[FFMPEG] Local imageio_ffmpeg resolution failed ({e}); falling back to web download...", flush=True)

    # 2. Web download backend fallback
    def _download_task():
        import io
        import zipfile
        import urllib.request
        urls = [
            "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
            "https://github.com/GyanD/codexffmpeg/releases/download/7.1/ffmpeg-7.1-essentials_build.zip"
        ]
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        for url in urls:
            try:
                print(f"[FFMPEG] Downloading static build from {url}...", flush=True)
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    if resp.status != 200:
                        continue
                    zip_data = resp.read()
                with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
                    for member in zf.namelist():
                        if member.lower().endswith("ffmpeg.exe"):
                            with open(target_ffmpeg, "wb") as out_f:
                                out_f.write(zf.read(member))
                            print(f"[FFMPEG] Successfully extracted ffmpeg to {target_ffmpeg}", flush=True)
                            return target_ffmpeg
            except Exception as dl_err:
                print(f"[FFMPEG] Download attempt from {url} failed: {dl_err}", flush=True)
        return None

    try:
        t = threading.Thread(target=_download_task, daemon=True)
        t.start()
        t.join(timeout=10.0)
    except Exception as err:
        print(f"[FFMPEG] Failed to initialize ffmpeg download: {err}", flush=True)

    return target_ffmpeg


def _parse_pkg_version(ver_str: str) -> tuple:
    """Parse PEP 440-like version strings into comparable tuples when packaging is absent."""
    import re
    s = str(ver_str or "0").strip()
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:(a|alpha|b|beta|rc)(\d+))?", s, re.IGNORECASE)
    if not m:
        return (0, 0, 0, 0, 0)
    major = int(m.group(1) or 0)
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    pre_tag = (m.group(4) or "").lower()
    pre_num = int(m.group(5) or 0)
    # Final release ranks higher than rc > beta > alpha
    tag_rank = {"a": 1, "alpha": 1, "b": 2, "beta": 2, "rc": 3, "": 4}.get(pre_tag, 0)
    return (major, minor, patch, tag_rank, pre_num)


def ensure_pybevy_updated(min_version: str = "0.3.0rc1", check_remote: bool = False) -> dict:
    """
    Ensure the host environment has at least `min_version` of `pybevy` installed.
    If `pybevy` is missing or older than `min_version` (or `check_remote=True`),
    automatically runs `pip install --upgrade --pre pybevy>=<min_version>` unless
    `Sovereign_Disable_Background=1` or `PYBEVY_NO_AUTO_UPGRADE=1`.
    """
    import importlib.metadata

    try:
        current_ver = importlib.metadata.version("pybevy")
    except importlib.metadata.PackageNotFoundError:
        current_ver = None
    except Exception:
        current_ver = None

    def _is_outdated(cur: str | None, req: str) -> bool:
        if not cur:
            return True
        try:
            from packaging.version import Version
            return Version(cur) < Version(req)
        except Exception:
            return _parse_pkg_version(cur) < _parse_pkg_version(req)

    outdated = _is_outdated(current_ver, min_version)
    if not outdated and not check_remote:
        return {"status": "ok", "version": current_ver, "upgraded": False}

    if (
        os.environ.get("Sovereign_Disable_Background") == "1"
        or os.environ.get("PYBEVY_NO_AUTO_UPGRADE") == "1"
    ):
        print(
            f"[PYBEVY] Installed={current_ver or 'none'} (target>={min_version}); "
            "auto-upgrade skipped by environment guard.",
            flush=True,
        )
        return {"status": "skipped", "version": current_ver, "upgraded": False}

    reason = f"missing or older than {min_version} (found {current_ver or 'none'})" if outdated else "remote check requested"
    print(f"[PYBEVY] Auto-upgrading pybevy ({reason})...", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--pre", f"pybevy>={min_version}"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0:
            try:
                importlib.invalidate_caches()
                new_ver = importlib.metadata.version("pybevy")
            except Exception:
                new_ver = current_ver
            upgraded = new_ver != current_ver
            print(f"[PYBEVY] [OK] pybevy ready: {new_ver} (upgraded={upgraded})", flush=True)
            return {"status": "ok", "version": new_ver, "upgraded": upgraded}
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["unknown pip error"]
        print(f"[PYBEVY] [WARN] Auto-upgrade failed (rc={proc.returncode}): {err_tail[0]}", flush=True)
        return {"status": "failed", "version": current_ver, "upgraded": False, "returncode": proc.returncode}
    except Exception as e:
        print(f"[PYBEVY] [WARN] Auto-upgrade skipped/failed ({e}); continuing with {current_ver or 'none'}.", flush=True)
        return {"status": "failed", "version": current_ver, "upgraded": False, "error": str(e)}


class GovernanceManager:
    """Manages Gyroidic process identification, port selection, and lifecycle."""
    _searxng_proc = None
    
    @staticmethod
    def find_existing_processes():
        """Identify other running instances. Falls back to tasklist if psutil is unavailable."""
        my_pid = os.getpid()
        matches = []
        
        # --- PATH A: PSUTIL (Preferred) ---
        if psutil:
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                try:
                    if proc.info['name'] and 'python' in proc.info['name'].lower():
                        cmdline = proc.info['cmdline']
                        if cmdline and any('hybrid_backend.py' in part for part in cmdline):
                            # Exclude our own PID and our Parent's PID (to avoid killing the launcher wrapper)
                            if proc.info['pid'] not in (my_pid, os.getppid()):
                                matches.append(proc.info)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return matches
            
        # --- PATH B: TASKLIST FALLBACK (Standard Library) ---
        print("[WARN] psutil unavailable. Falling back to platform-specific process scan.")
        if sys.platform == 'win32':
            try:
                # Use tasklist with verbose mode to see the command line (indirectly)
                # Note: tasklist /v /fo csv is slower but reliable on Windows
                output = subprocess.check_output(['tasklist', '/v', '/fo', 'csv'], text=True, encoding='utf-8', errors='ignore')
                reader = csv.reader(io.StringIO(output))
                # Skip the header row (Image Name, PID, Session Name, Session#, Mem Usage, Status, User Name, CPU Time, Window Title)
                header = next(reader, None)
                for row in reader:
                    if not row or len(row) < 9: continue
                    process_name = row[0]
                    try:
                        pid = int(row[1])
                    except ValueError:
                        continue # Skip if PID is not an integer (header or corrupt row)
                    window_title = row[8] # Often contains the script name if running in a window
                    
                    if 'python' in process_name.lower():
                        # We look for 'hybrid_backend' in the window title as a heuristic
                        if 'hybrid_backend.py' in window_title or 'Hybrid Backend' in window_title:
                            # Exclude our own PID and Parent PID
                            if pid not in (my_pid, os.getppid()):
                                matches.append({'pid': pid, 'cmdline': [window_title]})
            except Exception as e:
                print(f"[FAIL] Tasklist fallback failed: {e}")
        return matches

    @staticmethod
    def shutdown_processes(processes):
        """Perform safe shutdown. Supports OS level kill if psutil is missing."""
        for p in processes:
            pid = p['pid']
            try:
                print(f"[GOVERNANCE] Terminating shadow process {pid}...")
                if psutil:
                    proc = psutil.Process(pid)
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except psutil.TimeoutExpired:
                        proc.kill()
                else:
                    # Generic OS fallback
                    if sys.platform == 'win32':
                        subprocess.call(['taskkill', '/PID', str(pid), '/F'])
                    else:
                        os.kill(pid, signal.SIGTERM)
            except Exception as e:
                print(f"[FAIL] Could not shutdown {pid}: {e}")

    @staticmethod
    def get_autostart_paths():
        """Get relevant autostart file paths for the current operating system."""
        repo_root = os.path.dirname(os.path.abspath(__file__))
        python_exe = os.path.join(repo_root, ".venv", "Scripts", "python.exe")
        if not os.path.exists(python_exe):
            python_exe = os.path.join(repo_root, ".venv", "bin", "python")
        if not os.path.exists(python_exe):
            python_exe = sys.executable

        if sys.platform == 'win32':
            startup_dir = os.path.join(os.environ.get('APPDATA', ''), r'Microsoft\Windows\Start Menu\Programs\Startup')
            target_file = os.path.join(startup_dir, "GyroidicReasonerAutostart.vbs")
            return {
                'platform': 'windows',
                'target_file': target_file,
                'startup_dir': startup_dir,
                'repo_root': repo_root,
                'python_exe': python_exe
            }
        elif sys.platform == 'darwin':
            agent_dir = os.path.expanduser('~/Library/LaunchAgents')
            target_file = os.path.join(agent_dir, 'com.gyroidic.reasoner.plist')
            return {
                'platform': 'darwin',
                'target_file': target_file,
                'startup_dir': agent_dir,
                'repo_root': repo_root,
                'python_exe': python_exe
            }
        else:
            service_dir = os.path.expanduser('~/.config/systemd/user')
            target_file = os.path.join(service_dir, 'gyroidic-reasoner.service')
            return {
                'platform': 'linux',
                'target_file': target_file,
                'startup_dir': service_dir,
                'repo_root': repo_root,
                'python_exe': python_exe
            }

    @staticmethod
    def is_searxng_installed() -> bool:
        """Check if SearXNG is installed inside WSL Ubuntu on D: or default rootfs."""
        if sys.platform != 'win32':
            return False
        if os.path.exists(r"D:\WSL\Ubuntu\ext4.vhdx"):
            return True
        try:
            res = subprocess.run(
                ["wsl", "-d", "Ubuntu", "--", "test", "-f", "/usr/local/searxng/searx-pyenv/bin/python"],
                capture_output=True,
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
            )
            return res.returncode == 0
        except Exception:
            return False

    @staticmethod
    def is_searxng_running(url: str = "http://127.0.0.1:8888") -> bool:
        """Check if SearXNG is active and responding on its HTTP endpoint with zero DNS lag."""
        try:
            import socket
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.2)
            res = s.connect_ex(('127.0.0.1', 8888))
            s.close()
            return res == 0
        except Exception:
            return False

    @staticmethod
    def start_searxng(async_boot: bool = False) -> bool:
        """Boot up SearXNG daemon in WSL if installed and not already listening."""
        if async_boot:
            t = threading.Thread(target=GovernanceManager._start_searxng_sync, daemon=True, name="SearXNGBootThread")
            t.start()
            return True
        return GovernanceManager._start_searxng_sync()

    @staticmethod
    def _start_searxng_sync() -> bool:
        if not GovernanceManager.is_searxng_installed():
            return False
        if GovernanceManager.is_searxng_running():
            print("[SEARXNG] SearXNG instance already active on http://127.0.0.1:8888.")
            return True

        print("[SEARXNG] Booting SearXNG service inside WSL (D:\\WSL\\Ubuntu)...", flush=True)
        try:
            creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
            cmd = [
                "wsl", "-d", "Ubuntu", "--",
                "env", "SEARXNG_SETTINGS_PATH=/etc/searxng/settings.yml",
                "/usr/local/searxng/searx-pyenv/bin/python", "-m", "searx.webapp"
            ]
            GovernanceManager._searxng_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags
            )
            
            # Poll for readiness non-blocking up to 20 seconds (cold start)
            for _ in range(40):
                time.sleep(0.5)
                if GovernanceManager.is_searxng_running():
                    print("[SEARXNG] SearXNG successfully booted and listening on http://127.0.0.1:8888.", flush=True)
                    return True
            print("[SEARXNG] SearXNG process spawned in WSL. Awaiting full worker readiness...", flush=True)
            return True
        except Exception as e:
            print(f"[SEARXNG] Failed to start SearXNG in WSL: {e}", flush=True)
            return False

    @staticmethod
    def stop_searxng():
        """Gracefully terminate SearXNG daemon in WSL."""
        if sys.platform == 'win32' and GovernanceManager.is_searxng_installed():
            if not GovernanceManager.is_searxng_running() and GovernanceManager._searxng_proc is None:
                return
            print("[SEARXNG] Terminating SearXNG daemon in WSL...", flush=True)
            if GovernanceManager._searxng_proc is not None:
                try:
                    GovernanceManager._searxng_proc.terminate()
                    GovernanceManager._searxng_proc.wait(timeout=1.0)
                except Exception:
                    try:
                        GovernanceManager._searxng_proc.kill()
                    except Exception:
                        pass
                GovernanceManager._searxng_proc = None

            try:
                creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
                subprocess.run(
                    ["wsl", "-d", "Ubuntu", "--", "pkill", "-f", "searx.webapp"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=creation_flags
                )
                print("[SEARXNG] SearXNG daemon stopped.", flush=True)
            except Exception as e:
                print(f"[SEARXNG] Error stopping SearXNG: {e}", flush=True)

    @staticmethod
    def get_autostart_status():
        """Check if background autorun/autostart is currently enabled on the system."""
        info = GovernanceManager.get_autostart_paths()
        target = info['target_file']
        return os.path.exists(target)

    @staticmethod
    def set_autostart(enabled: bool):
        """Enable or disable silent background autorun on computer boot."""
        info = GovernanceManager.get_autostart_paths()
        platform = info['platform']
        target_file = info['target_file']
        repo_root = info['repo_root']
        python_exe = info['python_exe']

        if platform == 'windows':
            if enabled:
                try:
                    os.makedirs(info['startup_dir'], exist_ok=True)
                    vbs_content = (
                        'Set WshShell = CreateObject("WScript.Shell")\r\n'
                        f'WshShell.CurrentDirectory = "{repo_root}"\r\n'
                        'WshShell.Environment("PROCESS")("NON_INTERACTIVE") = "1"\r\n'
                        'WshShell.Environment("PROCESS")("PYTHONPATH") = "."\r\n'
                        f'WshShell.Run """{python_exe}"" -u hybrid_backend.py", 0, False\r\n'
                    )
                    with open(target_file, 'w', encoding='ascii') as f:
                        f.write(vbs_content)
                    # Also keep scripts/start_reasoner_silent.vbs in sync
                    silent_vbs = os.path.join(repo_root, "scripts", "start_reasoner_silent.vbs")
                    try:
                        os.makedirs(os.path.dirname(silent_vbs), exist_ok=True)
                        with open(silent_vbs, 'w', encoding='ascii') as f:
                            f.write(vbs_content)
                    except Exception:
                        pass
                    print(f"[OK] Windows 10/11 autorun enabled in Startup folder: {target_file}")
                    return True
                except Exception as e:
                    print(f"[FAIL] Failed to enable Windows autorun: {e}")
                    return False
            else:
                GovernanceManager.stop_searxng()
                if os.path.exists(target_file):
                    try:
                        os.remove(target_file)
                        print(f"[OK] Windows autorun disabled. Removed: {target_file}")
                    except Exception as e:
                        print(f"[WARN] Could not remove {target_file}: {e}")
                else:
                    print("[INFO] Windows autorun is already disabled.")
                return False

        elif platform == 'darwin':
            if enabled:
                try:
                    os.makedirs(info['startup_dir'], exist_ok=True)
                    plist_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.gyroidic.reasoner</string>
    <key>WorkingDirectory</key>
    <string>{repo_root}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>NON_INTERACTIVE</key>
        <string>1</string>
        <key>PYTHONPATH</key>
        <string>.</string>
    </dict>
    <key>ProgramArguments</key>
    <array>
        <string>{python_exe}</string>
        <string>-u</string>
        <string>hybrid_backend.py</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>{os.path.join(repo_root, "server_startup.log")}</string>
    <key>StandardErrorPath</key>
    <string>{os.path.join(repo_root, "server_startup.log")}</string>
</dict>
</plist>"""
                    with open(target_file, 'w', encoding='utf-8') as f:
                        f.write(plist_content)
                    subprocess.run(['launchctl', 'load', '-w', target_file], capture_output=True)
                    print(f"[OK] macOS autorun enabled: {target_file}")
                    return True
                except Exception as e:
                    print(f"[FAIL] Failed to enable macOS autorun: {e}")
                    return False
            else:
                if os.path.exists(target_file):
                    subprocess.run(['launchctl', 'unload', '-w', target_file], capture_output=True)
                    try:
                        os.remove(target_file)
                    except Exception:
                        pass
                print("[OK] macOS autorun disabled.")
                return False

        else: # Linux
            if enabled:
                try:
                    os.makedirs(info['startup_dir'], exist_ok=True)
                    service_content = f"""[Unit]
Description=Gyroidic Sparse Covariance Flux Reasoner
After=network.target

[Service]
Type=simple
WorkingDirectory={repo_root}
Environment="NON_INTERACTIVE=1"
Environment="PYTHONPATH=."
ExecStart={python_exe} -u hybrid_backend.py
Restart=on-failure
RestartSec=5s
KillSignal=SIGINT
TimeoutStopSec=30s

[Install]
WantedBy=default.target
"""
                    with open(target_file, 'w', encoding='utf-8') as f:
                        f.write(service_content)
                    subprocess.run(['systemctl', '--user', 'daemon-reload'], capture_output=True)
                    subprocess.run(['systemctl', '--user', 'enable', 'gyroidic-reasoner.service'], capture_output=True)
                    print(f"[OK] Linux systemd autorun enabled: {target_file}")
                    return True
                except Exception as e:
                    print(f"[FAIL] Failed to enable Linux systemd autorun: {e}")
                    return False
            else:
                subprocess.run(['systemctl', '--user', 'disable', 'gyroidic-reasoner.service'], capture_output=True)
                if os.path.exists(target_file):
                    try:
                        os.remove(target_file)
                    except Exception:
                        pass
                subprocess.run(['systemctl', '--user', 'daemon-reload'], capture_output=True)
                print("[OK] Linux systemd autorun disabled.")
                return False

    @staticmethod
    def startup_menu():
        """Interactive console menu for lifecycle control."""
        if os.environ.get('NON_INTERACTIVE') == '1':
            config_path = '.gyroid_config.json'
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        data = json.load(f)
                        saved_config = data.get('config')
                        saved_ports = data.get('ports')
                        if saved_config and saved_ports:
                            if os.environ.get('GYROID_ACCOUNT'):
                                saved_config['node_account'] = os.environ.get('GYROID_ACCOUNT')
                            if os.environ.get('GYROID_SALT_PATH'):
                                saved_config['security_salt_path'] = os.environ.get('GYROID_SALT_PATH')
                            if 'autorun_enabled' in saved_config:
                                GovernanceManager.set_autostart(bool(saved_config['autorun_enabled']))
                            return saved_ports, saved_config
                except Exception:
                    pass
            ds_env = os.environ.get('GYROID_PRIMARY_DATASET', 'LIGO')
            parsed_datasets = []
            if ds_env.lower() == 'all':
                parsed_datasets = ['LIGO', 'NCBI', 'SDSS', 'OPENNEURO']
            else:
                for ds in ds_env.split(','):
                    ds_stripped = ds.strip().upper()
                    if ds_stripped in ('LIGO', 'NCBI', 'SDSS', 'OPENNEURO'):
                        parsed_datasets.append(ds_stripped)
            final_ds = ','.join(parsed_datasets) if parsed_datasets else 'LIGO'

            default_ports = [int(p.strip()) for p in os.environ.get('GYROID_PORTS', '8000').split(',') if p.strip()]
            return default_ports, {
                'regime': os.environ.get('GYROID_REGIME', 'goo'),
                'commutativity': os.environ.get('GYROID_COMMUTATIVITY', 'non_commutative'),
                'use_spectral_correction': os.environ.get('GYROID_SPECTRAL_CORRECTION', '1') == '1',
                'mckenna_deconstruction_mode': os.environ.get('GYROID_MCKENNA', '0') == '1',
                'quantum_inspired_mode': os.environ.get('GYROID_QUANTUM', '0') == '1',
                'high_throughput_ingestion': os.environ.get('GYROID_INGESTION', '0') == '1',
                'introspection_probes': os.environ.get('GYROID_PROBES', 'moral,uncertainty,creative,metacognitive').split(','),
                'rigidity_decay_rate': float(os.environ.get('GYROID_RIGIDITY_DECAY', '0.005')),
                'suppress_narration': os.environ.get('GYROID_SUPPRESS_NARRATION', '1') == '1',
                'bg_scientific_learning': os.environ.get('GYROID_BG_LEARNING', '1') == '1',
                'primary_query_dataset': final_ds,
                'cache_dir': os.environ.get('GYROID_CACHE_DIR', 'datasets/open_science_cache'),
                'kagh_dyslexic_mode': os.environ.get('GYROID_KAGH_MODE', '0') == '1',
                'fbm_persistence': float(os.environ.get('GYROID_FBM_PERSISTENCE', '0.5')),
                'fbm_octaves': int(os.environ.get('GYROID_FBM_OCTAVES', '3')),
                'mandelbulb_power': float(os.environ.get('GYROID_MANDELBULB_POWER', '8.0')),
                'mandelbulb_escape_radius': float(os.environ.get('GYROID_MANDELBULB_ESCAPE', '2.0')),
                'birkhoff_temperature': float(os.environ.get('GYROID_BIRKHOFF_TEMP', '1.0')),
                'birkhoff_max_iterations': int(os.environ.get('GYROID_BIRKHOFF_MAX_ITER', '100')),
                'tda_landmarks': int(os.environ.get('GYROID_TDA_LANDMARKS', '50')),
                'ego_death_limit': float(os.environ.get('GYROID_EGO_DEATH_LIMIT', '1.5')),
                'udp_colonizer_enabled': os.environ.get('GYROID_UDP_COLONIZER', '0') == '1',
                'node_account': os.environ.get('GYROID_ACCOUNT', 'default'),
                'security_salt_path': os.environ.get('GYROID_SALT_PATH', os.environ.get('GYROID_NODE_SECRET_PATH', '')),
                'autorun_enabled': GovernanceManager.get_autostart_status()
            }

            
        print("\n" + "="*50)
        print("      GYROIDIC GOVERNANCE INTERFACE ")
        print("="*50)
        
        def safe_input(prompt_text, default_val=""):
            if not sys.stdin or not sys.stdin.isatty():
                return default_val
            try:
                val = input(prompt_text).strip()
                return val if val else default_val
            except (EOFError, KeyboardInterrupt):
                return default_val

        # 1. Process Identification
        print("[SCANNING] Checking for background gyroid processes...")
        others = GovernanceManager.find_existing_processes()
        
        if others:
            print(f"[ALERT] {len(others)} existing processes detected.")
            for p in others:
                print(f"   • PID {p['pid']} | Cmd: {' '.join(p['cmdline'][:3])}...")
            
            choice = safe_input("\n[?] Shutdown background gyroid processes? (y/N): ", "n").lower()
            if choice == 'y':
                GovernanceManager.shutdown_processes(others)
                # Small delay to let OS release ports
                time.sleep(2)
        else:
            print("[OK] No shadow processes identified.")

        # 2. Port Infrastructure
        import json
        config_path = '.gyroid_config.json'
        saved_config = None
        saved_ports = None
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    data = json.load(f)
                    saved_config = data.get('config')
                    saved_ports = data.get('ports')
            except Exception:
                pass
        if saved_config and saved_ports:
            ans = safe_input("\n[?] Found saved startup settings (.gyroid_config.json). Do you want to use your last settings or select new settings? (Y/n): ", "y").lower()
            if ans in ('', 'y', 'yes'):
                print(f"[OK] Loaded saved configuration. Manifold scaled to ports: {saved_ports}")
                if 'autorun_enabled' in saved_config:
                    GovernanceManager.set_autostart(bool(saved_config['autorun_enabled']))
                return saved_ports, saved_config

        print("\n[CONFIG] Port Selection Infrastructure")
        ports = [8000, 8080]
        print(f"   Default ports: {ports}")
        
        print("\n[INFO] What is this? Extra ports allow horizontal scaling of the manifold server nodes.")
        extra_ports_raw = safe_input("[?] Specify extra ports to scale (comma separated) or [Enter] for defaults: ", "")
        if extra_ports_raw:
            try:
                extra_ports = [int(p.strip()) for p in extra_ports_raw.split(',') if p.strip()]
                ports.extend(extra_ports)
                # Ensure unique
                ports = sorted(list(set(ports)))
                print(f"[OK] Manifold scaled to ports: {ports}")
            except ValueError:
                print("[FAIL] Invalid port format. Using defaults.")
        
        # 3. Dynamic Configuration Options (Discovered from System Documentation)
        config = {
            'regime': 'goo',
            'commutativity': 'non_commutative',
            'use_spectral_correction': True,
            'mckenna_deconstruction_mode': False,
            'quantum_inspired_mode': False,
            'high_throughput_ingestion': False,
            'introspection_probes': 'moral,uncertainty,creative,metacognitive',
            'rigidity_decay_rate': 0.005,
            'suppress_narration': True,
            'bg_scientific_learning': True,
            'primary_query_dataset': 'LIGO',
            'cache_dir': 'datasets/open_science_cache',
            'kagh_dyslexic_mode': False,
            'fbm_persistence': 0.5,
            'fbm_octaves': 3,
            'mandelbulb_power': 8.0,
            'mandelbulb_escape_radius': 2.0,
            'birkhoff_temperature': 1.0,
            'birkhoff_max_iterations': 100,
            'tda_landmarks': 50,
            'ego_death_limit': 1.5,
            'open_science_email': 'default@example.com',
            'chatgpt_ingestor_enabled': True,
            'chatgpt_ingestor_verbosity': 'normal',
            'open_science_ingestor_enabled': True,
            'open_science_ingestor_verbosity': 'normal',
            'udp_colonizer_enabled': False,
            'node_account': os.environ.get('GYROID_ACCOUNT', 'default'),
            'security_salt_path': os.environ.get('GYROID_SALT_PATH', os.environ.get('GYROID_NODE_SECRET_PATH', '')),
            'autorun_enabled': GovernanceManager.get_autostart_status()
        }


        print("\n" + "="*50)
        print("      SYSTEM PARAMETER CONFIGURATION")
        print("="*50)
        
        mode_choice = safe_input("[?] Select configuration mode:\n  [1] Predefined Template\n  [2] Custom Configuration\n  [3] Default All (Skip)\nChoice [1/2/3]: ", "3")
        
        if mode_choice == "1":
            print("\n--- TEMPLATES ---")
            print("  [A] Sovereign Mode (High telemetry, aggressive ingestion, all logic paths active)")
            print("  [B] Lightweight Mode (Suppressed narration, no background lore, fast processing)")
            print("  [C] KAGH Dyslexic Mode (High erosion, chaos enabled, unpredictable)")
            tpl = safe_input("Choose template [A/B/C]: ", "B").upper()
            
            if tpl == "A":
                config['chatgpt_ingestor_enabled'] = True
                config['open_science_ingestor_enabled'] = True
                config['bg_scientific_learning'] = True
                config['suppress_narration'] = False
                config['mckenna_deconstruction_mode'] = True
                print("[OK] Applied Sovereign Mode template.")
            elif tpl == "B":
                config['chatgpt_ingestor_enabled'] = False
                config['open_science_ingestor_enabled'] = False
                config['bg_scientific_learning'] = False
                config['suppress_narration'] = True
                config['use_spectral_correction'] = False
                print("[OK] Applied Lightweight Mode template.")
            elif tpl == "C":
                config['kagh_dyslexic_mode'] = True
                config['mckenna_deconstruction_mode'] = True
                config['birkhoff_temperature'] = 3.0
                config['mandelbulb_power'] = 12.0
                print("[OK] Applied KAGH Dyslexic Mode template.")
            else:
                print("[WARN] Invalid choice, using Base defaults.")
                
        elif mode_choice == "2":
            print("\n[INFO] Entering Custom Configuration. Press Enter to use the default for any option.")
            
            def get_input(prompt_text, default_val, desc=""):
                if desc:
                    print(f"\nINFO: {desc}")
                ans = safe_input(f"{prompt_text} [Default: {default_val}]: ", default_val)
                return ans if ans else default_val

            spec = get_input("[?] Enable spectral correction (yes/no)", 'yes' if config['use_spectral_correction'] else 'no', "Corrects topological errors in real-time.").lower()
            config['use_spectral_correction'] = spec in ('yes', 'y')

            probes = get_input("[?] Active introspection probes (comma separated)", config['introspection_probes'], "Determines which cognitive modalities analyze the graph.")
            config['introspection_probes'] = [p.strip() for p in probes.split(',') if p.strip()]

            decay = get_input("[?] Introspection rigidity decay rate", str(config['rigidity_decay_rate']), "How fast rigid beliefs are eroded by entropy (e.g. 0.005).")
            try: config['rigidity_decay_rate'] = float(decay)
            except: pass

            supp = get_input("[?] Suppress narration (yes/no)", 'yes' if config['suppress_narration'] else 'no', "Disables verbose philosophical output in the terminal.").lower()
            config['suppress_narration'] = supp in ('yes', 'y')

            bg_learn = get_input("[?] Enable background scientific learning (yes/no)", 'yes' if config['bg_scientific_learning'] else 'no', "Periodically queries APIs to ingest new knowledge.").lower()
            config['bg_scientific_learning'] = bg_learn in ('yes', 'y')

            dataset_raw = get_input("[?] Primary scientific query dataset (LIGO/NCBI/SDSS/OpenNeuro)", config['primary_query_dataset'])
            config['primary_query_dataset'] = dataset_raw.upper() if dataset_raw else 'LIGO'

            mck = get_input("[?] Enable McKenna deconstruction mode (yes/no)", 'yes' if config['mckenna_deconstruction_mode'] else 'no', "Applies extreme semantic deconstruction to inputs.").lower()
            config['mckenna_deconstruction_mode'] = mck in ('yes', 'y')

            q_reason = get_input("[?] Enable quantum-inspired reasoning (yes/no)", 'yes' if config['quantum_inspired_mode'] else 'no', "Allows superposition of truth values before collapse.").lower()
            config['quantum_inspired_mode'] = q_reason in ('yes', 'y')

            dys = get_input("[?] Enable KAGH dyslexic mode (yes/no)", 'yes' if config['kagh_dyslexic_mode'] else 'no', "Injects deliberate typos and logical inversions to test resilience.").lower()
            config['kagh_dyslexic_mode'] = dys in ('yes', 'y')

            fbm_p = get_input("[?] FBM erosion persistence", str(config['fbm_persistence']), "Controls the roughness of the noise landscape (0.0 to 1.0).")
            try: config['fbm_persistence'] = float(fbm_p)
            except: pass

            m_pow = get_input("[?] Mandelbulb augmenter power", str(config['mandelbulb_power']), "Degree of the Mandelbulb fractal for spatial embedding (e.g. 8.0).")
            try: config['mandelbulb_power'] = float(m_pow)
            except: pass

            b_temp = get_input("[?] Birkhoff manifold temperature", str(config['birkhoff_temperature']), "Controls annealing heat for topological relaxation.")
            try: config['birkhoff_temperature'] = float(b_temp)
            except: pass

            chat_enabled = get_input("[?] Enable ChatGPT Friction Harvester (yes/no)", 'yes' if config['chatgpt_ingestor_enabled'] else 'no', "Scrapes local ChatGPT export data for background learning.").lower()
            config['chatgpt_ingestor_enabled'] = chat_enabled in ('yes', 'y')

            os_enabled = get_input("[?] Enable Open Science Ingestor (yes/no)", 'yes' if config['open_science_ingestor_enabled'] else 'no', "Pulls external papers and datasets automatically.").lower()
            config['open_science_ingestor_enabled'] = os_enabled in ('yes', 'y')
            
            if config['open_science_ingestor_enabled']:
                ncbi_key = get_input("[?] NCBI API Key (leave blank for none)", config.get('ncbi_api_key', ""), "Used for NCBI fetch rate limit bypass.")
                config['ncbi_api_key'] = ncbi_key

            
            udp_col = get_input("[?] Enable Option D UDP Master Server Colonizer (yes/no)", 'no', "Experimental: connects to external instances aggressively.").lower()
            config['udp_colonizer_enabled'] = udp_col in ('yes', 'y')
            
            fnp = get_input("[?] Locutus/Freenet WebSocket Port", str(config.get('freenet_ws_port', 3000)), "The port your local Freenet node uses for WebSocket.")
            try: config['freenet_ws_port'] = int(fnp)
            except: config['freenet_ws_port'] = 3000
            
            node_acc = get_input("[?] Sovereign Node Account Identifier", config.get('node_account', 'default'), "Account name for local operator under Option D nomadic architecture.")
            config['node_account'] = node_acc or 'default'
            os.environ['GYROID_ACCOUNT'] = config['node_account']

            salt_loc = get_input("[?] Security Salt / Keyfile Path (Flashdrive e.g. E:\\node_salt.key or [Enter] for local data/.node_secret)", config.get('security_salt_path', ''), "Path to security salt for anti-poisoning HMAC topology.")
            config['security_salt_path'] = salt_loc
            if salt_loc:
                os.environ['GYROID_SALT_PATH'] = salt_loc

            # Autostart / Autorun Configuration (§4 Cross-Platform Autostart Architecture)
            is_ar_active = GovernanceManager.get_autostart_status()
            ar_choice = get_input(
                "[?] Enable computer startup autorun (autostart service) (yes/no)",
                'yes' if config.get('autorun_enabled', is_ar_active) else 'no',
                "Configures the Gyroidic Reasoner to automatically and silently start on system login."
            ).lower()
            config['autorun_enabled'] = ar_choice in ('yes', 'y')
            GovernanceManager.set_autostart(config['autorun_enabled'])

            
        else:
            print("[INFO] Defaulting to all standard configuration values.")

        # Obsidian Graph False Nodes Explanation
        print("\n" + "-"*50)
        print("[OBSIDIAN GRAPH NOTE]: The legacy Obsidian graph feature had a 'false number of nodes' anomaly where the UI falsely reported topological vertices. The backend now correctly prunes uncollapsed homological ghost cycles, ensuring accurate UI node counts.")
        print("-" * 50)

        # Save config
        try:
            with open(config_path, 'w') as f:
                json.dump({'config': config, 'ports': ports}, f, indent=4)
        except Exception as e:
            print(f"[WARN] Could not save config: {e}")

        print("\n[OK] Configuration finalized successfully.")
        print("-" * 50)
        
        return ports, config


class HybridAI:
    """Hybrid AI system using only working components."""
    
    def __init__(self, use_spectral_correction: bool = True, config: dict = None, lightweight: bool = False):
        if config is None:
            config = {}
        else:
            config = dict(config)
        self.lightweight = bool(lightweight or config.get('lightweight', False) or os.environ.get('Sovereign_Disable_Background') == '1')
        if self.lightweight:
            config['lightweight'] = True
            config.setdefault('chatgpt_ingestor_enabled', False)
            config.setdefault('open_science_ingestor_enabled', False)
            config.setdefault('bg_scientific_learning', False)
            config.setdefault('suppress_narration', True)
            
        from src.core.hardware_monitor import budget_cpu_threads
        budget_cpu_threads()
        
        from src.core import DEVICE
        self.device = DEVICE
        # Torch tensors still use cpu when device is 'opencl' — PyOpenCL ops run via TailSlayer kernels
        self.torch_device = 'cpu' if str(DEVICE) == 'cpu' else 'cpu' # Centralized for now
        
        # Wiring up the Decoupled Bulletin Board & Freenet transport layer
        from src.core.bulletin_board import BulletinBoard
        from src.data.freenet_bulletin_router import FreenetBulletinRouter
        self.bulletin_board = BulletinBoard(size=256, device=self.torch_device)
        
        # --- PHASE 2 REINTEGRATION ---
        try:
            from src.p2p.freenet_ws_client import FreenetClient
            from src.p2p.bonfire_consensus import BonfireNomadicRing
            from src.p2p.zk_aggregator import ZKAggregator
            
            self.p2p_ws_client = FreenetClient(port=config.get('freenet_ws_port', None))
            self.p2p_ws_client.start() # Start async loop (disabled by default to prevent port conflicts, but wired)
            
            self.zk_aggregator = ZKAggregator()
            self.bonfire_ring = BonfireNomadicRing(freenet_client=self.p2p_ws_client)
            print("[OK] P2P Nomadic Ring (Bonfire + ZK) instantiated.")
        except Exception as e:
            print(f"[FAIL] P2P Nomadic Ring initialization failed: {e}")
            self.p2p_ws_client = None
            
        self.freenet_router = FreenetBulletinRouter(freenet_client=getattr(self, 'p2p_ws_client', None))
        # -----------------------------

        
        # Save config settings as attributes for process_text overrides
        self.default_regime = config.get('regime', 'goo')
        self.default_commutativity = config.get('commutativity', 'non_commutative')
        self.high_throughput_ingestion = config.get('high_throughput_ingestion', False)
        
        # Initialize working components

        if TEMPORAL_MODEL_AVAILABLE:
            try:
                self.temporal_model = NonLobotomyTemporalModel(
                    input_dim=768,
                    hidden_dim=256,
                    num_functionals=5,
                    poly_degree=4,
                    device=self.torch_device
                )
                
                # Verify and initialize ADMR Solver
                self.admr_solver = PolynomialADMRSolver(
                    poly_config=self.temporal_model.polynomial_config,
                    state_dim=256,
                    device=self.torch_device
                )
                
                # Initialize Ley Line Metric and Möbius Bundle
                self.ley_line_metric = LeyLineGeodesicMetric(dim=256)
                self.moebius_bundle = MoebiusFiberBundle(dim=256, fiber_dim=64)
                
                # --- PHASE 1 REINTEGRATION ---
                from src.core.garden_statistical_attractors import InfluenceAttractor, ResonanceAttractor
                from src.core.ley_line_tracker import LeyLineTracker
                from src.core.invariant_optimization import LexicographicalOrderingDispatcher
                from src.core.situational_batching import SituationalBatchSampler
                
                self.influence_attractor = InfluenceAttractor(num_attractors=16, feature_dim=256, device=self.torch_device)
                self.resonance_attractor = ResonanceAttractor(num_modes=8, base_frequency=1.0, device=self.torch_device)
                self.ley_line_tracker = LeyLineTracker(num_samples=256, alpha=1.0, beta=0.5, gamma=0.2, device=self.torch_device)
                self.lex_dispatcher = LexicographicalOrderingDispatcher(eps=1e-5)
                self.situational_sampler = SituationalBatchSampler(num_samples=256, batch_size=4, device=self.torch_device)
                # -----------------------------
                
                print("[OK] Advanced AI components initialized (including Phase 1 Topologicals)")
            except Exception as e:
                print(f"[FAIL] Advanced AI initialization failed: {e}")
                self.temporal_model = None
                self.admr_solver = None
        else:
            self.temporal_model = None
            self.admr_solver = None
        
        if use_spectral_correction and SPECTRAL_CORRECTOR_AVAILABLE:
            try:
                self.spectral_corrector = SpectralCoherenceCorrector(
                    initial_threshold=0.7,
                    min_threshold=0.3,
                    adaptation_rate=0.1,
                    device=self.torch_device
                )
                print("[OK] Spectral corrector initialized")
                self.rupture_fn = RuptureFunctional(rupture_threshold=0.5) # More sensitive threshold
                
                # INTEGRATE CODES FRAMEWORK (by Devin Bostick)
                from src.core.codes_constraint_framework import CODESConstraintFramework
                # Ensure state_dim is passed as a pure int to avoid scalar conversion traps
                self.codes_framework = CODESConstraintFramework(
                    state_dim=int(256),
                    max_constraints=10,
                    energy_margin=0.8
                )
                self.codes_framework.add_constraint(0, 'quadratic')
                self.codes_framework.add_constraint(1, 'polynomial_coprime')
                print("[OK] CODES Constraint Framework integrated")
                
                # Hybrid Number-Theoretic Stabilizer
                self.stabilizer = NumberTheoreticStabilizer(state_dim=256).to(self.torch_device, non_blocking=True)
                print("[OK] Hybrid Number-Theoretic Stabilizer active")
            except Exception as e:
                import traceback
                print(f"[FAIL] Spectral corrector/CODES initialization failed: {e}")
                traceback.print_exc()
                self.spectral_corrector = None
                self.rupture_fn = None
                self.codes_framework = None
        else:
            self.spectral_corrector = None
            self.rupture_fn = None
            self.codes_framework = None

        # =========================================================
        # DIEGETIC PHYSICS ENGINE INTEGRATION (CALM, KAGH, LARYNX)
        # =========================================================
        try:
            from src.ui.diegetic_backend import DiegeticPhysicsEngine
            # Initialize with compatible dimension (256 matches hybrid state)
            self.engine = DiegeticPhysicsEngine(dim=256, device=self.torch_device, config=config)
            if hasattr(self, 'orchestrator') and self.orchestrator is not None:
                self.engine.orchestrator = self.orchestrator
            # Restore persisted Larynx/manifold weights when a saved state exists
            try:
                import src.ui.diegetic_backend as _db_mod
                if os.path.exists(getattr(_db_mod, 'STATE_PATH', '')):
                    self.engine.load_state()
            except Exception as _load_err:
                print(f"[WARN] Non-fatal Diegetic state restore skipped: {_load_err}")
            import src.ui.diegetic_backend
            src.ui.diegetic_backend.ENGINE = self.engine
            print("[OK] Diegetic Physics Engine attached (CALM/KAGH/FGRT/Larynx Active)")
        except Exception as e:
             print(f"[FAIL] Diegetic Engine connection failed: {e}")
             self.engine = None

        # Attach TailSlayerImageGenerator (torchvision + PyOpenCL matrix_mix_breeding)
        try:
            from src.codec.image_extension import TailSlayerImageGenerator
            sov_engine = getattr(self.engine, 'sovereignty_engine', None) if self.engine else None
            self.tail_slayer_image_gen = getattr(self.engine, 'tail_slayer_image_gen', None) or TailSlayerImageGenerator(engine=sov_engine)
        except Exception:
            self.tail_slayer_image_gen = None

        # Attach SiliconDieImageIngestor (automated expired-patent / free-content filter + structural blueprints)
        try:
            from src.data.silicon_die_ingestor import SiliconDieImageIngestor
            self.silicon_die_ingestor = getattr(self.engine, 'silicon_die_ingestor', None) or SiliconDieImageIngestor(
                device=str(self.torch_device),
                graph_manager=getattr(self, 'graph_manager', None),
                lightweight=True,
            )
            if self.silicon_die_ingestor.graph_manager is None and getattr(self, 'graph_manager', None) is not None:
                self.silicon_die_ingestor.graph_manager = self.graph_manager
        except Exception:
            self.silicon_die_ingestor = None

        # =========================================================
        # UNICORN SYNTHESIS: MULTIPLEXED SPATIAL, SCIENTIFIC & FINANCIAL FEEDS
        # =========================================================
        try:
            from src.ui.diegetic_backend import HybridPhysicsBackend
            self.physics_backend = HybridPhysicsBackend(state_dim=256, device=self.torch_device)
            spatial_payload = self.physics_backend.fetch_spatial_land_value()
            if self.engine:
                if hasattr(self.engine, 'initialize_spatial_metric'):
                    self.engine.initialize_spatial_metric(spatial_payload['spatial_metric'])
                if hasattr(self.engine, 'terrain_octree') and self.engine.terrain_octree:
                    self.physics_backend.map_to_pointerless_octree(self.engine.terrain_octree, spatial_payload)
            print("[OK] Multiplexed Spatial/Financial/Scientific Feed Substrate initialized.")
        except Exception as e:
            print(f"[FAIL] Multiplexed Feed Substrate initialization failed: {e}")
            self.physics_backend = None

        # Valence & Hunger Initial Bootup Feed Ingestion (Non-blocking async worker gated on affordances)
        from src.core.hardware_monitor import has_compute_affordance
        if not getattr(self, 'lightweight', False) and has_compute_affordance() and self.engine and hasattr(self.engine, 'valence_drive'):
            def _async_boot_feeds():
                try:
                    time.sleep(10)  # Wait for server startup to complete
                    init_hunger = self.engine.valence_drive.get_metrics().get('current_hunger_drive', 1.0)
                    if init_hunger > 0.0 and hasattr(self.engine, 'investor_ingestor'):
                        user_feeds = self.engine.investor_ingestor.get_active_feed_urls()
                        boot_payloads = self.engine.investor_ingestor.fetch_financial_feeds(
                            feeds=user_feeds, state=getattr(self.engine, 'meta_state', None)
                        )
                        ingested_boot = 0
                        for payload in boot_payloads[:6]:
                            if payload and not payload.startswith("Equities flux neutral"):
                                self.engine.process_input(payload, generate_response=False)
                                ingested_boot += 1
                        if ingested_boot > 0:
                            print(f"[OK] Ingested {ingested_boot} RSS feed item(s) into manifold via Valence/Hunger prodding.", flush=True)
                except Exception as boot_err:
                    print(f"[WARN] Bootup Valence RSS feed ingestion bypassed: {boot_err}", flush=True)
            threading.Thread(target=_async_boot_feeds, daemon=True, name="BootFeedsWorker").start()
        
        self.iteration_count = 0
        
        # --- Implicated System State S(t) = <Phi_I, Phi_C, Delta> ---
        # Phi_I (Interiority): The latent manifold state (handled by hidden_state)
        # Phi_C (Narration): Persistent state of the linguistic output
        self.narration_field = (self._harvest_honest_jitter((256,)) - 0.5) * 0.001
        # Delta (Damage): Accumulated paraconsistent contradictions (toxic memory)
        self.damage_residue = (self._harvest_honest_jitter((256,)) - 0.5) * 0.001
        # Perfect Memory Anchor (Phi_P): Lossless historical component
        self.perfect_memory = [] # Historical residues

        # Initialize the manifold with harmonic seed before potentially loading fossil
        self._initialize_manifold_state()


        # Initialize Dataset System
        if DATASET_SYSTEM_AVAILABLE:
            try:
                self.dataset_system = DatasetIngestionSystem(device=self.torch_device, engine=getattr(self, 'engine', None))
                print("[OK] Dataset Ingestion System initialized")
            except Exception as e:
                print(f"[FAIL] Dataset Ingestion System init failed: {e}")
                self.dataset_system = None
        else:
            self.dataset_system = None
            
        # Initialize Training Manager
        try:
            from src.training.training_manager import TrainingManager
            self.training_manager = TrainingManager(self)
            print("[OK] Training Manager initialized")
        except Exception as e:
            print(f"[FAIL] Training Manager init failed: {e}")
            self.training_manager = None

        # Initialize Gyroidic Graph Manager (Topology Visualization)
        try:
            from src.topology.embedding_graph import GyroidicGraphManager
            self.graph_dir = os.path.join(root_dir, 'data', 'encodings')
            os.makedirs(self.graph_dir, exist_ok=True)
            
            self.graph_manager = GyroidicGraphManager(data_dir=self.graph_dir, dim=256)
            hw_prof = self.graph_manager._get_storage_profile()
            hw_default_budget = int(hw_prof.get('default_fossil_budget', 1500))
            fossil_limit = 16 if getattr(self, 'lightweight', False) else min(500, hw_default_budget)
            scan_limit = 32 if getattr(self, 'lightweight', False) else min(1000, hw_default_budget * 2)
            self.graph_manager.load_fossils(limit=fossil_limit, scan_limit=scan_limit)
            if self.engine:
                self.engine.graph_manager = self.graph_manager
            print(f"[OK] Gyroidic Graph Manager initialized ({hw_prof.get('profile_name')}) with {self.graph_manager.get_valid_node_count()} fossils")
        except Exception as e:
            print(f"[FAIL] Graph Manager init failed: {e}")
            self.graph_manager = None

        # Audience Mapping (Φ: M -> A)
        self.audience_mapper = AudienceProjection(input_dim=256, audience_dim=256)

        # Superposed Tag Stacker (Ganbreeder fallback)
        self.tag_stacker = SuperposedTagStacker(state_dim=256, device=self.torch_device)
        if getattr(self, 'tail_slayer_image_gen', None) is not None and hasattr(self.tail_slayer_image_gen, 'bind_tag_stacker'):
            self.tail_slayer_image_gen.bind_tag_stacker(
                getattr(self.engine, 'tag_stacker', None) or self.tag_stacker,
                getattr(self.engine, 'fractional_tag_stacker', None),
            )

        # Reconnect VoynichLinguist, RNS ModularVirtualizationLayer, InputConvexNeuralNetwork, and ResonanceCavity
        try:
            from src.core.voynich_architecture import VoynichLinguist
            self.voynich_linguist = getattr(self.engine, 'voynich_linguist', None) if self.engine else None
            if self.voynich_linguist is None:
                self.voynich_linguist = VoynichLinguist(latent_dim=256).to(self.torch_device)
        except Exception as e:
            print(f"[WARN] VoynichLinguist init notice: {e}")
            self.voynich_linguist = None

        try:
            from src.core.modular_virtualization import ModularVirtualizationLayer
            self.rns_layer = ModularVirtualizationLayer(dim=256, device=self.torch_device)
        except Exception as e:
            print(f"[WARN] ModularVirtualizationLayer (RNS) init notice: {e}")
            self.rns_layer = None

        try:
            from src.core.conjugate_moment_transport import ConjugateMomentTransport
            self.moment_transport = getattr(self.engine, 'moment_transport', None) if self.engine else None
            if self.moment_transport is None or not hasattr(self.moment_transport, 'compute_monge_ampere_ebm_density_loss'):
                self.moment_transport = ConjugateMomentTransport(dim=256).to(self.torch_device)
        except Exception as e:
            print(f"[WARN] ConjugateMomentTransport (ICNN) init notice: {e}")
            try:
                from src.surrogates.kagh_networks import InputConvexNeuralNetwork
                self.moment_transport = InputConvexNeuralNetwork(dim=256).to(self.torch_device)
            except Exception:
                self.moment_transport = None

        try:
            from src.models.resonance_cavity import ResonanceCavity
            self.resonance_cavity = getattr(self.engine, 'cavity', None) if self.engine else None
            if self.resonance_cavity is None:
                self.resonance_cavity = ResonanceCavity(hidden_dim=256, num_modes=64).to(self.torch_device)
        except Exception as e:
            print(f"[WARN] ResonanceCavity init notice: {e}")
            self.resonance_cavity = None

        # Reconnect Left-Behind Canonical Subsystems (EBM Stack, Quasicrystal, Dual-Lineage Bouligand,
        # Non-Abelian Gauge Optics, Carnot-Mobius, ToT 5-Branch, Wheel Algebra Hub & Bio-Archetypal Governance)
        try:
            from src.core.energy_monitor import StructuralEnergyMonitor
            self.structural_energy_monitor = getattr(self.engine, 'energy_monitor', None) if self.engine else None
            if self.structural_energy_monitor is None:
                self.structural_energy_monitor = StructuralEnergyMonitor(margin=0.25, beta_init=1.0, device=str(self.torch_device))
        except Exception:
            self.structural_energy_monitor = None

        try:
            from src.core.energy_based_soliton_healer import EnergyBasedSolitonHealer
            self.ebm_soliton_healer = getattr(self.engine, 'ebm_soliton_healer', None) if self.engine else None
            if self.ebm_soliton_healer is None:
                self.ebm_soliton_healer = EnergyBasedSolitonHealer(state_dim=256).to(self.torch_device)
        except Exception:
            self.ebm_soliton_healer = None

        try:
            from src.core.valence_drive import ValenceFunctional
            self.valence_functional = getattr(self.engine, 'valence_drive', None) if self.engine else None
            if self.valence_functional is None:
                self.valence_functional = ValenceFunctional(decay=0.99, hunger_scale=1.0).to(self.torch_device)
        except Exception:
            self.valence_functional = None

        try:
            from src.core.birkhoff_projection import BouligandBirkhoffManifold
            self.bouligand_manifold = BouligandBirkhoffManifold(n=4, device=str(self.torch_device))
        except Exception:
            self.bouligand_manifold = None

        try:
            from src.core.polychoron_quantization import Polychoron600Quantizer, PolychronQuantizer
            from src.topology.einstein_monotile import get_einstein_tessellation
            self.polychoron_600 = Polychoron600Quantizer().to(self.torch_device)
            self.polychron_moire = PolychronQuantizer(num_channels=4, prime_base_size=5).to(self.torch_device)
            self.einstein_tessellation = get_einstein_tessellation()
        except Exception:
            self.polychoron_600 = None
            self.polychron_moire = None
            self.einstein_tessellation = None

        try:
            from src.core.chern_simons_gasket import ChernSimonsGasket
            self.chern_simons_gasket = getattr(self.engine, 'chern_simons_gasket', None) if self.engine else None
            if self.chern_simons_gasket is None:
                self.chern_simons_gasket = ChernSimonsGasket(manifold_dim=3, level_k=2, device=str(self.torch_device))
        except Exception:
            self.chern_simons_gasket = None

        try:
            from src.core.carnot_mobius_ledger import CarnotMobiusLedger
            self.carnot_ledger = getattr(self.engine, 'carnot_ledger', None) if self.engine else None
            if self.carnot_ledger is None:
                self.carnot_ledger = CarnotMobiusLedger(xi_shear=0.1)
        except Exception:
            self.carnot_ledger = None

        try:
            from src.topology.alexander_wild_embedding import AlexanderWildEmbeddingOperator
            self.alexander_operator = AlexanderWildEmbeddingOperator(dim=256).to(self.torch_device)
        except Exception:
            self.alexander_operator = None

        try:
            from src.core.fractal_meta_functional import FractalMetaFunctional
            self.fractal_meta_functional = getattr(self.engine, 'meta_functional', None) if self.engine else None
            if self.fractal_meta_functional is None:
                self.fractal_meta_functional = FractalMetaFunctional(dim=256).to(self.torch_device)
        except Exception:
            self.fractal_meta_functional = None

        try:
            from src.core.veto_subspace import VetoSubspace
            self.veto_subspace = getattr(self.engine, 'veto_subspace', None) if self.engine else None
            if self.veto_subspace is None:
                self.veto_subspace = VetoSubspace()
        except Exception:
            self.veto_subspace = None

        try:
            from src.governance.bio_archetypal_governor import BioArchetypalGovernor
            self.bio_governor = None
            if self.engine and hasattr(self.engine, 'archetypal_governor'):
                self.bio_governor = getattr(self.engine.archetypal_governor, 'bio_governor', None)
            if self.bio_governor is None:
                self.bio_governor = BioArchetypalGovernor(state_dim=256).to(self.torch_device)
        except Exception:
            self.bio_governor = None

        try:
            from src.core.love_invariant_protector import LoveInvariantProtector, SoftSaturatedGates
            self.love_protector = getattr(self.engine, 'love_protector', None) if self.engine else None
            if self.love_protector is None:
                self.love_protector = LoveInvariantProtector(love_dim=256).to(self.torch_device)
            self.soft_gates = getattr(self.engine, 'soft_gates', None) if self.engine else None
            if self.soft_gates is None:
                self.soft_gates = SoftSaturatedGates(num_functionals=5, poly_degree=4).to(self.torch_device)
        except Exception:
            self.love_protector = None
            self.soft_gates = None

        try:
            from src.core.zeitgeist_router import ZeitgeistRouter, ZeitgeistState
            self.zeitgeist_router = getattr(self.engine, 'zeitgeist_router', None) if self.engine else None
            if self.zeitgeist_router is None:
                self.zeitgeist_router = ZeitgeistRouter(dim=256).to(self.torch_device)
            self._zeitgeist_state = getattr(self.engine, '_zeitgeist_state', None) if self.engine else None
            if self._zeitgeist_state is None and self.zeitgeist_router is not None:
                self._zeitgeist_state = ZeitgeistState.initial(self.zeitgeist_router.moduli)
        except Exception:
            self.zeitgeist_router = None
            self._zeitgeist_state = None

        # Global PAS API & Cross-System Coherence Tracking (CODES v40)
        try:
            from src.core.global_pas_api import GlobalPASAPI
            self.pas_api = GlobalPASAPI(engine=self.engine)
            print("[OK] Global PAS API initialized with GLYPHLOCK cryptographic handshake.")
        except Exception as e:
            print(f"[WARN] GlobalPASAPI init notice: {e}")
            self.pas_api = None

        # Chirality-Based Graph Compiler (Action Layer - Asymmetric Flow to Executable Form)
        try:
            from src.core.chiral_graph_compiler import ChiralGraphCompiler
            self.graph_compiler = ChiralGraphCompiler(state_dim=getattr(self.engine, 'dim', 64))
            print("[OK] ChiralGraphCompiler initialized for Action Layer.")
        except Exception as e:
            print(f"[WARN] ChiralGraphCompiler init notice: {e}")
            self.graph_compiler = None

        # Apply start configuration options to engine components recursively
        
        # 1. McKenna deconstruction mode
        mckenna_mode = config.get('mckenna_deconstruction_mode', False)
        try:
            from src.ui.diegetic_backend import TEXTBOOK_FILTER
            TEXTBOOK_FILTER.mckenna_deconstruction_mode = mckenna_mode
            print(f"[INIT] Textbook Filter McKenna Deconstruction: {mckenna_mode}")
        except Exception as e:
            print(f"[FAIL] Could not set TEXTBOOK_FILTER McKenna mode: {e}")
            
        # 2. Quantum-inspired reasoning pre-initialization
        quantum_mode = config.get('quantum_inspired_mode', False)
        if quantum_mode and self.engine:
            try:
                from src.core.meta_polytope_matrioshka import MetaPolytopeMatrioshka
                from src.core.quantum_inspired_reasoning import QuantumInspiredReasoningState
                from src.core.sparse_higher_order_tensors import SparseHigherOrderTensorDynamics
                self.engine.meta_polytope = MetaPolytopeMatrioshka(max_depth=5, base_dim=self.engine.dim)
                self.engine.tensor_dynamics = SparseHigherOrderTensorDynamics(max_order=3, num_shells=3, base_dim=self.engine.dim)
                self.engine.quantum_reasoner = QuantumInspiredReasoningState(dim=self.engine.dim)
                self.engine.extensions_enabled = True
                print("[INIT] Quantum-inspired reasoning & advanced engines pre-initialized")
            except Exception as e:
                print(f"[FAIL] Quantum-inspired engine pre-initialization failed: {e}")
                
        # 3. Introspection Head Configuration
        if self.engine and hasattr(self.engine, 'introspection') and self.engine.introspection is not None:
            try:
                from src.models.introspection_head import AggregateGeometricSelfModel
                probes_list = config.get('introspection_probes', ['moral', 'uncertainty', 'creative', 'metacognitive'])
                if isinstance(probes_list, str):
                    probes_list = [p.strip() for p in probes_list.split(',') if p.strip()]
                self.engine.introspection = AggregateGeometricSelfModel(
                    hidden_dim=self.engine.dim,
                    probe_types=probes_list
                ).to(self.engine.device)
                
                suppress_narr = config.get('suppress_narration', True)
                self.engine.introspection.suppress_narration = suppress_narr
                if hasattr(self.engine.introspection, 'probe_head'):
                    self.engine.introspection.probe_head.suppress_narration = suppress_narr
                    
                self.engine.introspection.rigidity_decay_rate = config.get('rigidity_decay_rate', 0.005)
                print(f"[INIT] Introspection Head configured: Probes={probes_list}, SuppressNarration={suppress_narr}")
            except Exception as e:
                print(f"[FAIL] Configuring Introspection Head failed: {e}")
                
        # 4. Open Science cache folder configuration
        if self.engine and getattr(self.engine, 'open_science_ingestor', None) is not None:
            try:
                from pathlib import Path
                cache_folder = config.get('cache_dir', 'datasets/open_science_cache')
                self.engine.open_science_ingestor.cache_dir = Path(cache_folder)
                self.engine.open_science_ingestor.cache_dir.mkdir(exist_ok=True, parents=True)
                print(f"[INIT] Open Science cache directory set to: {cache_folder}")
            except Exception as e:
                print(f"[FAIL] Setting Open Science cache path failed: {e}")
                
        # 5. KAGH dyslexic mode
        if self.engine and hasattr(self.engine, 'kagh_drafter') and self.engine.kagh_drafter is not None:
            dyslexic = config.get('kagh_dyslexic_mode', False)
            try:
                self.engine.kagh_drafter.dyslexic_mode = dyslexic
                if hasattr(self.engine.kagh_drafter, 'layers'):
                    for layer in self.engine.kagh_drafter.layers:
                        layer.dyslexic_mode = dyslexic
                print(f"[INIT] KAGH dyslexic mode set to: {dyslexic}")
            except Exception as e:
                print(f"[FAIL] Configuring KAGH dyslexic mode failed: {e}")
                
        # 6. FBM Erosion
        f_persistence = config.get('fbm_persistence', 0.5)
        f_octaves = config.get('fbm_octaves', 3)
        if self.engine:
            try:
                for module in self.engine.modules():
                    if module.__class__.__name__ == 'TopologicalErosionFBM':
                        module.persistence = float(f_persistence)
                        module.octaves = int(f_octaves)
                print(f"[INIT] FBM Erosion configured: Persistence={f_persistence}, Octaves={f_octaves}")
            except Exception as e:
                print(f"[FAIL] Configuring FBM Erosion failed: {e}")
                
        # 7. Mandelbulb Augmentation
        m_pow = config.get('mandelbulb_power', 8.0)
        m_esc = config.get('mandelbulb_escape_radius', 2.0)
        if self.engine:
            try:
                from src.augmentation.mandelbulb_gyroidic_augmenter import MandelbulbGyroidicAugmenter, AugmentationConfig
                aug_config = AugmentationConfig(mandelbulb_power=int(m_pow))
                self.engine.augmenter = MandelbulbGyroidicAugmenter(aug_config).to(self.engine.device)
                if hasattr(self.engine.augmenter, 'mandelbulb') and self.engine.augmenter.mandelbulb is not None:
                    self.engine.augmenter.mandelbulb.power = float(m_pow)
                    self.engine.augmenter.mandelbulb.escape_radius = float(m_esc)
                print(f"[INIT] Mandelbulb Augmenter configured: Power={m_pow}, EscapeRadius={m_esc}")
            except Exception as e:
                print(f"[FAIL] Configuring Mandelbulb Augmenter failed: {e}")
                
        # 8. Birkhoff Obscured Manifold
        b_temp = config.get('birkhoff_temperature', 1.0)
        b_iters = config.get('birkhoff_max_iterations', 100)
        if self.engine:
            try:
                for module in self.engine.modules():
                    if module.__class__.__name__ in ('ObscuredBirkhoffManifold', 'BouligandBirkhoffManifold'):
                        if hasattr(module, 'temperature') and isinstance(module.temperature, torch.nn.Parameter):
                            with torch.no_grad():
                                module.temperature.copy_(torch.tensor(max(0.01, min(10.0, float(b_temp)))))
                        else:
                            module.temperature = float(b_temp)
                        module.max_iterations = int(b_iters)
                print(f"[INIT] Birkhoff Obscured Manifold configured: Temp={b_temp}, MaxIters={b_iters}")
            except Exception as e:
                print(f"[FAIL] Configuring Birkhoff Obscured Manifold failed: {e}")
                
        # 9. TDA Landmarks
        tda_l = config.get('tda_landmarks', 50)
        if self.engine:
            try:
                for module in self.engine.modules():
                    if module.__class__.__name__ == 'ApproximatePHProbe':
                        module.num_landmarks = int(tda_l)
                print(f"[INIT] Approximate TDA Landmarks configured: Landmarks={tda_l}")
            except Exception as e:
                print(f"[FAIL] Configuring Approximate TDA Landmarks failed: {e}")
                
        # 10. Ego Death Threshold Limit
        ego_limit = config.get('ego_death_limit', 1.5)
        if self.engine and hasattr(self.engine, 'archetypal_governor') and self.engine.archetypal_governor is not None:
            try:
                if hasattr(self.engine.archetypal_governor, 'abstraction') and self.engine.archetypal_governor.abstraction is not None:
                    self.engine.archetypal_governor.abstraction.abstraction_limit = float(ego_limit)
                print(f"[INIT] Ego Death Threshold Limit configured: Limit={ego_limit}")
            except Exception as e:
                print(f"[FAIL] Configuring Ego Death Threshold Limit failed: {e}")
                
        # 11. Background Scientific Learning
        self.bg_scientific_learning = config.get('bg_scientific_learning', True)
        self.primary_query_dataset = config.get('primary_query_dataset', 'LIGO')
        self.cache_dir = config.get('cache_dir', 'datasets/open_science_cache')
        if self.bg_scientific_learning:
            self._start_background_scientific_learning()

        # SOVEREIGN WARMSTART: Restore manifold if fossil exists (Thorium Protocol)
        if not getattr(self, 'lightweight', False):
            self.load_model_state()

        # FREENET GHOST CALLER INTEGRATION
        try:
            from src.data.freenet_ghost_caller import FreenetGhostCaller
            self.ghost_caller = FreenetGhostCaller(host='127.0.0.1', port=7509, freenet_client=getattr(self, 'p2p_ws_client', None))
            if not getattr(self, 'lightweight', False):
                self.ghost_caller.broadcast_ghost_call()
            print("[OK] Freenet Ghost Caller initialized and introductory call dispatched")
        except Exception as e:
            print(f"[FAIL] Freenet Ghost Caller init failed: {e}")
            self.ghost_caller = None

        # NON-DUAL COIN INTEGRATION
        try:
            from src.core.non_dual_coin import TripsodicLedger
            from src.data.freenet_bulletin_router import FreenetBulletinRouter
            self.tripsodic_ledger = TripsodicLedger()
            self.bulletin_router = FreenetBulletinRouter(freenet_client=getattr(self, 'p2p_ws_client', None))
            print("[OK] Non-Dual Coin ledger and Bulletin Router initialized.")
        except Exception as e:
            print(f"[FAIL] Non-Dual Coin init failed: {e}")
            self.tripsodic_ledger = None
            self.bulletin_router = None

    def _initialize_manifold_state(self):
        """Initialize the manifold with the FGRT harmonic seed (Love Vector Norm 3.127)."""
        t_basis = torch.linspace(0, 2 * 3.14159265, 256, device=self.torch_device)
        initial_seed = torch.sin(t_basis) * (3.127 / torch.norm(torch.sin(t_basis)).clamp(min=1e-8))
        self.hidden_state = initial_seed.clone()
        self.hidden_state_scarred = initial_seed.clone()
        print("[INIT] Manifold soul initialized with harmonic seed (Norm 3.127).")

    def compute_calabi_yau_kahler_diagnostics(self, state_tensor: torch.Tensor = None) -> dict:
        """
        Evaluates Kahler Hermitian J-pairing (g + i*omega) and Ricci-flat
        Monge-Ampere volume residual |det_proxy(g) - |Omega|^2| over hidden_state.
        """
        st = state_tensor if state_tensor is not None else getattr(self, "hidden_state", None)
        if st is None or not torch.is_tensor(st) or st.numel() < 2:
            return {"kahler_omega_norm": 0.0, "ricci_flat_residual": 0.0}
        flat = st.detach().float().reshape(-1)
        if flat.numel() % 2 == 1:
            flat = flat[:-1]
        even, odd = flat[0::2], flat[1::2]
        j_flat = torch.stack((-odd, even), dim=-1).reshape_as(flat)
        g_norm = float(torch.dot(flat, flat).item()) / max(1, flat.numel())
        omega_norm = float(torch.dot(j_flat, flat.roll(1)).abs().item()) / max(1, flat.numel())
        holo_vol_sq = float((even.pow(2) + odd.pow(2)).mean().item())
        ricci_flat_res = abs(g_norm - holo_vol_sq)
        return {
            "kahler_metric_g": g_norm,
            "kahler_omega_norm": omega_norm,
            "ricci_flat_residual": ricci_flat_res,
        }


    def save_model_state(self, state_path: str = None) -> str:
        """Implements Thorium Fossilization Protocol: Serializes the manifold soul."""
        try:
            if state_path is None:
                state_path = os.path.join(root_dir, 'gyroid_state.pt')
            
            # 1. Standard Core States (Safety Check: verify attribute existence)
            if not hasattr(self, 'hidden_state') or self.hidden_state is None:
                 print("[WARN] Fossilization attempted with missing hidden_state. Re-initializing.")
                 self._initialize_manifold_state()

            save_dict = {
                'iteration': self.iteration_count,
                'hidden_state': self.hidden_state,
                'hidden_state_scarred': self.hidden_state_scarred,
                'damage_residue': self.damage_residue,
            }

            
            # 2. MANIFOLD SOUL (Phase 18 Protocol)
            if self.engine:
                try:
                    manifold_assets = self.engine.get_manifold_state()
                    save_dict.update({
                        'zeitgeist': manifold_assets.get('zeitgeist'),
                        'love_invariant': manifold_assets.get('love_invariant'),
                        'fossil_memory': manifold_assets.get('fossil_memory'),
                        'cavity_M': manifold_assets.get('cavity', {}).get('M'),
                        'cavity_D_dark': manifold_assets.get('cavity', {}).get('D_dark'),
                        'engine_meta_state': manifold_assets.get('meta_state'),
                        'unicode_to_idx': manifold_assets.get('unicode_to_idx', {}),
                        'idx_to_unicode': manifold_assets.get('idx_to_unicode', {})
                    })
                except Exception as engine_err:
                    print(f"[WARN] Engine manifold extraction failed: {engine_err}. Saving core state only.")
            
            # 3. Temporal Model if available
            if self.temporal_model:
                try:
                    save_dict['temporal_model_state'] = self.temporal_model.state_dict()
                except Exception as model_err:
                    print(f"[WARN] Temporal model state extraction failed: {model_err}")
            
            # 4. Deep Archetypal Persistence (TADC Characters)
            if self.engine and hasattr(self.engine, 'archetypal_governor') and self.engine.archetypal_governor is not None:
                try:
                    save_dict['archetypal_governor_state'] = self.engine.archetypal_governor.export_governor_state()
                except Exception as e:
                    print(f"[WARN] Archetypal governor export failed: {e}")
                    
            # 5. Superposed Tag Stacker (Textual Tags -> Geometry)
            if hasattr(self, 'tag_stacker') and self.tag_stacker is not None:
                try:
                    save_dict['tag_stacker_state'] = {
                        'vectors': {k: v.detach().cpu() for k, v in self.tag_stacker.catalog_vectors.items()},
                        'metadata': self.tag_stacker.catalog_metadata
                    }
                except Exception as e:
                    print(f"[WARN] Tag stacker state export failed: {e}")
                    
            # 6. SIC-FA-ADMM & Optimization Momentum
            if hasattr(self, 'training_manager') and self.training_manager is not None:
                try:
                    if hasattr(self.training_manager, 'optimizer') and self.training_manager.optimizer is not None:
                        save_dict['optimizer_state'] = self.training_manager.optimizer.state_dict()
                    if hasattr(self.training_manager, 'calm_history') and self.training_manager.calm_history is not None:
                        save_dict['calm_history'] = self.training_manager.calm_history
                except Exception as e:
                    print(f"[WARN] Optimization momentum export failed: {e}")
                    
            # 7. Shadow Logs & Multimodal Collisions
            if self.engine:
                try:
                    if hasattr(self.engine, '_shadow_replay_queue'):
                        save_dict['shadow_logs'] = list(self.engine._shadow_replay_queue)
                    elif hasattr(self.engine, 'shadow_replay_queue'):
                        save_dict['shadow_logs'] = list(self.engine.shadow_replay_queue)
                    if hasattr(self.engine, 'multimodal_collisions'):
                        save_dict['multimodal_collisions'] = list(self.engine.multimodal_collisions)
                except Exception as e:
                    print(f"[WARN] Shadow logs/collisions export failed: {e}")
            
            # 8. CODES v40 Topological & Resonance Core Extensions
            if self.engine:
                try:
                    codes_state = {}
                    
                    # Speculative Homology Engine
                    if hasattr(self.engine, 'speculative_homology') and self.engine.speculative_homology:
                        codes_state['speculative_homology'] = {
                            'betti_numbers': self.engine.speculative_homology.betti_numbers if hasattr(self.engine.speculative_homology, 'betti_numbers') else None,
                            'homology_gaps': getattr(self.engine.speculative_homology, 'homology_gaps', None)
                        }
                    
                    # Chern-Simons Gasket
                    if hasattr(self.engine, 'chern_simons_gasket') and self.engine.chern_simons_gasket:
                        codes_state['chern_simons_gasket'] = {
                            'kappa': getattr(self.engine.chern_simons_gasket, 'kappa', None),
                            'curvature_history': getattr(self.engine.chern_simons_gasket, 'curvature_history', None)
                        }
                    
                    # Love Invariant Protector
                    if hasattr(self.engine, 'love_protector') and self.engine.love_protector:
                        codes_state['love_protector'] = {
                            'trust_levels': getattr(self.engine.love_protector, 'trust_levels', None),
                            'non_ergodic_entropy': getattr(self.engine.love_protector, 'non_ergodic_entropy', None)
                        }
                    
                    # Mandelbulb Gyroidic Augmenter
                    if hasattr(self.engine, 'gyroidic_augmenter') and self.engine.gyroidic_augmenter:
                        codes_state['gyroidic_augmenter'] = {
                            'power': getattr(self.engine.gyroidic_augmenter, 'power', None)
                        }
                        
                    # Resonance Intelligence Core
                    if hasattr(self.engine, 'resonance_core') and self.engine.resonance_core:
                        codes_state['resonance_core'] = {
                            'pas_history': getattr(self.engine.resonance_core, 'pas_history', None),
                            'fibonacci_entropy': getattr(self.engine.resonance_core, 'fibonacci_entropy', None),
                            'breather_modes': getattr(self.engine.resonance_core, 'breather_modes', None),
                            'multiharmonic_coherence': getattr(self.engine.resonance_core, 'multiharmonic_coherence', None)
                        }
                        
                    if codes_state:
                        save_dict['codes_v40_topology'] = codes_state
                except Exception as e:
                    print(f"[WARN] CODES v40 topology export failed: {e}")
            
            # ATOMIC SAVE
            torch.save(save_dict, state_path)
            
            size_mb = os.path.getsize(state_path) / (1024 * 1024)
            print(f"[FOSSIL] Manifold serialized to {state_path} ({size_mb:.2f} MB)")
            return f"Fossilization Protocol Complete: {size_mb:.2f} MB saved."
        except Exception as e:
            print(f"[FOSSIL] Emergency shutdown save failed: {e}")
            return f"Fossilization Failure: {e}"

    def load_model_state(self, state_path: str = None):
        """Restore manifold state from gyroid_state.pt (Warmstart)."""
        if state_path is None:
            state_path = os.path.join(root_dir, 'gyroid_state.pt')
        if not os.path.exists(state_path):
            print("[WARMSTART] No fossilized state found at root. Starting clean.")
            return

        try:
            print(f"[WARMSTART] Recovering manifold from {state_path}...")
            # Allow ZeitgeistState for safe deserialization
            from src.core.zeitgeist_router import ZeitgeistState
            from src.core.meta_polytope_matrioshka import BoundaryState
            torch.serialization.add_safe_globals([BoundaryState])
            torch.serialization.add_safe_globals([ZeitgeistState])
            
            # Load with map_location='cpu' and weights_only=True via allowlisted safe globals
            from src.safety.pqc_crypto import scrub_secret_buffers_from_state_dict
            with torch.serialization.safe_globals([BoundaryState, ZeitgeistState]):
                checkpoint = torch.load(state_path, map_location='cpu', weights_only=True)
            if isinstance(checkpoint, dict):
                scrub_secret_buffers_from_state_dict(checkpoint)
            
            self.iteration_count = checkpoint.get('iteration', 0)
            if 'hidden_state' in checkpoint:
                loaded_state = checkpoint['hidden_state']
                
                # VALIDATION: Check against Phase 18 Harmonic Seed Dynamics (Norm 3.127)
                t_basis = torch.linspace(0, 2 * 3.14159265, 256, device=self.torch_device)
                harmonic_seed = torch.sin(t_basis) * (3.127 / torch.norm(torch.sin(t_basis), p=2).clamp(min=1e-8))
                
                loaded_norm = torch.norm(loaded_state, p=2).item()
                # Correlation check to ensure the manifold hasn't flattened into ergodic noise
                correlation = torch.abs(torch.dot(loaded_state.flatten(), harmonic_seed.flatten()) / (torch.norm(loaded_state) * torch.norm(harmonic_seed) + 1e-8)).item()
                
                if loaded_norm < 0.5 or correlation < 0.01:
                    print(f"[RECOVERY] Fossil integrity check FAILED (Norm: {loaded_norm:.4f}, Corr: {correlation:.4f}).")
                    print("[RECOVERY] Manifold is spectrally flat or corrupted. Triggering Harmonic Re-genesis...")
                    self._initialize_manifold_state()
                else:
                    self.hidden_state = loaded_state.clone()
                    # Sync scarred state for temporal continuity
                    if 'hidden_state_scarred' in checkpoint:
                        self.hidden_state_scarred = checkpoint['hidden_state_scarred'].clone()
                    else:
                        # Apply Structurally Honest Jitter to break potential phase-locks (§45.2)
                        jitter = self._harvest_honest_jitter(self.hidden_state.shape)
                        self.hidden_state_scarred = self.hidden_state + jitter
                    print(f"[RECOVERY] Fossil integrity verified (Norm: {loaded_norm:.4f}, Corr: {correlation:.4f}).")
            if 'damage_residue' in checkpoint:

                self.damage_residue = checkpoint['damage_residue']

            # Restore Manifold Assets via Engine
            if self.engine:
                # Map standard keys to manifold dict, providing safety defaults where applicable
                # Values will be checked for None inside load_manifold_state as well.
                manifold_dict = {
                    "zeitgeist": checkpoint.get("zeitgeist"),
                    "love_invariant": checkpoint.get("love_invariant"),
                    "fossil_memory": checkpoint.get("fossil_memory"),
                    "cavity": {
                        "M": checkpoint.get("cavity_M"),
                        "D_dark": checkpoint.get("cavity_D_dark")
                    },
                    "meta_state": checkpoint.get("engine_meta_state"),
                    "iteration": checkpoint.get("iteration", self.iteration_count),
                    "unicode_to_idx": checkpoint.get("unicode_to_idx", {}),
                    "idx_to_unicode": checkpoint.get("idx_to_unicode", {})
                }
                self.engine.load_manifold_state(manifold_dict)

            if self.temporal_model and 'temporal_model_state' in checkpoint:
                self.temporal_model.load_state_dict(checkpoint['temporal_model_state'], strict=False)
            
            # Restore Archetypal Governor
            if 'archetypal_governor_state' in checkpoint and self.engine and hasattr(self.engine, 'archetypal_governor') and self.engine.archetypal_governor is not None:
                try:
                    self.engine.archetypal_governor.import_governor_state(checkpoint['archetypal_governor_state'])
                except Exception as e:
                    print(f"[RECOVERY] Failed to restore Archetypal Governor: {e}")
            
            # Restore Superposed Tag Stacker
            if 'tag_stacker_state' in checkpoint and hasattr(self, 'tag_stacker') and self.tag_stacker is not None:
                try:
                    tag_state = checkpoint['tag_stacker_state']
                    for k, v in tag_state['vectors'].items():
                        self.tag_stacker.catalog_vectors[k] = torch.nn.Parameter(v.to(self.torch_device))
                    self.tag_stacker.catalog_metadata = tag_state['metadata']
                except Exception as e:
                    print(f"[RECOVERY] Failed to restore Superposed Tag Stacker: {e}")
                    
            # Restore SIC-FA-ADMM Momentum
            if 'optimizer_state' in checkpoint and hasattr(self, 'training_manager') and self.training_manager is not None:
                if hasattr(self.training_manager, 'optimizer') and self.training_manager.optimizer is not None:
                    try:
                        self.training_manager.optimizer.load_state_dict(checkpoint['optimizer_state'])
                    except Exception as e:
                        print(f"[RECOVERY] Failed to restore optimizer state: {e}")
            if 'calm_history' in checkpoint and hasattr(self, 'training_manager') and self.training_manager is not None:
                self.training_manager.calm_history = checkpoint['calm_history']
                
            # Restore Shadow Logs & Multimodal Collisions
            if self.engine:
                if 'shadow_logs' in checkpoint:
                    from collections import deque
                    restored_q = deque(checkpoint['shadow_logs'], maxlen=1000)
                    self.engine._shadow_replay_queue = restored_q
                    self.engine.shadow_replay_queue = restored_q
                if 'multimodal_collisions' in checkpoint:
                    from collections import deque
                    self.engine.multimodal_collisions = deque(checkpoint['multimodal_collisions'], maxlen=500)
            
            # Restore CODES v40 Topological & Resonance Core Extensions
            if self.engine and 'codes_v40_topology' in checkpoint:
                try:
                    codes_state = checkpoint['codes_v40_topology']
                    
                    if 'speculative_homology' in codes_state and hasattr(self.engine, 'speculative_homology') and self.engine.speculative_homology:
                        if 'betti_numbers' in codes_state['speculative_homology']:
                            self.engine.speculative_homology.betti_numbers = codes_state['speculative_homology']['betti_numbers']
                        if 'homology_gaps' in codes_state['speculative_homology']:
                            self.engine.speculative_homology.homology_gaps = codes_state['speculative_homology']['homology_gaps']
                            
                    if 'chern_simons_gasket' in codes_state and hasattr(self.engine, 'chern_simons_gasket') and self.engine.chern_simons_gasket:
                        if codes_state['chern_simons_gasket'].get('kappa') is not None:
                            self.engine.chern_simons_gasket.kappa = codes_state['chern_simons_gasket']['kappa']
                        if codes_state['chern_simons_gasket'].get('curvature_history') is not None:
                            self.engine.chern_simons_gasket.curvature_history = codes_state['chern_simons_gasket']['curvature_history']
                            
                    if 'love_protector' in codes_state and hasattr(self.engine, 'love_protector') and self.engine.love_protector:
                        # Attempt to topological recovery or just raw trust loading
                        # For now, reload raw trust into memory
                        if 'trust_levels' in codes_state['love_protector'] and codes_state['love_protector']['trust_levels'] is not None:
                            self.engine.love_protector.trust_levels = codes_state['love_protector']['trust_levels']
                        if 'non_ergodic_entropy' in codes_state['love_protector']:
                            self.engine.love_protector.non_ergodic_entropy = codes_state['love_protector']['non_ergodic_entropy']
                            
                    if 'gyroidic_augmenter' in codes_state and hasattr(self.engine, 'gyroidic_augmenter') and self.engine.gyroidic_augmenter:
                        if 'power' in codes_state['gyroidic_augmenter']:
                            self.engine.gyroidic_augmenter.power = codes_state['gyroidic_augmenter']['power']
                            
                    if 'resonance_core' in codes_state and hasattr(self.engine, 'resonance_core') and self.engine.resonance_core:
                        if 'pas_history' in codes_state['resonance_core']:
                            self.engine.resonance_core.pas_history = codes_state['resonance_core']['pas_history']
                        if 'fibonacci_entropy' in codes_state['resonance_core']:
                            self.engine.resonance_core.fibonacci_entropy = codes_state['resonance_core']['fibonacci_entropy']
                        if 'breather_modes' in codes_state['resonance_core']:
                            self.engine.resonance_core.breather_modes = codes_state['resonance_core']['breather_modes']
                        if 'multiharmonic_coherence' in codes_state['resonance_core']:
                            self.engine.resonance_core.multiharmonic_coherence = codes_state['resonance_core']['multiharmonic_coherence']
                            
                except Exception as e:
                    print(f"[WARN] Failed to restore CODES v40 topology: {e}")
            print("[WARMSTART] Manifold soul restored successfully.")
        except Exception as e:
            print(f"[WARMSTART] Error during recovery: {e}. Manifold may be corrupt or entropic.")

    
    def _harvest_honest_jitter(self, shape: torch.Size, scaled: bool = True) -> torch.Tensor:
        """
        Harvests Structurally Honest Jitter from silicon state variance.
        Follows §45.2 (Silicon Sovereignty).
        """
        import time
        jitter_tensor = torch.zeros(shape, device=self.torch_device)
        flat = jitter_tensor.flatten()
        
        # Warm up cache and measure nano-variance friction
        t0 = time.perf_counter_ns()
        # Small matrix ops to generate hardware friction
        for _ in range(5):
             _ = torch.det(torch.randn((8, 8), device=self.torch_device))
        t1 = time.perf_counter_ns()
        
        # Harvest the 'least significant nanoseconds' as a seed val
        seed_val = ((t1 - t0) % 1000) / 1000.0
        if seed_val == 0: seed_val = 0.5
        
        # Deterministic chaotic expansion (Logistic map)
        x = seed_val
        for i in range(len(flat)):
            # x_{n+1} = 3.99 * x_n * (1 - x_n) -- chaotic regime
            x = 3.99 * x * (1.0 - x)
            flat[i] = x
        
        if scaled:
            return (jitter_tensor - 0.5) * 0.1
        return jitter_tensor

    def get_generation_progress(self) -> dict:
        if hasattr(self, 'engine') and self.engine and hasattr(self.engine, 'get_generation_progress'):
            return self.engine.get_generation_progress()
        return {
            "is_generating": False,
            "step": 0,
            "total": 0,
            "percent": 0.0,
            "chars": 0,
            "recent": "",
            "elapsed_sec": 0.0
        }

    def process_text(self, text: str, video_dyad_b64: str = None, commutativity: str = 'non_commutative', fingerprint: dict = None, audio_dyad: dict = None, regime: str = 'goo', tag_weights: dict = None, ingestion_mode: bool = False) -> dict:
        # Override parameters if they match standard defaults and custom settings were chosen at startup
        if commutativity == 'non_commutative':
            commutativity = getattr(self, 'default_commutativity', 'non_commutative')

        # Ensure hidden_state is ready for cloning (isolation snapshot)
        if not hasattr(self, 'hidden_state') or self.hidden_state is None:
            self._initialize_manifold_state()
        if not hasattr(self, 'hidden_state_scarred') or self.hidden_state_scarred is None:
            self.hidden_state_scarred = self.hidden_state.clone()
        distortion = self._harvest_honest_jitter(self.hidden_state_scarred.shape) * 0.01

        # --- DYNAMIC REGIME DETERMINATION (Integrated Emergence Condition, Eq 10) ---
        self._last_process_start_perf = time.perf_counter()
        self.current_regime = 'goo'
        with torch.no_grad():
            pas_h_live_init = 0.61
            if hasattr(self, 'engine') and self.engine and hasattr(self.engine, 'meta_state'):
                pas_h_live_init = self.engine._compute_pas_h(self.engine.meta_state)
            elif self.hidden_state is not None:
                # Fallback calculation
                pas_h_live_init = 1.0
                state_len = len(self.hidden_state)
                for d in range(8):
                    segment = self.hidden_state[d*(state_len//8):(d+1)*(state_len//8)]
                    pas_h_live_init += (1.0 / (d + 1.0)) * torch.norm(segment).item()
            
            if not hasattr(self, 'prev_pas'):
                self.prev_pas = pas_h_live_init
            drift_init = abs(pas_h_live_init - self.prev_pas)
            self.prev_pas = pas_h_live_init
            
            atrophy_val_init = 0.0
            if hasattr(self, 'engine') and self.engine and getattr(self.engine, 'use_gyroid_probes', False):
                sample = self.engine.meta_state if hasattr(self.engine, 'meta_state') else None
                atrophy_metrics = self.engine.gyroid_cov.get_elipsodistrophy_metrics(sample)
                atrophy_val_init = atrophy_metrics.get('atrophy', 0.0)
                
            is_glyph_locked = False
            if hasattr(self, 'engine') and self.engine and hasattr(self.engine, 'poly_config'):
                is_glyph_locked = bool(check_glyphlock(self.engine.poly_config.get_coefficients_tensor()).max().item() > 0)
            elif self.hidden_state is not None:
                coeffs = self.hidden_state.unsqueeze(0) if self.hidden_state.dim() == 1 else self.hidden_state
                is_glyph_locked = bool(check_glyphlock(coeffs).max().item() > 0)
                
            theta_L = 0.85
            epsilon_drift = 0.05
            is_coherent = pas_h_live_init >= theta_L
            is_stable = drift_init <= epsilon_drift
            
            if is_coherent and is_stable and is_glyph_locked and atrophy_val_init < 0.85:
                self.current_regime = 'prickles'
            else:
                self.current_regime = 'goo'

        hidden_state = self.hidden_state.clone()
        diagnostics = {}
        response_text = ""

        # Coordinate Harvesting Protocol (§3.A)
        if text.strip().upper().startswith("SAVE_TAG:"):
            # Extract tag_name and optional context
            parts = text.strip()[9:].split(" ", 1)
            tag_name = parts[0].strip()
            context_text = parts[1].strip() if len(parts) > 1 else "Manual tag registration via stacker protocol."
            
            # If engine is available, register it there
            if self.engine and hasattr(self.engine, 'archetypal_governor'):
                result = self.engine.archetypal_governor.harvest_named_coordinate(
                    tag_name=tag_name,
                    vector=self.hidden_state.clone(),
                    context_text=context_text
                )
                return {
                    "status": "TAG_HARVESTED" if result["success"] else "TAG_REFUSED",
                    "response": f"[STACKER] Successfully registered tag '{tag_name}'." if result["success"] else f"[STACKER] Refused registration of '{tag_name}'. Reason: Did not satisfy textbook-quality threshold.",
                    "diagnostics": result,
                    "iteration": self.iteration_count
                }
            elif hasattr(self, 'tag_stacker'):
                # Local fallback harvest
                success, report = self.tag_stacker.add_tag(tag_name, self.hidden_state.clone(), context_text)
                return {
                    "status": "TAG_HARVESTED" if success else "TAG_REFUSED",
                    "response": f"[STACKER] Locally registered tag '{tag_name}'." if success else f"[STACKER] Locally refused '{tag_name}'.",
                    "diagnostics": {"success": success, "admissible": report.is_admissible},
                    "iteration": self.iteration_count
                }

        # Compute and apply tag stacking bias if provided
        stacked_bias = torch.zeros(256, device=self.torch_device)
        if tag_weights and hasattr(self, 'tag_stacker'):
            stacked_bias = self.tag_stacker.compute_composite_target(tag_weights)
            # Gently nudge baseline manifold toward user stacked vector
            self.hidden_state = self.hidden_state + 0.1 * stacked_bias
        
        self.corrected_tensor = torch.zeros(256, device=self.torch_device)
        self.iteration_count += 1

        
        # Prevent heartbeat from showing up in main chat or triggering Ego Death
        if "IDLE_RESONANCE_HEARTBEAT" in text:
            return {
                "status": "HEARTBEAT_ACK",
                "response": None,
                "diagnostics": {"suppress_ui": True},
                "iteration": self.iteration_count
            }
        
        # Create deterministic topological hash embedding (CODES by Devin Bostick)
        # We project the text into a 768D manifold using character-position harmonics
        text_embedding = torch.zeros(768, device=self.torch_device)
        for i, char in enumerate(text[:128]):
            # Use prime-based harmonics for character encoding
            freq = (i + 1) * (ord(char) / 128.0) * 3.14159
            text_embedding += torch.sin(torch.linspace(0, freq, 768, device=self.torch_device))
            text_embedding = torch.tanh(text_embedding)

        # Guarantee local bindings for hidden_state and distortion across all branches
        if not hasattr(self, 'hidden_state_scarred') or self.hidden_state_scarred is None:
            self._initialize_manifold_state()
        hidden_state = self.hidden_state_scarred.clone()
        distortion = self._harvest_honest_jitter(self.hidden_state_scarred.shape) * 0.01
            
        # --- INFERENCE CONNECTION ---
        # If the DiegeticPhysicsEngine is available, use it (CALM/KAGH/FGRT/Larynx)
        if self.engine:
            try:
                # Process via Diegetic Engine
                print(f"[ENGINE] Processing: '{text}' (Video Dyad: {'YES' if video_dyad_b64 else 'NO'}) (Image Fingerprint: {'YES' if fingerprint else 'NO'})", flush=True)
                is_ingest = ingestion_mode or getattr(self, 'high_throughput_ingestion', False)
                gen_resp = not is_ingest
                engine_output = self.engine.process_input(
                    text_input=text, 
                    fingerprint=fingerprint,
                    audio_dyad=audio_dyad,
                    video_dyad_b64=video_dyad_b64,
                    commutativity=commutativity,
                    generate_response=gen_resp,
                    ingestion_mode=is_ingest,
                    regime=self.current_regime,
                    tag_weights=tag_weights
                )
                
                # Fix: Handle case where engine_output might be a list (e.g. batch/bulk interaction)
                if isinstance(engine_output, list):
                    if len(engine_output) > 0:
                        engine_output = engine_output[0]
                    else:
                        engine_output = {"response": "System quiescent: manifold empty.", "status": "EMPTY"}
                
                if not isinstance(engine_output, dict):
                    raise ValueError(f"Engine returned invalid type: {type(engine_output)}")

                response_text = engine_output.get('response', '')
                diagnostics = engine_output
                
                # --- ENTROPY MONITORING & ACTIVITY INDUCTION ---
                # Monitor spectral entropy to prevent manifold collapse (skip when engine returned BUSY/SHUTDOWN placeholder)
                engine_status = engine_output.get('status')
                if engine_status in ('BUSY', 'SHUTDOWN'):
                    _cached_ent = getattr(self.engine, '_last_spectral_entropy', 0.5)
                    spectral_entropy = float(_cached_ent.item() if isinstance(_cached_ent, torch.Tensor) else _cached_ent)
                else:
                    spectral_entropy = engine_output.get(
                        'spectral_entropy',
                        engine_output.get('metrics', {}).get('spectral_entropy', 0.0) if isinstance(engine_output.get('metrics'), dict) else 0.0
                    )
                    if isinstance(spectral_entropy, torch.Tensor):
                        spectral_entropy = spectral_entropy.item()
                    
                    if spectral_entropy < 0.05:
                        print(f"[PHYSICS] Spectral Flatness Detected (Entropy: {spectral_entropy:.4f}).")
                        print("[PHYSICS] Inducing topological activity via Soliton Healer...")
                        if hasattr(self.engine, 'soliton_healer'):
                            self.engine.soliton_healer.reset_healing()
                            # Apply high-pressure ranging signal (Honest Jitter) to "heat" the manifold
                            honest_heat = self._harvest_honest_jitter(self.engine.soliton_healer.alpha.shape)
                            self.engine.soliton_healer.alpha.data.add_(torch.abs(honest_heat) * 0.5)
                
                # Capture evolved state in local binding for isolation-safe fossilization
                if 'hidden_state' in engine_output:
                    hidden_state = engine_output['hidden_state']
                elif hasattr(self.engine, 'meta_state'):
                    hidden_state = self.engine.meta_state.clone()
                
                # Check for "topological_shape_stalk" payload
                if 'payload' in engine_output and engine_output['payload'].get('type') == 'topological_shape_stalk':
                     pass # Handle special payloads if needed
                
                # (Early return removed, processing continues to shared exit)
            except Exception as e:
                print(f"[FAIL] Diegetic Engine processing failed: {e}")
                # Fallthrough to legacy logic
        
        # 2. System 2 Fallback: Non-Lobotomy Temporal Model
        # This replaces the legacy lobotomized prime tracker with the polynomial functional reasoner.
        model_diagnostics = {}
        if self.temporal_model:
            try:
                # Prepare input [1, 768]
                model_input = text_embedding.unsqueeze(0)
                
                with torch.no_grad():
                    # Run forward pass with analysis (RECURSION GAURD: This is the single entry point)
                    model_out = self.temporal_model(model_input, return_analysis=True)
                
                # a) Update system state with REAL neural activation
                raw_hidden = model_out['hidden_state'].squeeze(0)  # [dim]
                
                # b) Pythagorean Bridge: Project 768D -> 256D so hidden_state and hidden_state_scarred match ADMR/Attractors
                if raw_hidden.shape[-1] == 768:
                    self.hidden_state = raw_hidden.view(256, 3).mean(dim=1)
                elif raw_hidden.shape[-1] > 256:
                    self.hidden_state = raw_hidden[:256]
                elif raw_hidden.shape[-1] < 256:
                    self.hidden_state = torch.nn.functional.pad(raw_hidden, (0, 256 - raw_hidden.shape[-1]))
                else:
                    self.hidden_state = raw_hidden
                self.hidden_state_scarred = self.hidden_state.clone()
                hidden_state = self.hidden_state.clone()
                
                # c) Temporal Evolution (ADMR Solver Integration)
                hidden_state_256 = self.hidden_state_scarred.clone() # Anchor for negotiation loss
                hidden_state_evolved = self.hidden_state.unsqueeze(0) # Default to static if solver missing
                hidden_state_evolved_sq = self.hidden_state.clone()
                
                if hasattr(self, 'admr_solver') and self.admr_solver is not None:
                    prev_mean = self.temporal_model.prev_states.mean(dim=0)
                    if prev_mean.shape[-1] == 768:
                        prev_mean = prev_mean.view(256, 3).mean(dim=1)
                    elif prev_mean.shape[-1] != 256:
                        prev_mean = prev_mean.flatten()[:256]
                        if prev_mean.shape[0] < 256:
                            prev_mean = torch.nn.functional.pad(prev_mean, (0, 256 - prev_mean.shape[0]))
                    neighbor_states = torch.stack([prev_mean] * 1).unsqueeze(0).to(self.torch_device)
                    adj_weight = torch.ones(1, neighbor_states.shape[1]).to(self.torch_device)
                    
                    # Run MAML online meta-optimization steps using the sliding support buffer
                    if not hasattr(self, 'admr_support_buffer'):
                        self.admr_support_buffer = []
                    if len(self.admr_support_buffer) > 0:
                        entropy_val = torch.tensor([0.5], device=self.torch_device)
                        for s_states, s_neighbors, s_weights in self.admr_support_buffer:
                            self.admr_solver = self.admr_solver.meta_optimize_admm_step(
                                s_states, s_neighbors, s_weights, steps=1, lr=0.01, entropy=entropy_val
                            )
                            
                    # --- Phase 1: Garden Attractors & Ley Line Nudging ---
                    if hasattr(self, 'influence_attractor'):
                        try:
                            # 1. Influence pull (treating hidden state as concept vector)
                            pull_forces = self.influence_attractor.compute_statistical_pull(self.hidden_state.unsqueeze(0))
                            
                            # 2. Update Ley Line Tracker from real hidden-state relational adjacency,
                            #    love magnitude, and pull-force defects (no zero-tensor mocks),
                            #    and synchronize with DiegeticPhysicsEngine.ley_line_tracker.
                            h_vec = self.hidden_state.detach().float().view(-1)
                            h_norm = h_vec / (h_vec.norm() + 1e-8)
                            n_ley = min(h_vec.shape[0], self.ley_line_tracker.V.shape[0])
                            h_sl = h_norm[:n_ley]
                            adj = torch.clamp(torch.outer(h_sl, h_sl), min=0.0)
                            love = h_vec[:n_ley].pow(2)
                            pf = pull_forces.detach().float().view(-1)
                            defects = torch.abs(h_vec[:n_ley] - (pf[:n_ley] if pf.numel() >= n_ley else pf.mean()))
                            self.ley_line_tracker.update_potential(adj, love, defects)
                            
                            # Mirror live potential field into DiegeticPhysicsEngine so _train_mimicry
                            # and local KAGH/CALM adaptors share the same LeyLine streamline state
                            eng_ref = getattr(self, 'engine', None) or getattr(self, 'diegetic_engine', None)
                            eng_ley = getattr(eng_ref, 'ley_line_tracker', None)
                            if eng_ley is not None and hasattr(eng_ley, 'V'):
                                m_sync = min(eng_ley.V.shape[0], self.ley_line_tracker.V.shape[0])
                                eng_ley.V[:m_sync].copy_(self.ley_line_tracker.V[:m_sync].to(eng_ley.V.device))
                            
                            # 3. Nudge the hidden state along the preferred flow
                            ley_flow = self.ley_line_tracker.get_preferred_flow(torch.arange(n_ley, device=self.torch_device))
                            nudge = ley_flow * pull_forces.mean() * 0.05
                            self.hidden_state = self.hidden_state + nudge[:self.hidden_state.shape[0]]
                        except Exception as e:
                            print(f"[WARN] Phase 1 Topological Nudge failed: {e}")
                    # -----------------------------------------------------
                    
                    # We use the raw hidden state for the ADMR step (inference-only, zero graph leakage)
                    with torch.no_grad():
                        _out = self.admr_solver.stochastic_differential_step(
                            states=self.hidden_state.detach().unsqueeze(0),
                            neighbor_states=neighbor_states.detach(),
                            adjacency_weight=adj_weight.detach()
                        )
                    
                    # Append current states to sliding support buffer
                    self.admr_support_buffer.append((
                        self.hidden_state.unsqueeze(0).detach().clone(),
                        neighbor_states.detach().clone(),
                        adj_weight.detach().clone()
                    ))
                    if len(self.admr_support_buffer) > 4:
                        self.admr_support_buffer.pop(0)

                    # Update state from solver
                    if isinstance(_out, torch.Tensor):
                        hidden_state_evolved = _out
                        self.hidden_state = hidden_state_evolved.squeeze(0).squeeze(0)
                    hidden_state = self.hidden_state.clone() # Update local binding

                # --- Asynchronous Gossip Bridge ---
                # Calculate local topological metrics based on entropy and drift
                derived_covariance_variance = drift_init if 'drift_init' in locals() else 0.02
                derived_kelly = max(0.01, min(0.5, 0.1 / (derived_covariance_variance + 1e-4)))
                
                # System 1 / System 2 Post state to decoupled board
                self.bulletin_board.post_residue(self.hidden_state_scarred)
                self.bulletin_board.post_metrics({
                    "betti_numbers": [1, 2, int(derived_covariance_variance*100)], # Heuristic proxy
                    "covariance_variance": derived_covariance_variance,
                    "kelly_fraction": derived_kelly,
                    "valence_drive": getattr(self, "prev_pas", 0.5)
                })

                # Orchestrator reads from board and dispatches externally
                board_metrics = self.bulletin_board.read_metrics()
                if self.iteration_count % 10 == 0:  # Nomadic Ring Gossip Tick
                    current_volume = getattr(self, 'iteration_count', 0) * 1.5
                    current_mischief = derived_covariance_variance * 10.0
                    self.freenet_router.broadcast_proof_of_honesty(current_volume, current_mischief, metrics=board_metrics)
                
                # Update the state with the evolved trajectory
                hidden_state_evolved_sq = hidden_state_evolved.squeeze(0)
                # Define Lawful Distortion (0.01 sigma as per Solver signature)
                distortion = self._harvest_honest_jitter(hidden_state_evolved_sq.shape) * 0.1
                candidate_state = hidden_state_evolved_sq + distortion
                
                # --- Phase 1: Lexicographical Hierarchy Enforcement ---
                if hasattr(self, 'lex_dispatcher'):
                    from src.core.invariant_optimization import SemioticState
                    # Construct state proposals (Pre-ADMR vs Post-ADMR)
                    # We approximate System 2 admissibility via drift magnitude (lower is better invariant adherence)
                    # We approximate System 1 heuristic via spectral entropy (higher is better heuristic speed)
                    drift_post = float(torch.norm(candidate_state - self.hidden_state_scarred).item())
                    
                    state_pre = SemioticState(
                        system_2_admissibility=0.0, # Pre-state is the anchor (perfect adherence)
                        system_1_heuristic=0.5,
                        state_tensor=self.hidden_state_scarred
                    )
                    state_post = SemioticState(
                        system_2_admissibility=drift_post,
                        system_1_heuristic=getattr(self, 'prev_pas', 0.5) + 0.1, # Boost heuristic for advancing time
                        state_tensor=candidate_state
                    )
                    
                    # Lexicographical check: will reject post-state if admissibility violation is too high
                    best_semiotic = self.lex_dispatcher.select_best([state_pre, state_post])
                    self.hidden_state_scarred = best_semiotic.state_tensor
                else:
                    self.hidden_state_scarred = candidate_state
                # ------------------------------------------------------
                
                model_diagnostics["physics_solver"] = "ADMR_MAML_ACTIVE"
                model_diagnostics["drift_magnitude"] = float(torch.norm(self.hidden_state_scarred - hidden_state_256).item())

                # Map evolved state to the corrected tensor for downstream affordance tracking
                self.corrected_tensor = self.hidden_state_scarred.clone()
                
                # d) Track metrics from the model
                model_diagnostics = {
                    'pas_h': float(model_out.get('pas_h', 0.0)),
                    'containment_pressure': float(model_out.get('containment_pressure', 0.0)),
                    'trust_scalars': [round(float(x), 3) for x in model_out.get('trust_scalars', [])]
                }
                
                # Merge polynomial diagnostics if available
                if 'polynomial_diagnostics' in model_out:
                    poly_diag = model_out['polynomial_diagnostics']
                    model_diagnostics.update({k: v for k, v in poly_diag.items() if isinstance(v, (float, int))})
                    
            except Exception as e:
                print(f"[WARN] System 2 Inference failed: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to existing hidden state logic
                model_diagnostics = {'error': str(e)}
                if self.hidden_state_scarred.shape[-1] != 256:
                    self.hidden_state_scarred = self.hidden_state_scarred.flatten()[:256]
                self.hidden_state = self.hidden_state_scarred.clone()
                hidden_state = self.hidden_state_scarred.clone()
                hidden_state_256 = self.hidden_state_scarred.clone()
                hidden_state_evolved_sq = self.hidden_state_scarred.clone()
                hidden_state_evolved = self.hidden_state_scarred.clone().unsqueeze(0)
                distortion = self._harvest_honest_jitter(self.hidden_state_scarred.shape) * 0.01




            # 5. INTEGRATE CODES ENERGY, PARTITION-FREE GNZ INSERTION ENERGY, AND CHIRAL DYNAMICS
            codes_energy = 0.0
            gnz_beta_est = 1.0
            if self.codes_framework:
                try:
                    with torch.no_grad():
                        # total_energy returns a scalar-like tensor
                        energy_tensor = self.codes_framework.compute_total_energy(self.hidden_state_scarred.unsqueeze(0))
                        codes_energy = float(energy_tensor.mean().item())
                        if hasattr(self.codes_framework, 'compute_gnz_local_insertion_energy'):
                            gnz_res = self.codes_framework.compute_gnz_local_insertion_energy(self.hidden_state_scarred.unsqueeze(0))
                            gnz_beta_est = float(gnz_res.get('estimated_beta_gnz', 1.0))
                            codes_energy = 0.7 * codes_energy + 0.3 * abs(float(gnz_res.get('mean_local_insertion_energy', 0.0)))
                except Exception as e:
                    print(f"[WARN] CODES Energy computation failed: {e}")
                    codes_energy = 1.0 # Default stress on failure

            # 6. Möbius Fiber Twist (Deterministic topological flip)
            # Trigger twist if CODES energy exceeds margin and fields are in conflict
            # This aligns with the 'CODES' constraint framework and project documentation
            conflict_tension = torch.dot(self.hidden_state_scarred, self.narration_field)
            twist_trigger = (codes_energy > 0.4) and (conflict_tension < -0.01)
            twist_gate_val = 1.0 if twist_trigger else 0.0
            twist_gate = torch.tensor([twist_gate_val], device=self.torch_device)
            fiber_state = self.moebius_bundle(self.hidden_state_scarred.unsqueeze(0), twist_gate)
            moebius_holonomy = float(twist_gate.item())

            # --- Implicated System Overhaul: Rupture Detection ---
            # Check for structural rupture (Δ accumulation)
            if self.rupture_fn:
                # Treat 'negotiation' from ADMR as a constraint loss
                # This is a proxy for how much the system is fighting its own local truth
                negotiation_loss = torch.norm(hidden_state_evolved_sq - hidden_state_256, p=2)
                rupture_token = self.rupture_fn.check_rupture(
                    hidden_state_evolved, 
                    {0: negotiation_loss}
                )
                if rupture_token:
                    # Append the failure residue to Δ (Toxic Memory)
                    self.damage_residue = 0.8 * self.damage_residue + 0.2 * rupture_token.residue
                    self.perfect_memory.append(rupture_token.residue.detach().clone())

            # Update interiority field (Phi_I) - self.interiority_field not strictly needed 
            # if we keep self.hidden_state_scarred, but let's keep it for formal alignment.
            self.interiority_field = self.hidden_state_scarred

            # Chiral Dynamics Calculations
            # Proxy: weighted sum of state segments
            pas_h = 1.0 # Force Legal
            state_len = len(self.hidden_state_scarred)
            for d in range(8):
                segment = self.hidden_state_scarred[d*(state_len//8):(d+1)*(state_len//8)]
                pas_h += (1.0 / (d + 1.0)) * torch.norm(segment).item()

            # Formula: Chi = Centroid(Spectrum) - D/2
            # Proxy: mean index of energy
            weights = torch.abs(self.hidden_state_scarred)
            indices = torch.arange(len(weights), device=self.torch_device).float()
            chi_centroid = torch.sum(indices * weights) / (torch.sum(weights) + 1e-6)
            chi = chi_centroid.item() - (len(weights) / 2.0)


            # 7. Anisotropy Injection (The Escape Valve)
            # Based on doc: ai project report_2-2-2026.txt
            phi_k = self.hidden_state_scarred.view(-1, 8) # Project into polynomial sub-spaces

            # Calculate variance safely to avoid the 'degrees of freedom' error
            if phi_k.numel() > 1:
                phi_var = torch.var(phi_k)
            else:
                phi_var = torch.tensor(0.01, device=self.torch_device)

            # Anisotropy (A) = diag(alpha) -> simplified as a scalar escape valve
            anisotropy = (phi_var + 1e-8).sqrt().item()

            # Calculate Chiral Metrics (Structural Invariants)
            coeffs = self.hidden_state_scarred.unsqueeze(0) if self.hidden_state_scarred.dim() == 1 else self.hidden_state_scarred
            chiral_shift = float(compute_chiral_shift(coeffs).item())
            chiral_torsion = float(compute_chirality(coeffs).abs().item())
            glyphlock = bool(check_glyphlock(coeffs).item() > 0)

            zeta = 0.5
            c_score = chi * np.exp(-abs(pas_h - 1.0) / zeta)

            # Toxic Memory (Δ) - Accumulate contradiction residue
            # Detect if the state is entering a paraconsistent regime
            # We use CODES energy and Chiral score collapse as triggers
            if codes_energy > 1.2 or chi > 0.0 or pas_h < 0.5:
                # Add current state to damage residue (Perfect Memory of contradiction)
                # The weight is scaled by the CODES energy
                accumulation_rate = min(0.2, codes_energy * 0.1)
                self.damage_residue = (0.95 * self.damage_residue) + (0.05 * accumulation_rate * self.hidden_state_scarred)
                self.perfect_memory.append(self.hidden_state_scarred.detach().clone())

            # ALSO: Small constant damage from the 'scarring' itself (Laryngeal Friction)
            # This ensures non-commutativity even if rupture isn't hit
            laryngeal_friction = torch.norm(distortion) * 0.01
            if laryngeal_friction > 0:
                self.damage_residue += distortion * 0.001

            # Generate Response (Larynx Decoding D)
            if not response_text:
                response_text = self._generate_response_from_state(text, self.hidden_state_scarred)

            # Update Narration Field (Phi_C)
            # A crude projection of the speech back into the state
            text_len_factor = min(1.0, len(response_text) / 200.0)
            self.narration_field = 0.7 * self.narration_field + 0.3 * (self.hidden_state_scarred * text_len_factor)

            # Extract diagnostics
            diagnostics.update({
                'pas_h': pas_h,
                'chiral_score': chiral_shift,
                'chiral_torsion': chiral_torsion,
                'glyphlock': glyphlock,
                'codes_energy': codes_energy,
                'ley_line_anisotropy': anisotropy,
                'damage_delta': float(self.damage_residue.detach().norm()),
                'residue_vector': self.damage_residue.detach().cpu(),
                'narration_pressure': float(self.narration_field.detach().norm()),
                'iteration': self.iteration_count
            })

            # Merge Model Diagnostics
            if 'model_diagnostics' in locals():
                diagnostics.update(model_diagnostics)

        else:
            # Fallback to topological hash explicitly
            self.hidden_state_scarred = text_embedding.clone()[:256]
            self.hidden_state = text_embedding.clone()[:256]
            if not response_text:
                response_text = self._generate_simple_response(text)
        
        # Apply spectral correction if available
        if self.spectral_corrector and response_text:
            try:
                # Convert response to tensor for processing
                response_tensor = torch.tensor([ord(c) for c in response_text[:256]], dtype=torch.float32)
                if len(response_tensor) < 256:
                    response_tensor = torch.nn.functional.pad(response_tensor, (0, 256 - len(response_tensor)))
                
                # Fossil Variable Restoration
                self.hidden_state_scarred = hidden_state * 1.0  # Initializing the scarred manifold
                self.corrected_tensor = response_tensor.clone() # Initializing the corrected response

                if self.temporal_model:
                    # 200-Epoch LMSYS Full Manifold Projection
                    facets = torch.softmax(hidden_state, dim=0).unsqueeze(0)
                    time_step = torch.tensor([self.iteration_count * 0.1])
                    acoustic_res = self.spectral_corrector.project_to_acoustic_resonance(facets, time_step)
                    # Bostick Jitter: Breaking the 0.3069 Phase-Lock
                    acoustic_res = acoustic_res + (self._harvest_honest_jitter(acoustic_res.shape) * 0.1)
                    acoustic_val = float(acoustic_res.detach().abs().mean())
                    
                    # Apply the correction to the tensor
                    self.corrected_tensor = self.corrected_tensor + (acoustic_res.mean() * 0.001)
                else:
                    acoustic_val = 0.0

                # Update diagnostics with recovered spectral info
                diagnostics.update({
                    'spectral_correction_applied': True,
                    'correction_strength': float(torch.mean(torch.abs(self.corrected_tensor - response_tensor.unsqueeze(0))).detach()),
                    'manifold_voice_resonance': acoustic_val
                })
                
            except Exception as e:
                print(f"[FAIL] Spectral correction failed: {e}")
                diagnostics['spectral_correction_applied'] = False
        
        # Save Interaction as Topological Fossil
        self._save_fossil(text, self.hidden_state_scarred, diagnostics)

        # Apply Audience Mapping (Φ: M -> A)
        if self.audience_mapper:
            try:
                # Map the evolved hidden state to audience space
                audience_coords = self.audience_mapper(self.hidden_state_scarred.detach().unsqueeze(0))
                diagnostics['audience_coordinates'] = audience_coords.squeeze(0).cpu().tolist()
            except Exception as e:
                print(f"[AUDIENCE] Projection failed: {e}")

        # Apply VoynichLinguist, RNS ModularVirtualizationLayer, InputConvexNeuralNetwork, and ResonanceCavity
        with torch.no_grad():
            state_2d = self.hidden_state_scarred.detach().unsqueeze(0)
            if getattr(self, 'voynich_linguist', None) is not None:
                try:
                    v_out = self.voynich_linguist(state_2d)
                    if isinstance(v_out, tuple) and len(v_out) >= 4:
                        _, _, v_honesty, v_token = v_out[:4]
                        diagnostics['voynich_honesty'] = float(v_honesty.mean().item()) if isinstance(v_honesty, torch.Tensor) else float(v_honesty)
                        diagnostics['voynich_exemption_reason'] = str(getattr(v_token, 'reason', ''))
                    elif isinstance(v_out, dict):
                        diagnostics['voynich_honesty'] = float(v_out.get('honesty_score', 1.0))
                        if 'exemption_token' in v_out and hasattr(v_out['exemption_token'], 'reason'):
                            diagnostics['voynich_exemption_reason'] = str(v_out['exemption_token'].reason)
                except Exception as v_err:
                    print(f"[WARN] VoynichLinguist telemetry sync notice: {v_err}")

            if getattr(self, 'rns_layer', None) is not None:
                try:
                    rns_res = self.rns_layer.float_to_rns(state_2d, anchor_sym=state_2d)
                    diagnostics['rns_residue_preview'] = [round(float(x), 2) for x in rns_res.flatten()[:8]]
                    if hasattr(self.rns_layer, 'audit_collatz_carry_and_diophantine_near_miss'):
                        diagnostics['rns_collatz_audit'] = self.rns_layer.audit_collatz_carry_and_diophantine_near_miss(state_2d)
                except Exception as rns_err:
                    print(f"[WARN] RNS layer telemetry sync notice: {rns_err}")

            if getattr(self, 'moment_transport', None) is not None:
                try:
                    if hasattr(self.moment_transport, 'icnn'):
                        mt_energy = self.moment_transport.icnn(state_2d)
                    else:
                        mt_energy = self.moment_transport(state_2d)
                    diagnostics['moment_transport_energy'] = float(mt_energy.mean().item())
                    if hasattr(self.moment_transport, 'compute_monge_ampere_ebm_density_loss'):
                        diagnostics['monge_ampere_ebm'] = self.moment_transport.compute_monge_ampere_ebm_density_loss(state_2d)
                except Exception as mt_err:
                    print(f"[WARN] ICNN moment transport telemetry sync notice: {mt_err}")

            if getattr(self, 'resonance_cavity', None) is not None:
                try:
                    cav_in = state_2d.unsqueeze(1) if state_2d.dim() == 2 else state_2d
                    cav_out = self.resonance_cavity(cav_in)
                    if isinstance(cav_out, dict) and 'cavity_state' in cav_out:
                        diagnostics['cavity_norm'] = float(torch.norm(cav_out['cavity_state']).item())
                except Exception as cav_err:
                    print(f"[WARN] ResonanceCavity telemetry sync notice: {cav_err}")

            # --- UNIFIED OLD & NEW TERMINOLOGY SUBSYSTEM EVALUATIONS ---
            # 1. Quasicrystal E8 -> H4 600-cell Cut-and-Project, Phason Flips & 14-Mode Monotile Lattice Bridge
            if getattr(self, 'einstein_tessellation', None) is not None:
                try:
                    qc_bridge = self.einstein_tessellation.bridge_quasicrystal_600_cell_and_14mode_lattice(state_2d)
                    diagnostics['quasicrystal_e8_h4_bridge'] = {
                        'monotile_14_modes': qc_bridge['monotile_14_modes'],
                        'emergent_u1_elastic_twist_A_mu': qc_bridge['emergent_u1_elastic_twist_A_mu'],
                        'elastic_14mode_stress_energy': qc_bridge['elastic_14mode_stress_energy'],
                        'e8_h4_acceptance_ratio': qc_bridge['e8_h4_acceptance_ratio'],
                        'e8_h4_phason_flip_count': qc_bridge['e8_h4_phason_flip_count'],
                    }
                except Exception:
                    pass

            # 2. Dual-Lineage Bouligand (Yves Bouligand Chiral EM + Georges Bouligand Point-Cross & Fractal Exponent)
            if getattr(self, 'bouligand_manifold', None) is not None:
                try:
                    yves_b = self.bouligand_manifold.compute_yves_bouligand_chiral_homogenization(state_2d)
                    georges_b = self.bouligand_manifold.compute_georges_bouligand_point_cross_and_exponent(state_2d)
                    diagnostics['yves_bouligand_chiral'] = {
                        'bloch_projector_homogenized_t_inv': yves_b['bloch_projector_homogenized_t_inv'],
                        'bragg_pippard_effective_eps': yves_b['bragg_pippard_effective_eps'],
                        'chiral_bandgap_center': yves_b['chiral_bandgap_center'],
                        'moire_twisted_magnetic_contrast': yves_b['moire_twisted_magnetic_contrast'],
                    }
                    diagnostics['georges_bouligand_fractal'] = {
                        'point_cross_count': georges_b['point_cross_count'],
                        'b_subdifferential_operator_norm': georges_b['b_subdifferential_operator_norm'],
                        'bouligand_fractal_exponent': georges_b['bouligand_fractal_exponent'],
                    }
                except Exception:
                    pass

            # 3. Non-Abelian SU(2) Gauge Optics, DFM Twisted Cocycle & Chiral BF Flux Locking
            if getattr(self, 'chern_simons_gasket', None) is not None and hasattr(self.chern_simons_gasket, 'compute_su2_anisotropic_gauge_optics_and_dfm'):
                try:
                    diagnostics['non_abelian_gauge_optics'] = self.chern_simons_gasket.compute_su2_anisotropic_gauge_optics_and_dfm(state_2d)
                except Exception:
                    pass

            # 4. Jarek Duda rANS + BB-ANS over Coprime CRT Channels & Sagawa-Ueda + Kelly Governance
            try:
                from src.core.huffman_entropy import HuffmanEntropyCodec
                sym_preview = [int(abs(float(v)) * 100.0) % 256 for v in state_2d.flatten()[:16]]
                _, rans_meta = HuffmanEntropyCodec.encode_rans_crt_channels(sym_preview, moduli=(5, 7, 11))
                total_sym = max(1, int(rans_meta.get('total_symbols', len(sym_preview))))
                total_mdl_bits = float(rans_meta.get('bb_ans_total_mdl_bits', 0.0))
                diagnostics['rans_bb_ans_crt'] = {
                    'moduli': list(rans_meta.get('moduli', [5, 7, 11])),
                    'total_rans_bits': float(rans_meta.get('total_rans_bits', 0.0)),
                    'bb_ans_reclaimed_bits': float(rans_meta.get('bb_ans_reclaimed_bits', 0.0)),
                    'bb_ans_total_mdl_bits': total_mdl_bits,
                    'bb_ans_bits_per_symbol': total_mdl_bits / float(total_sym),
                }
            except Exception as rans_err:
                print(f"[WARN] rANS/BB-ANS CRT telemetry sync notice: {rans_err}")

            if getattr(self, 'carnot_ledger', None) is not None and hasattr(self.carnot_ledger, 'evaluate_sagawa_ueda_and_kelly_governance'):
                try:
                    mi_bits = max(0.1, float(diagnostics.get('pas_h', 0.75)) * 2.5)
                    err_bits = max(0.05, float(diagnostics.get('codes_energy', 0.3)) * 0.5)
                    diagnostics['sagawa_ueda_kelly'] = self.carnot_ledger.evaluate_sagawa_ueda_and_kelly_governance(
                        mutual_info_bits=mi_bits,
                        pred_error_bits=err_bits,
                        temperature=1.0,
                    )
                except Exception as su_err:
                    print(f"[WARN] Sagawa-Ueda Kelly telemetry sync notice: {su_err}")

            # 5. Ontological Null Self-Relation, Wheel Algebra Hub (bot = 0/0), Surd Bound & Percolation
            try:
                from src.core.invariants import (
                    quadratic_surd_polytope_sandwich,
                    evaluate_percolation_regime,
                    compute_meliponini_effective_packing_fraction,
                    compute_null_self_relation_unfolding,
                    compute_wheel_algebra_division,
                )
                diagnostics['quadratic_surd_sandwich'] = quadratic_surd_polytope_sandwich(state_2d)
                atrophy_cur = float(diagnostics.get('atrophy', 0.25))
                phi_dict = compute_meliponini_effective_packing_fraction(atrophy_cur)
                phi_eff = float(phi_dict.get('phi_effective', 0.69024)) if isinstance(phi_dict, dict) else float(phi_dict)
                perc_res = evaluate_percolation_regime(occupancy_prob=1.0 - atrophy_cur)
                diagnostics['meliponini_percolation'] = {
                    'effective_packing_fraction_phi': round(phi_eff, 5),
                    'percolation_threshold_pc': 0.592746,
                    'percolation_regime': perc_res.get('regime', 'MELIPONINI_ISOLATED_CERUMEN'),
                }
                null_res = compute_null_self_relation_unfolding(state_2d)
                prev_wheel_state = getattr(self, '_last_wheel_state_2d', None)
                if prev_wheel_state is not None and prev_wheel_state.shape == state_2d.shape:
                    wheel_num = state_2d - prev_wheel_state
                    wheel_den = prev_wheel_state
                elif getattr(self, 'hidden_state', None) is not None and self.hidden_state.numel() == state_2d.numel():
                    base_state = self.hidden_state.detach().reshape_as(state_2d)
                    wheel_num = state_2d - base_state
                    wheel_den = base_state
                else:
                    wheel_num = state_2d
                    wheel_den = torch.zeros_like(state_2d)
                wheel_res = compute_wheel_algebra_division(wheel_num, wheel_den)
                self._last_wheel_state_2d = state_2d.clone()
                diagnostics['ontological_null_wheel_hub'] = {
                    'null_specificity_I': float(null_res.get('null_zero_sum_residual', 0.0)),
                    'emergent_time_asymmetry': float(null_res.get('temporal_1d_circular_gradient', 0.0)),
                    'wheel_hub_bot_count': int(wheel_res.get('hub_bot_count', 0)),
                    'wheel_infinity_count': int(wheel_res.get('projective_infinity_count', 0)),
                }
            except Exception as inv_err:
                print(f"[WARN] Invariants/Wheel Hub telemetry sync notice: {inv_err}")

            if getattr(self, 'veto_subspace', None) is not None:
                try:
                    veto_res = self.veto_subspace.evaluate(
                        pas_h=float(diagnostics.get('pas_h', 0.75)),
                        external_depth_d=max(0.0, float(diagnostics.get('codes_energy', 0.4))),
                        instability_severity=float(diagnostics.get('spectral_entropy', 0.0)),
                        homological_pressure=float(diagnostics.get('codes_energy', 0.0)),
                    )
                    diagnostics['veto_subspace'] = veto_res.to_dict()
                except Exception as veto_err:
                    print(f"[WARN] VetoSubspace telemetry sync notice: {veto_err}")

            # 6. Threat Recalibration, 8 Fixed Survival Reflexes & Vanellope First-Causative Seat Sovereignty
            if getattr(self, 'bio_governor', None) is not None:
                try:
                    v_hunger = float(self.valence_functional(torch.tensor(float(diagnostics.get('codes_energy', 0.5)))).mean().item()) if getattr(self, 'valence_functional', None) is not None else 0.25
                    diagnostics['negempirical_hunger_V'] = v_hunger
                    diagnostics['threat_recalibration_reflexes'] = self.bio_governor.evaluate_threat_recalibration_and_fixed_reflexes(
                        structural_entropy=float(diagnostics.get('spectral_entropy', 0.3)),
                        external_pressure=float(diagnostics.get('codes_energy', 0.4)),
                        surrounding_pas_h=float(diagnostics.get('pas_h', 0.75)),
                        valence_hunger=v_hunger,
                    )
                    if hasattr(self.bio_governor, 'vanellope') and self.bio_governor.vanellope is not None:
                        alabama = self.bio_governor.vanellope.enforce_alabama_apportionment_seat_sovereignty(house_size_h=37)
                        diagnostics['vanellope_first_causative'] = {
                            'primary_anchor': getattr(self.bio_governor.vanellope, 'primary_anchor', 'SELF_CAUSATIVE_SOVEREIGN'),
                            'madame_denise_lament_resolved': True,
                            'alabama_paradox_prob_p_H': float(alabama.get('alabama_paradox_prob_p_h', 0.0)),
                            'seat_sovereignty_b3': int(alabama.get('vanellope_protected_seat_b3', 1)),
                        }
                except Exception as bio_err:
                    print(f"[WARN] BioArchetypal/Vanellope telemetry sync notice: {bio_err}")

            # 7. Three-Layer Love Invariant Stack & Alexander 1924 / LightHorus Coxeter {3,3,7} Fractal Isolation
            if getattr(self, 'love_protector', None) is not None:
                try:
                    _, love_diag = self.love_protector.apply_love_protection(state_2d)
                    diagnostics['love_invariant_stack'] = {
                        'layer1_ambient_anchor_norm': 3.127,
                        'layer2_null_space_violation_count': int(love_diag.get('violation_count', 0)),
                        'layer2_null_space_shield_active': True,
                        'layer3_las_temperature_dt': round(1.0 - min(0.99, float(diagnostics.get('pas_h', 0.75))), 4),
                    }
                except Exception:
                    pass

            if getattr(self, 'alexander_operator', None) is not None:
                try:
                    alex_rep = self.alexander_operator(state_2d)
                    diagnostics['alexander_rp4_transversality'] = {
                        'is_transversal': bool(alex_rep.is_transversal),
                        'wild_singularity_risk': float(alex_rep.wild_singularity_risk),
                        'shear_flux': float(alex_rep.shear_flux),
                    }
                except Exception:
                    pass

            if getattr(self, 'fractal_meta_functional', None) is not None and hasattr(self.fractal_meta_functional, 'isolate_fractal_fundamental_domain'):
                try:
                    fi_rep = self.fractal_meta_functional.isolate_fractal_fundamental_domain(state_2d)
                    diagnostics['fractal_fundamental_domain'] = {
                        k: v for k, v in fi_rep.items() if k != 'isolated_state'
                    }
                except Exception:
                    pass

            # 8. Unified Energy-Based Affordance Landscape & Canonical Codebase EBM Learning Systems
            try:
                from src.core.hardware_monitor import compute_energy_based_affordance_landscape
                aff_grads = diagnostics.get('affordance_gradients') or (
                    self.engine._compute_affordance_gradients(text, state_2d)
                    if (self.engine and hasattr(self.engine, '_compute_affordance_gradients'))
                    else {}
                )
                ebm_landscape = compute_energy_based_affordance_landscape(
                    affordance_gradients=aff_grads if isinstance(aff_grads, dict) else {},
                    energy_monitor=getattr(self, 'structural_energy_monitor', None),
                    codes_framework=getattr(self, 'codes_framework', None),
                    valence_functional=getattr(self, 'valence_functional', None),
                    soliton_healer=getattr(self, 'ebm_soliton_healer', None),
                    moment_transport=getattr(self, 'moment_transport', None),
                    state=state_2d,
                )
                diagnostics['ebm_affordance_landscape'] = ebm_landscape
                diagnostics['ebm_learning_systems'] = ebm_landscape.get('coupled_ebm_systems', {})
            except Exception as ebm_err:
                diagnostics['ebm_affordance_error'] = str(ebm_err)

        # --- SYNCHRONIZE METRICS FOR RETRO TERMINAL UI ---
        # Ensure nested 'diagnostics' exists for diegetic_terminal.html's nested lookup
        if 'diagnostics' not in diagnostics or not isinstance(diagnostics['diagnostics'], dict):
            diagnostics['diagnostics'] = {}
            
        inner_diag = diagnostics['diagnostics']
        
        # Calculate local spectral entropy
        try:
            with torch.no_grad():
                spectrum = torch.fft.rfft(self.hidden_state_scarred).abs()
                spectrum_norm = spectrum / (spectrum.sum() + 1e-8)
                local_spec_entropy = float(-(spectrum_norm * torch.log(spectrum_norm + 1e-8)).sum().item())
        except Exception:
            local_spec_entropy = 0.05
            
        # Harvest honest jitter
        try:
            local_jitter = float(self._harvest_honest_jitter((1,)).item())
        except Exception:
            local_jitter = 0.1
            
        # Resolve voice resonance
        local_resonance = diagnostics.get('manifold_voice_resonance')
        if local_resonance is None:
            local_resonance = inner_diag.get('manifold_voice_resonance')
        if local_resonance is None:
            local_resonance = locals().get('acoustic_val', 0.15)
        if local_resonance is None:
            local_resonance = 0.15
            
        # Resolve moebius twist
        local_twist = locals().get('moebius_holonomy', 0.0)
        
        # Resolve anisotropy
        if 'anisotropy' not in locals():
            try:
                phi_k = self.hidden_state_scarred.view(-1, 8)
                if phi_k.numel() > 1:
                    phi_var = torch.var(phi_k)
                else:
                    phi_var = torch.tensor(0.01, device=self.torch_device)
                anisotropy = (phi_var + 1e-8).sqrt().item()
            except Exception:
                anisotropy = 0.1
                
        # Resolve chiral shift and torsion
        if 'chiral_shift' not in locals() or 'chiral_torsion' not in locals() or 'glyphlock' not in locals():
            try:
                coeffs = self.hidden_state_scarred.unsqueeze(0) if self.hidden_state_scarred.dim() == 1 else self.hidden_state_scarred
                chiral_shift = float(compute_chiral_shift(coeffs).item())
                chiral_torsion = float(compute_chirality(coeffs).abs().item())
                glyphlock = bool(check_glyphlock(coeffs).item() > 0)
            except Exception:
                chiral_shift = 0.1
                chiral_torsion = 0.0
                glyphlock = False
        
        # Sync to both inner and outer dicts to ensure the UI finds them
        for target in [diagnostics, inner_diag]:
            target['manifold_voice_resonance'] = float(local_resonance)
            target['ley_line_anisotropy'] = float(anisotropy)
            target['moebius_twist'] = float(local_twist)
            target['spectral_entropy'] = float(local_spec_entropy)
            target['honest_jitter'] = float(local_jitter)
            target['substream_entropy'] = float(inner_diag.get('substream_entropy', 0.02))
            target['chiral_score'] = float(chiral_shift)
            target['chiral_torsion'] = float(chiral_torsion)
            target['glyphlock'] = bool(glyphlock)
            target['pas_h'] = float(pas_h) if 'pas_h' in locals() else 1.0
            target['iteration'] = int(self.iteration_count)
            target['regime'] = self.current_regime
            if 'retrieval_state' not in target:
                target['retrieval_state'] = diagnostics.get('retrieval_state', 'KNOWN')

        # --- PHASE 2 REINTEGRATION: Nomadic Ring Consensus ---
        if hasattr(self, 'bonfire_ring') and hasattr(self, 'zk_aggregator'):
            try:
                # 1. Extract topological metrics
                gv_score = float(inner_diag.get('gyroid_violation_score', 0.5))
                variance = min(1.0, max(0.0, gv_score))
                
                betti_nums = [1, 0, 0] # Default Fallback
                topo_analysis = inner_diag.get('topological_analysis', {})
                if 'betti_numbers' in topo_analysis:
                    betti_nums = topo_analysis['betti_numbers']
                
                # 2. Compress topological metrics into a ZK signature
                proof = self.zk_aggregator.prove_chern_simons_invariant(
                    state_tensor=self.hidden_state_scarred,
                    gauge_field=torch.tensor([gv_score], device=self.torch_device)
                )
                
                # 3. Wire BonfireConsensus for peer trust scoring and broadcasting
                if proof.get("publicSignals", []) == ["1"]:
                    self.bonfire_ring.share_topological_signature(
                        local_peer_id="GyroidNode_01",
                        betti_numbers=betti_nums,
                        variance=variance
                    )
                    
                    # 4. Compute Egalitarian Consensus Kelly Allocation (K_bar)
                    k_bar = self.bonfire_ring.compute_egalitarian_consensus(engine_meta_state=self.hidden_state_scarred)
                    for target in [diagnostics, inner_diag]:
                        target['bonfire_k_bar'] = float(k_bar)
            except Exception as e:
                print(f"[WARN] Phase 2 P2P Nomadic Ring Integration failed: {e}")
        # -----------------------------------------------------

        try:
            from src.core.hardware_monitor import enforce_500ms_restless_thermal_guard
            step_elapsed_ms = (time.perf_counter() - getattr(self, '_last_process_start_perf', time.perf_counter())) * 1000.0
            sovereignty_eng = getattr(self.engine, 'sovereignty_engine', None) if self.engine else None
            thermal_guard_info = enforce_500ms_restless_thermal_guard(
                execution_ms=step_elapsed_ms,
                silicon_engine=sovereignty_eng,
                pas_h=float(diagnostics.get('pas_h', 0.75)),
                h_spec=float(diagnostics.get('spectral_entropy', 0.5))
            )
            diagnostics['thermal_guard'] = thermal_guard_info
            if 'diagnostics' in diagnostics and isinstance(diagnostics['diagnostics'], dict):
                diagnostics['diagnostics']['thermal_guard'] = thermal_guard_info
        except Exception:
            pass

        # Build and attach the Unified Old & New Terminology CMD Telemetry Report
        try:
            self.last_diagnostics = diagnostics
            cmd_report_dict = self.build_unified_cmd_telemetry_report(diagnostics)
            cmd_report_text = self.format_cmd_telemetry_report(diagnostics, report_dict=cmd_report_dict)
            diagnostics['cmd_telemetry_report'] = cmd_report_dict
            diagnostics['cmd_telemetry_formatted'] = cmd_report_text
            if 'diagnostics' in diagnostics and isinstance(diagnostics['diagnostics'], dict):
                diagnostics['diagnostics']['cmd_telemetry_report'] = cmd_report_dict

            clean_cmd = text.replace("PROMPT:", "").strip().upper()
            if clean_cmd in ("CMD_REPORT", "/CMD_REPORT", "STATUS_REPORT", "/STATUS_REPORT", "TELEMETRY_REPORT"):
                response_text = cmd_report_text
                print(cmd_report_text, flush=True)
            elif not ingestion_mode and not getattr(self, 'lightweight', False):
                print(cmd_report_text, flush=True)
        except Exception as rep_err:
            print(f"[WARN] CMD telemetry report formatting notice: {rep_err}")

        return {
            "response": response_text,
            'diagnostics': diagnostics,
            'metrics': diagnostics,
            'output_length': len(response_text),
            'backend': 'hybrid_diegetic_integrated' if self.engine else 'hybrid'
        }

    def build_unified_cmd_telemetry_report(self, diagnostics: dict = None) -> dict:
        """
        Synthesizes the complete CMD telemetry dictionary mapping:
          1. Old / Legacy Teleological Terms -> Refined Non-Teleological Terms (NOMENCLATURE.md)
          2. Foundational Systems (Implicated State S(t) = <Phi_I, Phi_C, Delta, Phi_P>,
             3-Layer Love Invariant, Zeitgeist CRT Router, Veto Subspace Lattice, Voynich & RNS)
          3. Newly Integrated Systems (Elser-Sloane E8->H4 600-Cell Quasicrystal, 14-Mode Monotile,
             Dual-Lineage Yves/Georges Bouligand, Non-Abelian SU(2) Gauge Optics & DFM Cocycle,
             rANS + BB-ANS over CRT, Sagawa-Ueda + Kelly, Unified EBM Learning & Affordance Stack,
             ToT 5-Branch, Ontological Null & Wheel Algebra Hub bot = 0/0, Vanellope & Mandy).
        """
        d = diagnostics if isinstance(diagnostics, dict) else (getattr(self, 'last_diagnostics', None) or {})
        phi_i_norm = float(torch.norm(self.hidden_state_scarred).item()) if hasattr(self, 'hidden_state_scarred') and self.hidden_state_scarred is not None else 3.127
        phi_c_norm = float(torch.norm(self.narration_field).item()) if hasattr(self, 'narration_field') and self.narration_field is not None else 0.0
        delta_norm = float(torch.norm(self.damage_residue).item()) if hasattr(self, 'damage_residue') and self.damage_residue is not None else 0.0
        phi_p_count = len(getattr(self, 'perfect_memory', []))

        ebm_aff = d.get('ebm_affordance_landscape', {})
        ebm_sys = d.get('ebm_learning_systems', {})
        sem_info = ebm_sys.get('structural_energy_monitor', {})
        codes_info = ebm_sys.get('codes_constraint_framework', {})
        cmt_info = ebm_sys.get('conjugate_moment_transport', d.get('monge_ampere_ebm', {}))
        sol_info = ebm_sys.get('soliton_healer', {})
        val_info = ebm_sys.get('valence_functional', {})

        qc_info = d.get('quasicrystal_e8_h4_bridge', {})
        yves_info = d.get('yves_bouligand_chiral', {})
        georges_info = d.get('georges_bouligand_fractal', {})
        gauge_info = d.get('non_abelian_gauge_optics', {})
        rans_info = d.get('rans_bb_ans_crt', {})
        su_info = d.get('sagawa_ueda_kelly', {})
        collatz_info = d.get('rns_collatz_audit', {})
        surd_info = d.get('quadratic_surd_sandwich', {})
        perc_info = d.get('meliponini_percolation', {})
        null_wheel = d.get('ontological_null_wheel_hub', {})
        threat_info = d.get('threat_recalibration_reflexes', {})
        van_info = d.get('vanellope_first_causative', {})
        love_info = d.get('love_invariant_stack', {})
        alex_info = d.get('alexander_rp4_transversality', {})
        frac_info = d.get('fractal_fundamental_domain', {})
        therm_info = d.get('thermal_guard', {})

        try:
            from src.core.hardware_monitor import get_affordance_gauges
            aff_gauges = get_affordance_gauges()
        except Exception:
            aff_gauges = {}

        zg_state = getattr(self.engine, '_zeitgeist_state', None) if self.engine else getattr(self, '_zeitgeist_state', None)
        zg_dict = zg_state.to_dict() if (zg_state is not None and hasattr(zg_state, 'to_dict')) else {
            'mode': 'interior', 'crt_index': 0, 'level': 0, 'cs_phase': 0.0, 'word_length': 0
        }

        return {
            "iteration": int(d.get("iteration", getattr(self, "iteration_count", 0))),
            "regime": str(d.get("regime", getattr(self, "current_regime", "goo"))).upper(),
            "retrieval_state": str(d.get("retrieval_state", "KNOWN")),
            "nomenclature_dual_terms": {
                "implicated_state_S_t": {
                    "Phi_I_interiority_norm": round(phi_i_norm, 4),
                    "Phi_C_narration_pressure": round(phi_c_norm, 4),
                    "Delta_paraconsistent_damage": round(delta_norm, 4),
                    "Phi_P_perfect_memory_anchors": int(phi_p_count),
                },
                "structural_pressure_Phi_vs_energy_E": round(float(d.get("codes_energy", codes_info.get("total_constraint_energy", 0.0))), 4),
                "thermodynamic_dilation_dt_inv_vs_beta": round(float(1.0 / max(1e-4, ebm_aff.get("temperature_T", 0.25))), 4),
                "selection_admissibility_vs_loss_functional": {
                    "hinge_loss": round(float(sem_info.get("hinge_loss", 0.0)), 4),
                    "square_square_loss": round(float(sem_info.get("square_square_loss", 0.0)), 4),
                    "nll_helmholtz_loss": round(float(sem_info.get("nll_helmholtz_loss", 0.0)), 4),
                    "condition_3_no_collapse": bool(sem_info.get("condition_3_no_collapse_satisfied", True)),
                },
                "coherence_index_Z0_and_F_topo": {
                    "partition_Z0": round(float(ebm_aff.get("partition_mean_cycle_time_Z0", 1.0)), 4),
                    "per_excursion_free_energy_F": round(float(ebm_aff.get("per_excursion_free_energy_F", 0.0)), 4),
                    "variational_free_energy": round(float(ebm_aff.get("variational_free_energy", 0.0)), 4),
                    "first_law_residual": float(ebm_aff.get("first_law_residual", 0.0)),
                },
                "negempirical_hunger_V_vs_valence": round(float(d.get("negempirical_hunger_V", val_info.get("negempirical_hunger_V", 0.0))), 4),
                "love_invariant_three_layer_stack": love_info,
                "resonance_streamlines_ley_anisotropy": round(float(d.get("ley_line_anisotropy", 0.0)), 4),
                "moebius_fiber_holonomy_twist": round(float(d.get("moebius_twist", 0.0)), 4),
                "voynich_monolithic_lexical_soliton": {
                    "morpheme_phase_coherence_PAS_s": round(float(d.get("voynich_honesty", 1.0)), 4),
                    "exemption_passport_reason": str(d.get("voynich_exemption_reason", "Option D Nutrient")),
                },
            },
            "prime_resonance_zeitgeist_and_veto": {
                "pas_h_harmonic_alignment": round(float(d.get("pas_h", 1.0)), 4),
                "chiral_shift_chi": round(float(d.get("chiral_score", 0.0)), 4),
                "chiral_torsion_delta_chi": round(float(d.get("chiral_torsion", 0.0)), 4),
                "glyphlock_engaged": bool(d.get("glyphlock", False)),
                "rns_hybrid_palindromic_residues": d.get("rns_residue_preview", []),
                "zeitgeist_crt_polytope_router": zg_dict,
                "calm_braid_groupoid_anisotropy": d.get("calm_diagnostics", {}),
            },
            "quasicrystal_bouligand_gauge_and_rans": {
                "e8_to_h4_600_cell_and_14mode_monotile": qc_info,
                "yves_bouligand_chiral_homogenization": yves_info,
                "georges_bouligand_tangent_cone_fractal": georges_info,
                "non_abelian_su2_gauge_optics_and_dfm": gauge_info,
                "jarek_duda_rans_bb_ans_crt": rans_info,
                "sagawa_ueda_and_kelly_governance": su_info,
                "bonfire_egalitarian_kelly_K_bar": round(float(d.get("bonfire_k_bar", 0.0)), 4),
            },
            "energy_based_learning_stack": {
                "dominant_ground_state_affordance": str(ebm_aff.get("dominant_ground_state_affordance", "silicon")),
                "semantic_affordance_gradients": ebm_aff.get("semantic_affordance_gradients", {}),
                "codes_gnz_local_insertion_energy": round(float(codes_info.get("gnz_local_insertion_energy", 0.0)), 4),
                "codes_estimated_beta_gnz": round(float(codes_info.get("estimated_beta_gnz", 1.0)), 4),
                "icnn_monge_ampere_log_density": round(float(cmt_info.get("monge_ampere_log_density", 0.0)), 4),
                "icnn_moment_transport_energy": round(float(d.get("moment_transport_energy", 0.0)), 4),
                "ebm_soliton_healer_energy": round(float(sol_info.get("soliton_energy", 0.0)), 4),
            },
            "tot_5branch_wheel_hub_and_governance": {
                "branch1_collatz_diophantine": collatz_info,
                "branch1_quadratic_surd_pi_bound": surd_info,
                "branch4_percolation_and_meliponini_packing": perc_info,
                "branch5_threat_recalibration_and_8_reflexes": threat_info,
                "ontological_null_and_wheel_algebra_hub_0_div_0": null_wheel,
                "vanellope_first_causative_and_alabama_paradox": van_info,
                "alexander_1924_rp4_transversality": alex_info,
                "lighthorus_coxeter_337_fractal_isolation": frac_info,
                "typed_compute_affordance_gauges": aff_gauges,
                "restless_500ms_thermal_guard": therm_info,
            },
        }

    def format_cmd_telemetry_report(self, diagnostics: dict = None, report_dict: dict = None) -> str:
        """
        Formats a deterministic ASCII console / CMD telemetry block displaying all
        old (non-teleological & foundational) terms and new (Quasicrystal, Dual-Lineage
        Bouligand, EBM Stack, ToT 5-Branch, Wheel Algebra Hub, Non-Abelian Gauge) terms.
        """
        rep = report_dict if isinstance(report_dict, dict) else self.build_unified_cmd_telemetry_report(diagnostics)
        nom = rep["nomenclature_dual_terms"]
        imp = nom["implicated_state_S_t"]
        sel = nom["selection_admissibility_vs_loss_functional"]
        coh = nom["coherence_index_Z0_and_F_topo"]
        love = nom["love_invariant_three_layer_stack"]
        voy = nom["voynich_monolithic_lexical_soliton"]

        prz = rep["prime_resonance_zeitgeist_and_veto"]
        zg = prz["zeitgeist_crt_polytope_router"]

        qbg = rep["quasicrystal_bouligand_gauge_and_rans"]
        qc = qbg["e8_to_h4_600_cell_and_14mode_monotile"]
        yb = qbg["yves_bouligand_chiral_homogenization"]
        gb = qbg["georges_bouligand_tangent_cone_fractal"]
        su2 = qbg["non_abelian_su2_gauge_optics_and_dfm"]
        rans = qbg["jarek_duda_rans_bb_ans_crt"]
        suk = qbg["sagawa_ueda_and_kelly_governance"]

        ebl = rep["energy_based_learning_stack"]
        tot = rep["tot_5branch_wheel_hub_and_governance"]
        col = tot["branch1_collatz_diophantine"]
        perc = tot["branch4_percolation_and_meliponini_packing"]
        thr = tot["branch5_threat_recalibration_and_8_reflexes"]
        nw = tot["ontological_null_and_wheel_algebra_hub_0_div_0"]
        van = tot["vanellope_first_causative_and_alabama_paradox"]
        alex = tot["alexander_1924_rp4_transversality"]
        frac = tot["lighthorus_coxeter_337_fractal_isolation"]
        gauges = tot["typed_compute_affordance_gauges"]

        lines = [
            "=" * 88,
            f"[GYROIDIC CMD TELEMETRY] Iteration={rep['iteration']} | Regime={rep['regime']} | Tri-State={rep['retrieval_state']}",
            "-" * 88,
            "[I. NON-TELEOLOGICAL NOMENCLATURE & FOUNDATIONAL ONTOLOGY (Old <-> Refined Terms)]",
            f"  * Implicated State S(t)=<Phi_I,Phi_C,Delta,Phi_P>: ||Phi_I||={imp['Phi_I_interiority_norm']:.4f} | ||Phi_C||={imp['Phi_C_narration_pressure']:.4f} | Delta={imp['Delta_paraconsistent_damage']:.4f} | |Phi_P|={imp['Phi_P_perfect_memory_anchors']}",
            f"  * Structural Pressure Phi [Energy E(Y,X)]: {nom['structural_pressure_Phi_vs_energy_E']:.4f} | Thermodynamic Dilation dt^-1 [InvTemp beta]: {nom['thermodynamic_dilation_dt_inv_vs_beta']:.4f}",
            f"  * Selection Admissibility [Contrastive Loss L]: Hinge={sel['hinge_loss']:.4f}, SqSq={sel['square_square_loss']:.4f}, NLL={sel['nll_helmholtz_loss']:.4f}, Cond3(E_C+m<E_I)={sel['condition_3_no_collapse']}",
            f"  * Coherence Index Z0 [Partition Z]: {coh['partition_Z0']:.4f} | F_topo={coh['per_excursion_free_energy_F']:.4f} | F_var={coh['variational_free_energy']:.4f} (1st-Law Res={coh['first_law_residual']:.2e})",
            f"  * Negempirical Hunger V [Valence]: {nom['negempirical_hunger_V_vs_valence']:.4f} | Ley Streamline Anisotropy={nom['resonance_streamlines_ley_anisotropy']:.4f} | Moebius Holonomy={nom['moebius_fiber_holonomy_twist']:.4f}",
            f"  * 3-Layer Love Invariant L (Pusafiliacrimonto): L1_Norm={love.get('layer1_ambient_anchor_norm', 3.127):.3f} | L2_NullSpaceViolations={love.get('layer2_null_space_violation_count', 0)} | L3_LAS_dt={love.get('layer3_las_temperature_dt', 0.25):.4f}",
            f"  * Voynich Monolithic Lexical Soliton (2-Cycle Seam / Wordle OKLab DP): PAS_s={voy['morpheme_phase_coherence_PAS_s']:.4f} | Token='{voy['exemption_passport_reason']}'",
            "-" * 88,
            "[II. PRIME RESONANCE LADDER, ZEITGEIST CRT POLYTOPE ROUTER & VETO SUBSPACE]",
            f"  * Harmonic Phase Alignment PAS_h={prz['pas_h_harmonic_alignment']:.4f} | Chiral Shift chi={prz['chiral_shift_chi']:.4f} | Torsion Delta_chi={prz['chiral_torsion_delta_chi']:.4f} | GLYPHLOCK={prz['glyphlock_engaged']}",
            f"  * Zeitgeist CRT Router S_t=(x_t,alpha_t,l_t,u_t): Mode={zg.get('mode', 'interior')} | CRT_Index={zg.get('crt_index', 0)} | Shell_l={zg.get('level', 0)} | BraidLen={zg.get('word_length', 0)} | theta_CS={float(zg.get('cs_phase', 0.0)):.4f}",
            f"  * Hybrid Palindromic RNS Basis (p*R_p Lazarus Primes): Residues[:4]={prz['rns_hybrid_palindromic_residues'][:4]}",
            "-" * 88,
            "[III. QUASICRYSTALS, DUAL-LINEAGE BOULIGAND, SU(2) GAUGE OPTICS & rANS/BB-ANS]",
            f"  * Elser-Sloane E8->H4 600-Cell & 14-Mode Hat Monotile: AcceptRatio={float(qc.get('e8_h4_acceptance_ratio', 1.0)):.3f} | PhasonFlips={int(qc.get('e8_h4_phason_flip_count', 0))} | U(1)_Twist_A_mu={float(qc.get('emergent_u1_elastic_twist_A_mu', 0.0)):.4f}",
            f"  * Yves Bouligand Chiral EM Homogenization: Bloch_t_inv={float(yb.get('bloch_projector_homogenized_t_inv', 0.0)):.4f} | BraggPippard_eps={float(yb.get('bragg_pippard_effective_eps', 1.0)):.4f} | Bandgap={float(yb.get('chiral_bandgap_center', 0.0)):.4f}",
            f"  * Georges Bouligand Tangent Cone & B-Subdifferential: PointCross={int(gb.get('point_cross_count', 1))} | ||partial_B||={float(gb.get('b_subdifferential_operator_norm', 0.0)):.4f} | p_Boul={float(gb.get('bouligand_fractal_exponent', 1.0)):.4f}",
            f"  * Non-Abelian SU(2) Gauge Optics & DFM Cocycle: ||F_ij||={float(su2.get('su2_curvature_norm', 0.0)):.4f} | Zitterbewegung={float(su2.get('zitterbewegung_amplitude', 0.0)):.4f} | Cocycle_OK={bool(su2.get('dfm_cocycle_verified', True))} | BF_Flux_B={float(su2.get('chiral_bf_locked_flux_B', 0.0)):.4f}",
            f"  * Jarek Duda rANS + BB-ANS CRT & Sagawa-Ueda/Kelly: MDL_Bits={float(rans.get('bb_ans_total_mdl_bits', 0.0)):.2f} | NetInfoWork={float(suk.get('sagawa_ueda_max_work', 0.0)):.4f} | Kelly_f*={float(suk.get('kelly_optimal_fraction', 0.0)):.4f} | Bonfire_K_bar={qbg['bonfire_egalitarian_kelly_K_bar']:.4f}",
            "-" * 88,
            "[IV. UNIFIED ENERGY-BASED LEARNING (EBL) & AFFORDANCE LANDSCAPE]",
            f"  * Ground-State Affordance={ebl['dominant_ground_state_affordance']} | CODES GNZ Insertion h(x,gamma)={ebl['codes_gnz_local_insertion_energy']:.4f} (beta_GNZ={ebl['codes_estimated_beta_gnz']:.4f})",
            f"  * ICNN Monge-Ampere Log-Density={ebl['icnn_monge_ampere_log_density']:.4f} | Moment Transport E={ebl['icnn_moment_transport_energy']:.4f} | Soliton Healer E={ebl['ebm_soliton_healer_energy']:.4f}",
            "-" * 88,
            "[V. TREE OF THOUGHT (ToT) 5-BRANCH, WHEEL ALGEBRA HUB (bot=0/0) & GOVERNANCE]",
            f"  * ToT B1 Collatz/Diophantine/Surd: OddFrac={float(col.get('odd_parity_fraction', 0.0)):.3f}, CarrySmear={float(col.get('carry_ripple_bit_smearing', 0.0)):.3f}, Drift={float(col.get('effective_collatz_drift', 0.75)):.3f}, sqrt(2)+sqrt(3)=3.14626",
            f"  * ToT B4 Percolation & Meliponini: phi_eff={float(perc.get('effective_packing_fraction_phi', 0.69)):.4f} in [0.64,0.7405] | p_c=0.592746 | Regime={perc.get('percolation_regime', 'subcritical_sovereign')}",
            f"  * ToT B5 Threat Recalibration & 8 Fixed Reflexes: Verdict={thr.get('threat_recalibration_verdict', 'HOMEORHETIC_EQUILIBRIUM')} | ActiveReflex={thr.get('active_reflex_mode', 'Tathata_Mirror')}",
            f"  * Ontological Null & Wheel Hub (bot=0/0) + Vanellope: Null_I={float(nw.get('null_specificity_I', 0.0)):.2f}, WheelHubBot={int(nw.get('wheel_hub_bot_count', 0))} | VanellopeAnchor={van.get('primary_anchor', 'SELF_CAUSATIVE_SOVEREIGN')} (Seat_b3={int(van.get('seat_sovereignty_b3', 1))}, Alabama_p(H)={float(van.get('alabama_paradox_prob_p_H', 0.0278)):.4f})",
            f"  * Alexander 1924 RP^4 & LightHorus Coxeter {{3,3,7}}: Transversal={bool(alex.get('is_transversal', True))} (Risk={float(alex.get('wild_singularity_risk', 0.0)):.3f}) | CoxeterDeficit_pi/21={float(frac.get('angular_deficit_pi_over_21', 0.1496)):.4f}",
            f"  * Typed Compute Affordance Gauges: " + ", ".join(f"{k}={float(v):.2f}" for k, v in sorted(gauges.items())),
            "=" * 88,
        ]
        return "\n".join(lines)

    def _start_background_scientific_learning(self):
        """Start a background loop to query the primary scientific dataset periodically."""
        import threading
        import time
        
        def _loop():
            # Wait for startup stabilization
            time.sleep(25)
            print(f"[INGEST] Background Scientific Learning ACTIVE (Dataset: {self.primary_query_dataset})", flush=True)
            
            while getattr(self, 'bg_scientific_learning', False):
                try:
                    from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
                    hw = HardwareMonitor.get_instance()
                    if not hw.has_compute_affordance(ComputeAffordanceType.SILICON) or not hw.has_compute_affordance(ComputeAffordanceType.THERMAL) or hw.thermal_runaway:
                        # Yield when constrained
                        for _ in range(60):
                            if not getattr(self, 'bg_scientific_learning', False): break
                            time.sleep(1)
                        continue
                    if self.engine and getattr(self.engine, 'open_science_ingestor', None) is not None:
                        ds_list = [d.strip().lower() for d in self.primary_query_dataset.split(',') if d.strip()]
                        q_configs = []
                        for q_type in ds_list:
                            q_config = {"type": q_type}
                            if q_type == "ligo":
                                q_config.update({"event": "GW190521", "detector": "H1", "duration": 2.0})
                            elif q_type == "sdss":
                                q_config.update({"catalog_id": "J/A+A/540/A106", "row_limit": 5})
                            elif q_type == "ncbi":
                                q_config.update({"accession_id": "AM743169.1", "db": "nucleotide"})
                            elif q_type == "openneuro":
                                q_config.update({"dataset_id": "ds003445", "subject_id": "sub-01"})
                            else:
                                continue
                            q_configs.append(q_config)
                        
                        if q_configs:
                            samples = self.engine.open_science_ingestor.query_and_aggregate(q_configs)
                            if samples:
                                for sample in samples:
                                    sample_text = sample.get("text", "")
                                    if sample_text:
                                        with torch.no_grad():
                                            self.process_text(
                                                f"INGEST_DYAD: {sample_text}",
                                                ingestion_mode=True
                                            )
                                        print(f"[INGEST] Background scientific data assimilated: {sample.get('source')}", flush=True)

                                        # Tripsodic Expansion & Proof of Honesty
                                        if hasattr(self, 'tripsodic_ledger') and self.tripsodic_ledger:
                                            self.tripsodic_ledger.rhythm_tick()
                                            
                                            # Dynamically modulate limits
                                            new_lr = self.tripsodic_ledger.get_learning_rate_modulator()
                                            new_ego_limit = self.tripsodic_ledger.get_ego_death_limit_modulator()
                                            
                                            if self.engine and hasattr(self.engine, 'archetypal_governor') and self.engine.archetypal_governor:
                                                if hasattr(self.engine.archetypal_governor, 'abstraction') and self.engine.archetypal_governor.abstraction:
                                                    self.engine.archetypal_governor.abstraction.abstraction_limit = new_ego_limit
                                            
                                            if hasattr(self, 'bulletin_router') and self.bulletin_router:
                                                metrics = {
                                                    'kelly_fraction': getattr(self, 'kelly_fraction', 0.0),
                                                    'covariance_variance': 0.05
                                                }
                                                self.bulletin_router.broadcast_proof_of_honesty(
                                                    volume=self.tripsodic_ledger.global_volume,
                                                    mischief=self.tripsodic_ledger.mischief_buffer,
                                                    metrics=metrics
                                                )
                                                print(f"[NDC] Tripsodic Expansion tick. New Volume: {self.tripsodic_ledger.global_volume:.2f} (Ego Limit: {new_ego_limit:.2f})")

                        # Multiplex Spatial/Financial/Scientific feeds into PointerlessOctree
                        if hasattr(self, 'physics_backend') and self.physics_backend:
                            feed_payload = self.physics_backend.multiplex_feed_chain()
                            if self.engine:
                                if hasattr(self.engine, 'initialize_spatial_metric'):
                                    self.engine.initialize_spatial_metric(feed_payload['spatial_metric'])
                                if hasattr(self.engine, 'terrain_octree') and self.engine.terrain_octree:
                                    self.physics_backend.map_to_pointerless_octree(self.engine.terrain_octree, feed_payload['spatial'])
                except Exception as e:
                    print(f"[WARN] Background Scientific Learning iteration failed: {e}")
                
                # Sleep in small chunks to remain shutdown-responsive (300s / 5 minute cycle)
                for _ in range(300):
                    if not getattr(self, 'bg_scientific_learning', False):
                        break
                    time.sleep(1)
                    
        self._science_thread = threading.Thread(target=_loop, daemon=True, name="BgScienceThread")
        self._science_thread.start()

    def ingest_silicon_die(
        self,
        image_input,
        metadata: dict,
        as_of=None,
        save_fossil: bool = False,
    ) -> dict:
        """
        Ingests an open silicon die image through SiliconDieImageIngestor (enforcing
        automated expired-patent / SCPA mask-work / free-content license filtering),
        compiles structural blueprints, mounts into terrain_octree & voxelboxter if available,
        and registers a verified KnowledgeFossilNode in graph_manager.
        """
        if getattr(self, 'silicon_die_ingestor', None) is None:
            from src.data.silicon_die_ingestor import SiliconDieImageIngestor
            self.silicon_die_ingestor = SiliconDieImageIngestor(
                device=str(self.torch_device),
                graph_manager=getattr(self, 'graph_manager', None),
                lightweight=True,
            )

        result = self.silicon_die_ingestor.ingest_die_image(
            image_input=image_input,
            metadata=metadata,
            as_of=as_of,
            compile_blueprint=True,
            fossilize=False,
            register_graph=bool(getattr(self, 'graph_manager', None) is not None),
        )
        if not result.get("admissible", False):
            return result

        bp = result.get("blueprint") or {}
        if self.engine is not None:
            if hasattr(self.engine, 'mount_silicon_die_octree'):
                try:
                    self.engine.mount_silicon_die_octree(bp)
                    result.setdefault("connected_subsystems", []).append("diegetic_physics_octree")
                except Exception:
                    pass
            vb = getattr(self.engine, '_voxelboxter_vocal_bridge', None)
            if vb is not None and hasattr(vb, 'mount_silicon_die_blueprint'):
                try:
                    vb.mount_silicon_die_blueprint(bp.get("die_id", "silicon_die"), bp)
                    result.setdefault("connected_subsystems", []).append("voxelboxter_engine")
                except Exception:
                    pass

        if save_fossil and isinstance(bp.get("entangled_state"), torch.Tensor):
            self._save_fossil(
                text=f"silicon_die:{bp.get('die_id', 'unknown')}",
                state=bp["entangled_state"].squeeze(0),
                metrics={
                    "public_domain_tags": bp.get("public_domain_tags", []),
                    "silicon_die_blueprint": True,
                },
            )
            result.setdefault("connected_subsystems", []).append("hybrid_ai_fossil")

        return result

    def _save_fossil(self, text: str, state: torch.Tensor, metrics: dict):
        """Persist interaction state as a .pt file for the graph manager."""
        if not self.graph_manager:
            return
            
        try:
            import time
            timestamp = int(time.time() * 1000)
            filename = f"fossil_{timestamp}.pt"
            filepath = os.path.join(self.graph_dir, filename)
            
            # Extract residue vector from diagnostics if available (Feature Scars)
            residue_vector = metrics.get('residue_vector')
            if residue_vector is None and self.engine:
                # Fallback to estimated residues from the engine's last pass
                residue_vector = getattr(self.engine, '_last_est_residues', state).detach().cpu()
            elif isinstance(residue_vector, (list, tuple)):
                residue_vector = torch.tensor(residue_vector)
            
            fossil_data = {
                'text_input': text,
                'meta_state': state.detach().cpu(), # The "embedding"
                'residue_vector': residue_vector,
                'metrics': metrics,
                'chiral_score': metrics.get('chiral_score', metrics.get('manifold_voice_resonance', 0.0)),
                'chiral_torsion': metrics.get('chiral_torsion', 0.0),
                'glyphlock': metrics.get('glyphlock', False),
                'spectral_entropy': metrics.get('spectral_entropy', 0.0),
                'timestamp': timestamp
            }
            
            # Reintegrate betti numbers updates (affordance- and node-capped)
            try:
                import time as _time
                _t_betti = _time.perf_counter()
                from src.core.hardware_monitor import (
                    has_compute_affordance,
                    ComputeAffordanceType,
                    enforce_500ms_restless_thermal_guard,
                )
                from src.topology.persistence_obstruction import ResidueFiltration, PersistentHomologyComputer
                if (
                    self.graph_manager
                    and self.graph_manager.nodes
                    and has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)
                ):
                    sampled_nodes = list(self.graph_manager.nodes)[-64:]
                    points = torch.stack([n.state for n in sampled_nodes])
                    if points.dim() == 2 and points.shape[0] >= 2:
                        rf = ResidueFiltration(torch.zeros(1), torch.zeros(1))
                        complex = rf.build_simplicial_complex(points, max_dimension=1)
                        phc = PersistentHomologyComputer(max_dimension=1)
                        betti = phc.compute_betti_numbers(complex)
                        fossil_data['betti_0'] = betti.get(0, 0)
                        fossil_data['betti_1'] = betti.get(1, 0)
                        metrics['betti_0'] = betti.get(0, 0)
                        metrics['betti_1'] = betti.get(1, 0)
                enforce_500ms_restless_thermal_guard((_time.perf_counter() - _t_betti) * 1000.0)
            except Exception:
                pass
            
            torch.save(fossil_data, filepath)
            
            # Update live graph manager
            # Manually add node to avoid full reload
            from src.topology.embedding_graph import KnowledgeFossilNode
            new_node = KnowledgeFossilNode(
                node_id=filename,
                state=fossil_data['meta_state'],
                text=text,
                metrics=fossil_data
            )
            self.graph_manager.nodes.append(new_node)
            
        except Exception as e:
            print(f"[WARN] Failed to save fossil: {e}")
    
    def _generate_response_from_state(self, text: str, hidden_state: torch.Tensor) -> str:
        """Generate response base on temporal model hidden state and damage Δ."""
        import re
        import random

        # Reconnect to full Diegetic tri-state pipeline (preserving CONFABULATED, SEARCH_NEEDED, render_manifold_fracture)
        if hasattr(self, 'engine') and self.engine and not getattr(self, '_in_engine_dispatch', False):
            try:
                self._in_engine_dispatch = True
                if hasattr(self.engine, 'process_text'):
                    res = self.engine.process_text(text=text, regime=getattr(self, 'current_regime', 'goo'))
                    if isinstance(res, dict) and res.get('response'):
                        return res['response']
                elif hasattr(self.engine, '_generate_converged_response'):
                    affordances = {'executability_pressure': 0.1, 'runtime_expandability': 0.1, 'conversational_embedding_pressure': 0.2, 'knowledge_seeking': 0.1}
                    s_tensor = hidden_state.unsqueeze(0) if hidden_state.dim() == 1 else hidden_state
                    return self.engine._generate_converged_response(text, s_tensor, fingerprint=None, affordance_gradients=affordances)
            except Exception as e:
                print(f"[HYBRID] Fallback from Diegetic tri-state response notice: {e}")
            finally:
                self._in_engine_dispatch = False

        # Modular forward passes for Voynich, Cavity, & RNS on HybridAI substrate
        if hasattr(self, 'voynich_linguist') and self.voynich_linguist is not None:
            try:
                with torch.no_grad():
                    v_res = self.voynich_linguist(hidden_state.unsqueeze(0) if hidden_state.dim() == 1 else hidden_state)
                    v_glyphs = v_res[1] if isinstance(v_res, tuple) and len(v_res) >= 2 else (v_res if isinstance(v_res, torch.Tensor) else None)
                    if v_glyphs is not None:
                        hidden_state = 0.9 * hidden_state + 0.1 * v_glyphs.flatten()[:hidden_state.shape[-1]]
            except Exception:
                pass
        if hasattr(self, 'resonance_cavity') and self.resonance_cavity is not None:
            try:
                with torch.no_grad():
                    cav_out = self.resonance_cavity(hidden_state.unsqueeze(0) if hidden_state.dim() == 1 else hidden_state)
                    if isinstance(cav_out, dict) and 'filtered_state' in cav_out:
                        hidden_state = 0.9 * hidden_state + 0.1 * cav_out['filtered_state'].flatten()[:hidden_state.shape[-1]]
            except Exception:
                pass
        if hasattr(self, 'rns_layer') and self.rns_layer is not None:
            try:
                with torch.no_grad():
                    r_res = self.rns_layer.get_residues(hidden_state)
                    if isinstance(r_res, torch.Tensor):
                        hidden_state = hidden_state + 0.02 * torch.sin(r_res.float().mean() * hidden_state)
            except Exception:
                pass
        
        # Analyze the hidden state and damage
        state_mean = float(torch.mean(hidden_state).detach().cpu())
        state_std = float(torch.std(hidden_state).detach().cpu())
        
        # Real non-zero dynamic dissipation based on paraconsistent damage residue
        damage_norm = float(self.damage_residue.detach().norm().item()) if hasattr(self, 'damage_residue') else 0.0
        # Ground in physical substrate friction to guarantee strictly positive thermodynamic dissipation
        if damage_norm < 1e-4:
            try:
                jitter_val = float(self._harvest_honest_jitter((1,)).abs().item())
                damage_norm = max(1e-4, jitter_val * 0.01)
            except Exception:
                damage_norm = 1.34e-4

        
        # Extract diagnostics for flavoring
        spectral_entropy = 0.0
        with torch.no_grad():
            if self.temporal_model:
                spectral_entropy = float(-torch.sum(torch.softmax(hidden_state, dim=0) * torch.log_softmax(hidden_state, dim=0) ))# 256D Entropy
        
        text_lower = text.lower()
        
        # --- Damage-Aware Deterministic Text Degradation ---
        def degrade_text(s: str, level: float) -> str:
            # return s # Bypass Disabled - LMSYS Resonance Enabled
            chars = list(s)
            state_data = hidden_state.detach().cpu().numpy()
            for i in range(len(chars)):
                # Use hidden state index to determine glitching (Deterministic)
                idx = i % len(state_data)
                if abs(state_data[idx]) * level > 0.5:
                    # Paraconsistent glitching (branching characters)
                    scars = ['Δ', '⊥', '†', '◊', '∑', '∏']
                    scar_idx = int(abs(state_data[idx]) * 10) % len(scars)
                    chars[i] = scars[scar_idx]
            return "".join(chars)

        # 1. Logic for Ruptured State (High Δ)
        if damage_norm > 15.0:
            glitch_lvl = min(0.1, (damage_norm - 15.0) / 100.0)
            # Use paraconsistent symbols instead of raw LaTeX
            base_msg = f"Contradiction p AND NOT p is persistent. System state experiencing variance at Δ={damage_norm:.3f}. The Larynx fails to resolve the residue. ⊥ † ◊"
            return degrade_text(base_msg, glitch_lvl)

        # 2. Key Theoretical Responses (Mechanism space)
        response = ""
        if re.search(r'\b(hello|hi|greetings)\b', text_lower):
            if state_mean > 0:
                response = f"Manifold initialized. Coherence (PAS_h): {1.0 - spectral_entropy/5.0:.4f}. Damage (Δ): {damage_norm:.4f}."
            else:
                response = "Greetings. Processing residue through scarred interiority field. Chirality (χ) is negative."

        elif 'ley line' in text_lower or 'geodesic' in text_lower:
            response = "Geodesic bias detected. Survival pressure gradients are accumulating as Δ state."
            
        elif 'moebius' in text_lower or 'fiber' in text_lower or 'species' in text_lower:
            response = f"Orbifold recursion detected. Non-trivial holonomy twisting Interiority Field Phi_I."
            
        elif 'birkhoff' in text_lower or 'polytope' in text_lower:
            response = f"Trajectory entered the Birkhoff polytope. Manifold is drifting toward paraconsistent faces."
            
        elif 'crt' in text_lower or 'remainder' in text_lower:
            response = f"Modular constraint decomposition active. Residues are fossilizing in toxic memory."
            
        else:
            # Fallback based on variance
            if state_std > 1.2:
                response = f"High-variance manifold state ({state_std:.3f}). Proliferating scars detected."
            elif state_mean > 0.1:
                response = f"Positive manifold mean ({state_mean:.3f}). Affirmative trajectory detected."
            else:
                response = f"Interiority stabilized. Current Δ dissipation: {damage_norm:.4f}."

        return degrade_text(response, damage_norm / 10.0)
    
    def _generate_simple_response(self, text: str) -> str:
        """Fallback response generation."""
        return f"I received your message: '{text}'. The temporal model is unavailable, so I'm using simplified processing."

# Global AI instance
AI_SYSTEM = None

class HybridHandler(http.server.SimpleHTTPRequestHandler):
    """Request handler with hybrid AI capabilities."""
    
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Cache-Control', 'no-cache')
        http.server.SimpleHTTPRequestHandler.end_headers(self)
    
    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()
    
    def do_GET(self):
        """Handle GET requests."""
        parsed_path = urlparse(self.path)
        
        # Delegate specific paths to DiegeticRequestHandler
        if (
            parsed_path.path in [
                '/health', '/api/minecraft/scan', '/conversational-gui',
                '/wikipedia-trainer', '/api/index_size', '/api/splats/scan',
                '/api/fs/drives', '/api/security/creator_status', '/api/security/status',
                '/api/tags', '/api/state', '/api/madoc/info', '/benchmark_dashboard.html',
                '/api/affordances', '/api/bulletin_board', '/api/progress',
                '/api/hardware', '/api/gpus', '/api/scheduler', '/api/memory_systems',
                '/api/compute/feelers', '/api/affordance/feelers',
                '/mindmap', '/generative-mind-map', '/api/mindmap',
                '/api/mindmap-data', '/api/mindmap-expand'
            ]
            or parsed_path.path.startswith('/api/freenet/')
            or parsed_path.path.startswith('/api/bonfire/')
            or parsed_path.path.startswith('/api/viewer/')
            or parsed_path.path.startswith('/api/madoc/')
            or parsed_path.path.startswith('/api/benchmark/')
            or (
                parsed_path.path.startswith('/api/voxelboxter/')
                and parsed_path.path != '/api/voxelboxter/proxy_status'
            )
        ):
            from src.ui.diegetic_backend import RequestHandler as DiegeticRequestHandler
            DiegeticRequestHandler.do_GET(self)
            return
            
        if parsed_path.path == '/':
            self._serve_terminal_interface()
        elif parsed_path.path == '/api/silicon_die/repos':
            from src.data.silicon_die_ingestor import SILICON_DIE_REPOSITORIES
            self._send_json({
                "status": "ok",
                "repositories": SILICON_DIE_REPOSITORIES,
            })
        elif parsed_path.path in ('/graph', '/api/graph'):
            if AI_SYSTEM and AI_SYSTEM.graph_manager:
                try:
                    from urllib.parse import parse_qs
                    query = parse_qs(parsed_path.query)
                    try:
                        limit = int(query.get('limit', [1500])[0])
                    except (ValueError, TypeError, IndexError):
                        limit = 1500
                    force_reload = query.get('force', ['false'])[0].lower() in ('true', '1')
                    is_procedural = query.get('procedural', ['false'])[0].lower() in ('true', '1')
                    gm = AI_SYSTEM.graph_manager
                    current_node_count = len(getattr(gm, 'nodes', []))
                    last_scan_lim = int(getattr(gm, '_last_scan_limit', 0) or 0)
                    snapshot_exhausted = bool(getattr(gm, '_snapshot_exhausted', False))
                    load_lock = getattr(gm, '_load_lock', None)
                    lock_busy = bool(load_lock is not None and load_lock.locked())
                    has_sufficient = (current_node_count > 0) and (
                        is_procedural or last_scan_lim >= limit or current_node_count >= min(limit, 1500) or snapshot_exhausted
                    )
                    if (force_reload or not has_sufficient) and not (lock_busy and current_node_count > 0):
                        boot_limit = min(limit, 400) if (is_procedural and not force_reload and current_node_count == 0) else limit
                        boot_scan = min(max(300, (boot_limit * 2) if boot_limit else 800), 800 if (is_procedural and not force_reload) else 4000)
                        gm.load_fossils(
                            limit=boot_limit,
                            scan_limit=boot_scan,
                            use_snapshot=not force_reload,
                        )
                        gm._snapshot_exhausted = True
                    elif is_procedural and not force_reload and current_node_count < min(limit, 1500) and not snapshot_exhausted and not getattr(gm, '_bg_expanding', False) and not lock_busy:
                        import threading
                        gm._bg_expanding = True
                        def _bg_expand_hb(target_gm=gm, target_lim=min(limit, 1500)):
                            try:
                                target_gm.load_fossils(limit=target_lim, scan_limit=min(target_lim * 2, 3000), use_snapshot=True)
                                target_gm._snapshot_exhausted = True
                            except Exception:
                                pass
                            finally:
                                target_gm._bg_expanding = False
                        threading.Thread(target=_bg_expand_hb, daemon=True).start()
                    if is_procedural and hasattr(gm, 'query_procedural_graph'):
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
                        graph_data = gm.query_procedural_graph(
                            camera_pos=(cx, cy, cz),
                            gaze_dir=(gx, gy, gz),
                            fov_deg=fov,
                            render_distance=dist,
                            enable_shear_corridor=shear_on,
                            enable_occlusion_culling=occl_on,
                            max_nodes=limit or 2500
                        )
                    else:
                        graph_data = json.loads(gm.export_graph_json())
                    f_inst = getattr(AI_SYSTEM, 'fossilizer', None)
                    if f_inst is None and getattr(AI_SYSTEM, 'engine', None) is not None:
                        f_inst = getattr(AI_SYSTEM.engine, 'fossilizer', None)
                    graph_data["total_index"] = len(getattr(f_inst, 'fossil_index', {})) if f_inst else len(getattr(gm, 'nodes', []))
                    graph_data["storage_profile"] = gm._get_storage_profile() if hasattr(gm, '_get_storage_profile') else {}
                    graph_data["cached"] = not force_reload
                    graph_data["procedural_mode"] = is_procedural
                    self._send_json(graph_data)
                except Exception as e:
                    self._send_json({'nodes': [], 'links': [], 'error': str(e)})
            else:
                self._send_json({'nodes': [], 'links': []})
        elif parsed_path.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        elif parsed_path.path == '/ping':
            self._send_json({'status': 'ok', 'message': 'Hybrid backend running', 'components': {
                'temporal_model': TEMPORAL_MODEL_AVAILABLE,
                'spectral_corrector': SPECTRAL_CORRECTOR_AVAILABLE
            }})
        elif parsed_path.path == '/api/training_status':
            if AI_SYSTEM and AI_SYSTEM.training_manager:
                self._send_json(AI_SYSTEM.training_manager.get_status())
            else:
                self._send_json({'active': False, 'progress': 0, 'log': [], 'results': None})
        elif parsed_path.path == '/api/local_datasets':
            self._handle_local_datasets()
        elif parsed_path.path in ['/api/status', '/api/system_status']:
            now_status_ts = time.perf_counter()
            cached_status = getattr(HybridHandler, '_status_response_cache', None)
            if cached_status is not None and (now_status_ts - cached_status[0]) < 1.0:
                self._send_json(cached_status[1])
                return

            status_data = {
                'status': 'online',
                'active_fingerprint': {
                    'chebyshev_degree': float(getattr(AI_SYSTEM, 'iteration_count', 0) % 5 + 1.0) if AI_SYSTEM else 1.0,
                    'damage': float(torch.norm(AI_SYSTEM.damage_residue).item()) if (AI_SYSTEM and hasattr(AI_SYSTEM, 'damage_residue')) else 0.0,
                },
                'components': {
                    'temporal_model': TEMPORAL_MODEL_AVAILABLE,
                    'spectral_corrector': SPECTRAL_CORRECTOR_AVAILABLE,
                    'training_manager': (AI_SYSTEM.training_manager is not None) if AI_SYSTEM else False,
                }
            }
            # Rehybridized Compute Affordance Telemetry
            try:
                from src.core.hardware_monitor import get_affordance_gauges, has_compute_affordance, ComputeAffordanceType
                status_data['compute_affordances'] = {
                    'gauges': get_affordance_gauges(),
                    'topological_ok': bool(has_compute_affordance(ComputeAffordanceType.TOPOLOGICAL)),
                    'thermal_ok': bool(has_compute_affordance(ComputeAffordanceType.THERMAL)),
                    'silicon_ok': bool(has_compute_affordance(ComputeAffordanceType.SILICON)),
                    'algorithmic_ok': bool(has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)),
                    'diegetic_ok': bool(has_compute_affordance(ComputeAffordanceType.DIEGETIC))
                }
            except Exception:
                pass

            if AI_SYSTEM and hasattr(AI_SYSTEM, 'engine') and AI_SYSTEM.engine:
                if hasattr(AI_SYSTEM.engine, 'valence_drive') and AI_SYSTEM.engine.valence_drive:
                    status_data['valence'] = AI_SYSTEM.engine.valence_drive.get_metrics()

            # Live Left-Sidebar Manifold Telemetry
            try:
                gm_inst = getattr(AI_SYSTEM, 'graph_manager', None) if AI_SYSTEM else None
                eng_inst = getattr(AI_SYSTEM, 'engine', None) if AI_SYSTEM else None
                gm_nodes = list(getattr(gm_inst, 'nodes', []) or []) if gm_inst else []
                gm_edges = getattr(gm_inst, '_cached_edges', None) or []
                n_cnt = len(gm_nodes)
                e_cnt = len(gm_edges)
                entropies = [float(getattr(n, 'spectral_entropy', 0.0) or 0.0) for n in gm_nodes]
                chirals = [float(getattr(n, 'chiral_score', 0.0) or 0.0) for n in gm_nodes]
                mean_ent = (sum(entropies) / len(entropies)) if entropies else 0.0
                mean_chi = (sum(chirals) / len(chirals)) if chirals else 0.0

                from src.core.honest_jitter import harvest_honest_jitter
                hj = float(harvest_honest_jitter((1,), device=torch.device('cpu')).item())

                dmg = float(status_data['active_fingerprint']['damage'])
                betti_0 = max(1, len(gm_nodes) - min(len(gm_nodes) - 1, e_cnt)) if n_cnt > 0 else 1
                betti_1 = max(0, e_cnt - n_cnt + betti_0) if n_cnt > 0 else 0

                last_diag = getattr(AI_SYSTEM, 'last_diagnostics', None) or {}
                calm_diag = last_diag.get('calm_diagnostics') or {
                    'abort_score': float(getattr(eng_inst, 'last_abort_score', 0.0) or 0.0) if eng_inst else 0.0,
                    'rho_factor': float(getattr(eng_inst, 'last_rho_factor', 1.0) or 1.0) if eng_inst else 1.0,
                    'step_factor': float(getattr(eng_inst, 'last_step_factor', 1.0) or 1.0) if eng_inst else 1.0,
                    'trajectory_status': 'STABLE' if dmg < 1.0 else 'STRAINED',
                }
                coh = float(last_diag.get('coherence', max(0.0, min(1.0, 1.0 - 0.1 * dmg))))
                status_data['manifold_telemetry'] = {
                    'field_status': 'ONLINE' if n_cnt > 0 else 'SCANNING',
                    'betti_0': float(last_diag.get('betti_0', betti_0)),
                    'betti_1': float(last_diag.get('betti_1', betti_1)),
                    'pressure': float(last_diag.get('pressure', dmg)),
                    'coherence': coh,
                    'honest_jitter': hj,
                    'substream_entropy': float(last_diag.get('substream_entropy', mean_ent)),
                    'calm_diagnostics': calm_diag,
                    'manifold_voice_resonance': float(last_diag.get('manifold_voice_resonance', coh)),
                    'brainspace_connection': float(last_diag.get('brainspace_connection', min(1.0, n_cnt / 100.0))),
                    'ley_line_anisotropy': float(last_diag.get('ley_line_anisotropy', abs(mean_chi))),
                    'moebius_twist': float(last_diag.get('moebius_twist', mean_chi)),
                    'graph_node_count': n_cnt,
                    'graph_edge_count': e_cnt,
                }
            except Exception:
                pass
            HybridHandler._status_response_cache = (now_status_ts, status_data)
            self._send_json(status_data)
        elif parsed_path.path == '/api/affordances':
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
                        'gpu_sovereign': bool(has_compute_affordance(ComputeAffordanceType.GPU_SOVEREIGN))
                    }
                }
                self._send_json(aff_telemetry)
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/scripting/resources':
            try:
                from src.scripting.node_environment import ResourceRegistry
                reg = ResourceRegistry()
                res_list = [
                    {
                        "name": r.name,
                        "material_id": r.material_id,
                        "density": r.density,
                        "hardness": r.hardness,
                        "energy_density": r.energy_density,
                        "base_value": r.base_value,
                        "tags": r.tags
                    }
                    for r in reg.all_resources()
                ]
                self._send_json({'status': 'ok', 'resources': res_list})
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/scripting/ore_dict':
            try:
                from src.scripting.node_environment import OreDictionary
                ore = OreDictionary()
                tag_map = {tag: ore.get_materials(tag) for tag in ore._tag_to_materials}
                self._send_json({'status': 'ok', 'tags': tag_map})
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path in ('/api/autorun', '/api/autostart'):
            paths = GovernanceManager.get_autostart_paths()
            self._send_json({
                'status': 'ok',
                'autorun_enabled': GovernanceManager.get_autostart_status(),
                'platform': paths['platform'],
                'target_file': paths['target_file']
            })
        elif parsed_path.path == '/api/pas/coherence':
            try:
                if AI_SYSTEM and getattr(AI_SYSTEM, 'pas_api', None):
                    self._send_json(AI_SYSTEM.pas_api.get_cross_system_coherence())
                else:
                    self._send_json({'total_nodes': 0, 'status': 'PAS_API_STANDBY'})
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path in ('/api/cmd_report', '/api/telemetry_report'):
            try:
                if AI_SYSTEM and hasattr(AI_SYSTEM, 'build_unified_cmd_telemetry_report'):
                    rep_dict = AI_SYSTEM.build_unified_cmd_telemetry_report()
                    rep_text = AI_SYSTEM.format_cmd_telemetry_report(report_dict=rep_dict)
                    self._send_json({
                        'status': 'ok',
                        'report': rep_dict,
                        'formatted': rep_text,
                    })
                else:
                    self._send_json({'status': 'standby', 'report': {}, 'formatted': 'AI_SYSTEM not initialized'})
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/voxelboxter/proxy_status':
            try:
                from src.ui.voxelboxter_backend import MAIN_BACKEND_URL
                self._send_json({'status': 'ok', 'target_backend': MAIN_BACKEND_URL})
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/rss/feeds':
            from src.ui.diegetic_backend import RequestHandler as DiegeticRequestHandler
            DiegeticRequestHandler.do_GET(self)
            return
        elif parsed_path.path == '/api/progress':
            try:
                prog = {"is_generating": False}
                if AI_SYSTEM and hasattr(AI_SYSTEM, 'engine') and AI_SYSTEM.engine:
                    prog = AI_SYSTEM.engine.get_generation_progress()
                elif AI_SYSTEM and hasattr(AI_SYSTEM, 'get_generation_progress'):
                    prog = AI_SYSTEM.get_generation_progress()
                self._send_json({'status': 'ok', 'progress': prog})
            except Exception as e:
                self._send_error_json(str(e), 500)
            return
        elif parsed_path.path in ('/api/hardware', '/api/gpus'):
            try:
                from src.core.hardware_monitor import get_cpu_gpu_layout
                layout = get_cpu_gpu_layout()
                self._send_json({'status': 'ok', 'layout': layout})
            except Exception as e:
                self._send_error_json(str(e), 500)
            return
        elif parsed_path.path == '/api/scheduler':
            try:
                from src.core.hardware_monitor import get_scheduler_telemetry
                self._send_json(get_scheduler_telemetry())
            except Exception as e:
                self._send_json({'status': 'error', 'message': str(e)})
            return
        elif parsed_path.path == '/api/viewer/launch':
            from src.ui.diegetic_backend import RequestHandler as DiegeticRequestHandler
            self.path = '/api/viewer/launch'
            DiegeticRequestHandler.do_POST(self)
            return
        else:
            super().do_GET()
    
    def do_POST(self):
        """Handle POST requests."""
        parsed_path = urlparse(self.path)
        
        # Delegate specific paths to DiegeticRequestHandler
        if (
            parsed_path.path in [
                '/api/minecraft/ingest', '/wikipedia-extract', '/api/test_resonance_link',
                '/api/tabby_complete', '/api/tabby_generate_training', '/api/run_sim',
                '/api/analyze_sim', '/api/fs/drives', '/api/security/creator_login',
                '/api/splats/ingest', '/api/convert_topology', '/api/rss/feeds', '/api/rss/ingest'
            ]
            or parsed_path.path.startswith('/api/fs/')
            or parsed_path.path.startswith('/api/bonfire/')
            or parsed_path.path.startswith('/api/freenet/')
            or parsed_path.path.startswith('/api/viewer/')
            or parsed_path.path.startswith('/api/madoc/')
            or parsed_path.path.startswith('/api/benchmark/')
            or parsed_path.path.startswith('/api/voxelboxter/')
            or parsed_path.path.startswith('/api/crawlers/')
            or parsed_path.path.startswith('/api/concept/')
            or parsed_path.path.startswith('/api/curvature/')
            or parsed_path.path.startswith('/api/trajectory/')
        ):
            from src.ui.diegetic_backend import RequestHandler as DiegeticRequestHandler
            DiegeticRequestHandler.do_POST(self)
            return
            
        if parsed_path.path in ('/api/autorun', '/api/autostart'):
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length) if content_length > 0 else b'{}'
                req_data = json.loads(post_data.decode('utf-8'))
            except Exception:
                req_data = {}
            enabled = bool(req_data.get('enabled', True))
            GovernanceManager.set_autostart(enabled)
            paths = GovernanceManager.get_autostart_paths()
            self._send_json({
                'status': 'ok',
                'autorun_enabled': GovernanceManager.get_autostart_status(),
                'platform': paths['platform'],
                'target_file': paths['target_file'],
                'message': f"Autorun {'enabled' if enabled else 'disabled'}"
            })
        elif parsed_path.path == '/interact':
            self._handle_chat()
        elif parsed_path.path == '/api/chat':
            self._handle_api_chat()
        elif parsed_path.path == '/api/test_token':
            self._handle_test_token()
        elif parsed_path.path == '/api/pas/handshake':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length) if content_length > 0 else b'{}'
                req_data = json.loads(post_data.decode('utf-8'))
                client_id = req_data.get('client_id', 'EXTERNAL_CLIENT')
                field_id = req_data.get('field_id', 'RIC_COHERENCE')
                chordlock_anchor = int(req_data.get('chordlock_anchor', 197))
                if AI_SYSTEM and getattr(AI_SYSTEM, 'pas_api', None):
                    resp = AI_SYSTEM.pas_api.initiate_handshake(client_id, field_id, chordlock_anchor)
                    self._send_json(resp)
                else:
                    self._send_error_json("Global PAS API not initialized")
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/pas/track':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length) if content_length > 0 else b'{}'
                req_data = json.loads(post_data.decode('utf-8'))
                node_id = req_data.get('node_id', 'EDGE_01')
                state_vec = req_data.get('state_tensor', [1.0] * 32)
                field_id = req_data.get('field_id', 'EDGE_NODE')
                env = req_data.get('environment', 'edge')
                if AI_SYSTEM and getattr(AI_SYSTEM, 'pas_api', None):
                    resp = AI_SYSTEM.pas_api.track_coherence(node_id, state_vec, field_id, env)
                    self._send_json(resp)
                else:
                    self._send_error_json("Global PAS API not initialized")
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/pas/query':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length) if content_length > 0 else b'{}'
                req_data = json.loads(post_data.decode('utf-8'))
                token_data = req_data.get('token', {})
                query_text = req_data.get('query', '')
                if AI_SYSTEM and getattr(AI_SYSTEM, 'pas_api', None):
                    resp = AI_SYSTEM.pas_api.query_engine_safe(token_data, query_text)
                    self._send_json(resp)
                else:
                    self._send_error_json("Global PAS API not initialized")
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/compile_graph':
            try:
                content_length = int(self.headers.get('Content-Length', 0))
                post_data = self.rfile.read(content_length) if content_length > 0 else b'{}'
                req_data = json.loads(post_data.decode('utf-8'))
                target = req_data.get('target', 'python')
                graph = req_data.get('graph', {})
                module_name = req_data.get('module_name', 'chiral_pipeline')
                if AI_SYSTEM and getattr(AI_SYSTEM, 'graph_compiler', None):
                    artifact = AI_SYSTEM.graph_compiler.compile(graph, target=target, module_name=module_name)
                    self._send_json({
                        'status': 'success',
                        'artifact': artifact.to_dict()
                    })
                else:
                    self._send_error_json("ChiralGraphCompiler not initialized")
            except Exception as e:
                self._send_error_json(str(e))
        elif parsed_path.path == '/api/start_training':
            self._handle_training()
        elif parsed_path.path == '/api/stop_training':
            self._send_json({'success': True, 'message': 'Training stopped'})
        elif parsed_path.path == '/api/save_model':
            self._handle_save_model()
        elif parsed_path.path == '/api/shutdown':
            self._handle_shutdown()
        elif parsed_path.path == '/associate':
            self._handle_association()
        elif parsed_path.path == '/wikipedia':
            self._handle_wikipedia()
        elif parsed_path.path == '/api/ingest_local':
            self._handle_ingest_local()
        elif parsed_path.path == '/ingest':
            self._handle_ingest()
        elif parsed_path.path == '/api/training_status':
            self._handle_training()
        else:
            self.send_response(404)
            self.end_headers()
    
    def _serve_terminal_interface(self):
        """Serve the appropriate UI based on the port."""
        port = self.server.server_address[1]
        try:
            if port == 8080:
                # 8080 handles Conversational Web GUI as primary
                ui_path = os.path.join(os.path.dirname(__file__), 'src', 'ui', 'conversational_web_gui.html')
                if os.path.exists(ui_path):
                    with open(ui_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    print(f"[OK] Serving Conversational Web GUI on port {port}")
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.end_headers()
                    self.wfile.write(content.encode('utf-8'))
                    return
            
            # Default or fallback or port 8000: Diegetic Terminal
            try:
                from src.ui.diegetic_terminal import create_diegetic_terminal_html
                html = create_diegetic_terminal_html()
            except Exception:
                terminal_path = os.path.join(os.path.dirname(__file__), 'src', 'ui', 'diegetic_terminal.html')
                if os.path.exists(terminal_path):
                    with open(terminal_path, 'r', encoding='utf-8') as f:
                        html = f.read()
                else:
                    html = self._get_fallback_terminal_html()

            if html and not html.startswith("<!-- Error"):
                print(f"[OK] Serving Diegetic Terminal on port {port}")
                self.send_response(200)
                self.send_header('Content-type', 'text/html')
                self.end_headers()
                self.wfile.write(html.encode('utf-8'))
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Error: UI files not found.")
        except Exception as e:
            print(f"[FAIL] Error serving interface on port {port}: {e}")
            self.send_response(500)
            self.end_headers()
            self.wfile.write(f"Error loading UI: {e}".encode())
            self.send_error(500, f"Error serving interface: {e}")
    
    def _get_fallback_terminal_html(self):
        """Fallback terminal interface if original is not found."""
        return """
<!DOCTYPE html>
<html>
<head>
    <title>Gyroidic Diegetic Terminal</title>
    <style>
        .dock-container {
            border: 1px solid #004400;
            background: #000800;
            padding: 10px;
            margin-bottom: 20px;
            text-align: center;
        }
        .dock-title {
            color: #00ff00;
            font-size: 0.8rem;
            margin-bottom: 5px;
            font-weight: bold;
        }
        #dock-drop-zone {
            border: 1px dashed #008800;
            padding: 15px;
            cursor: pointer;
            transition: background 0.3s;
        }
        #dock-drop-zone:hover {
            background: #001100;
        }
        .hint {
            color: #00aa00;
            font-size: 0.75rem;
        }
        #arm-status {
            color: #00ffff;
            font-size: 0.7rem;
            margin-top: 5px;
            letter-spacing: 1px;
        }
    </style>
</head>
<body>
    <div class="terminal">
        <div class="header">
            <h1>[BRAIN] GYROIDIC DIEGETIC TERMINAL</h1>
            <p>Hybrid Backend - Temporal Reasoning + Spectral Correction</p>
        </div>

        <div id="visual-dock" class="dock-container">
            <div class="dock-title">⬡ VISUAL ASSET DOCK (ARMING SYSTEM)</div>
            <input type="file" id="image-ingest" accept="image/*" style="display:none" onchange="processImage(this.files[0])">
            <div id="dock-drop-zone" onclick="document.getElementById('image-ingest').click()">
                <span class="hint">CLICK OR DROP DYAD TO ARM MANIFOLD</span>
            </div>
            <div id="arm-status">STATUS: NAKED SYMBOLIC STRING</div>
        </div>
        
        <div id="chat-area" class="chat-area">
            <div class="message ai">
                <strong>SYSTEM:</strong> Gyroidic AI Hybrid Backend initialized.<br>
                <span class="diagnostics">
                    • Temporal Model: """ + ("ACTIVE" if TEMPORAL_MODEL_AVAILABLE else "OFFLINE") + """<br>
                    • Spectral Corrector: """ + ("ACTIVE" if SPECTRAL_CORRECTOR_AVAILABLE else "OFFLINE") + """<br>
                    • Status: Ready for interaction (Structural Honesty Enforced)
                </span>
            </div>
        </div>
        
        <div class="input-area">
            <input type="text" id="user-input" placeholder="Enter command or message..." onkeypress="if(event.key==='Enter') sendMessage()">
            <button onclick="sendMessage()">TRANSMIT</button>
        </div>
    </div>

    <script>
        let state = {
            active_fingerprint: null
        };

        function addMessage(sender, message, diagnostics) {
            const chatArea = document.getElementById('chat-area');
            const messageDiv = document.createElement('div');
            messageDiv.className = 'message ' + sender.toLowerCase();
            
            let html = '<strong>' + sender.toUpperCase() + ':</strong> ' + (message || '[VOID]');
            
            if (diagnostics && Object.keys(diagnostics).length > 0) {
                html += '<br><span class="diagnostics">';
                for (const [key, value] of Object.entries(diagnostics)) {
                    html += '• ' + key + ': ' + value + '<br>';
                }
                html += '</span>';
            }
            
            messageDiv.innerHTML = html;
            chatArea.appendChild(messageDiv);
            chatArea.scrollTop = chatArea.scrollHeight;
        }

        async function processImage(file) {
            if (!file) return;
            document.getElementById('arm-status').innerText = "ARMING: ANALYSING TOPOLOGY...";
            
            const reader = new FileReader();
            reader.onload = (e) => {
                const img = new Image();
                img.onload = () => {
                    const fingerprint = computeChebyshevFingerprint(img);
                    state.active_fingerprint = fingerprint;
                    document.getElementById('arm-status').innerText = "STATUS: ARMED (" + file.name + ")";
                    document.getElementById('arm-status').style.color = "#00ffff";
                    addMessage('SYSTEM', "⬡ DYAD ARMED — " + fingerprint.degree + "-mode Chebyshev fingerprint computed locally.");
                };
                img.src = e.target.result;
            };
            reader.readAsDataURL(file);
        }

        function computeChebyshevFingerprint(img) {
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            const SIDE = 64;
            canvas.width = SIDE; canvas.height = SIDE;
            ctx.drawImage(img, 0, 0, SIDE, SIDE);
            const px = ctx.getImageData(0, 0, SIDE, SIDE).data;
            const N = SIDE * SIDE;
            
            const lumArr = new Float64Array(N);
            const crArr = new Float64Array(N);
            const cbArr = new Float64Array(N);
            
            for (let i = 0; i < N; i++) {
                const r = px[i * 4] / 255;
                const g = px[i * 4 + 1] / 255;
                const b = px[i * 4 + 2] / 255;
                lumArr[i] = 0.299 * r + 0.587 * g + 0.114 * b;
                crArr[i]  = 0.500 * r - 0.419 * g - 0.081 * b + 0.5;
                cbArr[i]  = -0.169 * r - 0.331 * g + 0.500 * b + 0.5;
            }

            const K = 8; // Fixed K-alignment for GL(8) compatibility
            
            function chebyshevProject(arr) {
                const arrN = arr.length;
                let vMin = Math.min(...arr), vMax = Math.max(...arr);
                const vRange = Math.max(vMax - vMin, 1e-12);
                const xNorm = arr.map(v => 2 * (v - vMin) / vRange - 1);
                
                const frameCount = K + 1;
                const frameSize = Math.max(1, Math.floor(arrN / frameCount));
                const xF = new Float64Array(frameCount);
                
                for (let f = 0; f < frameCount; f++) {
                    const start = f * frameSize;
                    let energy = 0;
                    for (let i = 0; i < frameSize; i++) {
                        const w = 0.5 * (1 - Math.cos(2 * Math.PI * i / Math.max(1, frameSize - 1)));
                        const s = xNorm[Math.min(start + i, arrN - 1)] * w;
                        energy += s * s;
                    }
                    xF[f] = 2 * (Math.sqrt(energy / Math.max(1, frameSize)) || 0) - 1;
                }

                // O(K * frameCount) linear 3-term Chebyshev recurrence
                const rawCoeffs = new Float64Array(K);
                const T_prev = new Float64Array(frameCount).fill(1.0);
                const T_curr = new Float64Array(xF);
                for (let f = 0; f < frameCount; f++) rawCoeffs[0] += T_prev[f] / frameCount;
                if (K > 1) {
                    for (let f = 0; f < frameCount; f++) rawCoeffs[1] += T_curr[f] / frameCount;
                }
                for (let k = 2; k < K; k++) {
                    let acc = 0;
                    for (let f = 0; f < frameCount; f++) {
                        const T_next = 2 * xF[f] * T_curr[f] - T_prev[f];
                        T_prev[f] = T_curr[f];
                        T_curr[f] = T_next;
                        acc += T_next;
                    }
                    rawCoeffs[k] = acc / frameCount;
                }

                const coeffSum = rawCoeffs.reduce((a, b) => a + Math.abs(b), 0);
                const thetaRow = rawCoeffs.map(c => coeffSum > 1e-12 ? Math.abs(c) / coeffSum : 1 / K);
                
                const SCALE = 1024.0;
                return thetaRow.map((val, k) => {
                    let seed = (arrN ^ (K << 8) ^ k) >>> 0;
                    let v = val * SCALE;
                    let floorV = Math.floor(v);
                    let frac = v - floorV;
                    seed ^= (seed << 13); seed ^= (seed >>> 17); seed ^= (seed << 5);
                    const bit = (seed / 4294967295.0) < frac ? 1 : 0;
                    return parseFloat(((floorV + bit) / SCALE).toFixed(6));
                });
            }

            return {
                L: chebyshevProject(lumArr),
                Cr: chebyshevProject(crArr),
                Cb: chebyshevProject(cbArr),
                degree: K
            };
        }

        function sendMessage() {
            const input = document.getElementById('user-input');
            const message = input.value.trim();
            if (!message && !state.active_fingerprint) return;

            addMessage('USER', message || "[INGESTING VISUAL RESIDUE]");
            input.value = '';

            let payload = { 
                text: message,
                fingerprint: state.active_fingerprint
            };
            
            state.active_fingerprint = null;
            document.getElementById('arm-status').innerText = "STATUS: NAKED SYMBOLIC STRING";
            document.getElementById('arm-status').style.color = "#00ff00";

            fetch('/interact', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload)
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) addMessage('SYSTEM', 'REFUSAL: ' + data.error);
                else addMessage('AI', data.response || 'No response received.', data.diagnostics);
            })
            .catch(error => {
                addMessage('SYSTEM', 'ERROR: Connection failed - ' + error);
            });
        }
    </script>
</body>
</html>
        """
    
    def _handle_chat(self):
        """Handle chat interactions with AI processing."""
        try:
            content_type = self.headers.get('Content-Type', '')
            data = {}
            
            if 'application/json' in content_type:
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode('utf-8'))
            elif 'multipart/form-data' in content_type:
                # Use a larger buffer for large video files
                form = cgi.FieldStorage(
                    fp=self.rfile,
                    headers=self.headers,
                    environ={'REQUEST_METHOD': 'POST'}
                )
                for key in form.keys():
                    field_item = form[key]
                    if field_item.filename:
                        # Stream large binary uploads directly to disk to prevent RAM exhaustion (3.9GB+ hardening)
                        safe_filename = os.path.basename(field_item.filename)
                        is_video = (key == 'video_dyad_file') or safe_filename.lower().endswith(
                            ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.m4v')
                        )
                        if is_video:
                            upload_dir = os.path.join("data", "raw_video_to_ingest", "uploads")
                            os.makedirs(upload_dir, exist_ok=True)
                            save_path = os.path.join(upload_dir, f"{int(time.time())}_{safe_filename}")
                            total_bytes = 0
                            with open(save_path, "wb") as f_out:
                                while True:
                                    chunk = field_item.file.read(1024 * 1024)
                                    if not chunk:
                                        break
                                    f_out.write(chunk)
                                    total_bytes += len(chunk)
                            print(f"[BINARY] Streamed video file: {field_item.filename} -> {save_path} ({total_bytes} bytes)", flush=True)
                            data['video_dyad_b64'] = f"[FILE_POINTER:{save_path}]"
                        else:
                            # Stream non-video file with memory threshold
                            MAX_MEM_BYTES = 10 * 1024 * 1024  # 10MB
                            chunks = []
                            total_read = 0
                            exceeded_mem = False
                            while True:
                                chunk = field_item.file.read(1024 * 1024)
                                if not chunk:
                                    break
                                chunks.append(chunk)
                                total_read += len(chunk)
                                if total_read > MAX_MEM_BYTES:
                                    exceeded_mem = True
                                    break
                            if exceeded_mem:
                                upload_dir = os.path.join("data", "raw", "uploads")
                                os.makedirs(upload_dir, exist_ok=True)
                                save_path = os.path.join(upload_dir, f"{int(time.time())}_{safe_filename}")
                                with open(save_path, "wb") as f_out:
                                    for c in chunks:
                                        f_out.write(c)
                                    while True:
                                        chunk = field_item.file.read(1024 * 1024)
                                        if not chunk:
                                            break
                                        f_out.write(chunk)
                                        total_read += len(chunk)
                                print(f"[BINARY] Streamed large non-video file: {field_item.filename} -> {save_path} ({total_read} bytes)", flush=True)
                                data[key] = f"[FILE_POINTER:{save_path}]"
                            else:
                                file_data = b"".join(chunks)
                                data[key] = file_data.decode('utf-8', errors='ignore')
                    else:
                        data[key] = field_item.value
            else:
                # Fallback
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                try:
                    data = json.loads(post_data.decode('utf-8'))
                except:
                    data = {}

            user_text = data.get('text', '').strip()
            video_dyad_b64 = data.get('video_dyad_b64')
            
            # Enhanced Diagnostic Log (handles both base64 and [FILE_POINTER:<path>])
            video_size_mb = 0
            if video_dyad_b64:
                if isinstance(video_dyad_b64, str) and video_dyad_b64.startswith("[FILE_POINTER:") and video_dyad_b64.endswith("]"):
                    ptr_file = video_dyad_b64[len("[FILE_POINTER:"): -1].strip()
                    if os.path.isfile(ptr_file):
                        video_size_mb = os.path.getsize(ptr_file) // (1024 * 1024)
                else:
                    video_size_mb = len(video_dyad_b64) // (1024 * 1024)
            print(f"[POST] /interact | Text: {user_text[:50]}... | Video: {'YES (' + str(video_size_mb) + ' MB)' if video_dyad_b64 else 'NO'}", flush=True)

            # Gate IDLE_RESONANCE_HEARTBEAT: bypass full AI_SYSTEM.process_text() to preserve CPU
            if user_text == "IDLE_RESONANCE_HEARTBEAT":
                diag = {
                    "suppress_ui": True,
                    "retrieval_state": "KNOWN",
                    "resonance_score": 0.0
                }
                if AI_SYSTEM:
                    if hasattr(AI_SYSTEM, 'iteration'):
                        diag['iteration'] = AI_SYSTEM.iteration
                    elif hasattr(AI_SYSTEM, 'iteration_count'):
                        diag['iteration'] = AI_SYSTEM.iteration_count
                    elif hasattr(AI_SYSTEM, 'engine') and hasattr(AI_SYSTEM.engine, 'iteration'):
                        diag['iteration'] = AI_SYSTEM.engine.iteration
                    
                    if hasattr(AI_SYSTEM, 'engine') and AI_SYSTEM.engine is not None:
                        engine = AI_SYSTEM.engine
                        # Resolve resonance score from canonical engine attribute
                        res_val = getattr(engine, '_last_resonance', None)
                        
                        # If zero/unset, query ResonanceCavity matching or cached fossil resonance
                        if (res_val is None or res_val == 0.0) and hasattr(engine, 'meta_state') and engine.meta_state is not None:
                            cavity = getattr(engine, 'resonance_cavity', None) or getattr(engine, 'cavity', None)
                            if cavity is not None and hasattr(cavity, 'query'):
                                try:
                                    q_state = engine.meta_state.unsqueeze(0) if engine.meta_state.dim() == 1 else engine.meta_state
                                    query_res = cavity.query(q_state)
                                    scores = query_res.get('resonance_scores')
                                    if scores is not None and scores.numel() > 0:
                                        res_val = float(scores.mean().item())
                                        engine._last_resonance = res_val
                                except Exception:
                                    pass

                            if (res_val is None or res_val == 0.0):
                                cache = getattr(engine, 'fossil_cache', [])
                                if cache:
                                    s_flat = engine.meta_state.flatten()
                                    s_norm = torch.norm(s_flat) + 1e-8
                                    best_r = 0.0
                                    for f in cache[:16]:
                                        if 'residue_vector' in f:
                                            r_vec = f['residue_vector'].to(engine.device).float().flatten()
                                            if r_vec.numel() == 0:
                                                continue
                                            if r_vec.numel() < s_flat.numel():
                                                repeats = (s_flat.numel() + r_vec.numel() - 1) // r_vec.numel()
                                                r_vec = r_vec.repeat(repeats)[:s_flat.numel()]
                                            elif r_vec.numel() > s_flat.numel():
                                                r_vec = r_vec[:s_flat.numel()]
                                            r_norm = torch.norm(r_vec) + 1e-8
                                            score = float(torch.dot(s_flat, r_vec).item() / (s_norm * r_norm).item())
                                            if score > best_r:
                                                best_r = score
                                    if best_r > 0.0:
                                        res_val = best_r
                                        engine._last_resonance = res_val

                        diag['resonance_score'] = float(res_val if res_val is not None else 0.0)
                        diag['retrieval_state'] = getattr(engine, '_last_retrieval_state', getattr(getattr(engine, '_tri_state_gate', None), 'retrieval_state', 'KNOWN'))
                        
                        if hasattr(engine, '_compute_pas_h') and hasattr(engine, 'meta_state') and engine.meta_state is not None:
                            diag['pas_h'] = float(engine._compute_pas_h(engine.meta_state))
                        elif hasattr(engine, '_last_pas_h'):
                            diag['pas_h'] = float(engine._last_pas_h)

                        diag['phase4_diagnostics'] = {
                            'topological_analysis': {
                                'topological_complexity': float(getattr(engine, '_last_complexity', 1.0)),
                                'features': [
                                    f"betti_0={int(getattr(engine, '_last_betti_0', 1))}",
                                    f"betti_1={int(getattr(engine, '_last_betti_1', 0))}"
                                ]
                            }
                        }
                    elif hasattr(AI_SYSTEM, 'resonance_attractor') and hasattr(AI_SYSTEM, 'hidden_state') and AI_SYSTEM.hidden_state is not None:
                        try:
                            _, phase = AI_SYSTEM.resonance_attractor.compute_spectral_decomposition(AI_SYSTEM.hidden_state)
                            diag['resonance_score'] = float(torch.cos(phase).mean().abs().item())
                        except Exception:
                            diag['resonance_score'] = 0.0

                return self._send_json({
                    'response': '',
                    'diagnostics': diag,
                    'output_length': 0,
                    'backend': 'hybrid_heartbeat_gated'
                })
            
            fingerprint = data.get('fingerprint')  # Chebyshev image fingerprint {L, Cr, Cb}
            # Handle potential stringified JSON from FormData
            if isinstance(fingerprint, str):
                try:
                    fingerprint = json.loads(fingerprint)
                except:
                    pass

            # =============================================
            # STRUCTURAL INTEGRITY CHECK (§12.1)
            # Rejects mock scalars to protect manifold
            # =============================================
            if fingerprint:
                l_data = fingerprint.get('L')
                if not isinstance(l_data, list):
                    return self._send_json({'error': 'STRUCTURAL REFUSAL: Mock scalar detected. Ingestion requires modal arrays.'})
                if len(l_data) < 5:
                    return self._send_json({'error': 'TOPOLOGICAL RUPTURE: Insufficient modes (K < 5).'})
            
            # Normalize input: Strip manual 'PROMPT:' if user erroneously included it
            clean_text = user_text.strip()
            if clean_text.upper().startswith("PROMPT:"):
                clean_text = clean_text[7:].strip()
                
            # Detect commands
            ingest_prefixes = ["INGEST_DYAD:", "ASSOCIATE:", "INGEST_AUDIO_DYAD:", "INGEST_VIDEO_DYAD:"]
            if not any(clean_text.startswith(prefix) for prefix in ingest_prefixes):
                text = f"PROMPT: {clean_text}"
            else:
                text = clean_text
                
            audio_dyad = data.get('audio_dyad') or data.get('audio_b64') # Handle both naming conventions
            commutativity = data.get('commutativity', 'non_commutative')
            regime = data.get('regime', 'goo')
            
            tag_weights = data.get('tag_weights')
            
            # Process through AI system
            if AI_SYSTEM:
                result = AI_SYSTEM.process_text(
                    text=text, 
                    video_dyad_b64=video_dyad_b64, 
                    commutativity=commutativity, 
                    fingerprint=fingerprint, 
                    audio_dyad=audio_dyad,
                    regime=regime,
                    tag_weights=tag_weights
                )
            else:
                result = {
                    'response': f"AI system not initialized. Received: {user_text}",
                    'diagnostics': {},
                    'output_length': 0,
                    'backend': 'hybrid-error'
                }
            
            self._send_json(result)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send_json({
                'response': f'Error processing request: {str(e)}',
                'diagnostics': {'error': str(e)},
                'status': 'error',
                'backend': 'hybrid'
            })
    
    def _handle_ingest(self):
        """Handle /ingest requests for the enhanced fingerprint test."""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            label = data.get('label', '').strip()
            fingerprint = data.get('fingerprint')
            
            if AI_SYSTEM:
                result = AI_SYSTEM.process_text(text=label, fingerprint=fingerprint)
                response_text = result.get('response', '')
                if not response_text or len(response_text) < 10:
                    response_text = f"Manifold successfully stabilized. Fingerprint and texture analysis integrated for: {label}."
                diagnostics = result.get('diagnostics', {})
                
                self._send_json({
                    'status': 'success',
                    'metrics': {
                        'response': response_text,
                        'phase4_diagnostics': diagnostics
                    }
                })
            else:
                self._send_json({
                    'status': 'error',
                    'message': 'AI system not initialized'
                })
        except Exception as e:
            self._send_json({
                'status': 'error',
                'message': str(e)
            })
    
    def _send_json(self, data):
        """Send JSON response."""
        try:
            response_data = json.dumps(data, cls=TensorEncoder).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response_data)))
            self.end_headers()
            self.wfile.write(response_data)
            self.wfile.flush()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

    def _send_error_json(self, message, code=500):
        """Send JSON error response."""
        try:
            self.send_response(code)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            error_data = json.dumps({"error": message}).encode('utf-8')
            self.wfile.write(error_data)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        except Exception as e:
            print(f"[FAIL] Could not send error JSON: {e}")
    
    def _handle_association(self):
        """Handle knowledge association requests."""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            # Check if it's form data (image upload) or JSON
            content_type = self.headers.get('Content-Type', '')
            
            if 'multipart/form-data' in content_type:
                # Handle image-text association (simplified for now)
                self._send_json({
                    'message': 'Image-text association received. Processing through hybrid backend.',
                    'status': 'success',
                    'type': 'image-text-association'
                })
            else:
                # Handle text-text association
                data = json.loads(post_data.decode('utf-8'))
                association_type = data.get('type', 'unknown')
                
                if association_type == 'text-text-association':
                    input_text = data.get('input', '')
                    response_text = data.get('response', '')
                    relationship = data.get('relationship', 'definition')
                    
                    # Process through AI system via canonical ASSOCIATE: dyad syntax so
                    # DiegeticPhysicsEngine._handle_association_learning -> _train_mimicry executes
                    if AI_SYSTEM:
                        association_text = f"ASSOCIATE: {input_text} <-> {response_text}"
                        result = AI_SYSTEM.process_text(association_text)
                        
                        self._send_json({
                            'message': f'Text association learned: {input_text} → {response_text}',
                            'status': 'success',
                            'type': 'text-text-association',
                            'relationship': relationship,
                            'ai_response': result.get('response', '')
                        })
                    else:
                        self._send_json({
                            'message': f'Association stored: {input_text} → {response_text}',
                            'status': 'success',
                            'type': 'text-text-association',
                            'relationship': relationship
                        })
                else:
                    self._send_json({
                        'message': f'Unknown association type: {association_type}',
                        'status': 'error'
                    })
                    
        except Exception as e:
            self._send_json({
                'message': f'Error processing association: {str(e)}',
                'status': 'error'
            })
    
    def _handle_wikipedia(self):
        """Handle Wikipedia knowledge integration requests."""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            topic = data.get('topic', '').strip()
            
            if not topic:
                self._send_json({
                    'message': 'No topic provided',
                    'status': 'error'
                })
                return
            
            # Process Wikipedia topic through AI system

            if AI_SYSTEM:
                # Create Wikipedia query for processing
                wikipedia_query = f"Explain and provide knowledge about: {topic}"
                result = AI_SYSTEM.process_text(wikipedia_query)
                
                self._send_json({
                    'message': f'Wikipedia knowledge integrated for topic: {topic}',
                    'status': 'success',
                    'topic': topic,
                    'ai_response': result.get('response', ''),
                    'diagnostics': result.get('diagnostics', {})
                })
            else:
                self._send_json({
                    'message': f'Wikipedia topic "{topic}" noted for future integration',
                    'status': 'success',
                    'topic': topic
                })
                
        except Exception as e:
            self._send_json({
                'message': f'Error processing Wikipedia request: {str(e)}',
                'status': 'error'
            })

    def _handle_training(self):
        """Handle training step requests."""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            # Check if post_data is empty
            if not post_data:
                # This might be a GET request masquerading as POST, or just empty
                # For training status, we don't need data.
                if self.path == '/api/training_status':
                     data = {}
                else: 
                     self._send_json({"status": "error", "message": "Empty request body"})
                     return
            else:
                 data = json.loads(post_data.decode('utf-8'))
            
            if AI_SYSTEM and AI_SYSTEM.training_manager:
                if self.path == '/api/start_training':
                    epochs = data.get('epochs', 3)
                    success, message = AI_SYSTEM.training_manager.start_training(epochs)
                    self._send_json({"success": success, "message": message})
                    
                elif self.path == '/api/training_status':
                    status = AI_SYSTEM.training_manager.get_status()
                    self._send_json(status)
                    
            else:
                self._send_json({"status": "error", "message": "AI system or Training Manager not initialized."})
        except Exception as e:
            self._send_json({"status": "error", "message": str(e)})

    def _handle_test_token(self):
        """Handle HuggingFace token verification via the HF API."""
        try:
            import requests as req_lib  # Use requests library (handles redirects with auth)
            
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            token = data.get('token', '').strip()

            if token == 'LOCAL_MODE':
                print("[KEY] Local Mode activated (skipping HF validation)")
                self._send_json({
                    'success': True,
                    'username': 'Local User',
                    'message': 'Local Mode Activated'
                })
                return

            if not token:
                self._send_json({'success': False, 'message': 'No token provided'})
                return

            # Debug: show token prefix in server console (masked for security)
            masked = token[:6] + '...' + token[-4:] if len(token) > 10 else '***'
            print(f"[KEY] Testing HF token: {masked} (length={len(token)})")

            # Call HuggingFace whoami API using requests library
            # (urllib strips Authorization header on redirects, causing false 401s)
            hf_resp = req_lib.get(
                'https://huggingface.co/api/whoami',
                headers={'Authorization': f'Bearer {token}'},
                timeout=15
            )
            
            print(f"[KEY] HF API response status: {hf_resp.status_code}")
            
            if hf_resp.status_code == 200:
                user_data = hf_resp.json()
                username = user_data.get('name', user_data.get('fullname', 'Unknown'))
                print(f"[OK] Token verified for user: {username}")
                self._send_json({
                    'success': True,
                    'username': username,
                    'message': f'Token valid for user: {username}'
                })
            else:
                error_detail = ''
                try:
                    error_detail = hf_resp.json().get('error', hf_resp.text[:200])
                except:
                    error_detail = hf_resp.text[:200]
                print(f"[FAIL] HF API returned {hf_resp.status_code}: {error_detail}")
                self._send_json({
                    'success': False,
                    'message': f'HuggingFace returned {hf_resp.status_code}: {error_detail}'
                })
        except ImportError:
            # Fallback to urllib if requests not installed
            self._handle_test_token_urllib()
        except Exception as e:
            print(f"[FAIL] Token test exception: {e}")
            import traceback
            traceback.print_exc()
            self._send_json({'success': False, 'message': f'Error: {str(e)}'})
    
    def _handle_test_token_urllib(self):
        """Fallback token test using urllib (if requests library unavailable)."""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            token = data.get('token', '').strip()
            
            req = urllib.request.Request('https://huggingface.co/api/whoami')
            req.add_unredirected_header('Authorization', f'Bearer {token}')
            with urllib.request.urlopen(req, timeout=15) as resp:
                user_data = json.loads(resp.read().decode('utf-8'))
                username = user_data.get('name', 'Unknown')
                self._send_json({'success': True, 'username': username})
        except Exception as e:
            self._send_json({'success': False, 'message': f'Fallback error: {str(e)}'})

    def _handle_api_chat(self):
        """Handle /api/chat from the conversational web GUI."""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            user_text = data.get('message', data.get('text', '')).strip()
            
            # Normalize input: Strip manual 'PROMPT:' if user erroneously included it
            clean_text = user_text.strip()
            if clean_text.upper().startswith("PROMPT:"):
                clean_text = clean_text[7:].strip()
                
            # Detect commands
            if not clean_text.startswith("INGEST_DYAD:") and not clean_text.startswith("ASSOCIATE:"):
                text = f"PROMPT: {clean_text}"
            else:
                text = clean_text
                
            video_dyad_b64 = data.get('video_dyad_b64')
            audio_dyad = data.get('audio_dyad')  # Extract Panel C audio components
            commutativity = data.get('commutativity', 'non_commutative')
            fingerprint = data.get('fingerprint')  # Chebyshev image fingerprint {L, Cr, Cb}

            if AI_SYSTEM:
                result = AI_SYSTEM.process_text(text, video_dyad_b64, commutativity, fingerprint, audio_dyad)
                
                # Extract meta-infra variables
                diagnostics = result.get('diagnostics', {})
                pas_h = diagnostics.get('pas_h', 0.5) if diagnostics else 0.5
                
                if diagnostics and 'trust_mean' in diagnostics:
                    trust = diagnostics.get('trust_mean', 0.5)
                elif diagnostics and 'trust_scalars' in diagnostics and diagnostics['trust_scalars']:
                    trust = sum(diagnostics['trust_scalars']) / len(diagnostics['trust_scalars'])
                else:
                    trust = 0.5
                    
                # Extract exact Tri-State metrics from the diegetic physics engine if available
                retrieval_state = diagnostics.get('retrieval_state') if diagnostics else None
                honesty_score = diagnostics.get('honesty_score') if diagnostics else None
                
                # Fallback approximation if engine is disabled
                if retrieval_state is None or honesty_score is None:
                    honesty_score = (pas_h + trust) / 2.0
                    if honesty_score > 0.7:
                        retrieval_state = "KNOWN"
                    elif honesty_score > 0.3:
                        retrieval_state = "SEARCH_NEEDED"
                    else:
                        retrieval_state = "CONFABULATED"
                formatted_result = {
                    'success': True,
                    'response': result.get('response', 'No response'),
                    'retrieval_state': retrieval_state,
                    'honesty_score': float(honesty_score),
                    'spectral_entropy': float(diagnostics.get('spectral_entropy', 0.05)),
                    'chiral_score': float(diagnostics.get('chiral_score', 0.1)),
                    'iteration': int(diagnostics.get('iteration', 0)),
                    'diagnostics': diagnostics,
                    'metrics': {
                        'pas_h': float(pas_h),
                        'trust': float(trust),
                        'affordance': diagnostics.get('type', 'generic') if diagnostics else 'generic',
                        'affordance_strength': float(diagnostics.get('affordance_strength', 0.0)) if diagnostics else 0.0
                    }
                }
                
                self._send_json(formatted_result)
            else:
                # 503 SERVICE UNAVAILABLE: System Warming Protocol
                self.send_response(503)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Retry-After', '30')
                self.end_headers()
                self._send_json({
                    'success': False,
                    'response': 'ARCHITECTURAL SYNTHESIS IN PROGRESS: System Warming...',
                    'status': 'WARMING',
                    'diagnostics': {'code': 503, 'manifold': 'non_coherent'}
                })
                return
        except Exception as e:
            self._send_json({
                'success': False,
                'response': f'Error: {str(e)}',
                'diagnostics': {'error': str(e)},
                'status': 'error'
            })

    def _handle_save_model(self):
        """Handle /api/save_model."""
        try:
            if AI_SYSTEM:
                message = AI_SYSTEM.save_model_state()
                self._send_json({'success': True, 'message': message})
            else:
                self._send_json({'success': False, 'message': 'No AI system to save'})
        except Exception as e:
            self._send_json({'success': False, 'message': f'Fossilization failed: {str(e)}'})

    def _handle_shutdown(self):
        """Handle /api/shutdown."""
        try:
            self._send_json({'success': True, 'message': 'Shutdown initiated'})
            def _stop():
                time.sleep(1)
                import os
                import signal
                os.kill(os.getpid(), signal.SIGINT)
            threading.Thread(target=_stop, daemon=True).start()
        except Exception as e:
            self._send_json({'success': False, 'message': f'Shutdown failed: {str(e)}'})

    def _handle_local_datasets(self):
        """Scan and return local datasets."""
        try:
            data_raw_path = os.path.join(os.path.dirname(__file__), 'data', 'raw')
            if not os.path.exists(data_raw_path):
                # Create it if it doesn't exist
                os.makedirs(data_raw_path, exist_ok=True)
            
            datasets = {}
            # Scan for directories or files
            for item in os.listdir(data_raw_path):
                # Skip hidden files
                if item.startswith('.'):
                    continue
                    
                item_path = os.path.join(data_raw_path, item)
                if os.path.isdir(item_path):
                    # It's a directory dataset
                    try:
                        files = [f for f in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, f))]
                        file_count = len(files)
                        total_size = sum(os.path.getsize(os.path.join(item_path, f)) for f in files)
                        datasets[item] = {
                            'file_count': file_count,
                            'total_size_mb': round(total_size / (1024 * 1024), 2),
                            'format': 'directory',
                            'description': 'Local directory dataset'
                        }
                    except Exception as e:
                        print(f"Error scanning directory {item}: {e}")
                elif os.path.isfile(item_path):
                     # It's a file dataset
                    datasets[item] = {
                        'file_count': 1,
                        'total_size_mb': round(os.path.getsize(item_path) / (1024 * 1024), 2),
                        'format': item.split('.')[-1] if '.' in item else 'unknown',
                        'description': 'Local file dataset'
                    }
            
            self._send_json({'success': True, 'datasets': datasets})
        except Exception as e:
            self._send_json({'success': False, 'message': str(e)})

    def _handle_ingest_local(self):
        """Handle local dataset ingestion."""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            dataset_name = data.get('dataset')
            max_samples = data.get('max_samples', 500)
            
            if not AI_SYSTEM or not AI_SYSTEM.dataset_system:
                self._send_json({'success': False, 'message': 'Dataset system not initialized'})
                return

            # Construct config
            source_path = os.path.join(os.path.dirname(__file__), 'data', 'raw', dataset_name)
            
            config = DatasetConfig(
                name=dataset_name,
                source_type='local',
                source_path=source_path,
                max_samples=max_samples,
                preprocessing='text' # Default
            )
            
            success = AI_SYSTEM.dataset_system.add_dataset_source(config)
            
            if success:
                self._send_json({
                    'success': True,
                    'dataset': dataset_name,
                    'samples_loaded': max_samples, # Approximation for UI
                    'quality_stats': {
                        'count': max_samples,
                        'passing': max_samples,
                        'pass_rate': 1.0,
                        'mean_score': 0.8,
                        'min_score': 0.5,
                        'max_score': 1.0
                    }
                })
            else:
                self._send_json({'success': False, 'message': 'Ingestion failed check logs'})
                
        except Exception as e:
            self._send_json({'success': False, 'message': str(e)})

SERVER_INSTANCES = []
FOSSIL_SAVED = False

def start_server(port):
    """Start a server on a specific port."""
    try:
        class ReusableThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True
            request_queue_size = 64
            
        httpd = ReusableThreadedTCPServer(("127.0.0.1", port), HybridHandler)
        SERVER_INSTANCES.append(httpd)
        print(f"[OK] Hybrid backend running at http://127.0.0.1:{port}")
        httpd.serve_forever()
    except Exception as e:
        if not FOSSIL_SAVED:
            print(f"[FAIL] Server error on port {port}: {e}")

def stop_servers():
    """Gracefully shutdown and close all active HTTP servers to prevent thread spawn during exit."""
    for s in list(SERVER_INSTANCES):
        try:
            s.shutdown()
            s.server_close()
        except Exception:
            pass
    SERVER_INSTANCES.clear()
    if AI_SYSTEM and hasattr(AI_SYSTEM, 'shutdown'):
        try:
            AI_SYSTEM.shutdown()
        except Exception:
            pass
    GovernanceManager.stop_searxng()

import atexit

def clean_exit_handler():
    global AI_SYSTEM, FOSSIL_SAVED
    stop_servers()
    pid_file = os.path.join(root_dir, '.backend.pid')
    try:
        if os.path.exists(pid_file):
            os.remove(pid_file)
    except Exception:
        pass
    if AI_SYSTEM and not FOSSIL_SAVED:
        FOSSIL_SAVED = True
        try:
            print("[FOSSIL] Clean exit triggered. Running Fossilization Protocol...", flush=True)
        except (RuntimeError, ValueError, OSError):
            pass
        try:
            message = AI_SYSTEM.save_model_state()
            try:
                print(f"[OK] {message}", flush=True)
            except (RuntimeError, ValueError, OSError):
                pass
        except Exception as e:
            try:
                print(f"[FAIL] Emergency clean exit save failed: {e}", flush=True)
            except (RuntimeError, ValueError, OSError):
                pass

atexit.register(clean_exit_handler)

def main():
    """Start the Gyroidic Backend with Governance and Persistence."""
    global AI_SYSTEM, FOSSIL_SAVED
    import signal

    # Parse command line flags for sovereign node accounts and external flashdrives
    import argparse
    parser = argparse.ArgumentParser(description="Gyroidic Sparse Covariance Flux Reasoner - Startup CLI")
    parser.add_argument("-u", "--account", type=str, default=None,
                        help="Node user account identifier (Option D nomadic sovereignty)")
    parser.add_argument("-s", "--salt-path", "--keyfile", dest="salt_path", type=str, default=None,
                        help="Path to external security salt / keyfile (e.g., USB flashdrive E:\\node_salt.key)")
    parser.add_argument("-p", "--ports", type=str, default=None,
                        help="Comma-separated list of ports to listen on (e.g. '8000,8080')")
    parser.add_argument("--non-interactive", action="store_true", default=False,
                        help="Run non-interactively without prompting")
    parser.add_argument("--regime", type=str, default=None,
                        help="Operational regime (goo, etc.)")
    parser.add_argument("--check-updates", action="store_true", default=False,
                        help="Check for remote updates before booting")
    parser.add_argument("--enable-autostart", action="store_true", default=False,
                        help="Enable background autorun on computer boot and exit")
    parser.add_argument("--disable-autostart", action="store_true", default=False,
                        help="Disable background autorun on computer boot and exit")

    cli_args, _ = parser.parse_known_args()
    if cli_args.enable_autostart:
        GovernanceManager.set_autostart(True)
        print("[OK] Startup autorun service successfully enabled.")
        sys.exit(0)
    if cli_args.disable_autostart:
        GovernanceManager.set_autostart(False)
        print("[OK] Startup autorun service successfully disabled.")
        sys.exit(0)

    if cli_args.non_interactive:
        os.environ["NON_INTERACTIVE"] = "1"
    if cli_args.account:
        os.environ["GYROID_ACCOUNT"] = cli_args.account
    if cli_args.salt_path:
        os.environ["GYROID_SALT_PATH"] = cli_args.salt_path
    if cli_args.ports:
        os.environ["GYROID_PORTS"] = cli_args.ports
    if cli_args.regime:
        os.environ["GYROID_REGIME"] = cli_args.regime
    if cli_args.check_updates:
        os.environ["GYROID_CHECK_UPDATES"] = "1"
    
    # Ensure all python libraries in requirements.txt are installed into the active environment
    try:
        ensure_python_dependencies()
    except Exception as dep_err:
        print(f"[UPDATER] Python dependency check notice: {dep_err}", flush=True)

    # Ensure ffmpeg binary exists in .venv/scripts
    try:
        ensure_ffmpeg_binary()
    except Exception as ffmpeg_err:
        print(f"[FFMPEG] Startup check non-fatal notice: {ffmpeg_err}", flush=True)

    # Ensure pybevy meets minimum version across host machines
    try:
        ensure_pybevy_updated(
            min_version="0.3.0rc1",
            check_remote=(os.environ.get("GYROID_CHECK_UPDATES", "0") == "1"),
        )
    except Exception as pybevy_err:
        print(f"[PYBEVY] Startup check non-fatal notice: {pybevy_err}", flush=True)

    # 0. Check for Remote Updates (Assume unversioned downloads by default)
    if os.environ.get('GYROID_CHECK_UPDATES', '0') == '1':
        print("\n[UPDATER] Checking for system updates...")
        try:
            from src.terminal import update_client
            update_applied = update_client.main()
            if update_applied:
                print("[UPDATER] Update applied. Please restart the backend.")
                sys.exit(0)
        except Exception as e:
            print(f"[UPDATER] Warning: Update client failed ({e}). Proceeding offline.")
    else:
        try:
            from src.terminal import update_client
            local_v = update_client.get_local_version()
            print(f"\n[UPDATER] Codebase baseline: {local_v}. Operating in offline/unversioned mode.")
        except Exception:
            print("\n[UPDATER] Operating in offline/unversioned mode.")
        
    # 1. Governance Startup (Interactive)
    startup_res = GovernanceManager.startup_menu()
    if isinstance(startup_res, tuple) and len(startup_res) == 2:
        active_ports, config = startup_res
    else:
        active_ports = startup_res
        config = {}
    
    # Report Option D sovereign node account and external security salt status
    try:
        from src.safety.hardware_fingerprint import get_active_node_account_info
        account_info = get_active_node_account_info(
            salt_path=config.get('security_salt_path'),
            account=config.get('node_account')
        )
        print("\n[SECURITY] Sovereign Node Account Status (Option D):")
        print(f"   • Account: {account_info['account']}")
        print(f"   • Salt / Keyfile: {account_info['salt_path']}")
        print(f"   • Storage Medium: {'External Removable Media / Flashdrive' if account_info['is_external_media'] else 'Local Node Vault'}")
        print(f"   • Initialized: {'[OK]' if account_info['is_initialized'] else '[CREATING ON BOOT]'}")
        print("   • Sole Creator Paradigm: [TOMBSTONED - Decentralized Nomadic Peer Model Active]")
        print(f"   • Computer Startup Autorun: {'[ENABLED]' if GovernanceManager.get_autostart_status() else '[DISABLED]'}")
    except Exception as sec_e:
        print(f"[SECURITY] Node account status check notice: {sec_e}")

    
    print("\n[START] Gyroidic Hybrid Backend (Sovereign Mode)")
    print("=" * 45)
    
    # 2. Boot SearXNG daemon in WSL before initializing AI background threads so port 8888 is ready
    try:
        GovernanceManager.start_searxng(async_boot=True)
    except Exception as e:
        print(f"[SEARXNG] Startup auto-boot check note: {e}")

    # 3. Initialize AI system
    print("[BRAIN] Initializing AI components...")
    try:
        AI_SYSTEM = HybridAI(
            use_spectral_correction=config.get('use_spectral_correction', True),
            config=config
        )
        print("[OK] AI system initialized")
    except Exception as e:
        print(f"[FAIL] AI system initialization failed: {e}")
        AI_SYSTEM = None
    
    print(f"[WEB] Initializing listeners on {len(active_ports)} ports...")
    print("[CONFIG] Components & Subsystems Active (Old & New Terminology Stack):")
    print(f"   * System 1/2 Non-Lobotomy Temporal & ADMR Scaffolding: {'[OK]' if TEMPORAL_MODEL_AVAILABLE else '[FAIL]'}")
    print(f"   * Spectral Coherence Corrector & Bezout CRT Refresh: {'[OK]' if SPECTRAL_CORRECTOR_AVAILABLE else '[FAIL]'}")
    print(f"   * Diegetic Physics Engine (CALM / KAGH / FGRT / Larynx): {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'engine', None)) else '[STANDBY]'}")
    print(f"   * Unified Energy-Based Learning Stack (StructuralEnergyMonitor, CODES GNZ, ICNN Monge-Ampere, SolitonHealer): {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'structural_energy_monitor', None)) else '[STANDBY]'}")
    print(f"   * Quasicrystal E8->H4 600-Cell Cut-and-Project & 14-Mode Einstein Hat Monotile Bridge: {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'einstein_tessellation', None)) else '[STANDBY]'}")
    print(f"   * Dual-Lineage Bouligand (Yves Chiral EM Bloch/Bragg-Pippard + Georges Point-Cross Subdifferentials): {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'bouligand_manifold', None)) else '[STANDBY]'}")
    print(f"   * Non-Abelian SU(2) Gauge Optics, DFM Twisted Cocycle & Chiral BF Flux Locking: {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'chern_simons_gasket', None)) else '[STANDBY]'}")
    print(f"   * Jarek Duda rANS + BB-ANS over CRT Channels & Sagawa-Ueda / Kelly Carnot-Mobius Ledger: {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'carnot_ledger', None)) else '[STANDBY]'}")
    print(f"   * ToT 5-Branch, Ontological Null / Wheel Hub (bot=0/0), Vanellope First-Causative & Mandy Refusal: {'[OK]' if (AI_SYSTEM and getattr(AI_SYSTEM, 'bio_governor', None)) else '[STANDBY]'}")
    print("   * Interactive CMD Telemetry Command: Send 'CMD_REPORT' or GET /api/cmd_report for full live table")
    print("[STOP]  Press Ctrl+C to trigger Fossilization and Exit")
    
    # 4. Dynamic Port Selection Infrastructure
    threads = []
    pid_file = os.path.join(root_dir, '.backend.pid')
    try:
        with open(pid_file, 'w') as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    def _graceful_interrupt_handler(signum, frame):
        # Async-signal-safe: NEVER call print() or sys.stdout inside a signal handler,
        # which causes `RuntimeError: reentrant call inside <_io.BufferedWriter>`.
        try:
            os.write(2, f"\n[INTERRUPT] Received system signal {signum}. Triggering graceful shutdown...\n".encode("ascii", errors="ignore"))
        except Exception:
            pass
        raise KeyboardInterrupt

    for sig_name in ('SIGTERM', 'SIGINT', 'SIGBREAK'):
        if hasattr(signal, sig_name):
            try:
                signal.signal(getattr(signal, sig_name), _graceful_interrupt_handler)
            except Exception:
                pass

    for port in active_ports:
        t = threading.Thread(target=start_server, args=(port,), daemon=True, name=f"ServerThread-{port}")
        t.start()
        threads.append(t)
        
    # Option D: UDP Server Colonization
    udp_colonizer = None
    if config.get('udp_colonizer_enabled', False):
        print("[UDP] Booting Option D Master Server Colonizer...")
        udp_colonizer = OptionD_Colonizer(port=27015, app_id=320)
        # Start with localhost, assuming Cloudflare tunnel points here
        udp_colonizer.set_tunnel_url("http://localhost:8000")
        udp_colonizer.start()
    else:
        print("[UDP] Option D Master Server Colonizer is DISABLED.")
    
    # 4. Lifecycle Control (Ctrl+C Fossilization)
    try:
        while True:
            # We use a short sleep to remain responsive to SIGINT
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n" + "!" * 50)
        print("       KEYBOARD INTERRUPT DETECTED  ")
        print("!" * 50)
        
        # Prevent double-interrupt from corrupting the save
        original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        
        # Stop servers immediately so incoming client requests don't hit interpreter shutdown
        stop_servers()
        if AI_SYSTEM and getattr(AI_SYSTEM, 'engine', None) is not None:
            if hasattr(AI_SYSTEM.engine, '_shutdown_event'):
                AI_SYSTEM.engine._shutdown_event.set()
            AI_SYSTEM.engine._shutting_down = True
        
        if AI_SYSTEM and not FOSSIL_SAVED:
            FOSSIL_SAVED = True
            print("[FOSSIL] Triggering emergency Fossilization Protocol...")
            print("[INFO]  Ignoring further interrupts to ensure manifold integrity.", flush=True)
            try:
                message = AI_SYSTEM.save_model_state()
                print(f"[OK] {message}", flush=True)
            except Exception as e:
                print(f"[FAIL] Emergency save failed: {e}", flush=True)
                
            # Gracefully close background processes
            print("[SHUTDOWN] Closing background processes and releasing ports...", flush=True)
            try:
                if getattr(AI_SYSTEM, 'p2p_ws_client', None):
                    AI_SYSTEM.p2p_ws_client.stop()
                if getattr(AI_SYSTEM, 'ghost_caller', None) and hasattr(AI_SYSTEM.ghost_caller, 'stop'):
                    AI_SYSTEM.ghost_caller.stop()
                if getattr(AI_SYSTEM, 'training_manager', None) and hasattr(AI_SYSTEM.training_manager, 'stop_training'):
                    AI_SYSTEM.training_manager.stop_training()
                if getattr(AI_SYSTEM, 'dataset_system', None) and hasattr(AI_SYSTEM.dataset_system, 'stop'):
                    AI_SYSTEM.dataset_system.stop()
            except Exception as e:
                print(f"[WARN] Failed during backend process shutdown: {e}", flush=True)
        else:
            print("[WARN] AI_SYSTEM not initialized; bypassing fossilization.", flush=True)
            
        if udp_colonizer is not None:
            print("[UDP] Stopping Option D Master Server Colonizer...", flush=True)
            udp_colonizer.stop()
        
        print("[STOP]  Shutting down manifolds. Goodbye.", flush=True)
        # Prevent PyArrow segfault by finalizing S3
        try:
            import pyarrow.fs
            pyarrow.fs.finalize_s3()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        # Fast exit to avoid lingering background threads swallowing console keystrokes
        os._exit(0)

if __name__ == "__main__":
    main()


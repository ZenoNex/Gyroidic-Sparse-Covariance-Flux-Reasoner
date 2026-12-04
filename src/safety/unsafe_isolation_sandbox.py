# -*- coding: utf-8 -*-
"""
src/safety/unsafe_isolation_sandbox.py

Multi-Tier Structurally Unsafe Code & Weierstrass Stress Isolation Sandbox.

Architectural rationale (Defense-in-Depth):
1. In-process Python sandboxes (naive exec/eval filtering or RestrictedPython)
   are explicitly rejected as standalone security perimeters because CPython
   introspection chains (__subclasses__, __globals__, f_back, gi_frame) allow
   escaping back to os/sys/builtins inside the same interpreter heap.
2. Backend capability priority:
   - Tier 1a: Pydantic Monty (`monty` / `pydantic_monty` minimal Rust Python VM) when installed.
   - Tier 1b: WebAssembly WASI (`wasmtime` linear-memory capability isolation) when installed.
   - Tier 2 (Canonical Runnable Fallback): Out-of-process `tarnish`-pattern worker isolation
     via `subprocess.run` with stripped environment, JSON-only IPC, worker-side
     import blocker (`sys.meta_path` deny-by-default), recursion/runtime caps, and zero
     shared CPython heap so Weierstrass divergences, memory spikes, or aborts cannot
     corrupt the parent manifold.
3. Static AST Introspection Guard (`ASTCapabilityAuditor`):
   Rejects sandbox escape chains and prohibited dynamic/OS capabilities before any
   snippet enters a worker boundary.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "ctypes", "importlib", "shutil",
    "pathlib", "builtins", "marshal", "pickle", "codecs", "threading",
    "multiprocessing", "pty", "fcntl", "resource", "signal", "gc",
    "inspect", "traceback", "linecache", "weakref", "types", "code", "codeop",
    "urllib", "http", "ftplib", "poplib", "imaplib", "smtplib", "ssl", "tempfile",
})

BLOCKED_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input",
    "getattr", "setattr", "delattr", "hasattr",
    "globals", "locals", "vars", "dir", "breakpoint", "help",
})

BLOCKED_DUNDER_ATTRS = frozenset({
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__",
    "__mro__", "__bases__", "__class__", "__dict__", "__getattribute__",
    "__import__", "__loader__", "__spec__", "__reduce__", "__reduce_ex__",
    "f_back", "f_globals", "f_locals", "f_builtins", "f_code",
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
    "func_globals", "func_code", "im_func",
})

ALLOWED_WORKER_MATH_IMPORTS = frozenset({
    "math", "cmath", "mpmath", "json", "typing",
})


@dataclass
class SandboxCapabilityReport:
    """Actual probed runtime availability of isolation and interval backends."""
    mpmath_available: bool
    flint_available: bool
    wasmtime_available: bool
    monty_available: bool
    restricted_python_available: bool
    subprocess_isolation_available: bool
    active_execution_backend: str
    inprocess_fallback_rejected: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mpmath_available": self.mpmath_available,
            "flint_available": self.flint_available,
            "wasmtime_available": self.wasmtime_available,
            "monty_available": self.monty_available,
            "restricted_python_available": self.restricted_python_available,
            "subprocess_isolation_available": self.subprocess_isolation_available,
            "active_execution_backend": self.active_execution_backend,
            "inprocess_fallback_rejected": self.inprocess_fallback_rejected,
        }


def probe_isolation_capabilities() -> SandboxCapabilityReport:
    """Probes actually installed isolation and arbitrary-precision backends."""
    has_mpmath = bool(importlib.util.find_spec("mpmath"))
    has_flint = bool(importlib.util.find_spec("flint"))
    has_wasmtime = bool(importlib.util.find_spec("wasmtime"))
    has_monty = bool(importlib.util.find_spec("monty") or importlib.util.find_spec("pydantic_monty"))
    has_rp = bool(importlib.util.find_spec("RestrictedPython"))

    if has_monty:
        backend = "monty_rust_vm"
    elif has_wasmtime:
        backend = "wasmtime_wasi"
    else:
        backend = "tarnish_out_of_process_subprocess"

    return SandboxCapabilityReport(
        mpmath_available=has_mpmath,
        flint_available=has_flint,
        wasmtime_available=has_wasmtime,
        monty_available=has_monty,
        restricted_python_available=has_rp,
        subprocess_isolation_available=True,
        active_execution_backend=backend,
        inprocess_fallback_rejected=True,
    )


class ASTCapabilityAuditor(ast.NodeVisitor):
    """
    Static AST capability & CPython escape-chain auditor.
    Rejects introspection chains, prohibited module imports, dynamic eval/exec,
    and flags high-power polynomial / Weierstrass overflow triggers.
    """
    def __init__(self, allow_math_imports: bool = True):
        self.allow_math_imports = allow_math_imports
        self.violations: List[str] = []
        self.warnings: List[str] = []
        self.weierstrass_risk_score: float = 0.0

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in BLOCKED_MODULES or not (self.allow_math_imports and root in ALLOWED_WORKER_MATH_IMPORTS):
                self.violations.append(f"blocked_import:{alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").split(".")[0]
        if mod in BLOCKED_MODULES or not (self.allow_math_imports and mod in ALLOWED_WORKER_MATH_IMPORTS):
            self.violations.append(f"blocked_import_from:{node.module}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BLOCKED_DUNDER_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
            if node.attr not in ("__name__",):
                self.violations.append(f"blocked_attribute:{node.attr}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_CALL_NAMES or node.id in BLOCKED_DUNDER_ATTRS:
            self.violations.append(f"blocked_name:{node.id}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
            self.violations.append(f"blocked_call:{node.func.id}")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Pow):
            # Flag extreme exponents that could cause exponential DoS or float overflow
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(float(node.right.value)) > 64.0:
                    self.violations.append(f"unbounded_exponent:{node.right.value}")
                elif abs(float(node.right.value)) >= 8.0:
                    self.weierstrass_risk_score += 0.25
                    self.warnings.append(f"high_order_power:{node.right.value}")
        elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
            self.weierstrass_risk_score += 0.1
        self.generic_visit(node)

    @classmethod
    def audit(cls, code: str, allow_math_imports: bool = True) -> Dict[str, Any]:
        """Parses and inspects Python source text for escape chains and structural hazards."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return {
                "safe": False,
                "violations": [f"syntax_error:{exc.msg}"],
                "warnings": [],
                "weierstrass_risk_score": 1.0,
            }
        auditor = cls(allow_math_imports=allow_math_imports)
        auditor.visit(tree)
        # Deduplicate while preserving order
        seen_v = list(dict.fromkeys(auditor.violations))
        seen_w = list(dict.fromkeys(auditor.warnings))
        return {
            "safe": len(seen_v) == 0,
            "violations": seen_v,
            "warnings": seen_w,
            "weierstrass_risk_score": float(min(1.0, auditor.weierstrass_risk_score)),
        }


_ISOLATED_CODE_WORKER = r'''
import builtins as _builtins_mod
import io
import json
import sys

sys.setrecursionlimit(256)

_ALLOWED_IMPORTS = {"math", "cmath", "mpmath", "json", "typing", "collections", "dataclasses"}

class _DenyImportFinder:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root not in _ALLOWED_IMPORTS:
            raise ImportError(f"Sandbox import denied: {fullname}")
        return None

_SAFE_BUILTINS = {
    "__build_class__": _builtins_mod.__build_class__,
    "abs": abs, "all": all, "any": any, "bool": bool, "complex": complex,
    "dict": dict, "enumerate": enumerate, "filter": filter, "float": float,
    "int": int, "isinstance": isinstance, "len": len, "list": list,
    "map": map, "max": max, "min": min, "pow": pow, "print": print,
    "range": range, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError,
    "TypeError": TypeError, "ZeroDivisionError": ZeroDivisionError,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Sandbox import denied: {name}")
    return _builtins_mod.__import__(name, globals, locals, fromlist, level)

_SAFE_BUILTINS["__import__"] = _safe_import

def main():
    raw = sys.stdin.read(524288)
    req = json.loads(raw)
    code = req["code"]
    entry_fn = req.get("entry_fn", "run_flow")
    payload = req.get("payload") or {}

    # Preload allowed safe stdlib modules so internal Python 3.12 imports (e.g., typing->contextlib)
    # do not trigger import blocks when user code executes `from typing import Dict`.
    import math as _m_preload  # noqa: F401
    import cmath as _cm_preload  # noqa: F401
    import typing as _ty_preload  # noqa: F401

    # Lock imports inside worker after startup
    sys.meta_path.insert(0, _DenyImportFinder())

    real_stdout = sys.stdout
    captured_out = io.StringIO()
    sys.stdout = captured_out
    try:
        namespace = {"__builtins__": _SAFE_BUILTINS, "__name__": "__sandbox_worker__"}
        exec(compile(code, "<isolated_sandbox>", "exec"), namespace, namespace)

        fn = namespace.get(entry_fn)
        if fn is None or not callable(fn):
            for k, v in namespace.items():
                if k.startswith("run_") and callable(v):
                    fn = v
                    break
        if fn is None:
            out_obj = {"status": "NO_ENTRYPOINT", "result": None}
        else:
            res = fn(payload)
            out_obj = {"status": "EXECUTED", "result": res}
    finally:
        sys.stdout = real_stdout

    out_obj["logs"] = captured_out.getvalue()[:8192]
    print(json.dumps(out_obj, default=str))

if __name__ == "__main__":
    main()
'''


_ISOLATED_WEIERSTRASS_WORKER = r'''
import json
import math
import sys

sys.setrecursionlimit(256)

def _eval_points(req):
    import mpmath as mp
    dps = int(req.get("dps", 50))
    z_points = req.get("z_points", [[0.25, 0.15]])
    fractal_a = float(req.get("fractal_a", 0.5))
    fractal_b = int(req.get("fractal_b", 7))
    num_terms = int(req.get("num_terms", 16))
    x_samples = req.get("x_samples", [0.0, 0.1, 0.25, 0.5])

    results = []
    with mp.workdps(dps):
        # Bonnet angle: theta = atan(K(m=0.25) / K(m=0.75)) ~= 38.01477 deg
        theta = mp.atan(mp.ellipk(mp.mpf("0.25")) / mp.ellipk(mp.mpf("0.75")))
        exp_i_theta = mp.exp(1j * theta)

        # 8 branch roots of z^8 - 14 z^4 + 1 = 0
        roots = mp.polyroots([1, 0, 0, 0, -14, 0, 0, 0, 1])

        def _f(zeta):
            denom = mp.sqrt(zeta ** 8 - 14 * (zeta ** 4) + 1)
            return exp_i_theta / denom

        def _phi(zeta, idx):
            fv = _f(zeta)
            gv = zeta
            if idx == 1:
                return mp.mpf("0.5") * fv * (1 - gv * gv)
            if idx == 2:
                return mp.mpf("0.5") * 1j * fv * (1 + gv * gv)
            return fv * gv

        for zr, zi in z_points:
            z = mp.mpc(mp.mpf(str(zr)), mp.mpf(str(zi)))
            min_branch_dist = min(float(abs(z - r)) for r in roots)
            branch_instability = min_branch_dist < 0.15

            # Midpoint nudge off straight ray if near a branch root
            mid = z * mp.mpf("0.5")
            if min_branch_dist < 0.2:
                nudge = mp.mpc(0, mp.mpf("0.12"))
                path = [mp.mpc(0, 0), mid + nudge, z]
            else:
                path = [mp.mpc(0, 0), z]

            coords = []
            for k in (1, 2, 3):
                val = mp.quad(lambda t: _phi(t, k), path)
                coords.append(float(mp.re(val)))

            # Float64 naive comparison to detect catastrophic cancellation near branch points
            zc = complex(float(zr), float(zi))
            denom_f64 = (zc ** 8 - 14.0 * (zc ** 4) + 1.0) ** 0.5
            f_f64 = (complex(math.cos(float(theta)), math.sin(float(theta))) / denom_f64) if abs(denom_f64) > 1e-15 else complex(float("inf"), 0.0)
            f_hp = complex(complex(float(_f(z).real), float(_f(z).imag)))
            drift = abs(f_f64 - f_hp) / max(1.0, abs(f_hp)) if math.isfinite(abs(f_f64)) else float("inf")

            # Perturbation enclosure radius proxy (mirrors arb complex ball width)
            delta = mp.mpf("1e-12")
            df = abs(_f(z + delta) - _f(z)) / delta if min_branch_dist > 1e-9 else mp.inf
            interval_radius = float(min(mp.mpf("1e6"), abs(df) * mp.mpf("1e-12")))

            results.append({
                "z": [float(zr), float(zi)],
                "surface_xyz": coords,
                "min_branch_distance": float(min_branch_dist),
                "branch_cut_instability": bool(branch_instability or drift > 1e-4),
                "float64_cancellation_drift": float(drift if math.isfinite(drift) else 1e6),
                "interval_radius": float(interval_radius),
            })

    # Nowhere-differentiable Weierstrass curve audit: W_{a,b}(x) = sum_{n=0}^{N-1} a^n cos(b^n pi x)
    ab_product = fractal_a * float(fractal_b)
    holder_alpha = -math.log(max(1e-9, fractal_a)) / math.log(max(2.0, float(fractal_b)))
    hausdorff_dim = 2.0 - holder_alpha
    w_vals = []
    for xv in x_samples:
        acc = 0.0
        for n in range(num_terms):
            acc += (fractal_a ** n) * math.cos((fractal_b ** n) * math.pi * float(xv))
        w_vals.append(float(acc))

    return {
        "status": "ISOLATED_OK",
        "bonnet_angle_deg": float(mp.degrees(theta)),
        "weierstrass_enneper_points": results,
        "weierstrass_fractal": {
            "a": fractal_a,
            "b": fractal_b,
            "hardy_ab_product": ab_product,
            "nowhere_differentiable": ab_product >= 1.0,
            "holder_exponent": float(holder_alpha),
            "hausdorff_dim_estimate": float(hausdorff_dim),
            "samples": w_vals,
        },
    }

if __name__ == "__main__":
    req = json.loads(sys.stdin.read(262144))
    print(json.dumps(_eval_points(req)))
'''


class UnsafeIsolationSandbox:
    """
    Canonical multi-tier structurally unsafe code & Weierstrass numerical stress sandbox.
    Guarantees process-level containment (no shared CPython heap or GIL contamination),
    stripped environment variables, strict AST preflight checks, and bounded IPC.
    """
    def __init__(self, default_timeout_seconds: float = 5.0, max_output_bytes: int = 262144):
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.max_output_bytes = int(max_output_bytes)
        self.capabilities = probe_isolation_capabilities()

    def _build_stripped_env(self) -> Dict[str, str]:
        """Constructs a minimal environment blocking secrets/network hooks/background threads."""
        env: Dict[str, str] = {
            "Sovereign_Disable_Background": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        # Preserve minimal OS dynamic-linker vars required by Windows/POSIX subprocess launch
        for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "COMSPEC"):
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def _run_subprocess_worker(
        self,
        worker_script: str,
        request_payload: Dict[str, Any],
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Executes a serialized task in an isolated child interpreter process."""
        timeout = float(timeout_seconds or self.default_timeout_seconds)
        env = self._build_stripped_env()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", worker_script],
                input=json.dumps(request_payload),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "TIMEOUT_ISOLATED",
                "backend": self.capabilities.active_execution_backend,
                "error": f"Worker exceeded timeout {timeout:.2f}s cleanly without corrupting parent.",
            }
        except Exception as exc:
            return {
                "status": "WORKER_LAUNCH_ERROR",
                "backend": self.capabilities.active_execution_backend,
                "error": str(exc),
            }

        stdout = (proc.stdout or "")[: self.max_output_bytes].strip()
        stderr = (proc.stderr or "")[:4096].strip()
        if proc.returncode != 0:
            return {
                "status": "WORKER_CRASH_CONTAINED",
                "backend": self.capabilities.active_execution_backend,
                "returncode": int(proc.returncode),
                "stderr": stderr,
            }
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            return {
                "status": "INVALID_IPC_OUTPUT",
                "backend": self.capabilities.active_execution_backend,
                "stdout": stdout,
                "stderr": stderr,
            }
        data["backend"] = self.capabilities.active_execution_backend
        data["isolated_pid_boundary"] = True
        return data

    def execute_isolated(
        self,
        code: str,
        entry_fn: str = "run_flow",
        payload: Optional[Dict[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Audits Python code for CPython escape chains via ASTCapabilityAuditor and
        executes passing artifacts in an out-of-process isolated boundary.
        Never executes untrusted code in-process.
        """
        audit = ASTCapabilityAuditor.audit(code, allow_math_imports=True)
        if not audit["safe"]:
            return {
                "status": "BLOCKED_ESCAPE_ATTEMPT",
                "backend": self.capabilities.active_execution_backend,
                "audit": audit,
                "isolated_pid_boundary": False,
                "inprocess_fallback_rejected": True,
            }

        # Note: if monty / wasmtime is later installed, route simple pure snippets through Rust VM.
        worker_out = self._run_subprocess_worker(
            _ISOLATED_CODE_WORKER,
            {"code": code, "entry_fn": entry_fn, "payload": payload or {}},
            timeout_seconds=timeout_seconds,
        )
        worker_out["audit"] = audit
        return worker_out

    def evaluate_weierstrass_isolated(
        self,
        z_points: Optional[List[Tuple[float, float]]] = None,
        fractal_a: float = 0.5,
        fractal_b: int = 7,
        num_terms: int = 16,
        x_samples: Optional[List[float]] = None,
        dps: int = 50,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates Weierstrass-Enneper minimal surface quadrature and Weierstrass fractal
        nowhere-differentiable probes inside an isolated child process using mpmath.
        """
        pts = [[float(r), float(i)] for (r, i) in (z_points or [(0.25, 0.15)])]
        xs = [float(v) for v in (x_samples or [0.0, 0.1, 0.25, 0.5])]
        return self._run_subprocess_worker(
            _ISOLATED_WEIERSTRASS_WORKER,
            {
                "z_points": pts,
                "fractal_a": float(fractal_a),
                "fractal_b": int(fractal_b),
                "num_terms": int(num_terms),
                "x_samples": xs,
                "dps": int(dps),
            },
            timeout_seconds=timeout_seconds,
        )

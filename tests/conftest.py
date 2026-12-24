"""
Root pytest configuration for tiered test suites under tests/.

Ensures the workspace root is on sys.path so `src.*` and `hybrid_backend`
resolve identically regardless of which subdirectory pytest is invoked on,
and disables background ingestion/disk-scan threads by default for thermal safety.
"""

import os
import sys

os.environ.setdefault("Sovereign_Disable_Background", "1")
os.environ.setdefault("ARROW_USER_FS_THREADS", "0")
os.environ.setdefault("ARROW_DISABLE_S3", "1")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

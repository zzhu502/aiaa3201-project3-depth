"""Portable NYU runtime guards and explicit historical-source verification.

Standard library only. Importing this module performs no IO and loads no model.
Historical results are immutable: compatibility is limited to reviewed pairs of
source hashes, and the recorded original bytes must still be available in Git.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "environment/nyu-source-history.json"


def require_runtime():
    """Accept any Linux Python 3.10 venv, independent of user or directory."""
    if sys.platform != "linux":
        raise RuntimeError("Use Linux/WSL with the documented NYU environment.")
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("The pinned NYU environment requires Python 3.10.")
    if Path(sys.prefix).resolve() == Path(sys.base_prefix).resolve():
        raise RuntimeError("Use an isolated Python venv; see reports/nyu_environment.md.")


def runtime_source_paths():
    """Include the runtime and compatibility policy in every new run record."""
    return {"nyu_runtime": Path(__file__).resolve(), "nyu_source_history": HISTORY}


def source_record_matches(record):
    """Verify exact current bytes, or an explicitly reviewed historical version.

    This does not authorize changing data, weights, predictions, frozen scales,
    or numerical helpers. Only paths and old/current hashes listed in HISTORY
    can use the historical route. Missing Git history is an error, not a bypass.
    """
    relative = record["path"]
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Expected a project-relative POSIX source path.")
    part = PurePosixPath(relative)
    if part.is_absolute() or ".." in part.parts or ":" in relative:
        raise ValueError("Source path must stay inside the project.")
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError(f"Missing or out-of-project source: {relative}")
    expected = record["sha256"]
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("Invalid source SHA256.")
    current = hashlib.sha256(path.read_bytes()).hexdigest()
    if current == expected:
        return True

    history = json.loads(HISTORY.read_text(encoding="utf-8"))
    if history.get("schema_version") != 1:
        raise RuntimeError("Unsupported NYU source-history schema.")
    policy = history["files"].get(relative)
    if policy is None or current != policy["portable_sha256"]:
        return False
    versions = [v for v in policy["historical_versions"] if v["sha256"] == expected]
    if len(versions) != 1:
        return False
    commit = versions[0]["git_commit"]
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise RuntimeError("Invalid historical Git commit.")
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required to verify historical NYU sources.")
    result = subprocess.run(
        [git, "-C", str(ROOT), "show", f"{commit}:{relative}"],
        capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Historical source unavailable: {commit}:{relative}. "
            "Use the full project Git history; see reports/nyu_environment.md."
        )
    return hashlib.sha256(result.stdout).hexdigest() == expected

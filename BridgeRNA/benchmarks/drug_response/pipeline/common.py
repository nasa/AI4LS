from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import hashlib
import json
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1]
REPO = _RELEASE_ROOT
SHARED = _external_asset('')
# Compatibility name used by the shared, read-only model adapters. Model assets
# deliberately resolve in the shared checkout rather than this worktree.
REPO_ROOT = SHARED
RESULTS = BENCHMARK / "results"
WORK = BENCHMARK / "work"
CONFIG = _load_benchmark_json(BENCHMARK / "config.json")
RESULTS.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)


def checksum(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

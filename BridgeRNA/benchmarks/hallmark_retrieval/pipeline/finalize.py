#!/usr/bin/env python3
"""Write a checksum inventory for all benchmark deliverables."""

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json
from pathlib import Path
import hashlib, json
H=Path(__file__).resolve().parents[1]
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(16<<20),b''): h.update(b)
 return h.hexdigest()
rows=[]
for root in [H/'results',H/'work']:
 for p in sorted(root.rglob('*')):
  if p.is_file() and p.name not in {'output_manifest.json'}:
   rows.append({'path':str(p.relative_to(H)),'bytes':p.stat().st_size,'sha256':sha(p),'regenerable':str(p.relative_to(H)).startswith('work/')})
(H/'results'/'output_manifest.json').write_text(json.dumps({'files':rows},indent=2))
print(f"Wrote checksums for {len(rows)} outputs")

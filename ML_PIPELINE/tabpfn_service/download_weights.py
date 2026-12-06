"""Download TabPFN's weights into the cache once, so pipeline runs don't wait for it.

    docker compose run --rm tabpfn_service python download_weights.py            # TabPFN-3.5
    docker compose run --rm tabpfn_service python download_weights.py v3.5-fast

Needs TABPFN_TOKEN and HF_TOKEN in the environment (see README / docker-compose block).
"""
import sys

import numpy as np

from src.tabpfn_runner import make_tabpfn

version = sys.argv[1] if len(sys.argv) > 1 else "v3.5"
X = np.random.default_rng(0).normal(size=(20, 5))
y = np.repeat([0, 1], 10)
make_tabpfn(version, n_estimators=1).fit(X, y)
print(f"TabPFN {version} weights are in the cache.")

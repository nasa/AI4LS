#!/usr/bin/env bash
# Install (first time) and start a self-hosted OpenScientist next to the ML pipeline, then attach its web
# container to the pipeline's Docker network as "openscientist", where the orchestration's /openscientist/
# pass-through reaches it. Run from a terminal on the pipeline server: the first run asks the setup questions.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OS_DIR="${OPENSCIENTIST_DIR:-$HERE/openscientist}"
OS_REF="${OPENSCIENTIST_REF:-ac43a2a}"            # pinned upstream commit (tested layout); set to update
NETWORK="${PIPELINE_NETWORK:-}"
# The setup tool runs on the host: use Python 3.12 (what OpenScientist's own images use). uv fetches it if
# needed. Newer versions can lack prebuilt packages (e.g. cffi for weasyprint) and fail to compile them.
export UV_PYTHON="${UV_PYTHON:-3.12}"

command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is required: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
# The pipeline's network: compose prefixes it with the project name (e.g. ml_pipeline_ml-pipeline-network)
if [ -z "$NETWORK" ]; then
  if docker network inspect ml-pipeline-network >/dev/null 2>&1; then
    NETWORK=ml-pipeline-network
  else
    NETWORK="$(docker network ls --format '{{.Name}}' | grep -E '(^|_)ml-pipeline-network$' | head -1 || true)"
  fi
fi
if [ -z "$NETWORK" ] || ! docker network inspect "$NETWORK" >/dev/null 2>&1; then
  echo "The pipeline's Docker network (…ml-pipeline-network) was not found: start the ML pipeline first" \
       "(docker compose up -d), or set PIPELINE_NETWORK to its name (docker network ls)." >&2
  exit 1
fi
echo "Pipeline network: $NETWORK"

if [ ! -d "$OS_DIR/.git" ]; then
  git clone https://github.com/openscientist-io/openscientist.git "$OS_DIR"
fi
cd "$OS_DIR"
git cat-file -e "$OS_REF^{commit}" 2>/dev/null || git fetch -q origin
git -c advice.detachedHead=false checkout -q "$OS_REF"

# First run: the setup wizard (see README.md for the answers), then build and start. Later runs: start.
uv run openscientist

CID="$(docker compose -f docker-compose.yml ps -q openscientist)"
[ -n "$CID" ] || { echo "The OpenScientist web container is not running: docker compose logs openscientist" >&2; exit 1; }
if docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$CID" | grep -qw "$NETWORK"; then
  echo "OpenScientist is already on $NETWORK."
else
  docker network connect --alias openscientist "$NETWORK" "$CID"
  echo "Attached OpenScientist to $NETWORK as 'openscientist'."
fi
echo "Web UI (through an SSH tunnel): http://localhost:${PORT:-8080}   Pipeline pass-through: <orchestration>/openscientist/api/v1/"

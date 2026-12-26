#!/usr/bin/env bash
# Stop the OLD stand-alone OpenScientist stack (compose project "openscientist", started by
# start_openscientist.sh / uv run openscientist), keeping its database volume and job files.
# Only needed once, when moving OpenScientist into the pipeline's compose project (see README).
# Afterwards stop OpenScientist like any pipeline service: docker compose stop openscientist ...
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "${OPENSCIENTIST_DIR:-$HERE/openscientist}"
docker compose -p openscientist -f docker-compose.yml down     # no -v: the volumes stay

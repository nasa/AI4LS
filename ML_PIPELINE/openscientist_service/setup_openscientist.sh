#!/usr/bin/env bash
# One-time OpenScientist configuration, without uv: runs OpenScientist's own setup wizard
# inside the base image and writes .env, .env.db and .env.owner in the checkout.
#
#   ./setup_openscientist.sh                 # clone/check out the pinned commit, build the base image,
#                                            # run the wizard if the checkout is not configured yet
#   ./setup_openscientist.sh --reconfigure   # run the wizard again (keeps the generated secrets)
#
# Then: ./build_openscientist.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS_REPO="${OS_REPO:-https://github.com/openscientist-io/openscientist.git}"
OS_REF="${OS_REF:-ac43a2a}"
OS_DIR="$HERE/openscientist"
BASE_IMAGE="${OPENSCIENTIST_BASE_IMAGE:-openscientist-base:latest}"

if [ ! -d "$OS_DIR/.git" ]; then
  git clone "$OS_REPO" "$OS_DIR"
fi
git -C "$OS_DIR" fetch --quiet origin || true
git -C "$OS_DIR" checkout --quiet "$OS_REF"
echo "OpenScientist checkout at $(git -C "$OS_DIR" rev-parse --short HEAD)"

# The requirements files go inside the build context (as .pipreqs/), so the builds work with the
# classic builder too (no BuildKit / buildx needed).
stage_requirements() {
  mkdir -p "$OS_DIR/.pipreqs"
  cp "$HERE/pip/requirements.txt" "$HERE/pip/requirements-executor.txt" "$OS_DIR/.pipreqs/"
  grep -qxF '.pipreqs/' "$OS_DIR/.git/info/exclude" 2>/dev/null || echo '.pipreqs/' >> "$OS_DIR/.git/info/exclude"
}

echo "Building $BASE_IMAGE (the wizard runs in it) ..."
stage_requirements
docker build -f "$HERE/docker/Dockerfile.base" -t "$BASE_IMAGE" "$OS_DIR"

if [ -f "$OS_DIR/.env" ] && [ -f "$OS_DIR/.env.db" ] && [ -f "$OS_DIR/.env.owner" ] && [ "${1:-}" != "--reconfigure" ]; then
  echo "Already configured (.env, .env.db and .env.owner exist). Use --reconfigure to run the wizard again."
  exit 0
fi

# The checkout is mounted at its own path and the source put first on the import path, so the
# wizard sees the real files. Host networking, so its live check reaches a local model server
# (e.g. Ollama on 172.17.0.1:11434) exactly as the stack will. Runs as you, so you own the files.
docker run --rm -it \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --network host \
  -v "$OS_DIR:$OS_DIR" -w "$OS_DIR" \
  -e PYTHONPATH="$OS_DIR/src" \
  "$BASE_IMAGE" python -m openscientist.cli setup

echo "Configured. Next: ./build_openscientist.sh"

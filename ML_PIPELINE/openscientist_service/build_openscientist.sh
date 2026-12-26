#!/usr/bin/env bash
# Build OpenScientist's images with pip (no uv) and start it as part of the pipeline's compose project.
#
#   ./build_openscientist.sh            # build everything, then start (or restart) OpenScientist
#   ./build_openscientist.sh --no-up    # build only
#
# What `uv run openscientist` did, step by step:
#   1. record the checkout's absolute path (OPENSCIENTIST_HOST_PROJECT_DIR) and the pipeline network in .env
#   2. build the base, executor and agent images
#   3. record the executor and agent image digests in .env (the launcher runs only these)
#   4. give the jobs directory to the jobs group (gid 1001)
#   5. build the web and launcher images and start them with the pipeline's docker compose
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE="$(cd "$HERE/.." && pwd)"
OS_DIR="$HERE/openscientist"
ENV_FILE="$OS_DIR/.env"

[ -f "$ENV_FILE" ] || { echo "No $ENV_FILE yet: run ./setup_openscientist.sh first." >&2; exit 1; }

get_env() { grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2- || true; }
set_env() {   # set KEY=VALUE in .env, replacing an existing line or appending one
  local key="$1" value="$2"
  if grep -qE "^$key=" "$ENV_FILE"; then
    sed -i "s|^$key=.*|$key=$value|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}

BASE_IMAGE="$(get_env OPENSCIENTIST_BASE_IMAGE)";         BASE_IMAGE="${BASE_IMAGE:-openscientist-base:latest}"
EXECUTOR_IMAGE="$(get_env OPENSCIENTIST_EXECUTOR_IMAGE)"; EXECUTOR_IMAGE="${EXECUTOR_IMAGE:-openscientist-executor:latest}"
AGENT_IMAGE="$(get_env OPENSCIENTIST_AGENT_IMAGE)";       AGENT_IMAGE="${AGENT_IMAGE:-openscientist-agent:latest}"
COMMIT="$(git -C "$OS_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BUILD_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ARGS=(--build-arg "BASE_IMAGE=$BASE_IMAGE" --build-arg "OPENSCIENTIST_COMMIT=$COMMIT" --build-arg "BUILD_TIME=$BUILD_TIME")

# 1. Paths and networks
set_env OPENSCIENTIST_HOST_PROJECT_DIR "$OS_DIR"
NET="$(get_env OPENSCIENTIST_PIPELINE_NETWORK)"
if [ -z "$NET" ]; then
  NET="$(docker network ls --format '{{.Name}}' | grep -E '(^|_)ml-pipeline-network$' | head -1 || true)"
  NET="${NET:-ml_pipeline_ml-pipeline-network}"
  set_env OPENSCIENTIST_PIPELINE_NETWORK "$NET"
fi
docker network inspect "$NET" >/dev/null 2>&1 || {
  echo "The pipeline network $NET does not exist yet: start the pipeline once (docker compose up -d) and re-run." >&2; exit 1; }
DB_VOLUME="$(get_env OPENSCIENTIST_DB_VOLUME)";         DB_VOLUME="${DB_VOLUME:-openscientist_postgres_data}"
SOCKET_VOLUME="$(get_env OPENSCIENTIST_SOCKET_VOLUME)"; SOCKET_VOLUME="${SOCKET_VOLUME:-openscientist_launcher_socket}"
for v in "$DB_VOLUME" "$SOCKET_VOLUME"; do
  docker volume inspect "$v" >/dev/null 2>&1 || { docker volume create "$v" >/dev/null; echo "Created volume $v"; }
done

# 2. Base and job images
# The requirements files go inside the build context (as .pipreqs/), so the builds work with the
# classic builder too (no BuildKit / buildx needed).
stage_requirements() {
  mkdir -p "$OS_DIR/.pipreqs"
  cp "$HERE/pip/requirements.txt" "$HERE/pip/requirements-executor.txt" "$OS_DIR/.pipreqs/"
  grep -qxF '.pipreqs/' "$OS_DIR/.git/info/exclude" 2>/dev/null || echo '.pipreqs/' >> "$OS_DIR/.git/info/exclude"
}
stage_requirements
build() { docker build -f "$HERE/docker/$1" "${ARGS[@]}" -t "$2" "$OS_DIR"; }
echo "== base image";     build Dockerfile.base     "$BASE_IMAGE"
echo "== executor image"; build Dockerfile.executor "$EXECUTOR_IMAGE"
echo "== agent image";    build Dockerfile.agent    "$AGENT_IMAGE"

# 3. Digests the launcher accepts
set_env EXECUTOR_IMAGE_DIGESTS "$(docker image inspect --format '{{.Id}}' "$EXECUTOR_IMAGE")"
set_env AGENT_IMAGE_DIGESTS    "$(docker image inspect --format '{{.Id}}' "$AGENT_IMAGE")"
echo "Recorded the executor and agent image digests in .env"

# 4. Jobs directory: group 1001, setgid, group-writable (OpenScientist's own script)
mkdir -p "$OS_DIR/jobs" "$OS_DIR/data" "$OS_DIR/skills"
docker run --rm --user root -v "$OS_DIR/jobs:/jobs" "$BASE_IMAGE" sh -c '
  chgrp 1001 /jobs && chmod 2770 /jobs &&
  find /jobs -mindepth 1 \( ! -group 1001 -o -type d ! -perm -2070 -o -type f ! -perm -060 \) \
    \( -type l -exec chgrp -h 1001 {} + -o -type d -exec chgrp 1001 {} + -exec chmod g+rwxs {} + \
       -o -exec chgrp 1001 {} + -exec chmod g+rwX {} + \) -printf . > /tmp/changed &&
  echo "Gave $(wc -c < /tmp/changed) entries of the jobs tree to the jobs group."'

# 5. Web and launcher, through the pipeline's compose project
cd "$PIPELINE"
docker compose build --build-arg "OPENSCIENTIST_COMMIT=$COMMIT" --build-arg "BUILD_TIME=$BUILD_TIME" \
  openscientist openscientist-migrate openscientist-launcher
if [ "${1:-}" != "--no-up" ]; then
  # --force-recreate on the launcher, so it reads the digests just recorded
  docker compose up -d --force-recreate openscientist-launcher
  docker compose up -d openscientist
  echo "Waiting for OpenScientist to become healthy ..."
  PORT="$(get_env PORT)"; PORT="${PORT:-8080}"
  for _ in $(seq 1 60); do
    if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null; then
      echo "OpenScientist is up (http://127.0.0.1:$PORT on this machine; the notebook uses the orchestration's /openscientist)."
      exit 0
    fi
    sleep 5
  done
  echo "Not healthy after 5 minutes: docker compose logs openscientist openscientist-launcher" >&2
  exit 1
fi

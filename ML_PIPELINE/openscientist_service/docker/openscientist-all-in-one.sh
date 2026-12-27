#!/usr/bin/env bash
# Entry point of the single OpenScientist container. Replaces the five compose services:
#   openscientist-postgres      -> PostgreSQL 18, as user postgres; logins from loopback and openscientist-net only
#   openscientist-db-bootstrap  -> bootstrap.sql (logins and passwords), every start
#   openscientist-migrate       -> alembic upgrade head, every start
#   openscientist-launcher      -> python -m openscientist_launcher, as root (it holds the Docker socket)
#   openscientist               -> the web app, as user web (uid 1002), which cannot use the socket itself
# If any long-running part stops, the others are stopped and the container exits, so Docker's
# restart policy starts all of it again.
set -euo pipefail

PGBIN=/usr/lib/postgresql/18/bin
export PGDATA="${PGDATA:-/var/lib/postgresql/18/docker}"
export PGHOST=127.0.0.1 PGPORT=5432
: "${POSTGRES_USER:=openscientist}" "${POSTGRES_DB:=openscientist}"
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD missing (.env.db)}"
log() { echo "[all-in-one] $*"; }
as_postgres() { setpriv --reuid postgres --regid postgres --init-groups "$@"; }
# The web and the launcher never get the database superuser's or owner's password.
SECRET_UNSET=(-u POSTGRES_PASSWORD -u POSTGRES_OWNER_PASSWORD -u PGPASSWORD)

pids=()
shutdown() {
  log "stopping"
  for pid in "${pids[@]:-}"; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]:-}"; do [ -n "$pid" ] && wait "$pid" 2>/dev/null || true; done
  # then the database: SIGTERM is a clean shutdown once its clients are gone (background
  # processes of a script ignore SIGINT, so that one would not work)
  if [ -n "${PG_PID:-}" ]; then kill -TERM "$PG_PID" 2>/dev/null || true; wait "$PG_PID" 2>/dev/null || true; fi
  pids=(); PG_PID=
}
trap 'trap - EXIT; shutdown; exit 0' TERM INT
# Any failure during start-up (set -e) also stops what was already started.
trap 'rc=$?; [ "$rc" = 0 ] || { log "start-up failed (exit $rc)"; shutdown; }' EXIT

# --- PostgreSQL ---------------------------------------------------------------------------------
mkdir -p "$PGDATA" /run/postgresql
chown postgres:postgres /var/lib/postgresql "$PGDATA" /run/postgresql
chmod 700 "$PGDATA"
fresh=0
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  log "initialising a new database in $PGDATA"
  pw="$(mktemp)"; printf '%s' "$POSTGRES_PASSWORD" > "$pw"; chown postgres "$pw"
  as_postgres "$PGBIN/initdb" -D "$PGDATA" -U "$POSTGRES_USER" --pwfile="$pw" \
    --auth-local=scram-sha-256 --auth-host=scram-sha-256 --locale=en_US.UTF-8 --encoding=UTF8
  rm -f "$pw"; fresh=1
fi
# Who may log in: loopback (bootstrap, migrations) and OpenScientist's own network, where the web
# (through openscientist-db) and the per-job agent containers connect. Not the pipeline's network,
# which this container is also on. Password logins only (the stock postgres image trusted 127.0.0.1).
JOB_NET="${LAUNCHER_NETWORK:-openscientist-net}"
JOB_SUBNET="$(curl -fs --unix-socket /var/run/docker.sock "http://localhost/networks/$JOB_NET" 2>/dev/null \
  | python -c 'import json,sys; print(json.load(sys.stdin)["IPAM"]["Config"][0]["Subnet"])' 2>/dev/null || true)"
if [ -n "$JOB_SUBNET" ]; then
  log "database logins allowed from loopback and $JOB_NET ($JOB_SUBNET)"
  NET_LINE="host  all all $JOB_SUBNET scram-sha-256"
else
  log "WARNING: could not read the subnet of $JOB_NET; allowing logins from every network this container is on"
  NET_LINE="host  all all samenet scram-sha-256"
fi
cat > "$PGDATA/pg_hba.conf" <<HBA
local all all              scram-sha-256
host  all all 127.0.0.1/32 scram-sha-256
host  all all ::1/128      scram-sha-256
$NET_LINE
HBA
chown postgres:postgres "$PGDATA/pg_hba.conf"; chmod 600 "$PGDATA/pg_hba.conf"

# started directly (not through a shell function), so $! is postgres itself and signals reach it
setpriv --reuid postgres --regid postgres --init-groups \
  "$PGBIN/postgres" -D "$PGDATA" -c listen_addresses='*' -c port=5432 &
PG_PID=$!
for _ in $(seq 1 120); do
  kill -0 "$PG_PID" 2>/dev/null || { PG_PID=; log "postgres exited during start (see above)"; exit 1; }
  "$PGBIN/pg_isready" -q -h 127.0.0.1 -U "$POSTGRES_USER" && break
  sleep 1
done
"$PGBIN/pg_isready" -q -h 127.0.0.1 -U "$POSTGRES_USER" || { log "postgres not ready after 120 s"; exit 1; }
sleep 1; kill -0 "$PG_PID" 2>/dev/null || { PG_PID=; log "postgres exited during start (see above)"; exit 1; }
export PGPASSWORD="$POSTGRES_PASSWORD"
if [ "$fresh" = 1 ]; then
  psql -X -q -U "$POSTGRES_USER" -d postgres -c "CREATE DATABASE \"$POSTGRES_DB\""
fi

# --- bootstrap (logins) and migrations ----------------------------------------------------------
log "bootstrap"
psql -X -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /app/docker/postgres/bootstrap.sql
unset PGPASSWORD
log "migrations"
( cd /app && OWNER_DATABASE_URL="postgresql+asyncpg://openscientist_owner@127.0.0.1:5432/$POSTGRES_DB" \
    alembic upgrade head )

# --- launcher, then web -------------------------------------------------------------------------
log "launcher"
mkdir -p /run/launcher
env "${SECRET_UNSET[@]}" python -m openscientist_launcher &
pids+=($!)
sock="${LAUNCHER_SOCKET_PATH:-/run/launcher/launcher.sock}"
for _ in $(seq 1 60); do [ -S "$sock" ] && break; sleep 1; done
[ -S "$sock" ] || { log "launcher socket $sock did not appear"; shutdown; exit 1; }

log "web"
cd /app
env "${SECRET_UNSET[@]}" HOME=/home/web \
  setpriv --reuid 1002 --regid 1001 --init-groups \
  python -m openscientist.web_app --host 0.0.0.0 --port 8080 &
pids+=($!)

# --- run until one part stops -------------------------------------------------------------------
set +e; trap - EXIT
wait -n "${pids[@]}" "$PG_PID"
code=$?
log "a process exited (code $code); stopping the rest so the container restarts"
shutdown
exit "${code:-1}"

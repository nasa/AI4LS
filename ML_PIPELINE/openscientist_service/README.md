# Self-hosted OpenScientist for the ML pipeline

OpenScientist ([github.com/openscientist-io/openscientist](https://github.com/openscientist-io/openscientist),
Apache-2.0, pinned to commit `ac43a2a`) runs as **one container**, the `openscientist` service of the pipeline's own
`docker compose` project, built with pip. Nothing needs uv, on the host or in the images.

```
Colab notebook ──HTTP──> orchestration :8000 /openscientist/api/v1/...   (pass-through, API only)
                              │ ml-pipeline-network
                              └──> openscientist (one container)
                                     ├─ web app + API :8080        (user web, uid 1002)
                                     ├─ launcher                   (root; holds the Docker socket)
                                     └─ PostgreSQL 18 on 127.0.0.1 (user postgres)
                                          │ openscientist-net
                                          └──> per-job agent + executor containers (started by the launcher)
```

The container's start script (`docker/openscientist-all-in-one.sh`) does what five services used to: starts
PostgreSQL, applies `bootstrap.sql` (logins), runs the migrations, starts the launcher and then the web. If any of
them stops, it stops the rest and the container exits, so Docker restarts all of it. The web and launcher processes
don't get the database superuser's or owner's password.

**Trade-off:** OpenScientist normally keeps the Docker socket (root on this machine) in a container of its own. Here
it is mounted into the same container as the web app. The web process runs as uid 1002 and can't use the socket,
but a flaw that gave an attacker root inside the container would now reach the socket too. The web is published on
loopback only, and the API is reachable from outside only through the orchestration's pass-through, with an API key.

The per-job agent and executor containers stay separate: they are the sandbox the agent's code runs in.

## What's here

| File | What it is |
|---|---|
| `pip/requirements.txt` | Every dependency of the web, launcher and agent images, pinned with hashes: OpenScientist's `uv.lock` exported with `uv export --locked --no-dev --no-emit-project` |
| `pip/requirements-executor.txt` | The same plus the `executor` extra (scipy, scikit-learn, statsmodels, scanpy, pydeseq2, ...) |
| `docker/Dockerfile.base` `.web` `.launcher` `.executor` `.agent` | The repo's five Dockerfiles, with `uv export … && uv pip install` replaced by `pip install --require-hashes -r …` |
| `docker/Dockerfile.all-in-one`, `docker/openscientist-all-in-one.sh` | The single container: the web image plus PostgreSQL 18, and its start script |
| `compose.openscientist.yml` | The one `openscientist` service, included in the pipeline's `docker-compose.yml` |
| `setup_openscientist.sh` | One-time: clones the pinned commit, builds the base image and runs OpenScientist's setup wizard inside it, writing `.env`, `.env.db` and `.env.owner` |
| `build_openscientist.sh` | Builds all images, records the job-image digests the launcher checks, prepares the jobs directory, backs up the database and stops the earlier OpenScientist containers if they're running, then starts the single container |
| `make_api_key.sh` | Creates an API key without a browser (dev mode) |

How the repo's build maps onto this:

| `uv run openscientist` (host) | here |
|---|---|
| setup wizard | `setup_openscientist.sh` runs the same wizard in the base image |
| `uv export` + `uv pip install` in each Dockerfile | `pip install --require-hashes -r pip/requirements*.txt` |
| builds base → executor → agent, records `AGENT_IMAGE_DIGESTS` / `EXECUTOR_IMAGE_DIGESTS` | `build_openscientist.sh` steps 2–3 |
| records `OPENSCIENTIST_HOST_PROJECT_DIR`, prepares `jobs/` | `build_openscientist.sh` steps 1 and 4 |
| `docker compose up` of its own project | `docker compose up` of the pipeline's project |

## Requirements

- Docker Compose 2.20 or later (`docker compose version`), for `include` with its own `env_file`.
- The pipeline's network must exist (start the pipeline once).
- Memory: each running job starts an agent (8 GB limit) and an executor (2 GB), plus about 2 GB for the web and
  database.
- A model server, e.g. Ollama on `172.17.0.1:11434` with `OLLAMA_KEEP_ALIVE=-1`.

## Moving from the five-container setup

Your configuration (`openscientist/.env*`) and the database volume (users, API keys, jobs) are kept.

```bash
cd ~/MLPIPE/AI4LS/ML_PIPELINE/openscientist_service
./build_openscientist.sh
```

Before it starts the new container, the script dumps the database to `db-backup-<time>.sql` (readable by you only),
then stops and removes the old `openscientist-postgres`, `-launcher`, `-migrate` and `-db-bootstrap` containers (two
PostgreSQL servers must never open the same data). Afterwards `docker compose ps` shows one `openscientist`
container. The `openscientist_launcher_socket` volume is no longer used; remove it with
`docker volume rm openscientist_launcher_socket` once everything works.

If the new container won't start, restore the earlier setup with the previous `compose.openscientist.yml` and the
backup: `cat db-backup-….sql | docker compose exec -T openscientist-postgres psql -U openscientist -d postgres`.

## Fresh install

```bash
cd openscientist_service
./setup_openscientist.sh      # answers: as for the stand-alone setup (Ollama, dev_mode, bind 127.0.0.1, ...)
# add the include block above to the pipeline's docker-compose.yml
./build_openscientist.sh
./make_api_key.sh             # prints colab:<secret>; put it in the Colab secret OPENSCIENTIST_LOCAL_API_KEY
```

## Day to day

From the pipeline folder, OpenScientist is just more services:

```bash
docker compose ps | grep openscientist
docker compose logs -f openscientist
docker compose restart openscientist
docker compose up -d          # starts it with the rest of the pipeline
```

After changing `OS_REF` (a newer OpenScientist), re-export the requirements from its `uv.lock` (once, anywhere
with uv: the two `uv export` commands at the top of the files), then run `./build_openscientist.sh`. Run that
script too after anything removes the job images (e.g. `docker system prune`): the launcher reports
"agent image is missing or off the digest allow-list" until they are rebuilt.

## Troubleshooting

- **`required variable … is missing a value: run ./build_openscientist.sh first`**: the pipeline's compose file
  can't be read until that script has recorded the paths and digests in `openscientist/.env`.
- **Container unhealthy:** `docker inspect $(docker compose ps -q openscientist) --format '{{range .State.Health.Log}}{{.Output}}{{end}}'` (the check covers both the web and the launcher).
- **Start-up stops:** `docker compose logs --tail 80 openscientist`; lines starting `[all-in-one]` say which step failed.
- **Notebook gets 502 from the pass-through:** `docker compose exec orchestration_service python -c "import urllib.request; print(urllib.request.urlopen('http://openscientist:8080/health').status)"` should print `200`.

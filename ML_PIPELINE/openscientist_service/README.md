# Self-hosted OpenScientist for the ML pipeline

OpenScientist ([github.com/openscientist-io/openscientist](https://github.com/openscientist-io/openscientist),
Apache-2.0, pinned to commit `ac43a2a`) runs as part of the pipeline's own `docker compose` project, built with
pip. Nothing needs uv, on the host or in the images.

```
Colab notebook ──HTTP──> orchestration :8000 /openscientist/api/v1/...   (pass-through, API only)
                              │ ml-pipeline-network
                              └──> openscientist:8080  (web + API)
                                        │ openscientist-net
                                        ├── openscientist-postgres
                                        └── openscientist-launcher ──> per-job agent + executor containers
```

The web is published only on the server's loopback address (pages through an SSH tunnel). Job containers run on
`openscientist-net` and never on the pipeline's network.

## What's here

| File | What it is |
|---|---|
| `pip/requirements.txt` | Every dependency of the web, launcher and agent images, pinned with hashes: OpenScientist's `uv.lock` exported with `uv export --locked --no-dev --no-emit-project` |
| `pip/requirements-executor.txt` | The same plus the `executor` extra (scipy, scikit-learn, statsmodels, scanpy, pydeseq2, ...) |
| `docker/Dockerfile.base` `.web` `.launcher` `.executor` `.agent` | The repo's five Dockerfiles, with `uv export … && uv pip install` replaced by `pip install --require-hashes -r …` |
| `compose.openscientist.yml` | The repo's `docker-compose.yml` as services of the pipeline's project (`openscientist-postgres`, `-db-bootstrap`, `-migrate`, `-launcher`, and the web `openscientist`) |
| `setup_openscientist.sh` | One-time: clones the pinned commit, builds the base image and runs OpenScientist's setup wizard inside it, writing `.env`, `.env.db` and `.env.owner` |
| `build_openscientist.sh` | Builds all images, records the job-image digests the launcher checks, prepares the jobs directory and starts the services: what `uv run openscientist` did |
| `make_api_key.sh` | Creates an API key without a browser (dev mode) |
| `stop_openscientist.sh` | Stops the old stand-alone stack, for the move described below |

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

## Moving from the stand-alone stack (`start_openscientist.sh`)

Your configuration (`openscientist/.env*`) and the database volume (users, API keys, jobs) are kept.

```bash
cd ~/MLPIPE/AI4LS/ML_PIPELINE/openscientist_service
./stop_openscientist.sh                          # stops the old project "openscientist"; volumes stay
docker volume ls | grep openscientist            # expect openscientist_postgres_data and openscientist_launcher_socket
```

Add this at the top level of the pipeline's `docker-compose.yml` (next to `services:`):

```yaml
include:
  - path: openscientist_service/compose.openscientist.yml
    project_directory: openscientist_service/openscientist
    env_file: openscientist_service/openscientist/.env
```

Then:

```bash
./build_openscientist.sh
```

If your volumes have other names, set `OPENSCIENTIST_DB_VOLUME` and `OPENSCIENTIST_SOCKET_VOLUME` in
`openscientist/.env` first.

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
docker compose logs -f openscientist openscientist-launcher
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
- **Launcher unhealthy:** `docker inspect $(docker compose ps -q openscientist-launcher) --format '{{range .State.Health.Log}}{{.Output}}{{end}}'`.
- **Notebook gets 502 from the pass-through:** `docker compose exec orchestration_service python -c "import urllib.request; print(urllib.request.urlopen('http://openscientist:8080/health').status)"` should print `200`.

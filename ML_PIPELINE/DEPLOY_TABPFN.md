# Adding TabPFN to the pipeline

## 1. Weights access (once)

TabPFN-3.5's weights are gated twice:

1. **Prior Labs:** sign in at https://ux.priorlabs.ai. Under **Licenses**, accept the TabPFN-3.5 license, then create an API key. This key becomes `TABPFN_TOKEN`.
2. **Hugging Face:** sign in, open https://huggingface.co/Prior-Labs/tabpfn_3_5 and accept the terms. Then create a read token under Settings → Access Tokens. This token becomes `HF_TOKEN`.

Put both tokens in a `.env` file next to `docker-compose.yml`, and keep that file out of git:

```
TABPFN_TOKEN=...
HF_TOKEN=hf_...
```

## 2. Files

Copy the folders from this zip into your project:

- **`tabpfn_service/`**: the new service. It builds its own gRPC stubs.
- **`orchestration_service/src/`**:
  - `main.py` and `models.py`. These include the earlier within-study centering and leave-one-study-out changes.
  - New: `tabpfn_models.py` and `clients/tabpfn_client.py`.
- **`notebook/mlpipe_alpha_part_1.ipynb`**

Then generate the orchestration service's stubs from the project root. On macOS, `sed -i` needs `''`:

```bash
python -m grpc_tools.protoc -I tabpfn_service/proto \
  --python_out=orchestration_service/src/generated --grpc_python_out=orchestration_service/src/generated \
  tabpfn_service/proto/tabpfn_service.proto
sed -i '' 's/^import tabpfn_service_pb2 as/from src.generated import tabpfn_service_pb2 as/' \
  orchestration_service/src/generated/tabpfn_service_pb2_grpc.py
```

## 3. docker-compose.yml

Add the service and a volume for the weights cache:

```yaml
  tabpfn_service:
    build: ./tabpfn_service
    container_name: ml-pipeline-tabpfn
    networks:
      - ml-pipeline-network
    environment:
      - TABPFN_TOKEN=${TABPFN_TOKEN}
      - HF_TOKEN=${HF_TOKEN}
      - TABPFN_MAX_CONCURRENT=1
    volumes:
      - tabpfn_models:/models        # weights are downloaded once and kept here

volumes:
  tabpfn_models:
```

If you already have a top-level `volumes:` section, add `tabpfn_models:` to it.

The orchestration service finds the new service at `tabpfn_service:50056` by default. To use a different address, set `TABPFN_SERVICE_URL`.

## 4. Build, download weights, run

```bash
docker compose build tabpfn_service orchestration_service
docker compose run --rm tabpfn_service python download_weights.py      # once; checks both tokens
docker compose up -d tabpfn_service orchestration_service
docker compose exec orchestration_service getent hosts tabpfn_service   # should print an IP
```

## 5. Turn it on in a configuration

```python
"tabpfn": {"enabled": True},                        # defaults below
# "model_version": "v3.5",      # or "v3.5-fast" (faster on CPU)
# "n_estimators": 4,            # TabPFN's internal ensemble; fewer = faster
# "gene_set": "top_n", "top_n": 50,
# "n_permutations": 0,          # >0: significance test like the ML ensemble's (slow on CPU)
# "loso": True,                 # leave-one-study-out
```

## Notes

- **Hardware.** Docker on a Mac runs TabPFN on CPU; it can't use the Apple GPU. Give Docker enough memory, probably 4 GB or more for this service. The first run is the slowest.
- **Licensing.** TabPFN-2.5 through 3.5 weights are for non-commercial use. TabPFN-2 (`"model_version": "v2"`) has a permissive license, but it was trained for at most 500 features.
- **What TabPFN gets.** It uses the same data as the ML ensemble, including within-study centering when `center_by_study` is on, and the same train/test split. Its test accuracy is therefore directly comparable with the ensemble's.

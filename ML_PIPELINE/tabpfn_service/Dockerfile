# tabpfn_service: TabPFN (Prior Labs' tabular foundation model) as a gRPC service.
# Own image: TabPFN needs Python >= 3.10 and a recent PyTorch.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TABPFN_NO_BROWSER=1 \
    TABPFN_MODEL_CACHE_DIR=/models/tabpfn \
    HF_HOME=/models/huggingface \
    TABPFN_DEVICE=auto
# No PYTORCH_CUDA_ALLOC_CONF=expandable_segments: it needs CUDA virtual-memory calls that the VM's
# virtual GPU (GRID A100X) rejects with "CUDA driver error: operation not supported".

WORKDIR /app

# PyTorch with CUDA, so TabPFN can use the GPU it shares with Ollama (it falls back to the CPU when
# there's no GPU or not enough free GPU memory). TORCH_VARIANT=cpu builds the much smaller CPU-only
# image instead. On ARM (Apple Silicon) the plain PyPI wheel is used: Docker on a Mac has no GPU.
ARG TORCH_VARIANT=cu126
RUN pip install --upgrade pip && \
    if [ "$(uname -m)" = "x86_64" ]; then \
        pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}"; \
    else \
        pip install torch; \
    fi

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY proto/ proto/
COPY src/ src/
COPY download_weights.py .

# gRPC stubs are generated here, with this image's grpcio-tools/protobuf, so they always match.
# (orchestration still needs its own copy in src/generated/, made the usual way.)
RUN python -m grpc_tools.protoc -I proto --python_out=src --grpc_python_out=src proto/tabpfn_service.proto && \
    sed -i 's/^import tabpfn_service_pb2 as/from src import tabpfn_service_pb2 as/' src/tabpfn_service_pb2_grpc.py && \
    touch src/__init__.py

RUN mkdir -p /models/tabpfn /models/huggingface
EXPOSE 50056
CMD ["python", "-m", "src.server"]

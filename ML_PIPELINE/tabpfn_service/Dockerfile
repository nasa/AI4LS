# tabpfn_service: TabPFN (Prior Labs' tabular foundation model) as a gRPC service.
# Own image: TabPFN needs Python >= 3.10 and a recent PyTorch.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TABPFN_NO_BROWSER=1 \
    TABPFN_MODEL_CACHE_DIR=/models/tabpfn \
    HF_HOME=/models/huggingface

WORKDIR /app

# PyTorch: the CPU-only build (much smaller). On x86_64 it comes from PyTorch's CPU index; on ARM
# (Apple Silicon) the plain PyPI wheel is already CPU-only. Docker on a Mac can't use the Apple GPU.
RUN pip install --upgrade pip && \
    if [ "$(uname -m)" = "x86_64" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu; \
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

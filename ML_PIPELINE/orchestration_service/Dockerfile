# orchestration-service/Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip3 install --upgrade protobuf

# Copy generated gRPC code (from data-service and ml-service)
COPY src/generated/ ./src/generated/

# Copy source code
COPY src/ ./src/

# Generate the bioinformatics gRPC code from the proto at build time
RUN pip3 install --no-cache-dir grpcio-tools
COPY proto/ ./proto/
RUN python3 -m grpc_tools.protoc -I./proto \
        --python_out=./src/generated --grpc_python_out=./src/generated \
        ./proto/bioinformatics_service.proto && \
    sed -i 's/^import bioinformatics_service_pb2 as/from . import bioinformatics_service_pb2 as/' \
        ./src/generated/bioinformatics_service_pb2_grpc.py

# Set PYTHONPATH
ENV PYTHONPATH=/app


# Expose HTTP port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=5)" || exit 1

# Run server
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

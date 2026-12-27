#!/bin/bash

docker run -d --name ollama --restart unless-stopped --gpus=all \
  -v ollama:/root/.ollama -p 172.17.0.1:11434:11434 \
  -e OLLAMA_CONTEXT_LENGTH=65536 -e OLLAMA_KEEP_ALIVE=-1 \
  -e OLLAMA_NUM_PARALLEL=1 \
  -e OLLAMA_FLASH_ATTENTION=1 -e OLLAMA_KV_CACHE_TYPE=q8_0 \
  ollama/ollama

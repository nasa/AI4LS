#!/bin/bash

KEY='colab:8bb36687e80b90bd453f1a4737b69a40a65e9ad168bb1d4f073ecc44d6eade20'
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/api/v1/jobs | head -c 600; echo

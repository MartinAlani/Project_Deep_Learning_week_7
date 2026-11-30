#!/usr/bin/env bash
# Start TensorFlow Serving (model API) and the Flask web app in the same container.
set -euo pipefail

# 1. TensorFlow Serving in the background: REST API on port 8501, model "cifar10".
tensorflow_model_server \
  --rest_api_port=8501 \
  --port=8500 \
  --model_name=cifar10 \
  --model_base_path=/models/cifar10 &
TFS_PID=$!

# 2. Wait until the model is loaded (state AVAILABLE) before accepting web traffic.
echo "Waiting for TensorFlow Serving..."
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8501/v1/models/cifar10 | grep -q AVAILABLE; then
    echo "TensorFlow Serving is ready"
    break
  fi
  if ! kill -0 "$TFS_PID" 2>/dev/null; then
    echo "TensorFlow Serving exited unexpectedly" >&2
    exit 1
  fi
  sleep 1
done

# 3. Flask app served by gunicorn on the public port (7860 on Hugging Face Spaces).
cd "$(dirname "$0")"
exec gunicorn --bind "0.0.0.0:${PORT:-7860}" --workers 1 --threads 4 --timeout 120 app:app

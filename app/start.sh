#!/usr/bin/env bash
# Start TensorFlow Serving (model API) and the Flask web app in the same container.
set -euo pipefail

# 1. TensorFlow Serving in the background: REST API on port 8501, model "cifar10".
# Free hosting plans give a fraction of one CPU: one thread each avoids wasted context switches,
# and polling for new model versions is not needed (the model is baked into the image).
tensorflow_model_server \
  --rest_api_port=8501 \
  --port=8500 \
  --model_name=cifar10 \
  --model_base_path=/models/cifar10 \
  --tensorflow_intra_op_parallelism=1 \
  --tensorflow_inter_op_parallelism=1 \
  --file_system_poll_wait_seconds=0 &
TFS_PID=$!

# 2. Wait until the model is loaded (state AVAILABLE) before accepting web traffic.
echo "Waiting for TensorFlow Serving..."
for _ in $(seq 1 300); do   # slow CPUs on free plans can take a while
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

# 3. Flask app served by gunicorn on the public port (the host sets $PORT; 7860 by default).
cd "$(dirname "$0")"
exec gunicorn --bind "0.0.0.0:${PORT:-7860}" --workers 1 --threads 4 --timeout 120 app:app

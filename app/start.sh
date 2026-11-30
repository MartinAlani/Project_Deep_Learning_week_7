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

# 3. Warm-up: the first prediction is much slower (TF Serving initializes the graph), so do it
#    now with a black image instead of making the first visitor wait.
#    The model signature as TF Serving sees it is printed first, to help debugging.
python3 - <<'PY' || echo "Warm-up request failed (continuing)"
import json, time, urllib.error, urllib.request
base = "http://127.0.0.1:8501/v1/models/cifar10"
meta = json.load(urllib.request.urlopen(base + "/metadata", timeout=60))
sig = meta["metadata"]["signature_def"]["signature_def"].get("serving_default", {})
print("Serving signature:", json.dumps(sig), flush=True)
body = json.dumps({"signature_name": "serving_default",
                   "instances": [[[[0.0] * 3] * 32] * 32]}).encode()
req = urllib.request.Request(base + ":predict", body, {"Content-Type": "application/json"})
start = time.time()
try:
    urllib.request.urlopen(req, timeout=300).read()
except urllib.error.HTTPError as e:
    print(f"Warm-up error {e.code}: {' '.join(e.read().decode().split())[:2000]}", flush=True)
    raise
print(f"Warm-up prediction done in {time.time() - start:.1f} s", flush=True)
PY

# 4. Flask app served by gunicorn on the public port (the host sets $PORT; 7860 by default).
cd "$(dirname "$0")"
exec gunicorn --bind "0.0.0.0:${PORT:-7860}" --workers 1 --threads 4 --timeout 120 app:app

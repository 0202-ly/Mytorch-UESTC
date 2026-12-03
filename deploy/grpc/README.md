# DonkeyCar gRPC Inference Service

This module exposes the MyTorch DonkeyCar steering model as a gRPC service.

## Files

| File | Purpose |
|---|---|
| `donkeycar.proto` | Service contract for health, single-image prediction and batch prediction. |
| `donkeycar_pb2.py` / `donkeycar_pb2_grpc.py` | Checked-in Python protobuf/gRPC bindings so runtime images only need `grpcio`. |
| `inference.py` | Model loading, image/tensor preprocessing and prediction wrapper. |
| `server.py` | gRPC server entrypoint. |
| `client.py` | CLI client for health checks and image prediction. |

## Local Run

Install runtime dependencies:

```bash
pip install grpcio protobuf pillow numpy
```

Start a server. If `--model-path` is omitted, the server starts with random
weights for deployment smoke testing.

```bash
python -m deploy.grpc.server \
  --host 0.0.0.0 \
  --port 50051 \
  --model-path results/resnet18_mytorch_jit_retrain/20260627_232957/best_mytorch_jit_state.pkl \
  --image-height 120 \
  --image-width 160
```

Call health:

```bash
python -m deploy.grpc.client --address 127.0.0.1:50051 --health
```

Predict one image:

```bash
python -m deploy.grpc.client --address 127.0.0.1:50051 --image data/0_1.2000.jpg
```

## Docker Compose

```bash
docker compose -f deploy/docker/docker-compose.grpc.yml up --build
```

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DONKEYCAR_GRPC_PORT` | `50051` | Host port mapped to service port 50051. |
| `DONKEYCAR_MODEL_ROOT` | `../../results` | Mounted read-only at `/outputs`. |
| `DONKEYCAR_MODEL_PATH` | empty | Checkpoint path inside the container. Empty means random-init smoke mode. |
| `DONKEYCAR_IMAGE_HEIGHT` | `120` | Resize height before inference. |
| `DONKEYCAR_IMAGE_WIDTH` | `160` | Resize width before inference. |
| `DONKEYCAR_DEFAULT_THROTTLE` | `0.2` | Returned throttle when request throttle is 0. |

## Kubernetes

Apply the service manifest after the image and result PVC are available:

```bash
kubectl apply -f deploy/k8s/donkeycar-grpc-service.yaml
kubectl port-forward svc/mytorch-donkeycar-grpc 50051:50051
python -m deploy.grpc.client --address 127.0.0.1:50051 --health
```

For production inference, set `DONKEYCAR_MODEL_PATH` in the Deployment to a
checkpoint mounted under `/outputs`.

## Regenerate Bindings

The checked-in bindings are sufficient for runtime. If the `.proto` changes and
`grpcio-tools` is installed, regenerate with:

```bash
python -m grpc_tools.protoc \
  -I. \
  --python_out=. \
  --grpc_python_out=. \
  deploy/grpc/donkeycar.proto
```

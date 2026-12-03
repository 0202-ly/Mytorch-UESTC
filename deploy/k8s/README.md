# Kubernetes Deployment Notes

## DonkeyCar training Job

1. Build the image from the repository root:

   ```bash
   docker build -f deploy/docker/Dockerfile.donkeycar -t mytorch-donkeycar:latest .
   ```

2. Load or push the image to your cluster, for example:

   ```bash
   minikube image load mytorch-donkeycar:latest
   ```

3. Prepare two PVCs:

   - `donkeycar-data-pvc`: mounted at `/data/donkeycar`, read-only. It should contain the DonkeyCar images plus `splits/temporal_block_gap20/train.txt` and `val.txt`.
   - `donkeycar-results-pvc`: mounted at `/outputs`, used for result files.

4. Submit the Job:

   ```bash
   kubectl apply -f deploy/k8s/donkeycar-training-job.yaml
   kubectl logs -f job/mytorch-donkeycar-train
   ```

## Legacy MNIST demo

`mnist-training-job.yaml` is kept as a small deployment smoke test. The defense
project should use `donkeycar-training-job.yaml`.

## DonkeyCar gRPC inference Service

Build or load the same `mytorch-donkeycar:latest` image, then apply:

```bash
kubectl apply -f deploy/k8s/donkeycar-grpc-service.yaml
kubectl port-forward svc/mytorch-donkeycar-grpc 50051:50051
python -m deploy.grpc.client --address 127.0.0.1:50051 --health
```

Set `DONKEYCAR_MODEL_PATH` in the Deployment to a checkpoint mounted under
`/outputs`. With the default empty value, the server starts in random-init smoke
mode so connectivity and serialization can be verified before a checkpoint is
available.

## DonkeyCar realtime monitor backend

Training writes `monitor_events.jsonl` into the result directory. The monitor
backend exposes REST APIs and SSE for the dashboard:

```bash
kubectl apply -f deploy/k8s/donkeycar-monitoring-service.yaml
kubectl port-forward svc/mytorch-donkeycar-monitor 8008:8008
curl http://127.0.0.1:8008/api/health
```

Useful endpoints are `/api/state`, `/api/metrics`, `/api/weights`,
`/api/gradients`, `/api/frame`, and `/api/events?replay=20`.

# DonkeyCar Realtime Monitoring Backend

This backend serves the training dashboard data shown in the DonkeyCar monitor
mockup. Training writes `monitor_events.jsonl` and `monitor_events.latest.json`;
the backend exposes REST endpoints plus a Server-Sent Events stream.

## Start Training With Realtime Events

The main ResNet18 training script writes monitor events by default into the
timestamped output directory:

```bash
python train_donkeycar_resnet18_jit_vs_pytorch.py \
  --backend mytorch_jit \
  --cpu \
  --epochs 5 \
  --batch-size 8 \
  --monitor-publish-interval 1 \
  --monitor-image-interval 5
```

Use `--monitor-events off` to disable event output, or pass a fixed path:

```bash
python train_donkeycar_resnet18_jit_vs_pytorch.py \
  --backend mytorch_jit \
  --monitor-events results/monitoring/monitor_events.jsonl
```

## Serve APIs

```bash
python -m deploy.monitoring.server --events results/monitoring/monitor_events.jsonl --port 8008
```

If `--events` is omitted, the server searches for the latest
`results/**/monitor_events.jsonl`.

Open the dashboard:

```text
http://127.0.0.1:8008/
```

If you open `dashboard.html` directly from disk, it connects to
`http://127.0.0.1:8008` by default. Override the backend with:

```text
dashboard.html?api=http://127.0.0.1:8008
```

## API Surface

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Backend health and event-log paths. |
| `GET /api/state` | Complete latest dashboard state. |
| `GET /api/metrics` | Loss curve points. |
| `GET /api/weights` | Selected layer weight histogram. |
| `GET /api/gradients` | Selected layer gradient heatmap. |
| `GET /api/frame` | Latest input frame as base64 PNG plus prediction/target. |
| `GET /api/events?replay=20` | SSE stream for realtime frontend updates. |

The default selected layer is `conv1.weight`; override with
`--monitor-layer layer_name`.

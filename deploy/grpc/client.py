"""CLI client for the DonkeyCar gRPC inference service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import grpc
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in deployment env
    raise SystemExit("grpcio is required. Install with: pip install grpcio") from exc

from deploy.grpc import donkeycar_pb2, donkeycar_pb2_grpc


def _reply_to_dict(reply):
    return {
        "steering": reply.steering,
        "throttle": reply.throttle,
        "raw_steering": reply.raw_steering,
        "model_name": reply.model_name,
        "latency_ms": reply.latency_ms,
        "request_id": reply.request_id,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Call the DonkeyCar gRPC inference service.")
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--image", action="append", default=[], help="Image path. Repeat for batch.")
    parser.add_argument("--throttle", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--request-id-prefix", default="", help="Optional prefix for generated request IDs.")
    return parser


def main(args=None):
    args = build_arg_parser().parse_args(args)
    with grpc.insecure_channel(args.address) as channel:
        stub = donkeycar_pb2_grpc.DonkeyCarInferenceStub(channel)

        if args.health or not args.image:
            reply = stub.Health(donkeycar_pb2.HealthRequest(), timeout=args.timeout)
            print(json.dumps({
                "ready": reply.ready,
                "model_name": reply.model_name,
                "model_path": reply.model_path,
                "device": reply.device,
                "version": reply.version,
                "detail": reply.detail,
            }, ensure_ascii=False, indent=2))
            if not args.image:
                return

        requests = []
        for index, image_path in enumerate(args.image):
            path = Path(image_path)
            request_id = f"{path.name}:{index}"
            if args.request_id_prefix:
                request_id = f"{args.request_id_prefix}:{request_id}"
            image = donkeycar_pb2.ImageTensor(
                image_bytes=path.read_bytes(),
                image_format=path.suffix.lstrip(".").lower(),
            )
            requests.append(
                donkeycar_pb2.PredictRequest(
                    image=image,
                    throttle_hint=args.throttle,
                    request_id=request_id,
                )
            )

        if len(requests) == 1:
            reply = stub.Predict(requests[0], timeout=args.timeout)
            print(json.dumps(_reply_to_dict(reply), ensure_ascii=False, indent=2))
        else:
            reply = stub.BatchPredict(
                donkeycar_pb2.BatchPredictRequest(requests=requests),
                timeout=args.timeout,
            )
            print(json.dumps([_reply_to_dict(item) for item in reply.replies],
                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

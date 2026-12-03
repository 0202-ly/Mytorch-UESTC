"""gRPC server for DonkeyCar steering inference."""

from __future__ import annotations

import argparse
import os
from concurrent import futures

try:
    import grpc
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in deployment env
    raise SystemExit("grpcio is required. Install with: pip install grpcio") from exc

from deploy.grpc import donkeycar_pb2, donkeycar_pb2_grpc
from deploy.grpc.inference import DonkeyCarPredictor, request_image_to_nchw


class DonkeyCarInferenceService(donkeycar_pb2_grpc.DonkeyCarInferenceServicer):
    def __init__(self, predictor: DonkeyCarPredictor):
        self.predictor = predictor
        self.pod_name = os.environ.get("POD_NAME") or os.environ.get("HOSTNAME", "")

    def Health(self, request, context):
        health = self.predictor.health()
        return donkeycar_pb2.HealthReply(**health)

    def Predict(self, request, context):
        try:
            return self._predict_one(request)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:  # pragma: no cover - keeps service errors explicit
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def BatchPredict(self, request, context):
        replies = []
        for item in request.requests:
            try:
                replies.append(self._predict_one(item))
            except ValueError as exc:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            except Exception as exc:  # pragma: no cover
                context.abort(grpc.StatusCode.INTERNAL, str(exc))
        return donkeycar_pb2.BatchPredictReply(replies=replies)

    def _predict_one(self, request):
        nchw = request_image_to_nchw(self.predictor, request.image)
        result = self.predictor.predict_array(nchw, throttle_hint=request.throttle_hint)
        print(
            "Predict "
            f"request_id={request.request_id or '-'} "
            f"pod={self.pod_name or '-'} "
            f"model={result.model_name} "
            f"steering={result.steering:.8f} "
            f"latency_ms={result.latency_ms:.3f}",
            flush=True,
        )
        return donkeycar_pb2.PredictReply(
            steering=result.steering,
            throttle=result.throttle,
            raw_steering=result.raw_steering,
            model_name=result.model_name,
            latency_ms=result.latency_ms,
            request_id=request.request_id,
        )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Serve DonkeyCar MyTorch inference over gRPC.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--model-path", default="", help="Path to a MyTorch .pkl checkpoint.")
    parser.add_argument("--model-name", default="mytorch_resnet18")
    parser.add_argument("--output-dim", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--image-height", type=int, default=0, help="Optional resize height.")
    parser.add_argument("--image-width", type=int, default=0, help="Optional resize width.")
    parser.add_argument("--default-throttle", type=float, default=0.2)
    parser.add_argument("--allow-random-init", action="store_true")
    parser.add_argument("--no-clip", action="store_true", help="Do not clip steering to [-1, 1].")
    parser.add_argument("--max-workers", type=int, default=4)
    return parser


def serve(args=None):
    args = build_arg_parser().parse_args(args)
    model_path = args.model_path or None
    predictor = DonkeyCarPredictor(
        model_path=model_path,
        model_name=args.model_name,
        output_dim=args.output_dim,
        device=args.device,
        image_height=args.image_height or None,
        image_width=args.image_width or None,
        default_throttle=args.default_throttle,
        clip_steering=not args.no_clip,
        allow_random_init=args.allow_random_init or model_path is None,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.max_workers))
    donkeycar_pb2_grpc.add_DonkeyCarInferenceServicer_to_server(
        DonkeyCarInferenceService(predictor), server
    )
    address = f"{args.host}:{args.port}"
    server.add_insecure_port(address)
    server.start()
    print(f"DonkeyCar gRPC inference server listening on {address}")
    print(f"Health: {predictor.health()}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()

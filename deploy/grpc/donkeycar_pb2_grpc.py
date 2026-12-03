# Generated-compatible gRPC bindings for deploy/grpc/donkeycar.proto.

import grpc

from deploy.grpc import donkeycar_pb2 as donkeycar__pb2


class DonkeyCarInferenceStub:
    def __init__(self, channel):
        self.Health = channel.unary_unary(
            "/donkeycar.DonkeyCarInference/Health",
            request_serializer=donkeycar__pb2.HealthRequest.SerializeToString,
            response_deserializer=donkeycar__pb2.HealthReply.FromString,
        )
        self.Predict = channel.unary_unary(
            "/donkeycar.DonkeyCarInference/Predict",
            request_serializer=donkeycar__pb2.PredictRequest.SerializeToString,
            response_deserializer=donkeycar__pb2.PredictReply.FromString,
        )
        self.BatchPredict = channel.unary_unary(
            "/donkeycar.DonkeyCarInference/BatchPredict",
            request_serializer=donkeycar__pb2.BatchPredictRequest.SerializeToString,
            response_deserializer=donkeycar__pb2.BatchPredictReply.FromString,
        )


class DonkeyCarInferenceServicer:
    def Health(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented.")
        raise NotImplementedError("Method not implemented.")

    def Predict(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented.")
        raise NotImplementedError("Method not implemented.")

    def BatchPredict(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented.")
        raise NotImplementedError("Method not implemented.")


def add_DonkeyCarInferenceServicer_to_server(servicer, server):
    rpc_method_handlers = {
        "Health": grpc.unary_unary_rpc_method_handler(
            servicer.Health,
            request_deserializer=donkeycar__pb2.HealthRequest.FromString,
            response_serializer=donkeycar__pb2.HealthReply.SerializeToString,
        ),
        "Predict": grpc.unary_unary_rpc_method_handler(
            servicer.Predict,
            request_deserializer=donkeycar__pb2.PredictRequest.FromString,
            response_serializer=donkeycar__pb2.PredictReply.SerializeToString,
        ),
        "BatchPredict": grpc.unary_unary_rpc_method_handler(
            servicer.BatchPredict,
            request_deserializer=donkeycar__pb2.BatchPredictRequest.FromString,
            response_serializer=donkeycar__pb2.BatchPredictReply.SerializeToString,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "donkeycar.DonkeyCarInference", rpc_method_handlers
    )
    server.add_generic_rpc_handlers((generic_handler,))


class DonkeyCarInference:
    @staticmethod
    def Health(request, target, options=(), channel_credentials=None, call_credentials=None,
               insecure=False, compression=None, wait_for_ready=None, timeout=None, metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            "/donkeycar.DonkeyCarInference/Health",
            donkeycar__pb2.HealthRequest.SerializeToString,
            donkeycar__pb2.HealthReply.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
        )

    @staticmethod
    def Predict(request, target, options=(), channel_credentials=None, call_credentials=None,
                insecure=False, compression=None, wait_for_ready=None, timeout=None, metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            "/donkeycar.DonkeyCarInference/Predict",
            donkeycar__pb2.PredictRequest.SerializeToString,
            donkeycar__pb2.PredictReply.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
        )

    @staticmethod
    def BatchPredict(request, target, options=(), channel_credentials=None, call_credentials=None,
                     insecure=False, compression=None, wait_for_ready=None, timeout=None, metadata=None):
        return grpc.experimental.unary_unary(
            request,
            target,
            "/donkeycar.DonkeyCarInference/BatchPredict",
            donkeycar__pb2.BatchPredictRequest.SerializeToString,
            donkeycar__pb2.BatchPredictReply.FromString,
            options,
            channel_credentials,
            insecure,
            call_credentials,
            compression,
            wait_for_ready,
            timeout,
            metadata,
        )

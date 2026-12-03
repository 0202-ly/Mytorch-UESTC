# -*- coding: utf-8 -*-
# Generated-compatible protobuf definitions for deploy/grpc/donkeycar.proto.
# Kept in the repository so runtime deployments only require grpcio.

from google.protobuf import descriptor as _descriptor
from google.protobuf import descriptor_pb2 as _descriptor_pb2
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder

_sym_db = _symbol_database.Default()

_file = _descriptor_pb2.FileDescriptorProto()
_file.name = "deploy/grpc/donkeycar.proto"
_file.package = "donkeycar"
_file.syntax = "proto3"

_service = _file.service.add()
_service.name = "DonkeyCarInference"
for _name, _input, _output in (
    ("Health", ".donkeycar.HealthRequest", ".donkeycar.HealthReply"),
    ("Predict", ".donkeycar.PredictRequest", ".donkeycar.PredictReply"),
    ("BatchPredict", ".donkeycar.BatchPredictRequest", ".donkeycar.BatchPredictReply"),
):
    _method = _service.method.add()
    _method.name = _name
    _method.input_type = _input
    _method.output_type = _output

_msg = _file.message_type.add()
_msg.name = "HealthRequest"

_msg = _file.message_type.add()
_msg.name = "HealthReply"
for _name, _number, _type in (
    ("ready", 1, _descriptor.FieldDescriptor.TYPE_BOOL),
    ("model_name", 2, _descriptor.FieldDescriptor.TYPE_STRING),
    ("model_path", 3, _descriptor.FieldDescriptor.TYPE_STRING),
    ("device", 4, _descriptor.FieldDescriptor.TYPE_STRING),
    ("version", 5, _descriptor.FieldDescriptor.TYPE_STRING),
    ("detail", 6, _descriptor.FieldDescriptor.TYPE_STRING),
):
    _field = _msg.field.add()
    _field.name = _name
    _field.number = _number
    _field.label = _descriptor.FieldDescriptor.LABEL_OPTIONAL
    _field.type = _type

_msg = _file.message_type.add()
_msg.name = "ImageTensor"
for _name, _number, _type, _label in (
    ("image_bytes", 1, _descriptor.FieldDescriptor.TYPE_BYTES, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
    ("image_format", 2, _descriptor.FieldDescriptor.TYPE_STRING, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
    ("height", 3, _descriptor.FieldDescriptor.TYPE_INT32, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
    ("width", 4, _descriptor.FieldDescriptor.TYPE_INT32, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
    ("channels", 5, _descriptor.FieldDescriptor.TYPE_INT32, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
    ("values", 6, _descriptor.FieldDescriptor.TYPE_FLOAT, _descriptor.FieldDescriptor.LABEL_REPEATED),
    ("layout", 7, _descriptor.FieldDescriptor.TYPE_STRING, _descriptor.FieldDescriptor.LABEL_OPTIONAL),
):
    _field = _msg.field.add()
    _field.name = _name
    _field.number = _number
    _field.label = _label
    _field.type = _type

_msg = _file.message_type.add()
_msg.name = "PredictRequest"
for _name, _number, _type, _type_name in (
    ("image", 1, _descriptor.FieldDescriptor.TYPE_MESSAGE, ".donkeycar.ImageTensor"),
    ("throttle_hint", 2, _descriptor.FieldDescriptor.TYPE_FLOAT, None),
    ("request_id", 3, _descriptor.FieldDescriptor.TYPE_STRING, None),
):
    _field = _msg.field.add()
    _field.name = _name
    _field.number = _number
    _field.label = _descriptor.FieldDescriptor.LABEL_OPTIONAL
    _field.type = _type
    if _type_name:
        _field.type_name = _type_name

_msg = _file.message_type.add()
_msg.name = "PredictReply"
for _name, _number, _type in (
    ("steering", 1, _descriptor.FieldDescriptor.TYPE_FLOAT),
    ("throttle", 2, _descriptor.FieldDescriptor.TYPE_FLOAT),
    ("raw_steering", 3, _descriptor.FieldDescriptor.TYPE_FLOAT),
    ("model_name", 4, _descriptor.FieldDescriptor.TYPE_STRING),
    ("latency_ms", 5, _descriptor.FieldDescriptor.TYPE_DOUBLE),
    ("request_id", 6, _descriptor.FieldDescriptor.TYPE_STRING),
):
    _field = _msg.field.add()
    _field.name = _name
    _field.number = _number
    _field.label = _descriptor.FieldDescriptor.LABEL_OPTIONAL
    _field.type = _type

_msg = _file.message_type.add()
_msg.name = "BatchPredictRequest"
_field = _msg.field.add()
_field.name = "requests"
_field.number = 1
_field.label = _descriptor.FieldDescriptor.LABEL_REPEATED
_field.type = _descriptor.FieldDescriptor.TYPE_MESSAGE
_field.type_name = ".donkeycar.PredictRequest"

_msg = _file.message_type.add()
_msg.name = "BatchPredictReply"
_field = _msg.field.add()
_field.name = "replies"
_field.number = 1
_field.label = _descriptor.FieldDescriptor.LABEL_REPEATED
_field.type = _descriptor.FieldDescriptor.TYPE_MESSAGE
_field.type_name = ".donkeycar.PredictReply"

DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(_file.SerializeToString())

_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, globals())
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, "deploy.grpc.donkeycar_pb2", globals())

if _descriptor._USE_C_DESCRIPTORS is False:
    DESCRIPTOR._options = None

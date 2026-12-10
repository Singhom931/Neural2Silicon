"""Strict ONNX importer for the initial N2S operator subset."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from n2s.ir import ModelGraph, Node, Parameter, TensorSpec, validate_graph


class UnsupportedONNXOperator(ValueError):
    """Raised when an ONNX node is outside the explicitly supported operator set."""


_SUPPORTED_OPS = {"Add", "Flatten", "Gemm", "Identity", "MatMul", "Relu", "Sigmoid", "Tanh"}


def _attribute_to_python(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_attribute_to_python(item) for item in value]
    return value


def _tensor_spec(value_info: Any, onnx: Any) -> TensorSpec:
    tensor_type = value_info.type.tensor_type
    try:
        dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)).name
    except (TypeError, ValueError, AttributeError):
        dtype = "unknown"
    shape: list[int | str | None] = []
    if tensor_type.HasField("shape"):
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                shape.append(int(dim.dim_value))
            elif dim.HasField("dim_param") and dim.dim_param:
                shape.append(str(dim.dim_param))
            else:
                shape.append(None)
    return TensorSpec(value_info.name, shape, dtype)


def from_onnx(model_or_path: Any, *, model_name: str | None = None) -> ModelGraph:
    """Import an ONNX ModelProto or file into N2S IR.

    Supported ops: Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh.
    Initializers are copied into the graph parameter table and remain explicit
    parameter operands; unsupported operators fail rather than being skipped.
    """
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("ONNX is required. Install with: pip install -e '.[onnx]'") from exc

    if isinstance(model_or_path, (str, Path)):
        model = onnx.load(str(model_or_path), load_external_data=True)
    elif isinstance(model_or_path, onnx.ModelProto):
        model = model_or_path
    else:
        raise TypeError("model_or_path must be an ONNX ModelProto, str path, or pathlib.Path.")

    onnx.checker.check_model(model)
    shape_inference_error = None
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:
        shape_inference_error = f"{type(exc).__name__}: {exc}"

    graph_proto = model.graph
    parameters: dict[str, Parameter] = {}
    for initializer in graph_proto.initializer:
        array = numpy_helper.to_array(initializer)
        parameters[initializer.name] = Parameter.from_array(
            initializer.name, np.asarray(array), role="initializer"
        )

    initializer_names = set(parameters)

    # Infer semantic roles for constant operands used as weights or biases.
    parameter_roles = {name: {"initializer"} for name in initializer_names}
    parameter_axes: dict[str, set[int]] = {}
    for node_proto in graph_proto.node:
        attrs = {
            attribute.name: _attribute_to_python(onnx.helper.get_attribute_value(attribute))
            for attribute in node_proto.attribute
        }
        if node_proto.op_type == "Gemm":
            if len(node_proto.input) > 1 and node_proto.input[1] in initializer_names:
                weight_name = node_proto.input[1]
                parameter_roles[weight_name].add("weight")
                # ONNX Gemm B is KxN when transB=0, NxK when transB=1.
                axis = 0 if int(attrs.get("transB", 0)) else 1
                parameter_axes.setdefault(weight_name, set()).add(axis)
            if len(node_proto.input) > 2 and node_proto.input[2] in initializer_names:
                parameter_roles[node_proto.input[2]].add("bias")
        elif node_proto.op_type == "MatMul":
            for operand_index in (0, 1):
                if len(node_proto.input) > operand_index:
                    operand = node_proto.input[operand_index]
                    if operand in initializer_names:
                        parameter_roles[operand].add("weight")
                        # A constant left operand contributes output rows; a right
                        # operand contributes output columns.
                        axis = 0 if operand_index == 0 else -1
                        parameter_axes.setdefault(operand, set()).add(axis)

    for name, parameter in list(parameters.items()):
        roles = parameter_roles[name] - {"initializer"}
        role = next(iter(roles)) if len(roles) == 1 else "initializer"
        parameters[name] = Parameter(
            name=parameter.name, shape=parameter.shape, dtype=parameter.dtype,
            values=parameter.values, role=role,
        )
    resolved_axes = {
        name: next(iter(axes))
        for name, axes in parameter_axes.items()
        if len(axes) == 1 and parameters[name].role == "weight"
    }

    inputs = [
        _tensor_spec(value_info, onnx)
        for value_info in graph_proto.input
        if value_info.name not in initializer_names
    ]
    outputs = [_tensor_spec(value_info, onnx) for value_info in graph_proto.output]

    nodes: list[Node] = []
    for index, node_proto in enumerate(graph_proto.node):
        if node_proto.domain not in ("", "ai.onnx"):
            raise UnsupportedONNXOperator(
                f"Node {node_proto.name or index!r} uses unsupported domain {node_proto.domain!r}."
            )
        if node_proto.op_type not in _SUPPORTED_OPS:
            raise UnsupportedONNXOperator(
                f"Node {node_proto.name or index!r} uses unsupported operator "
                f"{node_proto.op_type!r}. Supported: {', '.join(sorted(_SUPPORTED_OPS))}."
            )
        attrs = {
            attribute.name: _attribute_to_python(onnx.helper.get_attribute_value(attribute))
            for attribute in node_proto.attribute
        }
        node_inputs = [name for name in node_proto.input if name]
        node_outputs = [name for name in node_proto.output if name]
        node_name = node_proto.name or f"{node_proto.op_type.lower()}_{index}"
        nodes.append(
            Node(
                name=node_name,
                op_type=node_proto.op_type,
                inputs=node_inputs,
                outputs=node_outputs,
                attributes=attrs,
                parameters=[name for name in node_inputs if name in initializer_names],
            )
        )

    opsets = {entry.domain or "ai.onnx": int(entry.version) for entry in model.opset_import}
    result = ModelGraph(
        name=model_name or graph_proto.name or "onnx_model",
        framework=f"onnx-ir-{model.ir_version}",
        inputs=inputs,
        outputs=outputs,
        nodes=nodes,
        parameters=parameters,
        metadata={
            "producer_name": model.producer_name,
            "producer_version": model.producer_version,
            "opsets": opsets,
            "supported_frontend": "onnx",
            "parameter_axes": resolved_axes,
            "shape_inference_error": shape_inference_error,
        },
    )
    validate_graph(result)
    return result

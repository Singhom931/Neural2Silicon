"""Importer for a deliberately small PyTorch Sequential subset."""
from __future__ import annotations
from typing import Any
import numpy as np
from n2s.ir import ModelGraph, Node, Parameter, TensorSpec

class UnsupportedModelError(ValueError):
    """Raised when a model operation is not yet represented in N2S IR."""

def from_pytorch(model: Any, example_input: Any, *, model_name: str | None = None) -> ModelGraph:
    """Import Sequential models containing Linear, ReLU, Identity and Flatten."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Install PyTorch with: pip install -e '.[pytorch]'") from exc
    if not isinstance(model, nn.Sequential):
        raise UnsupportedModelError("Initial frontend supports nn.Sequential only.")
    if not isinstance(example_input, torch.Tensor):
        raise TypeError("example_input must be a torch.Tensor")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(example_input)
    finally:
        model.train(was_training)
    if not isinstance(output, torch.Tensor):
        raise UnsupportedModelError("Model must return one Tensor.")
    shape = list(example_input.shape)
    dtype = str(example_input.detach().cpu().numpy().dtype)
    current = "input_0"
    nodes, params = [], {}
    for i, module in enumerate(model):
        name, out = f"layer_{i}_{module.__class__.__name__.lower()}", f"tensor_{i}"
        if isinstance(module, nn.Linear):
            if not shape or shape[-1] != module.in_features:
                raise UnsupportedModelError(f"{name}: incompatible input feature dimension.")
            wname = f"{name}.weight"
            params[wname] = Parameter.from_array(wname, module.weight.detach().cpu().numpy().copy())
            pnames = [wname]
            if module.bias is not None:
                bname = f"{name}.bias"
                params[bname] = Parameter.from_array(bname, module.bias.detach().cpu().numpy().copy(), "bias")
                pnames.append(bname)
            shape = [*shape[:-1], module.out_features]
            nodes.append(Node(name, "Linear", [current], [out],
                              {"in_features": module.in_features, "out_features": module.out_features,
                               "has_bias": module.bias is not None}, pnames))
        elif isinstance(module, nn.ReLU):
            nodes.append(Node(name, "ReLU", [current], [out]))
        elif isinstance(module, nn.Identity):
            nodes.append(Node(name, "Identity", [current], [out]))
        elif isinstance(module, nn.Flatten):
            start = module.start_dim
            end = module.end_dim if module.end_dim >= 0 else len(shape) + module.end_dim
            if start == 0:
                raise UnsupportedModelError("Flattening the batch dimension is unsupported.")
            size = int(np.prod(shape[start:end + 1]))
            shape = shape[:start] + [size] + shape[end + 1:]
            nodes.append(Node(name, "Flatten", [current], [out], {"start_dim": start, "end_dim": end}))
        else:
            raise UnsupportedModelError(f"{name}: unsupported module {module.__class__.__name__}.")
        current = out
    actual = list(output.shape)
    if shape != actual:
        raise ValueError(f"Shape inference mismatch: inferred {shape}, PyTorch produced {actual}.")

    # Treat the leading dimension as a dynamic batch dimension for batched tensors.
    input_spec_shape = list(example_input.shape)
    output_spec_shape = list(actual)
    if len(input_spec_shape) >= 2:
        input_spec_shape[0] = None
        output_spec_shape[0] = None

    return ModelGraph(
        name=model_name or model.__class__.__name__, framework=f"pytorch-{torch.__version__}",
        inputs=[TensorSpec("input_0", input_spec_shape, dtype)],
        outputs=[TensorSpec(current, output_spec_shape, str(output.detach().cpu().numpy().dtype))],
        nodes=nodes, parameters=params,
        metadata={"training_mode_before_import": was_training,
                  "parameter_count": sum(p.numel() for p in model.parameters()),
                  "supported_frontend": "torch.nn.Sequential"})

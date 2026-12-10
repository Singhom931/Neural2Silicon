"""Backend-neutral intermediate representation and structural validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class IRValidationError(ValueError):
    """Raised when an N2S graph is structurally invalid."""


@dataclass
class TensorSpec:
    name: str
    shape: list[int | str | None]
    dtype: str = "float32"


@dataclass
class Parameter:
    name: str
    shape: list[int]
    dtype: str
    values: list[Any]
    role: str = "weight"

    @classmethod
    def from_array(cls, name: str, value: np.ndarray, role: str = "weight") -> "Parameter":
        array = np.asarray(value)
        return cls(name, list(array.shape), str(array.dtype), array.tolist(), role)


@dataclass
class Node:
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    attributes: dict[str, Any] = field(default_factory=dict)
    parameters: list[str] = field(default_factory=list)


@dataclass
class ModelGraph:
    name: str
    framework: str
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    nodes: list[Node]
    parameters: dict[str, Parameter]
    metadata: dict[str, Any] = field(default_factory=dict)
    ir_version: str = "0.1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def parameter_count(self) -> int:
        return sum(int(np.prod(p.shape, dtype=np.int64)) for p in self.parameters.values())

    def summary(self) -> str:
        lines = [
            f"Model: {self.name}", f"Framework: {self.framework}",
            f"IR version: {self.ir_version}", f"Nodes: {len(self.nodes)}",
            f"Parameters: {self.parameter_count():,}",
            f"Inputs: {[(x.name, x.shape) for x in self.inputs]}",
            f"Outputs: {[(x.name, x.shape) for x in self.outputs]}", "", "Operations:",
        ]
        lines.extend(f"  {node.name}: {node.op_type}" for node in self.nodes)
        return "\n".join(lines)


def validate_graph(graph: ModelGraph) -> None:
    """Validate names, topological order, parameter references and graph outputs.

    A node may consume a value produced by an earlier node, a graph input, or a
    named constant parameter. Raises IRValidationError with all detected issues.
    """
    errors: list[str] = []
    available: set[str] = set()

    for label, specs in (("input", graph.inputs), ("output", graph.outputs)):
        names = [spec.name for spec in specs]
        if any(not name for name in names):
            errors.append(f"Graph {label} names must be non-empty.")
        if len(names) != len(set(names)):
            errors.append(f"Graph contains duplicate {label} names.")

    for spec in graph.inputs:
        if spec.name:
            available.add(spec.name)

    for key, parameter in graph.parameters.items():
        if key != parameter.name:
            errors.append(f"Parameter key {key!r} does not match its declared name {parameter.name!r}.")
        if key in available:
            errors.append(f"Parameter {key!r} collides with a graph input name.")
        try:
            actual_shape = list(np.asarray(parameter.values).shape)
            if actual_shape != parameter.shape:
                errors.append(
                    f"Parameter {key!r} declares shape {parameter.shape}, values have shape {actual_shape}."
                )
        except (TypeError, ValueError) as exc:
            errors.append(f"Parameter {key!r} contains invalid values: {exc}.")
        available.add(key)

    node_names: set[str] = set()
    for index, node in enumerate(graph.nodes):
        if not node.name:
            errors.append(f"Node at index {index} has an empty name.")
        elif node.name in node_names:
            errors.append(f"Duplicate node name {node.name!r}.")
        node_names.add(node.name)
        if not node.op_type:
            errors.append(f"Node {node.name!r} has an empty op_type.")
        for input_name in node.inputs:
            if not input_name:
                errors.append(f"Node {node.name!r} has an empty input name.")
            elif input_name not in available:
                errors.append(
                    f"Node {node.name!r} references {input_name!r} before it is defined."
                )
        for parameter_name in node.parameters:
            if parameter_name not in graph.parameters:
                errors.append(
                    f"Node {node.name!r} references missing parameter {parameter_name!r}."
                )
        if not node.outputs:
            errors.append(f"Node {node.name!r} has no outputs.")
        for output_name in node.outputs:
            if not output_name:
                errors.append(f"Node {node.name!r} has an empty output name.")
            elif output_name in available:
                errors.append(f"Node {node.name!r} redefines existing value {output_name!r}.")
            else:
                available.add(output_name)

    for spec in graph.outputs:
        if spec.name not in available:
            errors.append(f"Graph output {spec.name!r} is not produced or provided as an input.")

    if errors:
        raise IRValidationError("Invalid N2S graph:\n- " + "\n- ".join(errors))

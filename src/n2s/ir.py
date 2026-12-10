"""Backend-neutral intermediate representation."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any
import numpy as np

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
        lines = [f"Model: {self.name}", f"Framework: {self.framework}",
                 f"IR version: {self.ir_version}", f"Nodes: {len(self.nodes)}",
                 f"Parameters: {self.parameter_count():,}",
                 f"Inputs: {[(x.name, x.shape) for x in self.inputs]}",
                 f"Outputs: {[(x.name, x.shape) for x in self.outputs]}", "", "Operations:"]
        lines.extend(f"  {node.name}: {node.op_type}" for node in self.nodes)
        return "\n".join(lines)

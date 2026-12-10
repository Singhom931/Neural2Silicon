"""IR serialization and Graphviz export."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from n2s.ir import ModelGraph, Node, Parameter, TensorSpec, validate_graph


def export_json(graph: ModelGraph, path: str | Path) -> Path:
    validate_graph(graph)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    return dest


def load_json(path: str | Path) -> ModelGraph:
    """Load and validate a previously exported N2S graph JSON file."""
    payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    graph = ModelGraph(
        name=payload["name"],
        framework=payload["framework"],
        inputs=[TensorSpec(**item) for item in payload["inputs"]],
        outputs=[TensorSpec(**item) for item in payload["outputs"]],
        nodes=[Node(**item) for item in payload["nodes"]],
        parameters={name: Parameter(**item) for name, item in payload["parameters"].items()},
        metadata=payload.get("metadata", {}),
        ir_version=payload.get("ir_version", "0.1"),
    )
    validate_graph(graph)
    return graph


def export_dot(graph: ModelGraph, path: str | Path) -> Path:
    """Export operations, runtime tensors and constant parameters as a DOT graph."""
    validate_graph(graph)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = ["digraph N2S {", '  rankdir="LR";', '  node [fontname="Helvetica"];']

    def q(value: str) -> str:
        return json.dumps(value)

    for spec in graph.inputs:
        node_id = f"tensor:{spec.name}"
        label = "Input\n" + spec.name
        lines.append(f"  {q(node_id)} [shape=oval, label={q(label)}];")
    for name, parameter in graph.parameters.items():
        node_id = f"parameter:{name}"
        label = "Constant\n" + name + "\n" + str(parameter.shape)
        lines.append(f"  {q(node_id)} [shape=diamond, label={q(label)}];")
    for node in graph.nodes:
        op_id = f"op:{node.name}"
        label = node.name + "\n" + node.op_type
        lines.append(f"  {q(op_id)} [shape=box, style=rounded, label={q(label)}];")
        for value_name in dict.fromkeys([*node.inputs, *node.parameters]):
            source_id = (
                f"parameter:{value_name}"
                if value_name in graph.parameters
                else f"tensor:{value_name}"
            )
            lines.append(f"  {q(source_id)} -> {q(op_id)};")
        for output_name in node.outputs:
            tensor_id = f"tensor:{output_name}"
            lines.append(f"  {q(op_id)} -> {q(tensor_id)};")
    for spec in graph.outputs:
        tensor_id = f"tensor:{spec.name}"
        label = "Output\n" + spec.name
        lines.append(f"  {q(tensor_id)} [shape=doublecircle, label={q(label)}];")
    lines.append("}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def export_summary(graph: ModelGraph, path: str | Path) -> Path:
    validate_graph(graph)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(graph.summary() + "\n", encoding="utf-8")
    return dest

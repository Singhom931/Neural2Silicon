"""IR serialization and Graphviz export."""
from __future__ import annotations
import json
from pathlib import Path
from n2s.ir import ModelGraph

def export_json(graph: ModelGraph, path: str | Path) -> Path:
    dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    return dest

def export_dot(graph: ModelGraph, path: str | Path) -> Path:
    dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True)
    lines = ["digraph N2S {", '  rankdir="LR";', '  node [shape=box, style="rounded"];',
             '  input_0 [label="Input"];']
    previous = "input_0"
    for node in graph.nodes:
        label = f"{node.name}\\n{node.op_type}"
        lines += [f'  "{node.name}" [label="{label}"];', f'  "{previous}" -> "{node.name}";']
        previous = node.name
    lines += [f'  "{previous}" -> "output";', '  output [shape=doublecircle, label="Output"];', "}"]
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest

def export_summary(graph: ModelGraph, path: str | Path) -> Path:
    dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(graph.summary() + "\n", encoding="utf-8")
    return dest

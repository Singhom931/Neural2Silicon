"""N2S command line."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def _demo(output_dir: str) -> int:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit("Install PyTorch with: pip install -e '.[pytorch]'") from exc
    from n2s.export import export_dot, export_json, export_summary
    from n2s.frontend.pytorch import from_pytorch
    from n2s.validation import compare_outputs
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(8,16), nn.ReLU(), nn.Linear(16,8),
                          nn.ReLU(), nn.Linear(8,2)).eval()
    graph = from_pytorch(model, torch.randn(1,8), model_name="n2s_demo_mlp")
    dest = Path(output_dir); dest.mkdir(parents=True, exist_ok=True)
    export_json(graph, dest / "model.json")
    export_dot(graph, dest / "model.dot")
    export_summary(graph, dest / "summary.txt")
    result = compare_outputs(model, graph, torch.randn(5,8))
    (dest / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(graph.summary()); print(f"\nNumerical validation: {result}")
    print(f"\nArtifacts written to: {dest.resolve()}")
    return 0 if result["passed"] else 1

def main() -> None:
    parser = argparse.ArgumentParser(prog="n2s", description="Neural network to hardware compiler")
    subs = parser.add_subparsers(dest="command", required=True)
    demo = subs.add_parser("demo", help="compile a deterministic example MLP")
    demo.add_argument("--output", default="output/demo")
    args = parser.parse_args()
    if args.command == "demo":
        raise SystemExit(_demo(args.output))

if __name__ == "__main__":
    main()

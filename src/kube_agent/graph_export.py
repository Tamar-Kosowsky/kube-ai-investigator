"""Export the compiled graph without creating clients, using keys, or calling models."""

import json
import shutil
import subprocess
from pathlib import Path

from kube_agent.workflow import build_workflow


def export_workflow(directory: Path, format="mermaid"):
    graph = build_workflow(None, None).get_graph()
    directory.mkdir(parents=True, exist_ok=True)
    mermaid = directory / "workflow.mmd"
    mermaid.write_text(graph.draw_mermaid())
    paths = {"mermaid": mermaid}
    dot = [
        "digraph workflow {",
        'rankdir=TB; bgcolor="white";',
        'graph [label="Kubernetes investigation: actual LangGraph workflow\\nDashed edges are conditional", labelloc=t, fontname="Helvetica"];',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fillcolor="#eaf1fb"];',
        'edge [fontname="Helvetica", fontsize=10];',
    ]
    for name in graph.nodes:
        color = "#fef3c7" if name in {"clarification_gate", "approval_gate"} else "#eaf1fb"
        if name == "apply_readiness_fix":
            color = "#fee2e2"
        if name == "enqueue_incident_summary":
            color = "#dcfce7"
        dot.append(
            f'{json.dumps(name)} [label={json.dumps(name.replace("_", " ").strip())}, fillcolor="{color}"];'
        )
    for edge in graph.edges:
        options = ['style="dashed"'] if edge.conditional else []
        if edge.data:
            options.append(f"label={json.dumps(str(edge.data))}")
        dot.append(
            f"{json.dumps(edge.source)} -> {json.dumps(edge.target)} [{', '.join(options)}];"
        )
    dot.append("}")
    dot_path = directory / "workflow.dot"
    dot_path.write_text("\n".join(dot))
    paths["dot"] = dot_path
    if format != "mermaid":
        if not shutil.which("dot"):
            raise RuntimeError(
                "SVG/PNG export needs Graphviz. Use the project's Docker image, or export --format mermaid."
            )
        for kind in ["svg", "png"] if format == "all" else [format]:
            result = subprocess.run(
                ["dot", f"-T{kind}", str(dot_path)], capture_output=True, check=True, timeout=15
            )
            destination = directory / f"workflow.{kind}"
            destination.write_bytes(result.stdout)
            paths[kind] = destination
    return paths

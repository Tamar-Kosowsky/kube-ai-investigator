"""A thin chat client; all model and Kubernetes work stays on the server."""

import asyncio
import json
import os
import re
from pathlib import Path
from urllib.parse import urlencode

import httpx
import typer
import websockets
from pydantic import ValidationError
from rich.console import Console

from kube_agent.models import Target

app = typer.Typer(no_args_is_help=True)
console = Console()
TERMINAL_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def parse_approval_answer(answer: str) -> bool | None:
    """Parse a clear yes/no, tolerating terminal escape sequences around pasted input."""
    clean = TERMINAL_ESCAPE.sub("", answer)
    clean = "".join(char for char in clean if char.isprintable()).strip().casefold()
    if clean in {"yes", "y"}:
        return True
    if clean in {"no", "n"}:
        return False
    return None


def connection():
    token = os.environ.get("API_TOKEN", "")
    if not token:
        raise typer.BadParameter("Set API_TOKEN")
    return os.environ.get("AGENT_URL", "http://localhost:8000"), {
        "Authorization": f"Bearer {token}"
    }


async def prompt(text):
    return await asyncio.to_thread(input, text)


async def choose_target(candidates):
    while True:
        answer = await prompt("Number, 'kind name', /new, or /exit: ")
        if answer in {"/new", "/exit"}:
            return answer
        if answer.isdigit() and 0 < int(answer) <= len(candidates):
            return candidates[int(answer) - 1]
        parts = answer.split()
        if len(parts) == 2:
            try:
                return Target(kind=parts[0], name=parts[1]).model_dump()
            except ValidationError:
                pass
        console.print("Use a valid number or 'pod name', 'deployment name', or 'service name'.")


async def read_chat_message(last_investigation_id):
    while True:
        text = await prompt("You (/thumb_up, /thumb_down, /new, /exit): ")
        command, _, comment = text.partition(" ")
        if command in {"/thumb_up", "/thumb_down"}:
            if not last_investigation_id:
                console.print("Complete a diagnosis before rating it.")
                continue
            if len(comment) > 500:
                console.print("Keep feedback comments within 500 characters.")
                continue
            return {
                "type": "feedback",
                "investigation_id": last_investigation_id,
                "rating": "up" if command == "/thumb_up" else "down",
                "comment": comment,
            }
        if text in {"/new", "/exit"}:
            return text
        return {"type": "user_message", "text": text}


async def chat_session(session_id=None, first_question=None, target=None):
    url, headers = connection()
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=15) as client:
        if not session_id:
            response = await client.post("/sessions")
            response.raise_for_status()
            session_id = response.json()["id"]
        console.print(f"Session: {session_id}")
        ws_url = url.replace("http://", "ws://").replace("https://", "wss://")
        scenario = os.getenv("TRACE_SCENARIO", "interactive")
        if scenario not in {"readiness", "missing-config", "service-selector", "healthy"}:
            scenario = "interactive"
        query = urlencode({"environment": "chat", "scenario": scenario})
        async with websockets.connect(
            f"{ws_url}/sessions/{session_id}/chat?{query}",
            additional_headers=headers,
            max_size=2**20,
        ) as ws:
            if first_question:
                await ws.send(
                    json.dumps({"type": "user_message", "text": first_question, "target": target})
                )
            needs_question = not first_question
            last_investigation_id = None
            while True:
                event = json.loads(await ws.recv())
                kind, data = event["type"], event["data"]
                if kind == "session_ready" and needs_question:
                    # Resumed sessions may have a pending question; check its persisted status first.
                    state = (await client.get(f"/sessions/{session_id}")).json()
                    current = state.get("current_investigation")
                    record = (
                        (await client.get(f"/investigations/{current}")).json() if current else {}
                    )
                    needs_question = record.get("status") != "paused"
                    if record.get("status") in {"completed", "failed"}:
                        last_investigation_id = current
                elif kind == "clarification_required":
                    console.print(data["question"])
                    for i, candidate in enumerate(data["candidates"], 1):
                        console.print(f"{i}. {candidate['kind']} {candidate['name']}")
                    selected = await choose_target(data["candidates"])
                    if isinstance(selected, str):
                        await ws.send(json.dumps({"type": "close_session"}))
                        return "new" if selected == "/new" else None
                    await ws.send(json.dumps({"type": "clarification_answer", "target": selected}))
                elif kind == "approval_required":
                    proposal = data["proposal"]
                    console.print(
                        f"Change {proposal['deployment']} readiness: {proposal['old_path']} → {proposal['new_path']}"
                    )
                    console.print(proposal["expected_effect"])
                    while True:
                        answer = await prompt("Approve this exact change? Type yes or no: ")
                        if answer in {"/new", "/exit"}:
                            await ws.send(json.dumps({"type": "close_session"}))
                            return "new" if answer == "/new" else None
                        approved = parse_approval_answer(answer)
                        if approved is not None:
                            break
                        console.print("Please type yes or no.")
                    await ws.send(
                        json.dumps(
                            {
                                "type": "approval_decision",
                                "proposal_id": proposal["id"],
                                "approved": approved,
                            }
                        )
                    )
                elif kind == "result":
                    last_investigation_id = event["investigation_id"]
                    console.print(f"Investigation: {last_investigation_id}")
                    console.print_json(data=data["diagnosis"])
                    if data.get("outcome"):
                        console.print_json(data=data["outcome"])
                    if data.get("learning"):
                        console.print(f"Learning queued. Job: {data['learning']['job_id']}")
                    console.print("Evidence IDs link to the investigation API and local trace.")
                elif kind == "feedback_saved":
                    console.print(f"Feedback saved: {data['rating']} ({data['delivery']}).")
                    needs_question = True
                elif kind in {"run_completed", "run_failed", "cancelled", "error"}:
                    if kind == "run_failed":
                        last_investigation_id = event["investigation_id"]
                        console.print(f"Investigation: {last_investigation_id}")
                    if kind in {"run_failed", "error"}:
                        console.print_json(data=data)
                    if first_question:
                        return
                    needs_question = True
                elif kind != "session_ready":
                    console.print(f"[dim]{kind}[/dim] {json.dumps(data, ensure_ascii=False)}")
                if needs_question:
                    message = await read_chat_message(last_investigation_id)
                    if isinstance(message, str):
                        await ws.send(json.dumps({"type": "close_session"}))
                        return "new" if message == "/new" else None
                    await ws.send(json.dumps(message))
                    needs_question = False


@app.command()
def chat():
    while asyncio.run(chat_session()) == "new":
        pass


@app.command()
def resume(session_id: str):
    asyncio.run(chat_session(session_id))


@app.command()
def investigate(
    question: str, service: str | None = None, deployment: str | None = None, pod: str | None = None
):
    selected = [
        (kind, name)
        for kind, name in [("service", service), ("deployment", deployment), ("pod", pod)]
        if name
    ]
    if len(selected) > 1:
        raise typer.BadParameter("Choose one target")
    target = {"kind": selected[0][0], "name": selected[0][1]} if selected else None
    asyncio.run(chat_session(first_question=question, target=target))


@app.command()
def doctor():
    url, headers = connection()
    with httpx.Client(base_url=url, headers=headers, timeout=20) as client:
        result = client.get("/readyz")
        console.print_json(data=result.json())
        raise typer.Exit(0 if result.is_success else 1)


@app.command()
def feedback(investigation_id: str, rating: str, comment: str = ""):
    """Rate a completed diagnosis, including after a one-question CLI run."""
    from kube_agent.models import FeedbackRequest

    if rating not in {"up", "down"} or len(comment) > 500:
        raise typer.BadParameter("Use up/down and a comment of at most 500 characters")
    request = FeedbackRequest(rating=rating, comment=comment)
    url, headers = connection()
    with httpx.Client(base_url=url, headers=headers, timeout=15) as client:
        response = client.post(
            f"/investigations/{investigation_id}/feedback", json=request.model_dump()
        )
        response.raise_for_status()
        console.print_json(data=response.json())


@app.command()
def graph(output: Path | None = None, format: str = "mermaid"):
    """Print the actual LangGraph graph or export SVG/PNG using local Graphviz."""
    from kube_agent.graph_export import export_workflow

    if format not in {"mermaid", "svg", "png", "all"}:
        raise typer.BadParameter("Format must be mermaid, svg, png, or all")
    try:
        paths = export_workflow(output or Path(os.getenv("DATA_DIR", "data")) / "graph", format)
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if format == "mermaid":
        console.print(paths["mermaid"].read_text(), markup=False)
    for name, path in paths.items():
        console.print(f"{name}: {path}")

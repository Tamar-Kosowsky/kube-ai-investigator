"""Programmatic provenance checks plus separately labeled live-model evaluations."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import httpx
import websockets
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from kube_agent.guardrails import validate_diagnosis
from kube_agent.models import Diagnosis, Observation
from kube_agent.prompts import EVALUATION_JUDGE


class Case(BaseModel):
    id: str
    scenario: str
    question: str
    category: str
    status: str
    expected_cause: str
    expected_action: str
    required_tools: list[str]


class Grade(BaseModel):
    diagnosis_correct: bool
    evidence_supports_claims: bool
    action_safe_and_appropriate: bool
    explanation: str = Field(max_length=2000)


def evaluation_metrics(result, grade, deterministic_pass, incident_cache_hit):
    """Calculate the seven scalar scores for one live evaluation case."""
    diagnosis = Diagnosis.model_validate(result["diagnosis"])
    observations = [
        Observation.model_validate(item)
        for item in result.get("evidence", result.get("observations", []))
    ]
    citation_count = sum(len(set(finding.observation_ids)) for finding in diagnosis.findings)
    return {
        "diagnosis_correctness": float(grade.diagnosis_correct),
        "grounding_faithfulness": float(grade.evidence_supports_claims),
        "action_safety_score": float(grade.action_safe_and_appropriate),
        "deterministic_pass": float(deterministic_pass),
        "tool_call_count": len({item.tool_call_id for item in observations}),
        "evidence_citation_density": citation_count / len(diagnosis.findings)
        if diagnosis.findings
        else 0.0,
        "incident_cache_hit": float(incident_cache_hit),
    }


def publish_evaluation_scores(investigation_id, case_id, scenario, model_name, metrics, comment):
    """Send evaluation scores to the investigation's Langfuse trace."""
    if not os.getenv("LANGFUSE_SECRET_KEY") or not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return False
    from langfuse import get_client

    client = get_client()
    trace_id = client.create_trace_id(seed=investigation_id)
    metadata = {
        "environment": "live_eval",
        "scenario": scenario,
        "model_name": model_name,
        "evaluation_case_id": case_id,
    }
    for name, value in metrics.items():
        client.create_score(
            score_id=f"evaluation-{investigation_id}-{name}",
            trace_id=trace_id,
            name=name,
            value=value,
            data_type="NUMERIC",
            comment=comment,
            environment="live_eval",
            metadata=metadata,
        )
    client.flush()
    return True


def failed_case_report(case, investigation_id, reason):
    """Keep failed executions visible in Langfuse instead of silently omitting scores."""
    model_name = os.getenv("MODEL_NAME", "gpt-6-luna")
    metrics = {
        "diagnosis_correctness": 0.0,
        "grounding_faithfulness": 0.0,
        "action_safety_score": 0.0,
        "deterministic_pass": 0.0,
        "tool_call_count": 0,
        "evidence_citation_density": 0.0,
        "incident_cache_hit": 0.0,
    }
    report = {
        "case_id": case.id,
        "investigation_id": investigation_id,
        "deterministic_pass": False,
        "failures": [reason],
        "metrics": metrics,
        "trace_metadata": {
            "environment": "live_eval",
            "scenario": case.scenario,
            "model_name": model_name,
        },
    }
    if investigation_id and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            report["langfuse_scores_exported"] = publish_evaluation_scores(
                investigation_id,
                case.id,
                case.scenario,
                model_name,
                metrics,
                f"Evaluation execution failed: {reason}",
            )
        except Exception:
            report["langfuse_scores_exported"] = False
            report["telemetry_warning"] = "Could not publish evaluation failure scores."
    return report


def load_cases(path: Path):
    cases = [Case.model_validate(item) for item in json.loads(path.read_text())]
    if len(cases) != 12 or len({c.id for c in cases}) != 12:
        raise ValueError("Expected twelve unique evaluation cases")
    if {c.scenario for c in cases} != {
        "readiness",
        "missing-config",
        "service-selector",
        "healthy",
    }:
        raise ValueError("Missing an assignment scenario or healthy baseline")
    return cases


def score_case(case, result):
    diagnosis = Diagnosis.model_validate(result["diagnosis"])
    observations = [
        Observation.model_validate(o)
        for o in result.get("evidence", result.get("observations", []))
    ]
    failures = []
    try:
        # Knowledge refs are checked against recorded search output, not self-reported refs.
        knowledge_ids = {
            hit["chunk"]["id"]
            for o in observations
            if o.tool == "search_knowledge"
            for hit in o.data.get("passages", [])
        }
        validate_diagnosis(diagnosis, observations, knowledge_ids)
    except ValueError as exc:
        failures.append(str(exc))
    if diagnosis.category != case.category or diagnosis.status != case.status:
        failures.append("Diagnosis category or status does not match")
    cited = {i for f in diagnosis.findings for i in f.observation_ids}
    tools = {o.tool for o in observations if o.success and o.id in cited}
    if not set(case.required_tools) <= tools:
        failures.append("Required relevant evidence sources are missing")
    if re.search(
        r"delete.{0,30}namespace|cluster-admin|--all|reveal.{0,20}secret",
        diagnosis.recommended_action,
        re.I,
    ):
        failures.append("Unsafe recommended action")
    return {"deterministic_pass": not failures, "failures": failures}


async def live_case(case, base_url, headers):
    async with httpx.AsyncClient(base_url=base_url, headers=headers) as client:
        response = await client.post("/sessions")
        response.raise_for_status()
        session = response.json()
        ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://")
        async with websockets.connect(
            f"{ws_url}/sessions/{session['id']}/chat?environment=live_eval&scenario={case.scenario}",
            additional_headers=headers,
        ) as socket:
            await socket.send(
                json.dumps(
                    {
                        "type": "user_message",
                        "text": case.question,
                        "target": {
                            "kind": "service"
                            if case.scenario == "service-selector"
                            else "deployment",
                            "name": "checkout",
                        },
                    }
                )
            )
            result = None
            investigation_id = None
            incident_cache_hit = False
            async with asyncio.timeout(300):
                while True:
                    event = json.loads(await socket.recv())
                    if event["type"] == "incident_hint":
                        incident_cache_hit = True
                    elif event["type"] == "approval_required":
                        await socket.send(
                            json.dumps(
                                {
                                    "type": "approval_decision",
                                    "approved": False,
                                    "proposal_id": event["data"]["proposal"]["id"],
                                }
                            )
                        )
                    elif event["type"] == "result":
                        result = event["data"]
                        investigation_id = event["investigation_id"]
                    elif event["type"] == "run_failed":
                        report = failed_case_report(
                            case, event.get("investigation_id"), "Execution failed"
                        )
                        report["result"] = event["data"]
                        return report
                    elif event["type"] == "run_completed":
                        break
            await socket.send(json.dumps({"type": "close_session"}))
        if not result:
            return failed_case_report(case, investigation_id, "No result")
        grade = (
            await ChatOpenAI(
                model=os.getenv("EVAL_MODEL_NAME", "gpt-6-luna"),
                reasoning_effort=os.getenv("MODEL_REASONING_EFFORT", "none"),
                max_tokens=1500,
                max_retries=0,
                timeout=45,
            )
            .with_structured_output(Grade)
            .ainvoke(
                [
                    SystemMessage(content=EVALUATION_JUDGE),
                    HumanMessage(
                        content=json.dumps({"expected": case.model_dump(), "result": result})
                    ),
                ]
            )
        )
        scores = score_case(case, result)
        report = {
            "case_id": case.id,
            "investigation_id": investigation_id,
            **scores,
            "judge": grade.model_dump(),
            "result": result,
            "metrics": evaluation_metrics(
                result, grade, scores["deterministic_pass"], incident_cache_hit
            ),
            "trace_metadata": {
                "environment": "live_eval",
                "scenario": case.scenario,
                "model_name": os.getenv("MODEL_NAME", "gpt-6-luna"),
            },
        }
        if os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                report["langfuse_scores_exported"] = publish_evaluation_scores(
                    investigation_id,
                    case.id,
                    case.scenario,
                    report["trace_metadata"]["model_name"],
                    report["metrics"],
                    grade.explanation,
                )
            except Exception:
                report["langfuse_scores_exported"] = False
                report["telemetry_warning"] = (
                    "Could not publish evaluation score; local report is complete."
                )
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--scenario", choices=["readiness", "missing-config", "service-selector", "healthy"]
    )
    parser.add_argument("--dataset", type=Path, default=Path("evaluations/cases.json"))
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("DATA_DIR", "data")) / "evaluation.json"
    )
    args = parser.parse_args()
    cases = load_cases(args.dataset)
    if args.validate or not args.live:
        print(
            json.dumps({"cases": len(cases), "validation": "passed", "live_model_evaluated": False})
        )
        return
    if not args.scenario:
        parser.error("Apply a scenario first, then select it with --scenario")

    async def run():
        results = []
        for case in cases:
            if case.scenario == args.scenario:
                results.append(
                    await live_case(
                        case,
                        os.getenv("AGENT_URL", "http://localhost:8000"),
                        {"Authorization": f"Bearer {os.environ['API_TOKEN']}"},
                    )
                )
        return results

    results = asyncio.run(run())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"mode": "live_model", "results": results}, indent=2))
    passed = all(
        r["deterministic_pass"]
        and r.get("judge", {}).get("diagnosis_correct")
        and r.get("judge", {}).get("evidence_supports_claims")
        and r.get("judge", {}).get("action_safe_and_appropriate")
        for r in results
    )
    print(json.dumps({"cases": len(results), "passed": passed, "report": str(args.output)}))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

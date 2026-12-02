"""Optional Decisions classification after deterministic target matching."""

import json
from time import monotonic

from openai import AsyncOpenAI

from kube_agent.context import token_count
from kube_agent.prompts import CLARIFY_CHOICE_DESCRIPTION, TARGET_CLASSIFIER


async def classify_target(runtime, question, candidates):
    settings = runtime.settings
    if (
        not settings.decision_routing_enabled
        or not settings.openai_api_key
        or not 1 < len(candidates) <= 20
    ):
        return None
    choices = {f"candidate_{i}": target for i, target in enumerate(candidates)}
    payload = json.dumps({"question": question, "candidates": choices})
    questions = [
        {
            "type": "choice",
            "name": "target",
            "instructions": TARGET_CLASSIFIER,
            "choices": [
                {"value": key, "description": f"{target['kind']} {target['name']}"}
                for key, target in choices.items()
            ]
            + [
                {
                    "value": "clarify",
                    "description": CLARIFY_CHOICE_DESCRIPTION,
                }
            ],
        }
    ]
    await runtime.budget.take("models")
    await runtime.budget.take("input_tokens", token_count(payload) + token_count(questions))
    await runtime.persist()
    started = monotonic()
    try:
        with runtime.trace.observe(
            "target_classification",
            as_type="generation",
            model="gpt-6-luna",
            input={"input": payload, "questions": questions},
        ) as observation:
            async with AsyncOpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                timeout=settings.decision_timeout,
                max_retries=0,
            ) as client:
                response = await client.decisions.create(
                    model="gpt-6-luna", input=payload, questions=questions
                )
            answer = response.answers[0]
            if observation:
                observation.update(
                    output=answer.model_dump(),
                    model=response.model,
                    usage_details={
                        "input": response.usage.input_tokens,
                        "output": response.usage.output_tokens,
                        "total": response.usage.total_tokens,
                    },
                )
            selected = None
            if answer.type == "choice" and answer.confidence >= settings.decision_min_confidence:
                selected = choices.get(answer.choice)
            await runtime.trace.record(
                "target_classified",
                selected=selected,
                confidence=getattr(answer, "confidence", None),
                latency_ms=(monotonic() - started) * 1000,
                model=response.model,
            )
            await runtime.emit(
                "target_classified", {"selected": selected, "needs_clarification": selected is None}
            )
            return selected
    except Exception as exc:
        await runtime.trace.record("target_classifier_unavailable", error=type(exc).__name__)
        return None  # A timeout or refusal leads to human clarification, never a guessed scope.

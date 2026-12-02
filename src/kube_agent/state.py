"""Typed state shared by the graph nodes and durable checkpoints."""

from typing import TypedDict


class State(TypedDict, total=False):
    question: str
    target: dict
    candidates: list[dict]
    plan: dict
    workload_report: dict
    network_report: dict
    follow_up: str
    follow_up_question: str
    follow_up_used: bool
    diagnosis: dict
    validation_error: str
    repair_used: bool
    proposal: dict | None
    outcome: dict | None
    before: dict
    learning_job_id: str

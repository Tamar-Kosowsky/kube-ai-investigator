"""Graph wiring only; node logic, prompts, and safety policies have separate modules."""

from langgraph.graph import END, START, StateGraph

from kube_agent.agent import investigate
from kube_agent.investigation_nodes import InvestigationNodes
from kube_agent.remediation_nodes import RemediationNodes
from kube_agent.result_nodes import ResultNodes
from kube_agent.review_nodes import ReviewNodes
from kube_agent.state import State


def build_workflow(runtime, checkpointer):
    investigation = InvestigationNodes(runtime, investigate)
    review = ReviewNodes(runtime)
    remediation = RemediationNodes(runtime)
    result = ResultNodes(runtime)
    graph = StateGraph(State)
    nodes = {
        "resolve_target": investigation.resolve_target,
        "clarification_gate": investigation.clarification_gate,
        "lookup_incident_hint": investigation.lookup_incident_hint,
        "supervisor_plan": investigation.supervisor_plan,
        "workload_investigator": investigation.workload_investigator,
        "network_investigator": investigation.network_investigator,
        "manager_review": review.manager_review,
        "validate_diagnosis": review.validate,
        "prepare_remediation": remediation.prepare_remediation,
        "approval_gate": remediation.approval_gate,
        "apply_readiness_fix": remediation.apply_readiness_fix,
        "verify_recovery": remediation.verify_recovery,
        "finalize": result.finalize,
        "enqueue_incident_summary": result.enqueue_incident_summary,
    }
    for name, function in nodes.items():
        graph.add_node(name, function)
    graph.add_edge(START, "resolve_target")
    graph.add_conditional_edges(
        "resolve_target",
        lambda s: "lookup_incident_hint" if s.get("target") else "clarification_gate",
        ["lookup_incident_hint", "clarification_gate"],
    )
    graph.add_edge("clarification_gate", "resolve_target")
    graph.add_edge("lookup_incident_hint", "supervisor_plan")
    graph.add_conditional_edges(
        "supervisor_plan",
        lambda s: [f"{role}_investigator" for role in set(s["plan"]["specialists"])],
        ["workload_investigator", "network_investigator"],
    )
    graph.add_edge("workload_investigator", "manager_review")
    graph.add_edge("network_investigator", "manager_review")
    graph.add_conditional_edges(
        "manager_review",
        lambda s: "supervisor_plan" if s.get("follow_up") else "validate_diagnosis",
        ["supervisor_plan", "validate_diagnosis"],
    )
    graph.add_conditional_edges(
        "validate_diagnosis",
        lambda s: "manager_review" if s.get("validation_error") else "prepare_remediation",
        ["manager_review", "prepare_remediation"],
    )
    graph.add_conditional_edges(
        "prepare_remediation",
        lambda s: "approval_gate" if s.get("proposal") else "finalize",
        ["approval_gate", "finalize"],
    )
    graph.add_conditional_edges(
        "approval_gate",
        lambda s: "finalize" if s.get("outcome") else "apply_readiness_fix",
        ["finalize", "apply_readiness_fix"],
    )
    graph.add_edge("apply_readiness_fix", "verify_recovery")
    graph.add_edge("verify_recovery", "enqueue_incident_summary")
    graph.add_edge("enqueue_incident_summary", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)

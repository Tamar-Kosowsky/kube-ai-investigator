from unittest.mock import AsyncMock

import pytest

from kube_agent.cli import choose_target, parse_approval_answer


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("yes", True),
        (" YES ", True),
        ("y", True),
        ("\x1b[200~yes\x1b[201~", True),
        ("no", False),
        ("n", False),
        ("maybe", None),
        ("", None),
    ],
)
def test_approval_answer_requires_clear_yes_or_no(answer, expected):
    assert parse_approval_answer(answer) is expected


async def test_bad_clarification_input_reprompts_without_waiting_for_server(monkeypatch):
    prompt = AsyncMock(side_effect=["invalid", "node forbidden", "pod checkout-abc"])
    monkeypatch.setattr("kube_agent.cli.prompt", prompt)
    target = await choose_target([])
    assert target["kind"] == "pod" and target["name"] == "checkout-abc"
    assert prompt.await_count == 3


async def test_exit_is_available_during_clarification(monkeypatch):
    monkeypatch.setattr("kube_agent.cli.prompt", AsyncMock(return_value="/exit"))
    assert await choose_target([]) == "/exit"


async def test_thumbs_command_is_feedback_not_a_new_question(monkeypatch):
    from kube_agent.cli import read_chat_message

    monkeypatch.setattr(
        "kube_agent.cli.prompt", AsyncMock(return_value="/thumb_down Wrong diagnosis")
    )
    message = await read_chat_message("investigation")
    assert message == {
        "type": "feedback",
        "investigation_id": "investigation",
        "rating": "down",
        "comment": "Wrong diagnosis",
    }


async def test_thumbs_before_a_result_reprompts_locally(monkeypatch):
    from kube_agent.cli import read_chat_message

    monkeypatch.setattr("kube_agent.cli.prompt", AsyncMock(side_effect=["/thumb_up", "/exit"]))
    assert await read_chat_message(None) == "/exit"

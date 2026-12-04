"""The settings check on what is sent at the final reply: a warning when two or more parts can send the agent back and
nothing coordinates them, and an error for ``checkers.verifier.reply_check`` where nothing reads it."""

import pytest
from loguru import logger

from polisys.package.files import from_build
from polisys.runtime.context import RuntimeWiringError

from .test_producers import intake_config
from .test_runtime_assembly import RULES_ON, STEP_BUILD, build, config

TRACKER_ON = {"requirements_tracker": {"mode": "on", "model": "m/t"}}
INTAKE_VERIFIER = {"compile": "m/i", "verifier": {"mode": "on", "model": "m/i", "scope": "all_statements"}}


def _sender_warnings(cfg, pkg=None):
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        parts, _ = build(cfg, pkg)
    finally:
        logger.remove(sink)
    return parts, [m for m in messages if "at its final reply" in m]


def test_one_sender_gives_no_warning():
    parts, warned = _sender_warnings(intake_config([]))
    assert parts.hooks[0].check_reply is True
    assert warned == []


def test_two_senders_without_the_ledger_give_one_warning_that_names_both():
    cfg = config(INTAKE_VERIFIER, TRACKER_ON, sources={"data": True, "request": True})
    _, warned = _sender_warnings(cfg)
    assert len(warned) == 1
    assert "2 parts can send the agent back at its final reply, and nothing coordinates them" in warned[0]
    assert "checkers.verifier (the online intake's question at the reply)" in warned[0]
    assert "organizers.requirements_tracker" in warned[0]


def test_with_the_ledger_the_question_of_the_intake_is_not_a_sender():
    parts, warned = _sender_warnings(intake_config(["request"]))
    assert parts.hooks[0].check_reply is False
    assert warned == []


def test_the_ledger_does_not_coordinate_a_read_back_turn():
    cfg = intake_config(["request"])
    cfg.notes.work_method = ["readback"]
    _, warned = _sender_warnings(cfg)
    assert len(warned) == 1
    assert "obligations.producers (the obligation ledger); notes.work_method: readback" in warned[0]


def test_the_procedure_monitor_and_a_read_back_turn_are_two_senders():
    cfg = config(RULES_ON, package="p.json", notes={"work_method": ["readback"]})
    _, warned = _sender_warnings(cfg, from_build(STEP_BUILD))
    assert len(warned) == 1
    assert "checkers.rules (the procedure monitor); notes.work_method: readback" in warned[0]
    _, alone = _sender_warnings(config(RULES_ON, package="p.json"), from_build(STEP_BUILD))
    assert alone == []


@pytest.mark.parametrize("value", [True, False])
def test_reply_check_set_with_a_producer_raises(value):
    cfg = intake_config(["request"])
    cfg.checkers.verifier.reply_check = value
    with pytest.raises(
        RuntimeWiringError,
        match=r"checkers\.verifier\.reply_check: is set, and nothing reads it: .*only the obligation ledger sends",
    ):
        build(cfg)


def test_reply_check_set_with_the_intake_verifier_off_raises():
    cfg = config({"compile": "m/i", "verifier": {"mode": "off", "reply_check": False}}, sources={"data": True})
    with pytest.raises(RuntimeWiringError, match=r"checkers\.verifier\.reply_check: is set, and nothing reads it"):
        build(cfg)


@pytest.mark.parametrize("value", [True, False])
def test_reply_check_set_without_a_producer_is_read(value):
    cfg = intake_config([])
    cfg.checkers.verifier.reply_check = value
    parts, _ = build(cfg)
    assert parts.hooks[0].check_reply is value

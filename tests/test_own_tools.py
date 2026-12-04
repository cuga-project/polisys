"""The policy layer's own tools (``record_decisions`` of the decision table, the procedure store's ``policy__*`` tools) are
not writes (tool_kind.is_own_tool): no write check and no model check runs on them, and no hook counts them as a write of
the agent. The names and values below are invented."""

import json

from polisys.checks.rules.rule_set_hooks import RuleSetHooks
from polisys.experimental.finish.finish_review import FinishReviewHooks
from polisys.experimental.finish.ledger.obligation_ledger import ObligationLedger
from polisys.experimental.finish.request_checklist import DeliverablesHooks
from polisys.finish.requirements_tracker import RequirementsTracker
from polisys.sources.intake.online_intake import OnlinePolicyIntake
from polisys.tool_kind import OWN_TOOLS, is_own_tool, is_write_tool

OWN = [
    ("record_decisions", {"rows": [{"record": "R-17", "action": "skip", "reason": "the owner asked to wait"}]}),
    ("policy__add_days", {"date": "2031-03-02", "days": 4, "unit": "business"}),
]
WRITE = ("create_ticket", {"requester": "dana@example.com", "summary": "The printer on floor two is jammed"})
SPECS = [
    {"name": name, "inputSchema": {"properties": {k: {"type": "string"} for k in args}}}
    for name, args in OWN + [WRITE]
]


def test_own_tools_are_not_writes_and_other_names_keep_their_kind():
    assert "record_decisions" in OWN_TOOLS
    for name, _ in OWN:
        assert is_own_tool(name) and not is_write_tool(name)
    assert is_write_tool("create_ticket") and not is_own_tool("create_ticket")
    assert is_write_tool("policy_update") and not is_own_tool("policy_update")  # one underscore: a tool of the task
    assert not is_own_tool("crm_record_decisions")  # the exact name only


class CountingVerifier:
    def __init__(self):
        self.calls = 0

    def check(self, *args, **kwargs):
        self.calls += 1
        return []


def test_the_rule_set_runs_no_rule_and_no_verifier_on_own_tools():
    rules = [
        {"id": "G1", "type": "grounded_values", "source": "s1", "level": "remind"},
        {"id": "V1", "type": "verify", "statement": "Never act on a record whose owner asked to wait.", "source": "s1"},
    ]
    verifier = CountingVerifier()
    rs = RuleSetHooks(rules, SPECS, brief=False, verifier=verifier)
    for name, args in OWN:
        for stage in (rs.before_tool_call, rs.check_code, rs.check_verifier):
            stage(name, args)
            assert rs.last_decision == "n/a", (name, stage.__name__)
    assert verifier.calls == 0 and rs.notes == []
    rs.before_tool_call(*WRITE)
    assert verifier.calls == 1  # a write of the agent is still checked


def test_the_intake_sends_no_verifier_call_for_own_tools():
    calls = []

    def model(system, user):
        calls.append(user)
        return json.dumps({"violations": []})

    hooks = OnlinePolicyIntake(model, wait_s=0.1, read_before_write=False, check_reply=False)
    hooks.on_user_message("Open a ticket for the jammed printer.", None)
    hooks.policies = [{"title": "Desk rules", "trust": "trusted", "statements": ["Never open a ticket twice."]}]
    for name, args in OWN:
        assert not hooks.before_tool_call(name, args).message
    assert calls == []
    hooks.before_tool_call(*WRITE)
    assert len(calls) == 1  # a write of the agent is still checked


def test_the_checklist_does_not_list_or_count_own_tools_as_writes():
    prompts = []

    def model(system, user):
        prompts.append(user)
        return json.dumps({"items": []})

    hooks = DeliverablesHooks(model, SPECS)
    hooks.on_user_message("Open a ticket for the jammed printer.", None)
    assert "create_ticket(" in prompts[0] and "record_decisions" not in prompts[0] and "policy__" not in prompts[0]
    for name, args in OWN:
        hooks.after_tool_call(name, args, {"ok": True})
    assert hooks.writes == []


def test_the_requirements_tracker_does_not_count_own_tools_as_writes():
    hooks = RequirementsTracker(lambda s, u: "{}")
    for name, args in OWN:
        hooks.after_tool_call(name, args, {"ok": True})
    assert hooks.writes == []


def test_the_finish_review_does_not_list_own_tools_as_writes():
    hooks = FinishReviewHooks("Open a ticket.", lambda s, u: "{}", is_write_tool)
    for name, args in OWN:
        hooks.after_tool_call(name, args, {"ok": True})
    hooks.after_tool_call(*WRITE, {"id": "T-1"})
    assert [line.split("(")[0] for line in hooks.actions] == [
        "- read: record_decisions",
        "- read: policy__add_days",
        "- create_ticket",
    ]
    assert hooks.decisions == {"R-17": {"action": "skip", "reason": "the owner asked to wait"}}  # the table is still read


def test_the_ledger_keeps_own_tools_out_of_the_data_it_read():
    led = ObligationLedger([], None, tool_specs=SPECS)
    led.on_user_message("Open a ticket for the jammed printer.", "t")
    for name, args in OWN:
        led.after_tool_call(name, args, {"ok": True})
    assert led.reads == []  # they read the procedures or note decisions, not the case
    led.after_tool_call("get_ticket", {"id": "T-1"}, {"id": "T-1", "status": "open"})
    assert len(led.reads) == 1

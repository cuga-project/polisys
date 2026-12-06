"""A reminder is about a call that runs ("POLICY NOTE about your ... call (it was run)"). When another hook of the same
registry blocks that call, the reminder is dropped (``tool_blocked``): it must not reach the agent with the result of the
next, different call. The names and values below are invented."""

import json

from polisys.checks.rules.rule_set_hooks import RuleSetHooks
from polisys.experimental.guidance.given_rules.rules_file import RulesFileHooks
from polisys.hooks import AgentHooks, HookRegistry
from polisys.sources.intake.online_intake import OnlinePolicyIntake

SPECS = [
    {"name": "create_ticket", "inputSchema": {"properties": {"requester": {"type": "string"}, "priority": {"type": "string"}}}},
    {"name": "get_ticket", "inputSchema": {"properties": {"id": {"type": "string"}}}},
]
REMIND = {"id": "R1", "type": "allowed_values", "tool": "create_ticket", "arg": "priority", "values": ["low", "normal"],
          "level": "remind", "source": "desk rules", "quote": "Priority is low or normal."}
CALL = ("create_ticket", {"requester": "dana@example.com", "priority": "urgent"})
READ = ("get_ticket", {"id": "T-4"}, {"id": "T-4", "status": "open"})


class Blocker(AgentHooks):
    """Hook B: stops every call of one tool while ``on``."""

    def __init__(self, tool):
        self.tool, self.on = tool, True

    def before_tool_call(self, tool, args):
        return "Stopped by another check." if self.on and tool == self.tool else None


def test_a_reminder_for_a_call_that_another_hook_blocked_is_not_shown():
    rules = RuleSetHooks([REMIND], SPECS, brief=False, note_channel="tool")
    blocker = Blocker("create_ticket")
    registry = HookRegistry([rules, blocker])
    assert registry.before_tool_call(*CALL) == "Stopped by another check."
    assert registry.after_tool_call(*READ) is None  # no "(it was run)" note on the next, different call
    blocker.on = False
    assert registry.before_tool_call(*CALL) is None
    note = registry.after_tool_call(*CALL, {"id": "T-5"})
    assert "(it was run)" in note and "urgent" in note  # a call that runs keeps its reminder


def test_on_the_system_channel_only_the_blocked_call_loses_its_reminder():
    rules = RuleSetHooks([REMIND], SPECS, brief=False, note_channel="system")
    blocker = Blocker("create_ticket")
    registry = HookRegistry([rules, blocker])
    blocker.on = False
    registry.before_tool_call("create_ticket", {"requester": "eli@example.com", "priority": "soon"})
    registry.after_tool_call("create_ticket", {"requester": "eli@example.com", "priority": "soon"}, {"id": "T-6"})
    blocker.on = True
    registry.before_tool_call(*CALL)
    registry.after_tool_call(*READ)
    text = registry.before_llm_call(None)
    assert "soon" in text and "urgent" not in text  # the earlier call ran: its reminder waits for the model call


FLAG = {"violations": [{"statement": 1, "reason": "no sponsor is named"}]}


def _intake(note_channel):
    hooks = OnlinePolicyIntake(lambda system, user: json.dumps(FLAG), wait_s=0.1, read_before_write=False,
                               check_reply=False, tool_specs=SPECS, brief=False, note_channel=note_channel)
    hooks.on_user_message("Open a ticket for Dana.", None)
    hooks.policies = [{"title": "Desk rules", "trust": "trusted", "statements": ["Tickets for guests need a sponsor."]}]
    hooks.enforcer.add_rules([REMIND])
    return hooks


def test_the_intake_drops_the_verifier_reminder_of_a_blocked_call_and_shows_it_at_a_call_that_runs():
    hooks = _intake("tool")
    blocker = Blocker("create_ticket")
    registry = HookRegistry([hooks, blocker])
    assert registry.before_tool_call(*CALL) == "Stopped by another check."
    assert registry.after_tool_call(*READ) is None
    blocker.on = False
    registry.before_tool_call(*CALL)
    note = registry.after_tool_call(*CALL, {"id": "T-5"})
    assert "(it was run): no sponsor is named" in note  # shown once per statement: the dropped one did not use it up


def test_the_intake_drops_the_reminders_of_its_own_rule_set_for_a_blocked_call():
    hooks = _intake("system")
    blocker = Blocker("create_ticket")
    registry = HookRegistry([hooks, blocker])
    registry.before_tool_call(*CALL)
    registry.after_tool_call(*READ)
    assert registry.before_llm_call(None) is None  # neither the verifier's nor the rule set's reminder
    blocker.on = False
    registry.before_tool_call(*CALL)
    registry.after_tool_call(*CALL, {"id": "T-5"})
    text = registry.before_llm_call(None)
    assert "urgent" in text and "no sponsor is named" in text


def _rules_file(check_by="model", modes=("remind", "checklist")):
    rules = {"task": "example", "rules": [
        {"id": "P1", "kind": "prohibition", "text": "Do not post pay details in an open channel.",
         "check": {"at": "before_write", "by": check_by, "on_fail": "deny"}, "effect": {"action": "post"}},
        {"id": "D1", "kind": "duty", "text": "Post the weekly summary in the team channel.",
         "check": {"at": "at_end"}, "effect": {"action": "post"}},
    ]}
    return RulesFileHooks(rules, {"chat": {"channels": [{"id": "ch1", "name": "team"}]}}, set(modes))


def test_the_rules_file_drops_the_note_and_the_write_of_a_blocked_call():
    hooks = _rules_file()
    blocker = Blocker("chat_post_message")
    registry = HookRegistry([hooks, blocker])
    post = ("chat_post_message", {"channel": "ch1", "text": "Weekly summary: four tickets closed"})
    assert registry.before_tool_call(*post) == "Stopped by another check."
    assert registry.after_tool_call("chat_get_channel", {"id": "ch1"}, {"id": "ch1"}) is None
    assert hooks.engine.writes == [] and [e.rule_id for e in hooks.engine.checklist()] == ["D1"]  # not done
    blocker.on = False
    registry.before_tool_call(*post)
    assert "rule P1" in registry.after_tool_call(*post, {"ok": True})
    assert len(hooks.engine.writes) == 1 and hooks.engine.checklist() == []


def test_the_rules_file_keeps_the_earlier_write_when_it_blocks_a_call_itself():
    hooks = _rules_file(check_by="code", modes=("deny", "remind"))
    registry = HookRegistry([hooks])
    create = ("drive_create_folder", {"name": "pay-review"})
    registry.before_tool_call(*create)
    registry.after_tool_call(*create, {"id": "f2"})
    post = ("chat_post_message", {"channel": "ch1", "text": "Pay rises for the team are out"})
    assert "Blocked by policy rule P1" in registry.before_tool_call(*post)
    assert hooks.engine.writes == [create]  # its own block took the post back once; tool_blocked takes nothing more

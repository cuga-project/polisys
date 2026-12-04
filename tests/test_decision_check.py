"""The experimental decision check and the one-message hold (experimental/checks/decision_check.py)."""

import json

from polisys.experimental.checks.decision_check import DecisionCheckHooks

REQUEST = "Send the renewal notice to the customers whose contracts end this month."
POLICY = "Customers who opted out of email must not get marketing messages."
DATA = "\n".join([
    json.dumps({"id": "C-101", "name": "Ana Ruiz", "email_opt_out": True, "note": "asked for no email contact at all"}),
    json.dumps({"id": "C-102", "name": "Ben Ode", "email_opt_out": False, "note": "prefers phone calls in the morning"}),
])
ROWS = [{"record": "C-101", "action": "act", "reason": "contract ends this month"},
        {"record": "C-102", "action": "act", "reason": "contract ends this month"}]


def _check(problems, **kw):
    calls = []

    def model(system, user):
        calls.append((system, user))
        return json.dumps({"problems": problems})

    log = []
    h = DecisionCheckHooks(REQUEST, model, policy_fn=lambda: POLICY, data_fn=lambda: DATA, decisions=True, audit=log.append, **kw)
    return h, calls, log


def test_a_problem_is_kept_only_with_evidence_copied_from_the_inputs():
    good = {"record": "C-101", "kind": "own_choice_ignored", "text": "opted out", "evidence": "asked for no email contact at all"}
    made_up = {"record": "C-102", "kind": "own_choice_ignored", "text": "?", "evidence": "said never to send anything again"}
    h, _, log = _check([good, made_up])
    note = h.after_tool_call("record_decisions", {"rows": ROWS}, "ok")
    assert "C-101" in note and "C-102" not in note
    assert log[-1]["dropped"] == 1


def test_strict_drops_evidence_about_another_record():
    other = {"record": "C-102", "kind": "own_choice_ignored", "text": "opted out", "evidence": "asked for no email contact at all"}
    h, calls, _ = _check([other], strict=True)
    assert h.after_tool_call("record_decisions", {"rows": ROWS}, "ok") is None
    assert "Strict limits for every kind" in calls[0][0]
    h2, _, _ = _check([other])  # without strict the same quote is accepted (it is in the data)
    assert "C-102" in h2.after_tool_call("record_decisions", {"rows": ROWS}, "ok")


def test_unknown_kinds_and_a_failed_model_call_never_stop_the_agent():
    h, _, _ = _check([{"record": "C-101", "kind": "skip_drops_required_step", "text": "x", "evidence": POLICY}])
    assert h.after_tool_call("record_decisions", {"rows": ROWS}, "ok") is None  # this kind is off by default

    def broken(system, user):
        raise TimeoutError("no answer")

    log = []
    h2 = DecisionCheckHooks(REQUEST, broken, policy_fn=lambda: POLICY, data_fn=lambda: DATA, decisions=True, audit=log.append)
    assert h2.after_tool_call("record_decisions", {"rows": ROWS}, "ok") is None
    assert log[-1]["event"] == "decision_check_error"


def test_at_most_max_checks_model_calls():
    h, calls, _ = _check([], max_checks=2)
    for _ in range(4):
        h.after_tool_call("record_decisions", {"rows": ROWS}, "ok")
    assert len(calls) == 2


def test_a_second_message_to_the_same_recipient_is_held_once():
    h = DecisionCheckHooks(REQUEST, None, one_message=True)
    first = {"to": "team@example.com", "body": "Renewal notice for C-101 is sent today."}
    second = {"to": "team@example.com", "body": "Renewal notice for C-102 is sent today."}
    assert h.before_tool_call("send_email", first) is None
    h.after_tool_call("send_email", first, {"ok": True})
    held = h.before_tool_call("send_email", second)
    assert held and "Held once" in held
    assert h.before_tool_call("send_email", second) is None  # the same call again goes through
    assert h.before_tool_call("send_email", {"to": "other@example.com", "body": "A different person gets this text."}) is None


def test_strict_matches_the_row_record_as_a_whole_word():
    data = "\n".join([json.dumps({"id": "C-1", "note": "prefers phone calls in the morning"}),
                      json.dumps({"id": "C-10", "note": "asked for no email contact at all"})])
    problem = {"record": "C-1", "kind": "own_choice_ignored", "text": "opted out", "evidence": "asked for no email contact at all"}
    h = DecisionCheckHooks(REQUEST, lambda s, u: json.dumps({"problems": [problem]}), policy_fn=lambda: POLICY,
                           data_fn=lambda: data, decisions=True, strict=True)
    rows = [{"record": "C-1", "action": "act", "reason": "ends this month"}]
    assert h.after_tool_call("record_decisions", {"rows": rows}, "ok") is None  # the quote is about C-10, not C-1


def _second_message():
    h = DecisionCheckHooks(REQUEST, None, one_message=True)
    first = {"to": "team@example.com", "body": "Renewal notice for C-101 is sent today."}
    h.before_tool_call("send_email", first)
    h.after_tool_call("send_email", first, {"ok": True})
    return h


def test_the_hold_is_once_per_recipient_also_when_the_text_changes():
    h = _second_message()
    held = h.before_tool_call("send_email", {"to": "team@example.com", "body": "Renewal notice for C-102 is sent today."})
    assert "this check will not hold it again" in held and "it will go through" not in held
    changed = {"to": "team@example.com", "body": "Renewals of this week: C-102 is sent today, the rest is done."}
    assert h.before_tool_call("send_email", changed) is None  # another check may have asked for a new text
    assert h.before_tool_call("send_email", {"to": ["team@example.com", "lead@example.com"], "body": changed["body"]}) is None
    h.after_tool_call("send_email", {"to": "lead@example.com", "body": changed["body"]}, {"ok": True})
    assert "lead@example.com" in h.before_tool_call("send_email", {"to": "lead@example.com", "body": "A second note to the lead."})
    assert h.before_tool_call("post_message", {"to": "team@example.com", "body": "The same team on another tool."})


def test_with_the_report_check_the_joined_block_asks_for_one_thing_and_the_changed_text_goes_through():
    from polisys.hooks import HookRegistry
    from polisys.sources.intake.online_intake import OnlinePolicyIntake
    from polisys.tool_kind import is_write_tool

    def model(system, user):
        named = "was skipped" in user
        return json.dumps({"names_skipped": named, "asked": False, "summary": True,
                           "skipped_items": ["C-103 was skipped because it opted out"] if named else []})

    intake = OnlinePolicyIntake(model, wait_s=0.1, verify_writes=False, check_reply=False, read_before_write=False,
                                unasked_report="deny")
    check = DecisionCheckHooks(REQUEST, is_write=is_write_tool, one_message=True)
    registry = HookRegistry([intake, check])
    registry.on_user_message(REQUEST, "t")
    first = {"to": "team@example.com", "body": "Renewal notice for C-101 is sent today, nothing else is open."}
    assert registry.before_tool_call("send_email", first) is None
    registry.after_tool_call("send_email", first, {"id": "m1"})
    second = {"to": "team@example.com", "body": "Renewals of this week: C-103 was skipped because it opted out, the rest is done."}
    joined = registry.before_tool_call("send_email", second)
    assert "Change only the text of this call" in joined and "Held once" in joined
    assert "send this same call again" not in joined and "it will go through" not in joined
    changed = {"to": "team@example.com", "body": "Renewals of this week: C-102 is sent today, the rest is done."}
    assert registry.before_tool_call("send_email", changed) is None  # what the report check asked for now goes through

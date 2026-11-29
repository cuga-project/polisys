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

"""The decision table in the online intake (sources/intake/decisions.py, organizers.decision_table)."""

import json

from polisys.sources.intake.online_intake import OnlinePolicyIntake

WORLD = {"billing": [{"id": "INV-7781", "status": "disputed"}, {"id": "INV-1200", "status": "open"}]}


def _model(system, user):
    if "rule" in user.lower() and "label" in user.lower():  # the listing's sort: keep no record
        return json.dumps({"labels": {}})
    return json.dumps({"policies": []})


def _hooks():
    h = OnlinePolicyIntake(_model, check_reply=False, read_before_write=False, verify_writes=False, listing=lambda: WORLD)
    h.on_user_message("Clean up the open invoices.", None)
    h._drain(5)
    return h


def test_record_decisions_keeps_only_records_copied_from_the_data():
    h = _hooks()
    out = h.record_decisions([{"record": "INV-1200", "action": "act", "reason": "open"},
                              {"record": "INV-9999", "action": "skip", "reason": "made up"},
                              {"record": "INV-7781", "action": "maybe", "reason": "no"}])
    assert "recorded 1 row(s)" in out and "INV-9999: not found" in out and "needs record, action act or skip" in out
    assert h.decision_rows == [{"record": "INV-1200", "action": "act", "reason": "open"}]
    h.record_decisions([{"record": "INV-1200", "action": "skip", "reason": "paid already"}])
    assert h.decision_rows == [{"record": "INV-1200", "action": "skip", "reason": "paid already"}]


def test_a_bare_short_value_names_no_record():
    h = _hooks()
    out = h.record_decisions([{"record": "120", "action": "act", "reason": "a number"}])
    assert "too short to name one record" in out and h.decision_rows == []


def test_the_layers_own_tool_is_not_a_write_and_not_a_source_of_rules():
    h = _hooks()
    rows = {"rows": [{"record": "INV-1200", "action": "act", "reason": "open"}]}
    assert h.before_tool_call("record_decisions", rows).message is None
    h.after_tool_call("record_decisions", rows, "recorded 1 row(s)")
    assert not any(w.startswith("record_decisions") for w in h.writes)
    assert not any(o.get("tool") == "record_decisions" for o in h.observations)


def test_the_tool_records_rows_through_its_schema():
    h = _hooks()
    tool = h.decisions_tool()
    assert tool.name == "record_decisions"
    out = tool.invoke({"rows": [{"record": "INV-7781", "action": "skip", "reason": "disputed"}]})
    assert "recorded 1 row(s)" in out and h.decision_rows[0]["record"] == "INV-7781"

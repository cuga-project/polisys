"""Experimental records index (experimental/guidance/records_pick.py): an index of every record at each model call, and
the full text of the records that match the agent's context, up to ``full_chars``."""

from polisys.experimental.guidance.records_pick import RecordsPickHooks

DATA = {
    "crm": [
        {"id": "c-1001", "name": "Ana Ruiz", "tier": "gold", "note": "Renewal call booked. " + "history " * 40},
        {"id": "c-1002", "name": "Ben Ode", "tier": "basic", "note": "Asked for a refund of the March invoice, and again in April."},
    ],
    "mail": [{"id": "m-77", "subject": "Refund handling", "body": "Refunds over 300 need a manager's approval."}],
    "empty": [],
}


def _hooks(**kw):
    events = []
    return RecordsPickHooks(lambda: DATA, audit=events.append, **kw), events


def test_the_index_has_one_line_per_record_with_its_identifying_and_short_fields():
    hooks, events = _hooks(request="Close the open tasks.", full_chars=0)
    text = hooks.before_llm_call(None)
    index = text.split("Index of all records read at the start (short fields):\n")[1]
    assert index.split("\n\n") == [
        '## crm (2 records)\n{"id": "c-1001", "name": "Ana Ruiz", "tier": "gold"}\n{"id": "c-1002", "name": "Ben Ode", "tier": "basic"}',
        '## mail (1 records)\n{"id": "m-77", "subject": "Refund handling"}',
    ]  # long fields are left out, and an app without records has no heading
    assert events[0] == {"event": "records_pick_start", "records": 3, "index_chars": len(index)}


def test_with_no_room_for_full_records_the_agent_gets_the_index_only_at_every_call():
    hooks, events = _hooks(request="Refund the March invoice of c-1002.", full_chars=0)
    first = hooks.before_llm_call(None)
    hooks.after_tool_call("crm_get", {"id": "c-1002"}, DATA["crm"][1])
    assert hooks.before_llm_call(None) == first  # sent again: the host keeps this text for one call
    assert "Full text" not in first and "Asked for a refund" not in first
    assert [e["shown_full"] for e in events if e["event"] == "records_pick"] == [0, 0]


def test_a_record_named_in_the_context_is_shown_in_full_before_the_ranked_ones():
    hooks, _ = _hooks(request="What does the manager decide?", full_chars=10_000)
    full = hooks.before_llm_call(None).split("your latest steps:\n")[1].split("\n")
    assert full[0].startswith('[mail] {"id": "m-77"')  # the only record with a word of the request
    hooks.after_tool_call("crm_find", {"query": "gold"}, "found c-1001")
    full = hooks.before_llm_call(None).split("your latest steps:\n")[1].split("\n")
    assert full[0].startswith('[crm] {"id": "c-1001"')  # its ID is in the latest tool result


def test_a_long_index_keeps_only_the_identifying_fields_and_a_failed_read_shows_nothing():
    hooks, _ = _hooks(full_chars=0, index_chars=120)
    index = hooks.before_llm_call(None).split("(short fields):\n")[1]
    assert len(index) <= 120 and "tier" not in index and '{"id": "c-1001", "name": "Ana Ruiz"}' in index

    def broken():
        raise RuntimeError("no data")

    events = []
    assert RecordsPickHooks(broken, audit=events.append).before_llm_call(None) is None
    assert events[0]["event"] == "records_pick_error"

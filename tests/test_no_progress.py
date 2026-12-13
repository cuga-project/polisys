"""Experimental no-progress note (experimental/guidance/no_progress.py): one note after the same tool fails or finds nothing
N times in a row, once per tool."""

from polisys.experimental.guidance.no_progress import NoProgressHooks
from polisys.hooks import AgentHooks

EMPTY = {"success": True, "results": []}  # a dict result: read as JSON
MISSING = '{"error": "Widget W-17 not found"}'
FOUND = {"success": True, "results": [{"id": "W-18", "name": "Blue widget"}]}


def _calls(hooks, tool, result, n):
    return [hooks.after_tool_call(tool, {"id": f"W-{i}"}, result) for i in range(n)]


def test_the_note_comes_after_n_failed_calls_of_one_tool_and_names_it():
    events = []
    hooks = NoProgressHooks(repeats=3, audit=events.append)
    out = _calls(hooks, "get_widget", MISSING, 3)
    assert out[:2] == [None, None]
    assert "`get_widget` failed or found nothing 3 times in a row" in out[2]
    assert events == [{"event": "no_progress", "tool": "get_widget", "repeats": 3}]


def test_a_dict_result_with_an_empty_list_counts_as_found_nothing():
    hooks = NoProgressHooks(repeats=2)
    assert _calls(hooks, "search_widgets", EMPTY, 2)[1] is not None


def test_dict_results_are_read_as_json_not_as_python_text():
    hooks = NoProgressHooks(repeats=2)  # str() of this dict is "{'success': False}", which the shapes do not match
    assert _calls(hooks, "get_widget", {"success": False}, 2)[1] is not None


def test_the_note_is_given_once_per_tool():
    hooks = NoProgressHooks(repeats=2)
    out = _calls(hooks, "get_widget", MISSING, 6)
    assert sum(o is not None for o in out) == 1
    assert _calls(hooks, "find_gadget", MISSING, 2)[1] is not None  # another tool gets its own note


def test_a_success_or_another_tool_in_between_restarts_the_count():
    hooks = NoProgressHooks(repeats=3)
    assert _calls(hooks, "get_widget", MISSING, 2) == [None, None]
    assert hooks.after_tool_call("get_widget", {}, FOUND) is None
    assert _calls(hooks, "get_widget", MISSING, 2) == [None, None]
    assert hooks.after_tool_call("list_gadgets", {}, MISSING) is None
    assert _calls(hooks, "get_widget", MISSING, 2) == [None, None]


def test_defaults_and_a_failing_audit_never_break_the_run():
    hooks = NoProgressHooks(audit=lambda e: 1 / 0)
    assert isinstance(hooks, AgentHooks) and hooks.repeats == 7
    out = _calls(hooks, "get_widget", MISSING, 7)
    assert out[:6] == [None] * 6 and out[6] is not None

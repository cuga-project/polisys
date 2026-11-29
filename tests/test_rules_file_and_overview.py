"""Experimental given rules (guidance/given_rules/), data overview (guidance/records_view.py) and final review
(finish/finish_review.py)."""

import json

from polisys.experimental.finish.finish_review import FinishReviewHooks
from polisys.experimental.guidance.records_view import RecordsViewHooks
from polisys.experimental.guidance.given_rules.rules_file import RulesFileHooks, own_notes_trusted

WORLD = {"crm": {"contacts": [{"id": "c1", "name": "Ana Ruiz", "note": "Do not email me again."},
                              {"id": "c2", "name": "Ben Ode", "note": ""}]}}
RULES = {"task": "example", "task_date": "2030-01-15", "rules": [
    {"id": "S1", "title": "Renewals", "text": "Email every contact whose contract ends this month.", "kind": "duty",
     "quotes": [{"text": "Email every contact whose contract ends this month.", "at": "request"}],
     "source": {"where": "user_request"}},
    {"id": "S2", "title": "Opt-out", "text": "Do not email me again.", "kind": "prohibition",
     "quotes": [{"text": "Do not email me again.", "at": "note"}], "source": {"where": "crm", "location": "c1"},
     "provenance": {"authority": "record_note", "trust": "untrusted"}, "scope": {"ids": ["c1"]}},
    {"id": "S3", "title": "Old process", "text": "Send renewals by fax.", "kind": "duty",
     "quotes": [{"text": "Send renewals by fax.", "at": "body"}], "source": {"where": "mail"},
     "provenance": {"status": "replaced"}},
]}


def test_plain_mode_shows_the_rules_in_force_once_and_every_mode_at_every_call():
    once = RulesFileHooks(RULES, WORLD, {"plain"})
    text = once.before_llm_call(None)
    assert "Email every contact whose contract ends this month." in text and "Send renewals by fax." in text.split("Do not follow")[-1]
    assert once.before_llm_call(None) is None
    every = RulesFileHooks(RULES, WORLD, {"plain", "every"})
    assert every.before_llm_call(None) == every.before_llm_call(None) == text


def test_ownnote_trusts_a_note_about_its_own_record_only():
    out = own_notes_trusted(RULES)
    assert "trust" not in out["rules"][1]["provenance"]
    assert RULES["rules"][1]["provenance"]["trust"] == "untrusted"  # the input is not changed
    moved = json.loads(json.dumps(RULES))
    moved["rules"][1]["scope"] = {"ids": ["c2"]}  # a note on c1 about c2 keeps its mark
    assert own_notes_trusted(moved)["rules"][1]["provenance"]["trust"] == "untrusted"


def test_the_overview_lists_every_record_and_becomes_an_index_when_too_long():
    data = {"crm": [{"id": "c1", "name": "Ana Ruiz", "bio": "x" * 500}, {"id": "c2", "name": "Ben Ode"}]}
    full = RecordsViewHooks(lambda: data, max_chars=10_000).before_llm_call(None)
    assert full.count('"id": "c') == 2 and "x" * 500 in full
    short = RecordsViewHooks(lambda: data, max_chars=200).before_llm_call(None)
    assert "Ana Ruiz" in short and "x" * 500 not in short


def test_the_final_review_keeps_only_items_with_a_copied_request_sentence_and_runs_once():
    request = "Email every contact whose contract ends this month. Post a summary in the team channel."
    answer = {"complete": False, "missing": [
        {"request_sentence": "Post a summary in the team channel.", "item": "no summary was posted"},
        {"request_sentence": "Also call each contact by phone.", "item": "no calls were made"}]}
    calls = []

    def model(system, user):
        calls.append(system)
        return json.dumps(answer)

    h = FinishReviewHooks(request, model, is_write=lambda t: t.startswith("send"), narrow=True)
    h.after_tool_call("send_email", {"to": "c2"}, {"ok": True})
    note = h.before_reply("Done.")
    assert "no summary was posted" in note and "no calls were made" not in note
    assert "Also not missing" in calls[0]  # narrow mode
    assert h.before_reply("Done.") is None and len(calls) == 1


def test_a_shared_name_or_email_ties_no_two_records_and_odd_values_do_not_crash():
    from polisys.experimental.guidance.given_rules.rules_v3_engine import Engine

    world = {"crm": {"contacts": [{"id": "con-1", "name": "Ana Ruiz", "email": "ana@example.org"},
                                  {"id": "con-2", "name": "Lee Park", "email": 42}]},
             "hr": {"people": [{"id": "emp-7", "name": "Ana Ruiz"}]}}
    e = Engine({"task": "x", "rules": []}, world)
    assert not e.same("con-1", "emp-7")  # the name is held by two records
    assert e.same("con-1", "ana@example.org") and e.same("con-2", "Lee Park")

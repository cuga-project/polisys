"""Experimental given rules (guidance/given_rules/), data overview (guidance/records_view.py) and final review
(finish/finish_review.py)."""

import json

from polisys.experimental.finish.finish_review import SYSTEM, FinishReviewHooks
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


def _review(answer, request="Email every contact whose contract ends this month. Post a summary in the team channel.",
            **options):
    seen, audit = [], []

    def model(system, user):
        seen.append((system, user))
        return json.dumps(answer)

    h = FinishReviewHooks(request, model, is_write=lambda t: t.startswith(("send", "post")), audit=audit.append, **options)
    return h, seen, audit


def test_with_no_option_the_final_review_sends_the_same_prompt_and_audit_as_before():
    h, seen, audit = _review({"complete": False, "missing": [
        {"request_sentence": "Post a summary in the team channel.", "item": "no summary was posted"}]})
    h.after_tool_call("list_contacts", {"month": "2030-01"}, {"contacts": [{"id": "c2", "marker": "READ-RESULT-7"}]})
    h.after_tool_call("send_email", {"to": "c2"}, {"ok": True, "marker": "W" * 400})
    note = h.before_reply("Done.")
    system, user = seen[0]
    assert system == SYSTEM
    assert "- read: list_contacts(" in user and "READ-RESULT-7" not in user  # a read shows its call only
    assert "W" * 100 in user and "W" * 200 not in user  # a write result is cut to 200 characters, its start included
    assert note.endswith("keep a skip you made for a stated reason. Then reply again.")
    assert set(audit[0]) == {"event", "listed", "kept", "items", "dropped_skips"}


def test_show_data_puts_read_and_write_results_in_the_log_and_cuts_old_reads_to_the_budget():
    h, seen, _ = _review({"complete": True}, show_data=True, data_chars=900)
    h.after_tool_call("list_contacts", {"page": 1}, {"contacts": [{"id": "c1", "note": "OLD-READ " + "x" * 800}]})
    h.after_tool_call("list_contacts", {"page": 2}, {"contacts": [{"id": "c2", "note": "NEW-READ"}]})
    h.after_tool_call("send_email", {"to": "c2"}, {"ok": True, "stored": "WRITE-RESULT " + "y" * 300})
    h.before_reply("Done.")
    system, user = seen[0]
    assert "Judge by these records" in system
    assert "NEW-READ" in user and "WRITE-RESULT " + "y" * 300 in user
    assert "OLD-READ" not in user and '{"page": 1}) -> (result not shown)' in user


def test_bind_quote_drops_an_item_whose_words_are_not_in_its_request_sentence():
    h, seen, audit = _review({"complete": False, "missing": [
        {"request_sentence": "Post a summary in the team channel.", "request_words": "summary in the team channel",
         "item": "no summary was posted"},
        {"request_sentence": "Email every contact whose contract ends this month.", "request_words": "phone call",
         "item": "no contact was called"},
        {"request_sentence": "Email every contact whose contract ends this month.", "item": "no words given"}]},
        bind_quote=True)
    note = h.before_reply("Done.")
    assert "request_words" in seen[0][0]
    assert "no summary was posted" in note and "no contact was called" not in note and "no words given" not in note
    assert audit[0]["kept"] == 1 and audit[0]["dropped_unbound"] == 2 and audit[0]["options"] == ["bind_quote"]


def test_minimal_fix_asks_for_the_smallest_change_in_the_follow_up():
    answer = {"complete": False, "missing": [
        {"request_sentence": "Post a summary in the team channel.", "item": "no summary was posted"}]}
    plain = _review(answer)[0].before_reply("Done.")
    small = _review(answer, minimal_fix=True)[0].before_reply("Done.")
    assert "smallest change" not in plain and "smallest change" in small and small.endswith("Then reply again.")


def test_check_values_shows_for_each_argument_a_write_passed_the_accepted_values_or_its_description():
    allowed = {"post_message": {"kind": ["summary", "alert"], "tone": "One of: formal, casual.", "channel": ["a", "b"]},
               "send_email": {"format": ["plain", "html"]}}
    h, seen, _ = _review({"complete": True}, check_values=True, allowed_values=lambda tool: allowed.get(tool, {}))
    h.after_tool_call("post_message", {"kind": "alert", "tone": "casual"}, {"ok": True})
    h.before_reply("Done.")
    system, user = seen[0]
    assert "other than the one the request states" in system
    assert "- post_message.kind: summary, alert" in user and "- post_message.tone: One of: formal, casual." in user
    assert "post_message.channel" not in user  # an argument no call passed
    assert "send_email.format" not in user  # a tool that was not called


def test_offered_steps_keeps_a_step_only_with_a_sentence_copied_from_the_reply():
    reply = "All emails are sent. I have not posted the summary yet, tell me if you want it."
    answer = {"complete": False, "missing": [
        {"request_sentence": None, "reply_sentence": "I have not posted the summary yet, tell me if you want it.",
         "item": "the summary is left to the user"},
        {"request_sentence": None, "reply_sentence": "I did not call the contacts by phone.", "item": "no calls"}]}
    assert _review(answer)[0].before_reply(reply) is None  # off: an item needs a request sentence
    h, seen, _ = _review(answer, offered_steps=True)
    note = h.before_reply(reply)
    assert "reply_sentence" in seen[0][0]
    assert "the summary is left to the user" in note and "no calls" not in note


def test_keep_skips_asks_for_the_record_and_drops_a_skipped_one_with_any_option_on():
    answer = {"complete": False, "missing": [
        {"request_sentence": "Email every contact whose contract ends this month.", "request_words": "Email every contact",
         "record": "c7", "item": "contact c7 got no email"},
        {"request_sentence": "Post a summary in the team channel.", "request_words": "summary", "record": None,
         "item": "no summary was posted"}]}
    old = ('"item": "what is not done or is wrong, in one sentence", "record": "the id of the record this item is about, '
           'copied exactly from the actions, or null"}')
    for options in ({}, {"bind_quote": True}, {"offered_steps": True},
                    {"show_data": True, "bind_quote": True, "minimal_fix": True, "check_values": True,
                     "offered_steps": True}):
        h, seen, audit = _review(answer, keep_skips=True, **options)
        h.after_tool_call("record_decisions", {"rows": [{"record": "c7", "action": "skip", "reason": "opted out"}]}, {})
        note = h.before_reply("Done.")
        system, user = seen[0]
        assert '"record": "the id of the record' in system and "- c7: opted out" in user, options
        assert "no summary was posted" in note and "c7" not in note and audit[0]["dropped_skips"] == ["c7"], options
        if not options:  # alone, the prompt is the one keep_skips sent before the options existed
            assert system == SYSTEM.replace('"item": "what is not done or is wrong, in one sentence"}', old)


def test_check_values_without_minimal_fix_lets_the_follow_up_correct_a_value():
    answer = {"complete": False, "missing": [
        {"request_sentence": "Post a summary in the team channel.", "item": "the message was posted as an alert"}]}
    note = _review(answer, check_values=True)[0].before_reply("Done.")
    assert "An item about a wrong value is the exception" in note and note.endswith("Then reply again.")
    both = _review(answer, check_values=True, minimal_fix=True)[0].before_reply("Done.")
    assert "is the exception" not in both and "smallest change" in both


def test_check_values_takes_a_host_answer_that_is_not_a_mapping_as_no_values():
    for bad in (["summary", "alert"], "summary", 7):
        h, seen, audit = _review({"complete": True}, check_values=True, allowed_values=lambda tool, bad=bad: bad)
        h.after_tool_call("post_message", {"kind": "alert"}, {"ok": True})
        assert h.before_reply("Done.") is None
        assert len(seen) == 1 and "Arguments of the writes" not in seen[0][1]  # the review still ran
        assert audit[0]["event"] == "finish_review"


def test_a_shared_name_or_email_ties_no_two_records_and_odd_values_do_not_crash():
    from polisys.experimental.guidance.given_rules.rules_v3_engine import Engine

    world = {"crm": {"contacts": [{"id": "con-1", "name": "Ana Ruiz", "email": "ana@example.org"},
                                  {"id": "con-2", "name": "Lee Park", "email": 42}]},
             "hr": {"people": [{"id": "emp-7", "name": "Ana Ruiz"}]}}
    e = Engine({"task": "x", "rules": []}, world)
    assert not e.same("con-1", "emp-7")  # the name is held by two records
    assert e.same("con-1", "ana@example.org") and e.same("con-2", "Lee Park")


def _scripted(answers, **options):
    """A final review whose model gives ``answers`` in turn (an exception instance is raised)."""
    calls, audit = [], []

    def model(system, user):
        calls.append(user)
        a = answers[len(calls) - 1]
        if isinstance(a, Exception):
            raise a
        return a

    request = "Email every contact whose contract ends this month. Post a summary in the team channel."
    h = FinishReviewHooks(request, model, is_write=lambda t: t.startswith("send"), audit=audit.append, **options)
    return h, calls, audit


MISSING = json.dumps({"complete": False, "missing": [
    {"request_sentence": "Post a summary in the team channel.", "item": "no summary was posted"}]})


def test_an_empty_or_failed_review_answer_gets_one_retry():
    for first in ("", "The answer was cut off {", TimeoutError("slow")):
        h, calls, audit = _scripted([first, MISSING])
        note = h.before_reply("Done.")
        assert len(calls) == 2 and calls[0] == calls[1]
        assert "no summary was posted" in note
        assert audit[0]["event"] in ("finish_review_empty", "finish_review_error") and audit[0]["attempt"] == 0


def test_two_empty_review_answers_give_no_follow_up_and_no_third_call():
    h, calls, audit = _scripted(["", "{}", MISSING])
    assert h.before_reply("Done.") is None and len(calls) == 2
    assert [e["event"] for e in audit] == ["finish_review_empty", "finish_review_empty"]


def test_a_valid_first_review_answer_is_not_retried():
    h, calls, audit = _scripted([json.dumps({"complete": True}), MISSING])
    assert h.before_reply("Done.") is None and len(calls) == 1
    assert audit == [{"event": "finish_review", "listed": 0, "kept": 0}]


def test_policy_quotes_keeps_an_item_quoted_from_the_company_policy_only_when_on():
    policy = "Log every renewal email in the contract tracker on the same day."
    answer = json.dumps({"complete": False, "missing": [
        {"request_sentence": "Log every renewal email in the contract tracker", "item": "the emails were not logged"}]})
    h, _, audit = _scripted([answer], policy_fn=lambda: policy)
    assert h.before_reply("Done.") is None  # off: the quote is not in the request
    assert "options" not in audit[-1]
    h, _, audit = _scripted([answer], policy_fn=lambda: policy, policy_quotes=True)
    assert "the emails were not logged" in h.before_reply("Done.")
    assert audit[-1]["options"] == ["policy_quotes"]

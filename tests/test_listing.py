"""sources.listing: every listed record is sorted by the model; rule records and tables reach extraction."""

import json
import re
import threading

import pytest

from polisys.runtime.context import RuntimeWiringError
from polisys.runtime.profile import PolicyConfigError
from polisys.sources import listing as L
from polisys.sources.intake.online_intake import OnlinePolicyIntake

from .test_runtime_assembly import CTX, build, config

NOTE = {"id": "m1", "subject": "Refund handling", "body": "Refunds over 300 need a manager's approval."}
CHAT = {"id": "m2", "subject": "Lunch", "body": "Pizza on Friday."}
TABLE = {
    "id": "s1/w1",
    "worksheet": "Vendors",
    "rows": [{"id": "r1", "Vendor": "Acme", "Note": ""}, {"id": "r2", "Vendor": "Birch", "Note": "on hold"}],
}


class Model:
    """Sorting calls get the labels; extraction calls return one trusted statement per call and record the records."""

    def __init__(self, labels):
        self.labels, self.extracted = labels, []

    def __call__(self, system, user):
        if "sort business records" in system:
            out = []
            for m in re.finditer(r"^\[(\d+)\] (.*)$", user, re.M):
                out.append(
                    {
                        "n": int(m.group(1)),
                        "label": next((v for k, v in self.labels.items() if k in m.group(2)), "data"),
                    }
                )
            return json.dumps({"labels": out})
        self.extracted.append(user)
        return json.dumps({"policies": [{"record": 1, "title": "t", "trust": "trusted", "statements": ["S"]}]})


def _hooks(model, by_source):
    hooks = OnlinePolicyIntake(model, verify_writes=False, check_reply=False, listing=lambda: by_source)
    hooks.on_user_message("process the refunds", None)
    hooks._drain(10)
    return hooks


def test_rule_record_and_table_reach_extraction_data_does_not():
    model = Model({"Refund handling": "rule", "Lunch": "data"})
    hooks = _hooks(model, {"gmail": [NOTE, CHAT], "sheets": [TABLE]})
    sent = "\n".join(model.extracted)
    assert "Refunds over 300" in sent and "on hold" in sent  # the table goes although the model said data
    assert "Pizza on Friday" not in sent
    listing = [r for r in hooks.records if r.get("outcome") == "listing"][0]
    assert listing["records"] == 3 and listing["kept"] == 2 and listing["tables"] == 1


def test_a_record_without_a_label_is_kept():
    class Broken(Model):
        def __call__(self, system, user):
            if "sort business records" in system:
                return "not json"
            return super().__call__(system, user)

    model = Broken({})
    _hooks(model, {"gmail": [CHAT]})
    assert any("Pizza on Friday" in u for u in model.extracted)


def test_records_the_listing_read_skip_the_online_intake():
    model = Model({"Refund handling": "rule"})
    hooks = _hooks(model, {"gmail": [NOTE]})
    n = len(model.extracted)
    hooks.after_tool_call("gmail_find_email", {"query": "refund"}, {"messages": [dict(NOTE, extra="x")]})
    hooks._drain(5)
    assert len(model.extracted) == n  # same ID: already read
    hooks.after_tool_call("gmail_find_email", {"query": "x"}, {"messages": [{"id": "m9", "body": "New policy: x."}]})
    hooks._drain(5)
    assert len(model.extracted) == n + 1  # a new record still goes


def test_long_table_is_split_into_parts_of_whole_rows():
    rows = [{"id": f"r{i}", "text": "x" * 500} for i in range(30)]
    parts = L.split_table({"id": "t", "worksheet": "W", "rows": rows}, limit=6000)
    assert len(parts) > 1 and all(p["worksheet"] == "W" for p in parts)
    assert [r["id"] for p in parts for r in p["rows"]] == [r["id"] for r in rows]


def test_records_sort_oldest_first_within_a_source():
    new = {"id": "b", "date": "2026-02-01T09:00:00Z", "body": "rule v2"}
    old = {"id": "a", "date": "2026-01-05T09:00:00Z", "body": "rule v1"}
    assert [r["id"] for _, r in L.flatten({"gmail": [new, old]})] == ["a", "b"]


def test_a_part_of_a_listed_record_without_an_id_is_known():
    listed = L.Listed(L.flatten({"sheets": [{"id": "t", "rows": [{"id": "r1", "cells": {"Note": "hold, policy"}}]}]}))
    assert L.unlisted([{"Note": "hold, policy"}, {"Note": "other"}], listed) == [{"Note": "other"}]


CORR = {"id": "s9", "text": "Correction: the East amount should be $35,000, not $38,000."}


def test_listing_data_keeps_corrections_for_the_brief_and_not_for_extraction():
    model = Model({"Refund handling": "rule", "Correction": "correction", "Lunch": "data"})
    hooks = OnlinePolicyIntake(
        model,
        verify_writes=False,
        check_reply=False,
        listing=lambda: {"gmail": [NOTE, CHAT], "slack": [CORR]},
        listing_data=True,
    )
    hooks.on_user_message("process the refunds", None)
    hooks._drain(10)
    assert not any("35,000" in u for u in model.extracted)
    brief = hooks.before_llm_call(None).message
    assert "[correction] (slack)" in brief and "35,000" in brief
    off = Model({"Refund handling": "rule", "Correction": "correction"})
    _hooks(off, {"slack": [CORR]})
    assert any("35,000" in u for u in off.extracted)  # without the flag a correction is not sorted out as data


# -- sources.listing_wait ------------------------------------------------------------------------------------------------


class Gated(Model):
    """A model that answers only after ``gate`` is set (a slow listing)."""

    def __init__(self, labels, gate):
        super().__init__(labels)
        self.gate = gate

    def __call__(self, system, user):
        self.gate.wait(10)
        return super().__call__(system, user)


def test_listing_wait_gives_the_first_model_call_the_rules_of_the_listing():
    hooks = OnlinePolicyIntake(
        Model({"Refund handling": "rule"}),
        verify_writes=False,
        check_reply=False,
        listing=lambda: {"gmail": [NOTE, CHAT]},
        listing_wait=10,
    )
    hooks.on_user_message("process the refunds", None)  # no _drain here: the request itself waited
    assert hooks.pending == []
    waited = [r for r in hooks.records if r.get("outcome") == "listing_wait"]
    assert len(waited) == 1 and waited[0]["still_pending"] == 0
    assert hooks.found_policy_text() == "Company policies found in the data:\n1. [t] S"
    assert "1. [t] S" in hooks.before_llm_call(None).message


def test_listing_wait_ends_at_its_limit_and_without_it_the_listing_runs_in_the_background():
    for wait_s in (0.05, 0):
        gate = threading.Event()
        hooks = OnlinePolicyIntake(
            Gated({"Refund handling": "rule"}, gate),
            verify_writes=False,
            check_reply=False,
            listing=lambda: {"gmail": [NOTE]},
            listing_wait=wait_s,
        )
        hooks.on_user_message("process the refunds", None)
        waited = [r for r in hooks.records if r.get("outcome") == "listing_wait"]
        assert [r["still_pending"] for r in waited] == ([1] if wait_s else [])  # the wait is recorded with what is left
        assert len(hooks.pending) == 1 and hooks.found_policy_text() == ""
        gate.set()
        hooks._drain(10)
        assert hooks.found_policy_text().endswith("\n1. [t] S")  # the rules still arrive, at a later model call


def test_listing_wait_is_a_profile_key_that_needs_the_listing():
    intake = lambda sources: next(  # noqa: E731
        h for h in build(config({"compile": "m/i"}, sources=sources), None, CTX)[0].hooks
        if type(h).__name__ == "OnlinePolicyIntake"
    )
    assert intake({"data": True}).listing_wait == 0
    with pytest.raises(RuntimeWiringError, match="nothing reads it"):
        intake({"data": True, "listing_wait": 30})
    with pytest.raises(PolicyConfigError, match="0 or more"):
        config(sources={"data": True, "listing": True, "listing_wait": -1})


def test_found_policy_text_lists_record_notes_only_with_listing_authority():
    note = {"trust": "note", "title": "Example row", "statements": ["Hold this record until the audit ends."]}
    for flag in (True, False):
        hooks = OnlinePolicyIntake(Model({}), verify_writes=False, check_reply=False, listing_authority=flag)
        hooks.policies.append(dict(note))
        text = hooks.found_policy_text()
        assert ("Notes on single records" in text) is flag
        assert ("- [Example row] Hold this record until the audit ends." in text) is flag

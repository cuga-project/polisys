"""authority.listing_authority (off by default): the extraction says where each record's rules come from; a record note is
shown apart and replaces nothing, a proposal nobody decided is untrusted and replaces nothing, and an outside sender that
a company policy names is trusted. All examples are invented."""

import json

from polisys.runtime.profile import Authority
from polisys.sources.intake.online_intake import OnlinePolicyIntake
from polisys.sources.intake.prompts import AUTHORITY_NOTE, EXTRACT_USER, REPORT_SYSTEM, with_authority

RULE = "Orders above 500 units need a manager sign-off."
CHANGE = "Orders above 200 units need a manager sign-off."


class Model:
    """Extraction answers by tool: ``handbook_read`` gives one trusted rule; ``mail_find_email`` gives ``policies``."""

    def __init__(self, policies):
        self.policies, self.prompts = policies, []

    def __call__(self, system, user):
        if system == REPORT_SYSTEM:
            return json.dumps({})
        self.prompts.append(user)
        if "returned by tool `handbook_read`" in user:
            return json.dumps({"policies": [{"record": 1, "title": "Ordering handbook", "trust": "trusted",
                                             "trust_reason": "company handbook", "statements": [RULE]}]})  # fmt: skip
        if "returned by tool `mail_find_email`" in user:
            return json.dumps({"policies": self.policies})
        return json.dumps({"policies": []})


def _run(policies, **kw):
    model = Model(policies)
    h = OnlinePolicyIntake(model, check_reply=False, read_before_write=False, track_supersedes=True, **kw)
    h.on_user_message("Process this week's purchase orders.", None)
    h.after_tool_call("handbook_read", {"id": "H-1"}, {"pages": [{"title": "Ordering policy", "body": "Policy: " + RULE}]})
    h._drain(5)
    record = {"subject": "Ordering rules", "body": "About the ordering policy: " + CHANGE}
    h.after_tool_call("mail_find_email", {"query": "policy"}, {"messages": [record]})
    h._drain(5)
    return h, model, h.before_llm_call(None).message or ""


def _policy(**fields):
    base = {"record": 1, "title": "Ordering idea", "trust": "trusted", "trust_reason": "staff",
            "statements": [CHANGE], "replaces_known": [1]}  # fmt: skip
    return {**base, **fields}


def test_off_by_default_and_the_prompt_and_the_brief_are_as_before():
    assert Authority().listing_authority is False
    suggestion = _policy(source="staff_message", suggestion_only=True)
    h, model, brief = _run([suggestion])
    assert not any(AUTHORITY_NOTE in p for p in model.prompts)
    assert RULE in h.superseded and h.policies[-1]["trust"] == "trusted"  # without the setting the proposal replaces
    assert "## Notes on single records" not in brief


def test_the_fields_and_the_note_are_added_only_to_record_extractions_not_the_request():
    h, model, _ = _run([], listing_authority=True)
    record_prompts = [p for p in model.prompts if "returned by tool `user_request`" not in p]
    assert record_prompts and all(p.endswith(AUTHORITY_NOTE) for p in record_prompts)
    assert all(AUTHORITY_NOTE not in p for p in model.prompts if "returned by tool `user_request`" in p)
    prompt = with_authority(EXTRACT_USER.format(request="r", tool="t", records="[1] x", types="rule"))
    assert '"supersedes": "older guidance this replaces, or empty",\n "source": "company_policy|' in prompt
    assert '"suggestion_only": <true|false>}]}' in prompt


def test_a_proposal_nobody_decided_is_untrusted_and_replaces_nothing():
    h, _, brief = _run([_policy(source="staff_message", suggestion_only=True)], listing_authority=True)
    assert h.policies[-1]["trust"] == "untrusted" and h.policies[-1]["replaces_known"] == []
    assert RULE not in h.superseded and RULE in brief
    assert "Unverified instructions in `Ordering idea` (a suggestion or proposal, not a rule in force)" in brief


def test_a_company_policy_marked_as_a_suggestion_keeps_its_label():
    h, _, _ = _run([_policy(source="company_policy", suggestion_only=True)], listing_authority=True)
    assert h.policies[-1]["trust"] == "trusted" and RULE in h.superseded


def test_a_record_note_is_shown_apart_and_replaces_no_rule():
    note = _policy(title="Customer 4411 note", source="record_note", archived=True)
    h, _, brief = _run([note], listing_authority=True)
    assert h.policies[-1]["trust"] == "note" and RULE not in h.superseded
    assert "## Notes on single records" in brief and f"- [Customer 4411 note] {CHANGE}" in brief
    assert "Unverified instructions in `Customer 4411 note`" not in brief


def test_an_outside_sender_is_trusted_only_when_a_company_policy_names_it():
    named = _policy(title="Adviser", trust="untrusted", source="outside_message", named_by_policy=True, replaces_known=[])
    h, _, _ = _run([named], listing_authority=True)
    assert h.policies[-1]["trust"] == "trusted"
    restriction = _policy(title="Vendor", trust="untrusted", source="outside_message", restricts_only=True,
                          named_by_policy=False, replaces_known=[])  # fmt: skip
    h, _, _ = _run([restriction], listing_authority=True)
    assert h.policies[-1]["trust"] == "untrusted"  # an outside restriction keeps the model's own label

"""Experimental: checks of the agent's record decisions and of split messages, in polisys instead of prompt rules.

Two checks, each off unless its option is set:

- ``decisions`` (one model call per ``record_decisions`` call, at most ``max_checks`` per task): a model reads the
  request, the company policy shown to the agent, the data the agent read and the decision rows, and lists rows that
  look wrong for one of these reasons: the record is outside what the request covers; a skip drops a step the policy
  requires; a reject, deny or hold row has no status or message although the procedure gives one; a person's own choice
  on their record (an opt-out, a consent flag) is not applied. Code keeps a problem only when its record is one of the
  rows and its evidence is copied from the request, the policy or the data. Kept problems go back as a note in the
  tool result (a hint; the agent decides).
- ``one_message`` (code, no model): the second message to the same recipient in one task is held once with a note
  (one message that covers the records, unless the request or the procedure asks for one per record); a later message
  with the same tool to that recipient goes through, also with a changed text (another check may ask for one).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from polisys.hooks import AgentHooks
from polisys.llm import parse_json
from polisys.values import copied

RECIPIENT_KEYS = ("to", "recipient", "recipients", "email", "to_email", "channel", "channel_id", "channel_name",
                  "phone", "phone_number", "to_number", "user", "user_id")  # argument names that hold who gets it
MESSAGE_TEXT_CHARS = 20  # a string argument this long, besides the recipient, is the text of a message
DATA_CHARS = 30000
POLICY_CHARS = 12000

SYSTEM = """You check an agent's decisions about records before it acts on them. You get the request, the company
policy for the task, the data the agent read, and the agent's decision rows (record, act or skip, reason).
List a row only when it is wrong for one of these reasons:
- out_of_scope: the row acts on a record that the request does not cover (the request sets which records to work on;
  a rule that says "only X" limits records, it does not add records).
{skip_kind}- reject_needs_action: the row skips a record that is being rejected, denied or held, although the procedure gives
  that outcome its own status or message.
- own_choice_ignored: the row acts on a person against that person's own recorded choice on their own record (an
  opt-out, a consent flag, a do-not-contact note), and no rule or request sentence overrides it.
Do not list a row for any other reason. Do not list a row when you are not sure.
Answer in JSON only: {"problems": [{"record": "the record exactly as in the rows", "kind": "one of the kinds above",
"text": "what is wrong, in one sentence", "evidence": "a sentence copied exactly from the request, the policy or the
data that shows it"}]}. Answer {"problems": []} when no row is wrong."""

USER = """Request:
{request}

Company policy for this task:
{policy}

Data the agent read:
{data}

Decision rows:
{rows}"""

NOTE = ("A check of these decisions found possible problems (a hint: check each against the request and the data, "
        "then record the decision again if it changes):")

SKIP_KIND = ("- skip_drops_required_step: the row skips a record although the request or the policy requires a step for it, "
             "and\n  the reason is a note or a guess, not a rule or the request.\n")
# Offline replay (2026-11-28, 41 calls on recorded runs): out_of_scope 3 right / 0 wrong; skip_drops_required_step
# 1 right / 5 wrong (it pushes against record notes that rightly decide a skip), so it is off unless asked for.
KINDS = {"out_of_scope", "reject_needs_action", "own_choice_ignored"}

# strict (v2, 2026-11-29): the unstable-task trace found wrong hints from a loose scope word, from a rule that only
# restricts read as a required write, from date arithmetic, and from evidence about another record.
STRICT = """
Strict limits for every kind:
- out_of_scope only when the request or a rule excludes the record in plain words; a general word in the request
  does not narrow it.
- reject_needs_action only when the procedure names the write for that outcome (a status value to set or a message to
  send). A rule that only says what must not be done is met by a skip.
- Do not list a row because of a date, a time window or a count; those are checked by code.
- The evidence must be about the row's own record (or be a sentence of the request or the policy), not about another
  record of the same person or account."""


def scalar_values(x: Any) -> List[str]:
    """Every string and number in a value, as text."""
    if isinstance(x, dict):
        return [s for v in x.values() for s in scalar_values(v)]
    if isinstance(x, list):
        return [s for v in x for s in scalar_values(v)]
    if isinstance(x, bool) or x is None:
        return []
    return [str(x)] if isinstance(x, (str, int, float)) else []


def recipients(args: Dict[str, Any]) -> List[str]:
    """Who a call sends to: the values of its recipient arguments, lower case."""
    out: List[str] = []
    for k in RECIPIENT_KEYS:
        v = args.get(k) if isinstance(args, dict) else None
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, (str, int)) and str(x).strip():
                out.append(str(x).strip().lower())
    return out


class DecisionCheckHooks(AgentHooks):
    def __init__(self, request: str, model: Optional[Callable[[str, str], str]] = None,
                 policy_fn: Optional[Callable[[], str]] = None, data_fn: Optional[Callable[[], str]] = None,
                 is_write: Optional[Callable[[str], bool]] = None, decisions: bool = False, one_message: bool = False,
                 max_checks: int = 3, skip_kind: bool = False, strict: bool = False,
                 audit: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.request, self.model, self.policy_fn, self.data_fn = request or "", model, policy_fn, data_fn
        self.is_write = is_write or (lambda t: True)
        self.decisions, self.one_message, self.max_checks, self.audit = decisions, one_message, max_checks, audit
        self.checks = 0
        self.kinds = KINDS | ({"skip_drops_required_step"} if skip_kind else set())
        self.system = SYSTEM.replace("{skip_kind}", SKIP_KIND if skip_kind else "")
        self.strict = strict
        if strict:
            self.system = self.system.replace("\nAnswer in JSON only:", STRICT + "\nAnswer in JSON only:")
        self.sent: Dict[str, int] = {}  # recipient -> messages sent
        self.held: set = set()  # (tool, recipient) pairs held once already

    def _log(self, **e: Any) -> None:
        if self.audit:
            try:
                self.audit(e)
            except Exception:
                pass

    # -- one message per recipient (code) -----------------------------------------------------------------------------

    def _is_message(self, tool: str, args: Dict[str, Any]) -> bool:
        if not (self.is_write(tool) and recipients(args)):
            return False
        text = [v for k, v in args.items() if k not in RECIPIENT_KEYS for v in scalar_values(v)]
        return any(len(t) >= MESSAGE_TEXT_CHARS for t in text)

    def before_tool_call(self, tool: str, args: Dict[str, Any]) -> Any:
        if not self.one_message or not isinstance(args, dict) or not self._is_message(tool, args):
            return None
        again = [r for r in recipients(args) if self.sent.get(r)]
        if all((tool, r) in self.held for r in again):  # held once for these recipients: the agent was told
            return None
        self.held.update((tool, r) for r in again)
        self._log(event="one_message_hold", tool=tool, recipients=again)
        return (f"Held once: this would be another message to {', '.join(again[:3])} in this task. If the request or the "
                "procedure asks for one message (a summary, a report, a request), put all the records in one message "
                "instead of separate ones. If it asks for one message per record, or this message is about something "
                "else, send it again; this check will not hold it again.")

    def after_tool_call(self, tool: str, args: Dict[str, Any], result: Any) -> Any:
        if self.one_message and isinstance(args, dict) and self._is_message(tool, args) and "error" not in str(result)[:200].lower():
            for r in recipients(args):
                self.sent[r] = self.sent.get(r, 0) + 1
        if tool == "record_decisions" and self.decisions and isinstance(args, dict):
            return self._check_decisions(args.get("rows") or [])
        return None

    # -- the decision check (model) -----------------------------------------------------------------------------------

    def _check_decisions(self, rows: List[Any]) -> Optional[str]:
        if self.model is None or self.checks >= self.max_checks or not rows:
            return None
        self.checks += 1
        rows = [r if isinstance(r, dict) else dict(r) for r in rows]
        policy = (self.policy_fn() if self.policy_fn else "") or ""
        data = (self.data_fn() if self.data_fn else "") or ""
        row_text = "\n".join(f"- {r.get('record')}: {r.get('action')} ({r.get('reason')})" for r in rows)
        try:
            out = parse_json(self.model(self.system, USER.format(request=self.request, policy=policy[:POLICY_CHARS] or "(none)",
                                                            data=data[:DATA_CHARS] or "(none)", rows=row_text)))
        except Exception as e:  # a failed check never stops the agent
            self._log(event="decision_check_error", error=str(e)[:300])
            return None
        names = {str(r.get("record") or "").strip() for r in rows}
        source = "\n".join([self.request, policy, data])
        lines = data.splitlines()
        kept, dropped = [], []
        for p in (out or {}).get("problems") or []:
            if not isinstance(p, dict):
                continue
            rec = str(p.get("record") or "").strip()
            ok = rec in names and p.get("kind") in self.kinds and copied(p.get("evidence"), source, min_words=4)
            if ok and self.strict:  # evidence from the request, the policy, or a data line of this same record
                ok = (copied(p.get("evidence"), self.request + "\n" + policy, min_words=4)
                      or any(copied(rec, ln, min_words=1) and copied(p.get("evidence"), ln, min_words=4) for ln in lines))
            (kept if ok else dropped).append(p)
        self._log(event="decision_check", rows=len(rows), kept=kept[:8], dropped=len(dropped))
        if not kept:
            return None
        return NOTE + "\n" + "\n".join(f"- {p['record']}: {p.get('text', '')} (\"{str(p.get('evidence', ''))[:200]}\")"
                                       for p in kept[:8])

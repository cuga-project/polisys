"""Experimental: one review when the agent first wants to finish (``before_reply``), as a data-first agent does.
A model compares the request with the writes the agent made and its reply. It must copy, for each missing item, the
request sentence that asks for it; code keeps only items whose quote (4+ words) is in the request. Skips with a stated
reason and writes that succeeded are not missing, and it never asks to undo or redo. Kept items go back to the agent
as one follow-up turn; the agent is told not to repeat or undo a write that succeeded. Once per run.
With ``keep_skips``: the records the agent marked ``skip`` in record_decisions (latest row per record) are listed for the
model, each item must name the record it is about, and code drops an item whose record id is a skipped record (exact
match), so the review cannot undo a skip the agent made for a stated reason.
An answer with neither ``complete`` nor ``missing`` (empty, cut off, not JSON) or a failed model call gets one retry; after
a second such answer the review gives no follow-up.

Six options, each off by default (with all off, the prompts and the filter are unchanged):

| Option | What it changes |
|---|---|
| ``show_data`` | the log holds the full arguments and result of each write and the result of each read (cut to a budget), so the model checks against the data and not against names alone |
| ``bind_quote`` | each item also copies the words of its request sentence that name the thing the item is about; code drops an item whose words are not in its sentence |
| ``minimal_fix`` | the follow-up asks for the smallest change, with no new record and no further message unless the request asks |
| ``check_values`` | the model also lists a write whose value differs from the value the request states in its own words; with ``allowed_values`` it sees, for each argument a write of the run passed, the values the tool accepts (a list) or the argument's description (a text) |
| ``offered_steps`` | the model also lists a step the final reply itself leaves undone or offers to the user (for runs where the agent must not ask the user); code keeps it only with a copied reply sentence of 4+ words |
| ``policy_quotes`` | code also keeps an item whose copied sentence (4+ words) is in the company policy given by ``policy_fn`` (the prompt is unchanged) |"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from polisys.hooks import AgentHooks
from polisys.llm import parse_json

SYSTEM = """You check finished work. Compare the request with the actions that were taken.
Answer in JSON only: {"complete": true or false, "missing": [{"request_sentence": "the sentence of the request that asks
for it, copied exactly", "item": "what is not done or is wrong, in one sentence"}]}.
List an item only when you can copy the request sentence that asks for it and no action in the log does it. These are not
missing: a record that was skipped with a stated reason; an action that the log shows succeeded (do not ask to send,
create or post it again); anything the request does not ask for; anything the company policy below forbids, overrules,
or puts under someone's approval (that is a correct skip). Never ask to delete, undo or redo an action that succeeded."""

NARROW = ("\nAlso not missing: a record left out because of a field in its own data (an opt-out, a consent flag, a status "
          "or a note on that record) unless the request names that record; a write that the request or a policy rule "
          "says the record must not get (a record a rule leaves out of a sheet must not be added to it).")

SHOW_DATA = ("\nThe log shows what each read returned and what each write stored. Judge by these records. When a name in the "
             "request was looked up and the log shows the record that was found and used for it, that record is the one "
             "meant; a difference in wording between the request and the record's stored name is not an item.")

BIND_QUOTE_FIELD = (', "request_words": "the words of that sentence that name the thing this item is about (the action, the '
                    'field or the value), copied exactly"')
BIND_QUOTE = ("\nThe request sentence of an item must itself ask for the thing the item is about. A sentence about something "
              "else does not count, and then the item is not listed.")

CHECK_VALUES = ("\nAlso list a write that was made with a value other than the one the request states in its own words (a "
                "type, a status, a category, a name or a text), when the tool accepts the value the request states. Copy "
                "the request sentence and name the argument, the value used and the value the request states. A value "
                "the request does not state is never an item, and an argument the request does not mention is not checked. "
                "When the request names the action with a word that is itself one of the values a tool accepts (the request "
                "says to inspect a machine and the tool accepts 'inspection'), that value is the one the request states.")

OFFERED_STEPS = ("\nThe agent works alone and must not ask the user. So also list a step that the final reply itself says is "
                 "not done yet, offers to do, or leaves to the user. For such an item give \"reply_sentence\": the sentence "
                 "of the final reply that says so, copied exactly, and set \"request_sentence\" to null. A step the reply "
                 "says is blocked, forbidden by the policy, or impossible with the data is not such an item.")
OFFERED_STEPS_FIELD = ', "reply_sentence": "for a step the final reply leaves undone: that sentence of the reply, copied exactly, else null"'

RECORD_FIELD = ', "record": "the id of the record this item is about, copied exactly from the actions, or null"'

# with check_values and without minimal_fix: the follow-up's "do not repeat" must not stop the correction of a value
FIX_VALUE = (" An item about a wrong value is the exception: correct that value in the record that holds it, and create "
             "no second record for it.")

MINIMAL_FIX = (" Fix each item with the smallest change: correct the record or the value that is wrong. Create no new record "
               "and send no further message unless the request asks for it and it is not done.")

FOLLOWUP = ("A check of your work says these may be missing:\n- {items}\nCheck each against the request and the data. Do "
            "it only if the request asks for it and it is not done yet. Do not repeat or undo an action that succeeded, "
            "and keep a skip you made for a stated reason. Then reply again.")


def _norm(t: str) -> str:
    return " ".join(str(t).lower().split())


def _text(v: Any) -> str:
    """A tool result as text: JSON for data, so that field names stay next to their values."""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, default=str, ensure_ascii=False)
    except Exception:
        return str(v)


def _words_in(words: Any, sentence: str) -> bool:
    """Whether ``words`` (as copied by the model) are whole words of the normalized ``sentence``, in order and adjacent."""
    strip = " .,;:!?\"'()"
    w = [x for x in (t.strip(strip) for t in _norm(words or "").split()) if x]
    s = [x for x in (t.strip(strip) for t in sentence.split()) if x]
    return bool(w) and any(s[i:i + len(w)] == w for i in range(len(s) - len(w) + 1))


class FinishReviewHooks(AgentHooks):
    def __init__(self, request: str, model: Callable[[str, str], str], is_write: Callable[[str], bool],
                 audit: Optional[Callable[[Dict[str, Any]], None]] = None, policy_fn: Optional[Callable[[], str]] = None,
                 keep_skips: bool = False, narrow: bool = False, show_data: bool = False, bind_quote: bool = False,
                 minimal_fix: bool = False, check_values: bool = False, offered_steps: bool = False,
                 allowed_values: Optional[Callable[[str], Dict[str, Any]]] = None, data_chars: int = 60000,
                 policy_quotes: bool = False):
        self.request, self.model, self.is_write, self.audit = request or "", model, is_write, audit
        self.policy_fn = policy_fn  # the company policy shown to the agent (rules in force, rules not to follow)
        self.actions: List[str] = []
        self.keep_skips = keep_skips
        self.narrow = narrow  # also: a skip based on the record's own data stands; never ask for a write a rule forbids
        self.decisions: Dict[str, Dict[str, str]] = {}  # record id -> latest {action, reason} from record_decisions
        self.show_data = show_data  # full write arguments and results, and read results, in the log
        self.bind_quote = bind_quote  # an item names the words of its request sentence that it is about
        self.minimal_fix = minimal_fix  # the follow-up asks for the smallest change
        self.check_values = check_values  # also: a write whose value differs from the one the request states
        self.offered_steps = offered_steps  # also: a step the final reply leaves undone or offers to the user
        self.policy_quotes = policy_quotes  # also keep an item whose quote is a sentence of the listed company policy
        # for check_values: tool name -> {argument: the list of values the tool accepts, or the argument's description}
        self.allowed_values = allowed_values
        # budget of the log under show_data: the oldest read results are cut first. Not a hard limit: writes are never
        # cut (each is at most about 5,000 characters, and the log holds the last 80 actions)
        self.data_chars = data_chars
        self.args_used: Dict[str, List[str]] = {}  # write tool -> the arguments its calls passed, in first-use order
        self.done = False

    def _log(self, **e: Any) -> None:
        if self.audit:
            try:
                self.audit(e)
            except Exception:
                pass

    def after_tool_call(self, tool: str, args: Dict[str, Any], result: Any) -> Any:
        if tool == "record_decisions" and isinstance(args, dict):
            for row in args.get("rows") or []:
                if isinstance(row, dict) and str(row.get("record") or "").strip():
                    self.decisions[str(row["record"]).strip()] = {"action": str(row.get("action") or ""),
                                                                  "reason": str(row.get("reason") or "")[:200]}
        if self.is_write(tool):
            used = self.args_used.setdefault(tool, [])
            used.extend(a for a in (args if isinstance(args, dict) else {}) if a not in used)
            if self.show_data:
                self.actions.append(f"- {tool}({json.dumps(args, default=str)[:3000]}) -> {_text(result)[:2000]}")
            else:
                self.actions.append(f"- {tool}({json.dumps(args, default=str)[:800]}) -> {str(result)[:200]}")
        elif self.show_data:
            self.actions.append(f"- read: {tool}({json.dumps(args, default=str)[:600]}) -> {_text(result)[:2500]}")
        else:  # reads count too: a read is how the agent checked something
            self.actions.append(f"- read: {tool}({json.dumps(args, default=str)[:200]})")
        return None

    def _action_log(self) -> str:
        """The log for the model. Under ``show_data`` it keeps to ``data_chars``: read results are cut, oldest first, to
        their call alone; writes are never cut, so a log of many large writes can stay above the budget."""
        rows = self.actions[-80:]
        if not self.show_data:
            return "\n".join(rows) or "(none)"
        size = sum(len(r) + 1 for r in rows)
        for i, r in enumerate(rows):
            if size <= self.data_chars:
                break
            if r.startswith("- read: ") and ") -> " in r:
                short = r.split(") -> ", 1)[0] + ") -> (result not shown)"
                size -= len(r) - len(short)
                rows[i] = short
        return "\n".join(rows) or "(none)"

    def _allowed_text(self) -> str:
        """Per write tool of the run, for each argument its calls passed: the values the tool accepts, or the argument's
        description when the host gives a text."""
        if not self.allowed_values:
            return ""
        lines = []
        for tool, used in self.args_used.items():
            try:
                known = self.allowed_values(tool) or {}
            except Exception:
                known = {}
            if not isinstance(known, dict):  # a host that returns something else gives no values
                known = {}
            for arg in used:
                values = known.get(arg)
                if isinstance(values, str) and values.strip():
                    lines.append(f"- {tool}.{arg}: {' '.join(values.split())[:300]}")
                elif isinstance(values, (list, tuple)) and values:
                    lines.append(f"- {tool}.{arg}: {', '.join(str(v) for v in list(values)[:40])}")
        return "\n".join(lines)

    def before_reply(self, answer: str) -> Any:
        if self.done:
            return None
        self.done = True
        policy = ""
        if self.policy_fn:
            try:
                policy = self.policy_fn() or ""
            except Exception:
                policy = ""
        user = (f"Request:\n{self.request}\n\n" + (f"Company policy for this task:\n{policy[:12000]}\n\n" if policy else "")
                + "Actions taken:\n" + self._action_log()
                + f"\n\nFinal reply:\n{str(answer)[:3000]}")
        skips = {k: v["reason"] for k, v in self.decisions.items() if v["action"] == "skip"} if self.keep_skips else {}
        system = SYSTEM
        if self.narrow:
            system += NARROW
        item_field = '"item": "what is not done or is wrong, in one sentence"'
        if self.show_data:
            system += SHOW_DATA
        if self.bind_quote:
            system = system.replace(item_field, item_field + BIND_QUOTE_FIELD) + BIND_QUOTE
        if self.check_values:
            system += CHECK_VALUES
            allowed = self._allowed_text()
            if allowed:
                user += "\n\nArguments of the writes, with the values the tool accepts or its description:\n" + allowed
        if self.offered_steps:
            system = system.replace(item_field, item_field + OFFERED_STEPS_FIELD) + OFFERED_STEPS
        if self.keep_skips:  # through item_field, like the options: a field another option added must not hide it
            system = system.replace(item_field, item_field + RECORD_FIELD)
            if skips:
                user += "\n\nRecords the agent skipped, with its reasons (a skip with a stated reason is not missing):\n" + \
                        "\n".join(f"- {k}: {v}" for k, v in list(skips.items())[:60])
        data = None
        for attempt in range(2):  # an empty, cut-off or failed answer gets one retry
            try:
                data = parse_json(self.model(system, user))
                if isinstance(data, dict) and ("complete" in data or "missing" in data):
                    break
                self._log(event="finish_review_empty", attempt=attempt)
                data = None
            except Exception as e:  # never break the run
                self._log(event="finish_review_error", error=str(e)[:300], attempt=attempt)
        if not isinstance(data, dict):
            return None
        if data.get("complete"):
            self._log(event="finish_review", listed=0, kept=0)
            return None
        req, kept, dropped = _norm(self.request), [], []
        reply, unbound = _norm(answer), 0
        pol = _norm(policy) if self.policy_quotes else ""
        listed = data.get("missing") or []
        for m in listed:
            if isinstance(m, dict):
                q = _norm(m.get("request_sentence") or "").strip(' ."\'')
                if self.keep_skips and str(m.get("record") or "").strip() in skips:
                    dropped.append(str(m.get("record")).strip())
                    continue
                if len(q.split()) >= 4 and (q in req or (pol and q in pol)):
                    if self.bind_quote and not _words_in(m.get("request_words"), q):
                        unbound += 1
                        continue
                    kept.append(f"{m.get('item')} (request: \"{m.get('request_sentence')}\")")
                elif self.offered_steps:
                    r = _norm(m.get("reply_sentence") or "").strip(' ."\'')
                    if len(r.split()) >= 4 and r in reply:
                        kept.append(f"{m.get('item')} (your reply: \"{m.get('reply_sentence')}\")")
        extra: Dict[str, Any] = {}
        options = [n for n in ("show_data", "bind_quote", "minimal_fix", "check_values", "offered_steps", "policy_quotes")
                   if getattr(self, n)]
        if options:  # the audit record keeps its old shape when no option is on
            extra = {"options": options, "dropped_unbound": unbound}
        self._log(event="finish_review", listed=len(listed), kept=len(kept), items=kept, dropped_skips=dropped, **extra)
        if not kept:
            return None
        note = FOLLOWUP.format(items="\n- ".join(kept))
        if self.minimal_fix:
            note = note.replace(" Then reply again.", MINIMAL_FIX + " Then reply again.")
        elif self.check_values:
            note = note.replace(" Then reply again.", FIX_VALUE + " Then reply again.")
        return note

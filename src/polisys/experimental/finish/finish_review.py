"""Experimental: one review when the agent first wants to finish (``before_reply``), as a data-first agent does.
A model compares the request with the writes the agent made and its reply. It must copy, for each missing item, the
request sentence that asks for it; code keeps only items whose quote (4+ words) is in the request. Skips with a stated
reason and writes that succeeded are not missing, and it never asks to undo or redo. Kept items go back to the agent
as one follow-up turn; the agent is told not to repeat or undo a write that succeeded. Once per run.
With ``keep_skips``: the records the agent marked ``skip`` in record_decisions (latest row per record) are listed for the
model, each item must name the record it is about, and code drops an item whose record id is a skipped record (exact
match), so the review cannot undo a skip the agent made for a stated reason."""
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

FOLLOWUP = ("A check of your work says these may be missing:\n- {items}\nCheck each against the request and the data. Do "
            "it only if the request asks for it and it is not done yet. Do not repeat or undo an action that succeeded, "
            "and keep a skip you made for a stated reason. Then reply again.")


def _norm(t: str) -> str:
    return " ".join(str(t).lower().split())


class FinishReviewHooks(AgentHooks):
    def __init__(self, request: str, model: Callable[[str, str], str], is_write: Callable[[str], bool],
                 audit: Optional[Callable[[Dict[str, Any]], None]] = None, policy_fn: Optional[Callable[[], str]] = None,
                 keep_skips: bool = False, narrow: bool = False):
        self.request, self.model, self.is_write, self.audit = request or "", model, is_write, audit
        self.policy_fn = policy_fn  # the company policy shown to the agent (rules in force, rules not to follow)
        self.actions: List[str] = []
        self.keep_skips = keep_skips
        self.narrow = narrow  # also: a skip based on the record's own data stands; never ask for a write a rule forbids
        self.decisions: Dict[str, Dict[str, str]] = {}  # record id -> latest {action, reason} from record_decisions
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
            self.actions.append(f"- {tool}({json.dumps(args, default=str)[:800]}) -> {str(result)[:200]}")
        else:  # reads count too: a read is how the agent checked something
            self.actions.append(f"- read: {tool}({json.dumps(args, default=str)[:200]})")
        return None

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
                + "Actions taken:\n" + ("\n".join(self.actions[-80:]) or "(none)")
                + f"\n\nFinal reply:\n{str(answer)[:3000]}")
        skips = {k: v["reason"] for k, v in self.decisions.items() if v["action"] == "skip"} if self.keep_skips else {}
        system = SYSTEM
        if self.narrow:
            system += NARROW
        if self.keep_skips:
            system = system.replace('"item": "what is not done or is wrong, in one sentence"}',
                                    '"item": "what is not done or is wrong, in one sentence", "record": "the id of the record '
                                    'this item is about, copied exactly from the actions, or null"}')
            if skips:
                user += "\n\nRecords the agent skipped, with its reasons (a skip with a stated reason is not missing):\n" + \
                        "\n".join(f"- {k}: {v}" for k, v in list(skips.items())[:60])
        try:
            data = parse_json(self.model(system, user))
        except Exception as e:  # never break the run
            self._log(event="finish_review_error", error=str(e)[:300])
            return None
        if data.get("complete"):
            self._log(event="finish_review", listed=0, kept=0)
            return None
        req, kept, dropped = _norm(self.request), [], []
        listed = data.get("missing") or []
        for m in listed:
            if isinstance(m, dict):
                q = _norm(m.get("request_sentence") or "").strip(' ."\'')
                if self.keep_skips and str(m.get("record") or "").strip() in skips:
                    dropped.append(str(m.get("record")).strip())
                    continue
                if len(q.split()) >= 4 and q in req:
                    kept.append(f"{m.get('item')} (request: \"{m.get('request_sentence')}\")")
        self._log(event="finish_review", listed=len(listed), kept=len(kept), items=kept, dropped_skips=dropped)
        return FOLLOWUP.format(items="\n- ".join(kept)) if kept else None

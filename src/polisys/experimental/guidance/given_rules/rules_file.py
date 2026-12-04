"""Experimental: a task's v3.1 policy rules from a JSON file (format: docs/rule-format.md),
used in three layers. The rules are given, not extracted: a run with them measures the layers, not intake.

Modes (the ``modes`` argument):
- ``show``: before the first model call, the rules in force (after status, trust and wins_over) and a per-record table.
- ``deny``: a prohibition or approval with an exact ``effect``, bound to exact records and checked by code, blocks a
  matching write once; the same write again is allowed and audited.
- ``remind``: any other effect match (a constraint a write breaks, a model-checked prohibition) becomes a note in the
  tool result.
- ``clear``: with ``plain``, exceptions name the other rule by its words (no ids), and rules whose status is
  ``unknown`` (not a prohibition) go in a separate 'proposed, not adopted' list.
- ``clear2``: like ``clear``, but no exception tails on a rule: the header says that the more specific rule wins only
  where two rules cannot both be done for a record (both are followed otherwise), and the task's open conflicts are
  shown in their own 'not settled' part.
- ``clear3``: ``clear2`` without the 'not settled' part and without 'disputed' marks (a stored open conflict can be a
  narrow case of a general rule, and the reviewer read the part as a missing step).
- ``ownnote``: a rule read from a note on a record, about that same record, with no named sender, is not demoted as
  untrusted (a person's own choice on their own record is not a message from an outside sender).
- ``every``: with ``show`` or ``plain``, send the text at every model call (the host keeps it for one call only).
- ``nodrop``: with ``plain``, leave out the list of rules not in force.
- ``checklist``: when the agent first wants to stop, duties with an effect and no matching write are listed once.
Only rules with an ``effect`` act on writes; every rule in force is shown."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from polisys.hooks import AgentHooks

from polisys.experimental.guidance.given_rules import rules_v3_engine as E

MAX_SHOW_CHARS = 14000
LABEL_FIELDS = ("employee", "name", "fullname", "firstname", "title", "subject", "case", "company", "customer", "vendor", "email")


def own_notes_trusted(task_rules: dict) -> dict:
    """A copy of the task's rules where a rule read from a note on a record, about that same record (its scope names the
    record it was read from), with no named sender, has no trust mark. Code on fields only: authority, source location,
    scope ids, issuer."""
    import copy

    out = copy.deepcopy(task_rules)
    for r in out.get("rules") or []:
        p, s, sc = r.get("provenance") or {}, r.get("source") or {}, r.get("scope") or {}
        if (p.get("trust") == "untrusted" and p.get("authority") == "record_note" and not p.get("issuer")
                and s.get("location") and s.get("location") in (sc.get("ids") or [])):
            p.pop("trust", None)
            r["provenance"] = p
    return out


class RulesFileHooks(AgentHooks):
    def __init__(self, task_rules: dict, world: dict, modes: set, world_fn: Any = None, tool_app: Optional[dict] = None,
                 audit_path: Optional[str] = None):
        self.modes = set(modes)
        if "clear3" in self.modes:
            self.modes.add("clear2")
        if "ownnote" in self.modes:
            task_rules = own_notes_trusted(task_rules)
        self.engine = E.Engine(task_rules, world, world_fn=world_fn, tool_app=tool_app or {}, effect_only=True)
        self.shown = self.listed = False
        self._pending: List[str] = []
        self._written: Any = None  # the engine's record of the call being checked, while it may still be blocked
        self.audit_path = audit_path
        self.audit: List[Dict[str, Any]] = [{"event": "start", "modes": sorted(self.modes), "rules_in_force": len(self.engine.rules),
                                             "with_effect": sum(1 for r in self.engine.rules if r.get("effect"))}]

    def _log(self, **x: Any) -> None:
        self.audit.append(x)
        if self.audit_path:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(x, default=str) + "\n")

    def _label(self, rid: str) -> str:
        r = self.engine.by_id.get(rid)
        if not r:
            return rid or "-"
        name = next((str(r.fields[k]) for k in LABEL_FIELDS if r.fields.get(k)), "")
        if r.coll == "rows":
            return f"row {r.fields.get('rowid')} of {r.fields.get('worksheetid')}" + (f" ({name[:40]})" if name else "")
        return rid + (f" ({name[:40]})" if name else "")

    def _template(self, text: str, rec_ids: list) -> str:
        """The rule text with the names of its own records replaced by <record>, so per-record copies of one rule merge."""
        out = text
        for i in rec_ids:
            r = self.engine.by_id.get(i)
            if not r:
                continue
            vals = sorted({str(v).strip() for v in r.fields.values()
                           if isinstance(v, str) and 3 <= len(v.strip()) <= 40 and len(v.split()) <= 4}, key=len, reverse=True)
            for v in vals:
                if v in out and len(v) < len(out) / 2:  # a name inside the rule, not the rule itself
                    out = out.replace(v, "<record>")
        while "<record> <record>" in out:
            out = out.replace("<record> <record>", "<record>")
        return out

    def show_text(self) -> str:
        groups: Dict[tuple, dict] = {}
        table: Dict[str, List[str]] = {}
        for b in self.engine.bound.values():
            r = b.rule
            t = " ".join(str(r.get("text", "")).split())
            sc = r.get("scope") or {}
            placed = bool(sc.get("ids") or sc.get("names") or sc.get("in"))  # conditions alone may match records elsewhere
            recs = b.record_ids if placed else []
            vals = (r.get("requires") or {}).get("values")
            tail = (f" | values: {json.dumps(vals, ensure_ascii=False)[:300]}" if vals else "") + \
                   (f" | except where {', '.join(b.narrowed_by)} applies" if b.narrowed_by else "")
            tmpl = self._template(t, recs) if recs else t
            g = groups.setdefault((r["kind"], tmpl, tail), {"ids": [], "recs": [], "texts": []})
            g["ids"].append(r["id"])
            g["texts"].append(t)
            g["recs"] += [i for i in recs if i not in g["recs"]]
            for i in recs:
                table.setdefault(i, []).append(r["id"])
        head = [("prohibition", "Must not"), ("approval", "Needs approval first"), ("duty", "Must be done"),
                ("constraint", "How writes must look"), ("permission", "Allowed"), ("definition", "Definitions"),
                ("fact", "Facts"), ("unknown", "Other")]
        by_kind: Dict[str, List[str]] = {}
        for (kind, tmpl, tail), g in groups.items():
            ids = ", ".join(g["ids"][:6]) + (f" +{len(g['ids']) - 6}" if len(g["ids"]) > 6 else "")
            one = len(set(g["texts"])) == 1  # nothing merged: keep the rule's own words
            line = f"[{ids}] {g['texts'][0] if one else tmpl}{tail}"
            if g["recs"]:
                line += " | applies to: " + ", ".join(self._label(i) for i in g["recs"][:30]) + \
                        (f" +{len(g['recs']) - 30} more" if len(g["recs"]) > 30 else "")
            by_kind.setdefault(kind, []).append(line)
        parts = ["Company policy rules for this task, from the company's records (replaced and untrusted rules are left out). "
                 "Follow them. 'except where Sx applies' means rule Sx takes over in its cases. <record> stands for each "
                 "record listed after 'applies to' (one rule per record)."]
        parts += [f"{h}:\n" + "\n".join(f"- {x}" for x in by_kind[k]) for k, h in head if by_kind.get(k)]
        dropped = self._not_in_force()
        if dropped:
            parts.append("Do not follow (found in the records, but not in force):\n" + "\n".join(f"- {x}" for x in dropped[:25]))
        if table and len(table) <= 25 and max(len(v) for v in table.values()) <= 6:
            parts.append("Records and the rules that apply to them:\n" + "\n".join(f"- {self._label(i)}: {', '.join(rs)}" for i, rs in table.items()))
        text = "\n\n".join(parts)
        return text if len(text) <= MAX_SHOW_CHARS else text[:MAX_SHOW_CHARS] + "\n[... more rules not shown]"

    def _not_in_force(self) -> List[str]:
        """Rules the records state that are not in force, with the reason: replaced, archived, draft, untrusted, or
        overruled by a rule of higher authority."""
        task = self.engine.task
        live = {r["id"] for r in self.engine.rules}
        winner = {}
        for r in task.get("rules") or []:
            for lk in r.get("links") or []:
                if lk.get("type") == "wins_over":
                    winner.setdefault(lk.get("target"), []).append(r["id"])
        out = []
        for r in task.get("rules") or []:
            if r["id"] in live:
                continue
            p = r.get("provenance") or {}
            if p.get("trust") == "untrusted":
                why = "from a source that is not trusted" + (f" ({p.get('issuer')})" if p.get("issuer") else "")
            elif p.get("status") in ("replaced", "archived", "draft"):
                why = p["status"] + (f" by {', '.join(w for w in winner.get(r['id'], []) if w in live)}" if p["status"] == "replaced" and winner.get(r["id"]) else "")
            elif winner.get(r["id"]):
                why = "overruled by " + ", ".join(winner[r["id"]])
            else:
                continue
            if "clear" in self.modes or "clear2" in self.modes:  # no ids: the reason without the winner's id
                why = why.split(" by ")[0] if why.startswith(("replaced", "overruled")) else why
                why = "replaced by a newer or higher rule" if why == "overruled" else why
                out.append(f"{' '.join(str(r.get('text', '')).split())[:300]} | {why}")
                continue
            out.append(f"[{r['id']}] {' '.join(str(r.get('text', '')).split())[:300]} | {why}")
        return out

    def plain_text(self) -> str:
        """The simpler form (mode ``plain``): the rules in force as one flat list in the source's own words, then the
        rules that are not in force. No kinds, no record lists, no table."""
        clear2 = "clear2" in self.modes
        clear = clear2 or "clear" in self.modes
        words = {}
        for b in self.engine.bound.values():
            r = b.rule
            q = " / ".join(x.get("text", "") for x in r.get("quotes") or [] if x.get("text")) or str(r.get("text", ""))
            words[r["id"]] = " ".join(q.split())
        unsure = {b.rule["id"] for b in self.engine.bound.values()
                  if (b.rule.get("provenance") or {}).get("status") == "unknown" and b.rule.get("kind") != "prohibition"}
        seen, lines, proposed = set(), [], []
        for b in self.engine.bound.values():
            r = b.rule
            q = words[r["id"]]
            if q in seen:
                continue
            seen.add(q)
            if clear2:
                # mode 'clear2': no tail; a narrowing rule is in the list itself and the header says when it wins
                tail = ""
                if "clear3" not in self.modes and any(r["id"] in (c.get("rules") or []) for c in self.engine.task.get("open_conflicts") or []):
                    tail = " (disputed: see 'Not settled' below)"
            elif clear:
                # mode 'clear': name the narrowing rule by its words, not by an id the agent cannot look up
                exc = [words[i][:160] for i in b.narrowed_by if i in words and i not in unsure]  # a proposal narrows nothing
                tail = f" (except where this other rule applies: {' / '.join(exc)})" if exc else ""
            else:
                tail = f" (except where {', '.join(b.narrowed_by)} applies)" if b.narrowed_by else ""
            if clear and r["id"] in unsure:
                # the record does not show the rule was adopted (a suggestion, a proposal); a ban is never demoted
                proposed.append(f"- {q}{tail}")
            else:
                lines.append(f"- {q}{tail}")
        head = ("Company policy rules for this task, in the words of the company's records (rules that were replaced or "
                "come from untrusted senders are left out). Follow them")
        if clear2:
            head += (". When two of them cannot both be done for the same record, the more specific one decides for that "
                     "record; when both can be done, do both")
        parts = [head + ":\n" + "\n".join(lines)]
        if proposed:
            parts.append("Proposed, not shown as adopted (the record suggests or proposes it; follow it only if the request "
                         "or a rule above adopts it):\n" + "\n".join(proposed))
        conflicts = [] if not clear2 or "clear3" in self.modes else [c for c in self.engine.task.get("open_conflicts") or [] if isinstance(c, dict)]
        if conflicts:
            all_by = {r.get("id"): r for r in self.engine.task.get("rules") or []}
            rows = []
            for c in conflicts[:10]:
                sides = [words.get(i) or " ".join(str((all_by.get(i) or {}).get("text", "")).split())
                         for i in c.get("rules") or []]
                sides = [x[:200] for x in sides if x]
                if len(sides) >= 2:
                    rows.append("- " + "  VERSUS  ".join(sides))  # no 'why': it is the reader's note and names ids
            if rows:
                parts.append("Not settled (two records disagree and neither is shown to replace the other): do what the "
                             "request itself names; do not act on a disputed side the request does not ask for, and name "
                             "the conflict in your reply:\n" + "\n".join(rows))
        dropped = [] if "nodrop" in self.modes else self._not_in_force()
        if dropped:
            parts.append("Do not follow (found in the records, but not in force):\n" + "\n".join(f"- {x}" for x in dropped[:25]))
        text = "\n\n".join(parts)
        return text if len(text) <= MAX_SHOW_CHARS else text[:MAX_SHOW_CHARS] + "\n[... more rules not shown]"

    def before_llm_call(self, thread_id: Optional[str]) -> Any:
        # mode ``every``: send the text at every model call. The host adds before_llm_call text to the system prompt of
        # THIS call only, so without it the rules were seen at the first call (tool search) and then gone (2026-11-27).
        if "every" in self.modes and getattr(self, "_text", None) is not None:
            return self._text
        if "plain" in self.modes and not self.shown:
            self.shown = True
            text = self.plain_text()
            self._log(event="show", form="plain", chars=len(text), every="every" in self.modes)
            self._text = text
            return text
        if "show" in self.modes and not self.shown:
            self.shown = True
            text = self.show_text()
            self._log(event="show", chars=len(text), every="every" in self.modes)
            self._text = text
            return text
        return None

    def before_tool_call(self, tool: str, args: Dict[str, Any]) -> Any:
        self._written = None
        if not E.is_write(tool):
            return None
        evs = self.engine.before_write(tool, args)
        block = [e for e in evs if e.effect in ("deny", "ask") and "deny" in self.modes]
        notes = [e for e in evs if e not in block and "remind" in self.modes]
        for e in evs:
            self._log(event="write", tool=tool, args=args, effect=e.effect, rule=e.rule_id, kind=e.kind, record=e.record_id,
                      acted="block" if e in block else "note" if e in notes else "none")
        if block:
            self.engine.writes.pop()  # a blocked write did not happen
            lines = [(f"Blocked by policy rule {e.rule_id} ({self._label(e.record_id)}): {e.why}" if e.effect == "deny" else
                      f"Needs approval first (policy rule {e.rule_id}, {self._label(e.record_id)}): {e.why}. Do not do it now; "
                      f"say in your answer that it needs approval.") for e in block]
            return "\n".join(lines) + "\nIf you are sure the rule does not apply here, say why in your answer; the same call again will not be blocked."
        self._pending = [f"Policy note (rule {e.rule_id}, {self._label(e.record_id)}): {e.why}" for e in notes]
        self._written = self.engine.writes[-1] if self.engine.writes else None
        return None

    def tool_blocked(self, tool: str, args: Dict[str, Any], message: str) -> None:
        """Another hook stopped the call, so it did not run: its note is dropped, and the engine no longer counts it as a
        write (the checklist and the rules that look at earlier writes read ``engine.writes``)."""
        written, self._written = self._written, None
        if written is None:
            return
        self._pending = []
        if self.engine.writes and self.engine.writes[-1] is written:
            self.engine.writes.pop()

    def after_tool_call(self, tool: str, args: Dict[str, Any], result: Any) -> Any:
        if self._pending:
            msg, self._pending = "\n".join(self._pending), []
            return msg
        return None

    def before_reply(self, answer: str) -> Any:
        if "checklist" not in self.modes or self.listed:
            return None
        self.listed = True
        miss = self.engine.checklist()
        self._log(event="checklist", missing=[(e.rule_id, e.record_id) for e in miss])
        if not miss:
            return None
        items = "\n".join(f"- rule {e.rule_id}" + (f", {self._label(e.record_id)}" if e.record_id else "") + f": {e.why}" for e in miss[:25])
        return ("Before you finish: these required actions from the company rules have no matching write yet. Do each one "
                "that still applies, or say why it does not apply:\n" + items)

    def on_task_end(self, answer: str) -> Any:
        self._log(event="end")
        return None

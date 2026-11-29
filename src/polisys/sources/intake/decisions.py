"""The decision table (part of ``OnlinePolicyIntake``, on with ``organizers.decision_table``; needs ``sources.listing``).

``record_decisions`` is a tool for the agent: one row per candidate record (its ID as written in the data, act or skip,
why). Code keeps a row only when its record is copied from the data read so far; a later row for the same record
replaces the earlier one. The table is for the agent and for checks that read it (``decision_rows``)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from polisys.values import copied, words

MIN_RECORD_CHARS = 4  # a one-word record value shorter than this (a bare number) names no record
OWN_TOOLS = {"record_decisions"}  # tools of this layer: never a write to check, never a source of rules

DECISIONS_NOTE = (
    "Before you change or message about several records, call record_decisions with one row per candidate record: the "
    "record's ID (or its name when it has no ID) copied exactly from the data, act or skip, and why. Record them again "
    "when a decision changes."
)
DECISIONS_DOC = (
    "Record the decision for each candidate record before you change records: rows of {record, action, reason}. "
    "record: the record's ID (or its name when it has no ID) copied exactly from the data. action: act or skip. "
    "reason: the rule or the part of the request that decides it. A later call with the same record replaces its row."
)


class _Decisions:
    def _data_text(self) -> str:
        """Everything read so far: the listing and the tool results, as text (for the copy checks)."""
        parts = [json.dumps(r, default=str, ensure_ascii=False) for _, r in (self.listed_items or [])]
        parts += [json.dumps(o.get("records"), default=str, ensure_ascii=False) for o in self.observations]
        return "\n".join(parts)

    def record_decisions(self, rows: List[Dict[str, Any]]) -> str:
        text = self._data_text()
        kept, bad = [], []
        for r in rows or []:
            if not isinstance(r, dict) or r.get("action") not in ("act", "skip") or not str(r.get("record") or "").strip():
                bad.append(f"{r!r:.120}: needs record, action act or skip, and reason")
                continue
            rec = str(r["record"]).strip()
            if len(words(rec)) == 1 and len(rec) < MIN_RECORD_CHARS:
                bad.append(f"{rec[:80]}: too short to name one record; use its ID or its full name")
                continue
            if not copied(rec, text, min_words=1):
                bad.append(f"{rec[:80]}: not found in the data read so far; copy the record's ID or name exactly")
                continue
            kept.append({"record": rec, "action": r["action"], "reason": str(r.get("reason") or "")[:300]})
        for row in kept:  # a later row for the same record replaces the earlier one
            self.decision_rows = [x for x in self.decision_rows if x["record"] != row["record"]] + [row]
        self.records.append({"hook": "tool", "tool": "record_decisions", "outcome": "recorded", "kept": len(kept),
                             "refused": len(bad), "rows": len(self.decision_rows)})
        acts = sum(1 for x in self.decision_rows if x["action"] == "act")
        out = f"recorded {len(kept)} row(s); table: {len(self.decision_rows)} rows, {acts} act, {len(self.decision_rows) - acts} skip"
        return out + ("\nnot recorded:\n- " + "\n- ".join(bad) if bad else "")

    def decisions_tool(self) -> Any:
        from langchain_core.tools import StructuredTool
        from pydantic import BaseModel, Field

        class Row(BaseModel):
            record: str = Field(description="the record's ID, or its name when it has no ID, copied from the data")
            action: str = Field(description="act or skip")
            reason: str = Field(description="the rule or the part of the request that decides it")

        class Args(BaseModel):
            rows: List[Row]

        def run(rows: List[Any]) -> str:
            return self.record_decisions([r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in rows])

        return StructuredTool.from_function(func=run, name="record_decisions", description=DECISIONS_DOC, args_schema=Args)

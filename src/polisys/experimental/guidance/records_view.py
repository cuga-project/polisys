"""Experimental: show the records read at the start (``RunContext.data_list()``: {source: [record, ...]}) to the agent at
every model call, as one JSON line per record grouped by source. Above ``max_chars``, an index: per source the record
count and each record's short fields (long fields cut; the agent reads them with the app's tools). Learned from a
data-first agent, which gets this overview in its first message. The host keeps ``before_llm_call`` text for one call,
so the text is sent at every call."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from polisys.hooks import AgentHooks

HEADER = ("# Data overview (records of the connected apps, read at the start of the task)\n"
          "Use these records to choose what to act on; read a record again with the app's tools when you need a field "
          "that is cut or a value that may have changed.\n\n")


def render(recs: Dict[str, List[Dict[str, Any]]], max_chars: int) -> str:
    full = "\n\n".join(f"## {app} ({len(rs)} records)\n" + "\n".join(json.dumps(r, default=str, ensure_ascii=False) for r in rs)
                       for app, rs in sorted(recs.items()) if rs)
    if len(full) <= max_chars:
        return full
    index = []
    for app, rs in sorted(recs.items()):
        if rs:
            lines = [json.dumps({k: v for k, v in r.items() if len(str(v)) <= 80}, default=str, ensure_ascii=False)[:300] for r in rs]
            index.append(f"## {app} ({len(rs)} records; long fields cut, read them with the app's tools)\n" + "\n".join(lines))
    return "\n\n".join(index)[:max_chars] + "\n...(cut: read the rest with the app's tools)"


class RecordsViewHooks(AgentHooks):
    def __init__(self, data_fn: Callable[[], Dict[str, List[Dict[str, Any]]]], max_chars: int = 90_000,
                 audit: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.data_fn, self.max_chars, self.audit = data_fn, max_chars, audit
        self._text: Optional[str] = None

    def before_llm_call(self, thread_id: Optional[str]) -> Any:
        if self._text is None:
            try:
                recs = {a: rs for a, rs in (self.data_fn() or {}).items() if rs}
                body = render(recs, self.max_chars)
            except Exception as e:  # never break the run; the agent reads with its tools
                body, recs = "", {}
                if self.audit:
                    self.audit({"event": "records_view_error", "error": str(e)[:300]})
            self._text = HEADER + body if body else ""
            if self.audit:
                self.audit({"event": "records_view", "sources": len(recs), "records": sum(map(len, recs.values())), "chars": len(self._text)})
        return self._text or None

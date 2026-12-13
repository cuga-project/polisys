"""Experimental: a note when the agent calls the same tool many times in a row and every call fails or finds nothing (a
trace study of long runs that guessed IDs until the step limit). The host builds ``NoProgressHooks``; no profile key.

Code only. A result is read as failed or empty from fixed shapes in its first 400 characters: ``"success": false``,
``"found": false``, an ``"error"`` string, the words "not found", or an empty list under a common result key. A dict
result is read as JSON (``str()`` of a dict has single quotes and ``False``, which the shapes do not match). After
``repeats`` such calls of one tool in a row, the tool result gets one note: stop guessing, create the item if the request
asks for it, else say it was not found. Once per tool and run.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Optional

from polisys.hooks import AgentHooks

FAILED = re.compile(
    r'"success":\s*false|not found|"error":\s*"|"found":\s*false|'
    r'"(results|rows|items|records|data|matches|emails|contacts|tickets|invoices)":\s*\[\]',
    re.I,
)
NOTE = (
    "`{tool}` failed or found nothing {n} times in a row. Stop trying new guesses for it. If the item does not exist "
    "and the request asks you to make it, create it with the name you were given; otherwise say in your answer that it "
    "was not found, and continue with the rest of the task."
)


class NoProgressHooks(AgentHooks):
    """``repeats``: failed or empty calls of one tool in a row before the note. ``audit``: gets
    ``{"event": "no_progress", "tool": ..., "repeats": ...}`` when the note is given."""

    def __init__(self, repeats: int = 7, audit: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.repeats, self.audit = repeats, audit
        self.prev: Optional[str] = None  # the tool of the previous call
        self.run = 0  # failed or empty calls of ``prev`` in a row
        self.noted: set = set()  # tools that got the note

    def after_tool_call(self, tool: str, args: Dict[str, Any], result: Any) -> Any:
        try:
            text = result if isinstance(result, str) else json.dumps(result, default=str)
        except Exception:
            text = str(result)
        bad = bool(FAILED.search(text[:400]))
        self.run = self.run + 1 if (bad and tool == self.prev) else (1 if bad else 0)
        self.prev = tool
        if self.run >= self.repeats and tool not in self.noted:
            self.noted.add(tool)
            if self.audit:
                try:
                    self.audit({"event": "no_progress", "tool": tool, "repeats": self.run})
                except Exception:
                    pass
            return NOTE.format(tool=tool, n=self.run)
        return None

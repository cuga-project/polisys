"""Experimental: show the agent a short index of the records read at the start and the full text of only the records that
match its current context, picked by polisys (the agent does not search). Sent at every model call (the host keeps
``before_llm_call`` text for one call).

- Index: one line per record with its identifying fields (id, name, title, ...) and other short values, cut to
  ``line_chars``; above ``index_chars`` only id/name per record.
- Context: the request plus the arguments and results of the agent's last ``recent`` tool calls.
- Pick: a record whose id appears in the context as a whole token is picked first; the rest are ranked by BM25 of the
  record's text against the context. Full records are added in that order until ``full_chars``. With ``full_chars`` 0
  the agent gets the index only and reads the records with its own tools.
Ranking only decides what is shown in full; it decides nothing about the rules."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from polisys.hooks import AgentHooks

ID_KEYS = ("id", "key", "number", "row_id", "ticket_id", "email", "name", "title", "subject", "full_name", "company", "customer")
WORD = re.compile(r"[a-z0-9][a-z0-9_.@-]{2,}")
STOP = set("the and for with that this from are was were has have had not but you your our all any can will its".split())


def _words(text: str) -> List[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def _ident(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in r.items() if k.lower() in ID_KEYS and v not in (None, "")}


class RecordsPickHooks(AgentHooks):
    def __init__(self, data_fn: Callable[[], Dict[str, List[Dict[str, Any]]]], request: str = "", full_chars: int = 20_000,
                 index_chars: int = 20_000, line_chars: int = 160, recent: int = 6,
                 audit: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.data_fn, self.request, self.audit = data_fn, request or "", audit
        self.full_chars, self.index_chars, self.line_chars, self.recent = full_chars, index_chars, line_chars, recent
        self.recs: Optional[List[Tuple[str, Dict[str, Any], str]]] = None
        self.calls: List[str] = []

    # -- setup -----------------------------------------------------------------------------------------------------
    def _load(self) -> None:
        try:
            data = {a: rs for a, rs in (self.data_fn() or {}).items() if rs}
        except Exception as e:  # never break the run
            data = {}
            self._log(event="records_pick_error", error=str(e)[:300])
        self.recs = [(app, r, json.dumps(r, default=str, ensure_ascii=False)) for app, rs in sorted(data.items()) for r in rs]
        docs = [Counter(_words(t)) for _, _, t in self.recs]
        self.df = Counter(w for d in docs for w in d)
        self.docs, self.avg = docs, (sum(sum(d.values()) for d in docs) / len(docs)) if docs else 1.0
        self.ids = [{str(v).lower() for v in _ident(r).values() if len(str(v)) >= 3} for _, r, _ in self.recs]
        self.index = self._index()
        self._log(event="records_pick_start", records=len(self.recs), index_chars=len(self.index))

    def _index(self) -> str:
        by: Dict[str, List[str]] = {}
        for app, r, _ in self.recs or []:
            short = {**_ident(r), **{k: v for k, v in r.items() if len(str(v)) <= 40 and k not in _ident(r)}}
            by.setdefault(app, []).append(json.dumps(short, default=str, ensure_ascii=False)[: self.line_chars])
        text = "\n\n".join(f"## {a} ({len(ls)} records)\n" + "\n".join(ls) for a, ls in by.items())
        if len(text) > self.index_chars:  # only identifying fields
            by2: Dict[str, List[str]] = {}
            for app, r, _ in self.recs or []:
                by2.setdefault(app, []).append(json.dumps(_ident(r), default=str, ensure_ascii=False)[:100])
            text = "\n\n".join(f"## {a} ({len(ls)} records)\n" + "\n".join(ls) for a, ls in by2.items())[: self.index_chars]
        return text

    def _log(self, **e: Any) -> None:
        if self.audit:
            try:
                self.audit(e)
            except Exception:
                pass

    # -- context ---------------------------------------------------------------------------------------------------
    def after_tool_call(self, tool: str, args: Dict[str, Any], result: Any) -> Any:
        self.calls.append(f"{tool} {json.dumps(args, default=str)[:1500]} {str(result)[:3000]}")
        self.calls = self.calls[-self.recent:]
        return None

    def _pick(self) -> List[int]:
        ctx = self.request + "\n" + "\n".join(self.calls)
        low = ctx.lower()
        toks = set(re.findall(r"[a-z0-9][a-z0-9_.@-]*", low))
        named = [i for i, ids in enumerate(self.ids) if any((v in toks) if " " not in v else (v in low) for v in ids)]
        q = Counter(_words(ctx))
        n = len(self.docs) or 1
        scores = []
        for d in self.docs:
            size = sum(d.values()) or 1
            scores.append(sum(
                math.log(1 + (n - self.df[w] + .5) / (self.df[w] + .5)) * d[w] * 2.2 / (d[w] + 1.2 * (.25 + .75 * size / self.avg))
                for w in q if w in d
            ))
        rest = sorted((i for i in range(len(self.docs)) if i not in set(named) and scores[i] > 0), key=lambda i: -scores[i])
        return named + rest

    def before_llm_call(self, thread_id: Optional[str]) -> Any:
        if self.recs is None:
            self._load()
        if not self.recs:
            return None
        full, used, picked = [], 0, 0
        for i in self._pick():
            app, _, t = self.recs[i]
            line = f"[{app}] {t}"
            if used + len(line) > self.full_chars:
                continue
            full.append(line)
            used += len(line) + 1
            picked += 1
        self._log(event="records_pick", shown_full=picked, chars=used + len(self.index))
        return ("# Data overview (picked by the policy layer for the current step)\n"
                "Index of all records read at the start (short fields):\n" + self.index
                + ("\n\nFull text of the records that match the request and your latest steps:\n" + "\n".join(full) if full else ""))

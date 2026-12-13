"""Which tools read and which act: one list of read verbs for the whole policy layer.

Two questions use this list, and they differ in one detail:

- ``is_write_tool(name)``: the first verb in the name that is known (a read verb or a write verb) decides, and a
  name with no known verb is a write (checking a read only costs a call; a missed write skips every check).
- ``acts(tool)``: the first word of the name decides. ``mark_as_read`` is an action, because its first word is not a read
  verb. The procedure store's own tools (``policy__*``) do not act.

Both read the same verbs, so a tool that one of them treats as a read is a read for the other, except for the way the name
is read. ``count``, ``average`` and ``total`` are reads (a tool named ``count_incidents`` changes nothing), and so are ``calc``,
``calculate`` and ``compute`` (a calculator tool changes nothing).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

# An argument that names a record: ``ticket_id``, ``jobKey``, ``order_number``. One pattern for the whole layer.
ID_ARG = re.compile(r"(?i:(^|_)(id|key|number))$|[a-z](?:Id|Key|Number)$")

READ_FIRST = {
    "calc",  # a calculator changes nothing; without these, a check of writes ran on calculator code
    "calculate",
    "compute",
    "get",
    "find",
    "list",
    "search",
    "lookup",
    "query",
    "retrieve",
    "count",
    "average",
    "total",
    "fetch",
    "read",
    "check",
    "view",
    "describe",
    "download",
    "export",
}


def acts(tool: str) -> bool:
    """Tools that change state: the first word of the name is not a read verb (``mark_as_read`` is an action)."""
    if tool.startswith("policy__"):
        return False
    words = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", tool.split("__", 1)[-1]).lower())
    return bool(words) and words[0] not in READ_FIRST


def case_of(args: Dict[str, Any]) -> str:
    """The case a call is about, as code can tell it: its identifying arguments (``*_id``, ``*_key``, ``*_number``) with
    their values, in name order; empty when the call names none. A rule that stops a call once (``block_once``) stops it once
    for each case, and the gate's own ``case`` is the same idea read by a model."""
    parts = [
        f"{key}={value}"
        for key, value in sorted((args or {}).items())
        if ID_ARG.search(key) and isinstance(value, (str, int)) and not isinstance(value, bool) and str(value)
    ]
    return ",".join(parts)


WRITE_VERBS = {
    "create", "update", "add", "delete", "link", "register", "remove", "send", "map", "set", "assign", "close",
    "resolve", "publish", "approve", "reject", "cancel", "escalate", "attach", "submit", "post", "transfer",
    "pay", "refund", "book", "reset", "move", "archive", "upload", "insert", "patch", "put", "write",
    "schedule", "enroll", "invite", "notify", "reply", "share", "grant", "revoke", "release", "allocate", "purchase",
    "edit", "modify", "save",
}  # fmt: skip

READ_VERBS = READ_FIRST  # the name the rules use for the same list


def _name_tokens(name: str) -> List[str]:
    """Words of a tool name: snake_case, kebab-case and camelCase ("recruitee_candidateCreate" -> candidate, create)."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in re.split(r"[_\-.\s]+", spaced.lower()) if t]


# The policy layer's own tools: the decision table (``record_decisions``) and the procedure store (``policy__*``). The agent
# calls them to note its decisions or to read the procedures; they change no record of the task. One list for the layer.
OWN_TOOLS = frozenset({"record_decisions"})
OWN_TOOL_PREFIX = "policy__"


def is_own_tool(name: str) -> bool:
    """A tool of the policy layer itself (``OWN_TOOLS``, or a name that starts with ``OWN_TOOL_PREFIX``): never a write to
    check, and its result is not data of the task."""
    return name in OWN_TOOLS or name.startswith(OWN_TOOL_PREFIX)


def is_write_tool(name: str) -> bool:
    """The first verb in the name decides: ``update_incident``, ``zoho_desk_update_ticket``, ``salesforce_case_create``
    are writes; ``find_incident_by_id``, ``google_sheets_get_many_rows`` are reads. The layer's own tools
    (``is_own_tool``: ``record_decisions``, ``policy__add_days``) are not writes."""
    if is_own_tool(name):
        return False
    for token in _name_tokens(name):
        if token in READ_VERBS:
            return False
        if token in WRITE_VERBS:
            return True
    return (
        True  # no known verb: check it (a missed write skips every check; checking a read only costs a call)
    )

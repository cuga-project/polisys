"""The components of the policy layer: a name, when the profile turns it on, and the function that builds it.

The order of the entries is the order of the hooks in a run. A new component is one entry here, a ``build`` function in its
own file and, when it has options, a ``Settings`` class there that ``runtime/profile.py`` gives a place in the profile.
Components under ``polisys.experimental`` have no gain shown on a held-out task set (docs/components.md).

A component that is core can have settings that are experimental (``sources.listing_wait`` of the online intake).
``SETTING_STATUS`` gives the status of each setting that docs/components.md gives a row, and ``settings_on`` lists
those that a profile turns on (``polisys explain``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from polisys.checks import procedure_monitor, rules
from polisys.experimental.checks import default_values, gate
from polisys.experimental.finish import ledger
from polisys.experimental.guidance import (
    policy_lines,
    procedure_guide,
    procedure_push,
    procedure_store,
    read_first,
    tool_notes,
)
from polisys.experimental.organizers import sop_loop, sop_navigator, sop_tracker
from polisys.finish import requirements_tracker
from polisys.guidance import work_method
from polisys.runtime.context import Component
from polisys.runtime.profile import ledger_on, rules_on_package
from polisys.sources import intake

COMPONENTS: Dict[str, Component] = {
    "rules": Component(rules_on_package, rules.build),
    "loop": Component(lambda cfg: cfg.organizers.loop.mode == "on", sop_loop.build),
    "procedure_monitor": Component(rules_on_package, procedure_monitor.build),
    "intake": Component(lambda cfg: cfg.sources.data, intake.build),
    "requirements_tracker": Component(
        lambda cfg: cfg.organizers.requirements_tracker.mode == "on", requirements_tracker.build
    ),
    "guide": Component(lambda cfg: cfg.organizers.guide.mode == "on", procedure_guide.build),
    "procedure_tools": Component(lambda cfg: cfg.organizers.procedure_tools == "on", procedure_store.build),
    "gate": Component(lambda cfg: cfg.checkers.gate.mode == "on", gate.build),
    "procedure_push": Component(lambda cfg: cfg.organizers.procedure_push.mode == "on", procedure_push.build),
    "read_first": Component(lambda cfg: cfg.notes.read_first, read_first.build),
    "work_method": Component(lambda cfg: bool(cfg.notes.work_method), work_method.build),
    "tool_notes": Component(lambda cfg: cfg.notes.tool_notes.mode == "on", tool_notes.build),
    "default_values": Component(lambda cfg: cfg.checkers.default_values.mode == "on", default_values.build),
    "policy_lines": Component(lambda cfg: cfg.notes.policy_lines.mode == "on", policy_lines.build),
    "sop_tracker": Component(lambda cfg: cfg.organizers.sop_tracker.mode == "on", sop_tracker.build),
    "navigator": Component(lambda cfg: cfg.organizers.navigator.mode == "on", sop_navigator.build),
    "obligations": Component(ledger_on, ledger.build),
}


def status(name: str) -> str:
    """``core`` or ``experimental``, from where the code of the component is (docs/components.md has the evidence)."""
    return "experimental" if ".experimental." in COMPONENTS[name].build.__module__ else "core"


# The status of each setting that the table "Core and experimental components" of docs/components.md gives a row, by its
# path in the profile (a test reads the table). A setting with no row there takes no status here.
SETTING_STATUS: Dict[str, str] = {
    "checkers.rules": "core",
    "sources.data": "core",
    "sources.listing": "core",
    "checkers.verifier.mode": "core",
    "decisions.mode": "core",
    "organizers.requirements_tracker.mode": "core",
    "notes.work_method": "experimental",  # each name of the list, except those in WORK_METHOD_CORE
    "checkers.gate.mode": "experimental",
    "organizers.guide.mode": "experimental",
    "organizers.procedure_tools": "experimental",
    "organizers.procedure_push.mode": "experimental",
    "obligations.producers": "experimental",
    "notes.tool_notes.mode": "experimental",
    "checkers.default_values.mode": "experimental",
    "notes.policy_lines.mode": "experimental",
    "checkers.guard_code": "experimental",
    "checkers.verifier.request_conditions": "experimental",
    "checkers.verifier.proven_only": "experimental",
    "checkers.unasked_report": "experimental",
    "checkers.own_message_undo": "experimental",
    "authority.listing_authority": "experimental",
    "sources.data_map": "experimental",
    "organizers.decision_table": "experimental",
    "notes.read_first": "experimental",
    "sources.listing_wait": "experimental",
    "organizers.loop.mode": "experimental",
    "organizers.sop_tracker.mode": "experimental",
    "organizers.navigator.mode": "experimental",
}
WORK_METHOD_CORE = ("readback",)


def _is_on(value: Any) -> bool:
    """A mode or a choice is on unless it is ``off`` or ``auto``; a flag, a number or a list is on when it is set."""
    return value not in ("off", "auto") if isinstance(value, str) else bool(value)


def _shown(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def settings_on(cfg: Any) -> List[Tuple[str, str, str]]:
    """``(setting, value, status)`` for each setting of ``SETTING_STATUS`` that the profile turns on, in the order of
    the table. Each name of ``notes.work_method`` is a row (``notes.work_method: readback``). A setting at ``auto`` is
    not on."""
    rows = []
    for path, kind in SETTING_STATUS.items():
        value: Any = cfg
        for key in path.split("."):
            value = getattr(value, key)
        if path == "notes.work_method":
            rows += [(f"{path}: {name}", "on", "core" if name in WORK_METHOD_CORE else kind) for name in value]
        elif _is_on(value):
            rows.append((path, _shown(value), kind))
    return rows

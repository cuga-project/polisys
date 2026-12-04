"""Old module paths. Until 2026-11 every module sat in one flat folder; this table names where each one is now.
Old paths that nothing imported any more were removed in 2026-12.

``import polisys.ruleset`` still works and gives the module ``polisys.checks.rules`` itself (the same object, not a
copy), so a patch through an old path is a patch of the module at the new path. It changes the code that runs only where
that code reads the name from that module. A module that is still one file does (``polisys.counts``). A module that
became a folder of parts does not: the old path gives the folder's ``__init__``, and the code is in the parts, which
hold their own names. Patch the part that reads the name (``polisys.checks.rules.rule_set_hooks.is_write_tool``, not
``polisys.ruleset.is_write_tool``). New code uses the new paths. ``polisys.runtime`` and ``polisys.package`` are folders
now and answer for their old names themselves (their ``__init__``).
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import Optional

OLD_TO_NEW = {
    "polisys.builder": "polisys.compile.builder",
    "polisys.counts": "polisys.compile.counts",
    "polisys.decisions": "polisys.checks.decisions",
    "polisys.deliverables": "polisys.experimental.finish.request_checklist",
    "polisys.detectors": "polisys.sources.detectors",
    "polisys.documents": "polisys.compile.documents",
    "polisys.dry_run": "polisys.runtime.dry_run",
    "polisys.facts": "polisys.checks.facts",
    "polisys.handlers": "polisys.compile.handlers",
    "polisys.handlers.links": "polisys.compile.handlers.links",
    "polisys.intake": "polisys.sources.intake",
    "polisys.levels": "polisys.runtime.levels",
    "polisys.model": "polisys.package.model",
    "polisys.obligations": "polisys.experimental.finish.ledger",
    "polisys.policy_config": "polisys.runtime.profile",
    "polisys.procedure_guide": "polisys.experimental.guidance.procedure_guide",
    "polisys.procedure_monitor": "polisys.checks.procedure_monitor",
    "polisys.procedure_store": "polisys.experimental.guidance.procedure_store",
    "polisys.references": "polisys.sources.references",
    "polisys.requirements": "polisys.finish.requirements",
    "polisys.router": "polisys.checks.router",
    "polisys.ruleset": "polisys.checks.rules",
    "polisys.sop_loop": "polisys.experimental.organizers.sop_loop",
    "polisys.sop_navigator": "polisys.experimental.organizers.sop_navigator",
    "polisys.sop_planner": "polisys.experimental.organizers.sop_planner",
    "polisys.sop_retrieval": "polisys.checks.retrieval",
    "polisys.sop_tracker": "polisys.experimental.organizers.sop_tracker",
    "polisys.store_gate": "polisys.experimental.checks.gate",
    "polisys.trace": "polisys.runtime.trace",
    "polisys.tracker": "polisys.finish.requirements_tracker",
    "polisys.validate": "polisys.compile.validate",
    "polisys.verifier": "polisys.checks.verifier",
}
_FOLDERS = ("polisys.handlers",)  # an old folder: a module under it moved with it


def new_path(name: str) -> Optional[str]:
    """The new path of an old module path, or ``None`` when ``name`` is not an old path."""
    if name in OLD_TO_NEW:
        return OLD_TO_NEW[name]
    for folder in _FOLDERS:
        if name.startswith(folder + "."):
            return OLD_TO_NEW[folder] + name[len(folder) :]
    return None


def names_of(module: str, *homes: str):
    """A ``__getattr__`` for ``module``: a name it does not hold is read from ``homes``, in order, on first use. For a
    module that became a folder of parts (the homes are its parts) and for a module whose helpers moved."""

    def __getattr__(name: str):
        if not name.startswith("__"):
            for home in homes:
                try:
                    return getattr(importlib.import_module(home), name)
                except AttributeError:
                    pass
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__


class _OldPaths(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if new_path(name) else None

    def create_module(self, spec):
        module = importlib.import_module(new_path(spec.name))
        spec.loader_state = module.__spec__  # the import system puts this spec on the module: keep the module's own
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state


def install() -> None:
    if not any(isinstance(finder, _OldPaths) for finder in sys.meta_path):
        sys.meta_path.insert(0, _OldPaths())

"""A module that answers for names of other modules through ``__getattr__`` (``_aliases.names_of``) also imports those names
under ``if TYPE_CHECKING:`` and lists them in ``__all__``, so a type checker and an editor see the real types. At run time
nothing changes: ``__getattr__`` still imports a home on first use.

Checked here: each name imported for type checkers is the object a run gets, and a plain import does not bind it;
``__all__`` is the module's own public names and those names; every public name of a home is among them. A home whose
names the old module only imported (shared helpers such as ``polisys.tool_kind``) still answers at run time, and is not
part of the module's own names.
"""

import ast
import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

import polisys

ROOT = Path(polisys.__file__).parent
FORWARDERS = (
    "polisys.runtime",
    "polisys.package",
    "polisys.checks.rules",
    "polisys.compile.validate",
    "polisys.sources.intake",
    "polisys.experimental.finish.ledger",
    "polisys.hooks",
    "polisys.guidance.work_method",
)
IMPORTED_ONLY = {"polisys.tool_kind", "polisys.values", "polisys.checks.facts"}


def _tree(module):
    base = ROOT.parent / module.replace(".", "/")
    path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    return ast.parse(path.read_text(encoding="utf-8"))


def _defined(module):
    """The public names the module defines at the top level."""
    found = []
    for node in _tree(module).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append(node.name)
        elif isinstance(node, ast.Assign):
            found += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.append(node.target.id)
    return [name for name in found if not name.startswith("_")]


def _offered(module):
    """The names a home offers: its ``__all__``, or the public names it defines."""
    for node in _tree(module).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets):
            return list(ast.literal_eval(node.value))
    return _defined(module)


def _homes(mod):
    return inspect.getclosurevars(mod.__getattr__).nonlocals["homes"]


def _for_type_checkers(module, homes):
    """name -> home, for the names the module imports from its homes under ``if TYPE_CHECKING:``."""
    out = {}
    for node in _tree(module).body:
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            for inner in node.body:
                if isinstance(inner, ast.ImportFrom) and inner.module in homes:
                    out.update({alias.asname or alias.name: inner.module for alias in inner.names})
    return out


@pytest.mark.parametrize("module", FORWARDERS)
def test_a_name_for_type_checkers_is_the_object_a_run_gets(module):
    mod = importlib.import_module(module)
    typed = _for_type_checkers(module, _homes(mod))
    assert typed
    for name, home in typed.items():
        assert getattr(mod, name) is getattr(importlib.import_module(home), name), f"{module}.{name}"


def test_a_plain_import_binds_none_of_the_names_for_type_checkers():
    typed = {m: sorted(_for_type_checkers(m, _homes(importlib.import_module(m)))) for m in FORWARDERS}
    code = (
        "import importlib, json, sys\n"
        "typed = json.loads(sys.argv[1])\n"
        "print(json.dumps({m: sorted(set(names) & set(vars(importlib.import_module(m)))) for m, names in typed.items()}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, json.dumps(typed)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT.parent)},
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {m: [] for m in FORWARDERS}


@pytest.mark.parametrize("module", FORWARDERS)
def test_all_lists_the_own_names_and_every_public_name_of_a_home(module):
    mod = importlib.import_module(module)
    homes = _homes(mod)
    parts = {home.rsplit(".", 1)[1] for home in homes if home.startswith(module + ".")}
    expected = set(_defined(module)) | set(_for_type_checkers(module, homes))
    assert len(mod.__all__) == len(set(mod.__all__)), f"{module}.__all__ lists a name twice"
    assert set(mod.__all__) == expected
    for home in homes:
        if home in IMPORTED_ONLY:
            continue
        missing = sorted(set(_offered(home)) - expected - parts)
        assert not missing, f"{home} has public names that {module} does not import for type checkers: {missing}"

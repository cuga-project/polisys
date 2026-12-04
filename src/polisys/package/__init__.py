"""The policy model (``model``) and the policy package file (``files``): load, save, convert.

    from polisys.package import load_package
"""

from typing import TYPE_CHECKING

from polisys._aliases import names_of

# The names of ``files``, read on first use: ``polisys.package`` was that module before the folders existed.
__getattr__ = names_of(__name__, "polisys.package.files")

if TYPE_CHECKING:  # the same names for type checkers and editors; a run gets them from ``__getattr__``, on first use
    from polisys.package.files import (
        BUILD_KEYS, GRAPH_GLOBAL_KEYS, GRAPH_KEYS, GRAPH_PROCEDURE_KEYS, exception_links, from_build, from_store_graph,
        load_package, obligations_from_package, procedure_dicts, rule_class, rule_level, runtime_rules, save_package,
        to_build, to_store_graph,
    )

__all__ = [
    "BUILD_KEYS", "GRAPH_GLOBAL_KEYS", "GRAPH_KEYS", "GRAPH_PROCEDURE_KEYS", "exception_links", "from_build",
    "from_store_graph", "load_package", "obligations_from_package", "procedure_dicts", "rule_class", "rule_level",
    "runtime_rules", "save_package", "to_build", "to_store_graph",
]

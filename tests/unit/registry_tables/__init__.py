"""The registry tables of ``test_process_registry.py``, one module per package of processes.

Each module of this package defines ``PROCESS_MODULES`` (the modules of the package that define
processes) and ``EXPECTED`` (registry key -> ``(name, provenance, grid)``). A line that adds
processes adds its own module here and edits no other table. The tables are merged in module-name
order; a key or a process module listed twice is an error.
"""

from __future__ import annotations

import importlib
import pkgutil

__all__ = ["EXPECTED", "PROCESS_MODULES", "merge_tables"]


def merge_tables(
    tables: list[tuple[str, tuple[str, ...], dict[str, tuple[str, str, str]]]],
) -> tuple[tuple[str, ...], dict[str, tuple[str, str, str]]]:
    """Merge ``(table, PROCESS_MODULES, EXPECTED)`` triples in the given order; a duplicate is an error."""
    modules: dict[str, str] = {}
    expected: dict[str, tuple[str, str, str]] = {}
    owner: dict[str, str] = {}
    for table, mods, exp in tables:
        for m in mods:
            if m in modules:
                raise ValueError(f"process module {m!r} listed in {modules[m]!r} and {table!r}")
            modules[m] = table
        for key, row in exp.items():
            if key in owner:
                raise ValueError(f"registry key {key!r} listed in {owner[key]!r} and {table!r}")
            owner[key] = table
            expected[key] = row
    return tuple(modules), expected


def _tables() -> list[tuple[str, tuple[str, ...], dict[str, tuple[str, str, str]]]]:
    out = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        mod = importlib.import_module(f"{__name__}.{info.name}")
        out.append((info.name, tuple(mod.PROCESS_MODULES), dict(mod.EXPECTED)))
    return out


PROCESS_MODULES, EXPECTED = merge_tables(_tables())

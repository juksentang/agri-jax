"""Host-side: the names of the reference data under the data directory (``--data-dir`` /
``AGRI_JAX_DATA``), which is kept outside the repository.

The code names each reference table, treatment set and run folder by a descriptive name (for example
the table ``soil_props_on``, the set ``maize_n`` or the folder ``n/runs_plain_on``). A data directory
whose files carry other names maps them in ``<data-dir>/layout.json``, a JSON object
``{"<name used here>": "<name on disk>"}``; a name it does not list is its own name on disk. The
mapping only renames: every file is read as it is.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

__all__ = ["LAYOUT_FILE", "data_name", "data_path", "public_keys"]

#: the mapping file of a data directory
LAYOUT_FILE = "layout.json"


@functools.lru_cache(maxsize=16)
def _layout(root: str) -> dict[str, str]:
    p = Path(root) / LAYOUT_FILE
    if not p.is_file():
        return {}
    try:
        table = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{p}: not valid JSON ({e})") from e
    if not isinstance(table, dict) or not all(isinstance(v, str) for v in table.values()):
        raise ValueError(f"{p}: expected a JSON object of names")
    return {str(k): v for k, v in table.items()}


def data_name(data_dir: str | os.PathLike[str], name: str) -> str:
    """The on-disk name of ``name`` (a table suffix, a set key or a relative path) under ``data_dir``."""
    return _layout(str(Path(data_dir).expanduser().resolve())).get(name, name)


def data_path(data_dir: str | os.PathLike[str], name: str | os.PathLike[str]) -> Path:
    """``data_dir`` joined with the on-disk path of the relative path ``name``."""
    return Path(data_dir) / data_name(data_dir, Path(name).as_posix())


def public_keys(data_dir: str | os.PathLike[str], table: dict[str, object]) -> dict[str, object]:
    """``table`` (for example a set file read from ``data_dir``) with each of its keys that the layout
    maps also under the name used here."""
    layout = _layout(str(Path(data_dir).expanduser().resolve()))
    return {**table, **{k: table[v] for k, v in layout.items() if v in table}}

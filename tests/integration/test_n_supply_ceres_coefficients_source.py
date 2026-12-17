"""Every coefficient of the computed P10 producer (``MZ_NFACTO`` and the ``XNF``/``NPOOL`` lines)
equals the literal in the DSSAT-CSM v4.8.6.0 source it cites, and no coefficient name is declared both
there and in the crop's plant nitrogen coefficients (each coefficient is declared once).

The Fortran is read from the pristine source tree (``AGRI_JAX_DSSAT_SRC``, default
``$AGRI_JAX_DATA/n/dssat486_src``; its ``MZ_CERES.for`` line count is asserted), never from the engine's
``source``, whose dump patches shift the line numbers. Skips (``allow_skip``) when that tree is absent
(it is not part of the repository); the declared-once check runs without it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE, dscsm_paths
from agrijax.processes.crop.ceres_maize.n_coefficients import coefficient_table as crop_table
from agrijax.processes.crop.ceres_maize.nfacto_coefficients import coefficient_table

DATA = Path(os.environ.get("AGRI_JAX_DATA", "~/agri_jax_data")).expanduser()
#: the pristine DSSAT-CSM v4.8.6.0 source tree, whose line numbers the citations give (the engine's own
#: ``source`` carries the dump patches, which shift ``MZ_CERES.for``)
SOURCE = Path(os.environ.get("AGRI_JAX_DSSAT_SRC", str(DATA / "n" / "dssat486_src"))).expanduser()
#: the engine's data directory (``Data/...`` rows: the species file of the run)
DATA_DIR = dscsm_paths(Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser())[1]
#: line count of the pristine ``Plant/CERES-Maize/MZ_CERES.for``
PRISTINE_MZ_CERES_LINES = 1161
_NUM = re.compile(r"(?<![A-Za-z_0-9])(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+|\d+)")
_SKIP = pytest.mark.skipif(
    not (SOURCE / "Plant" / "CERES-Maize").is_dir(),
    reason=f"pristine DSSAT-CSM source not found under {SOURCE}",
)
_ALLOW = pytest.mark.allow_skip(
    reason="needs the pristine DSSAT-CSM v4.8.6.0 source tree (not in the repository)"
)

ROWS = coefficient_table()


def _path(rel: str) -> Path:
    return DATA_DIR / rel.removeprefix("Data/") if rel.startswith("Data/") else SOURCE / rel


@_ALLOW
@_SKIP
def test_source_is_the_pristine_tree() -> None:
    text = (SOURCE / "Plant" / "CERES-Maize" / "MZ_CERES.for").read_text(errors="replace")
    assert len(text.splitlines()) == PRISTINE_MZ_CERES_LINES, SOURCE


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


@_ALLOW
@_SKIP
@pytest.mark.parametrize("row", ROWS, ids=[r["path"] for r in ROWS])
def test_default_equals_cited_literal(row) -> None:
    line = _path(row["file"]).read_text(errors="replace").splitlines()[int(row["line"]) - 1]
    assert line[:1] not in "!cC*", f"{row['source']} is a comment line: {line!r}"
    assert _norm(row["fortran"]) in _norm(line.split("!")[0]), (row["source"], line.strip(), row["fortran"])
    assert float(row["value"]) in [float(x) for x in _NUM.findall(row["fortran"])], row["path"]


def test_no_name_declared_in_both_modules() -> None:
    mine = {r["path"].rsplit(".", 1)[-1] for r in ROWS}
    crop = {r["path"].rsplit(".", 1)[-1] for r in crop_table()}
    assert not mine & crop, sorted(mine & crop)
    # and no cited statement is declared by both (a literal of one line belongs to one slot)
    s_mine = {(r["file"], r["line"]) for r in ROWS}
    s_crop = {(r["file"], r["line"]) for r in crop_table()}
    assert not s_mine & s_crop, sorted(s_mine & s_crop)

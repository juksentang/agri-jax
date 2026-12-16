"""Every CERES-Maize plant nitrogen coefficient equals the literal in the DSSAT-CSM source it cites.

For each row of :func:`agrijax.processes.crop.ceres_maize.n_coefficients.coefficient_table` the cited
line (``Plant/CERES-Maize/MZ_GROSUB.for``, ``MZ_NUPTAK.for``, ``MZ_ROOTS.for`` or the species file
``Data/Genotype/MZCER048.SPE`` of DSSAT-CSM v4.8.6.0) must hold the quoted statement (case and
whitespace aside, trailing ``!`` comments dropped) and the coefficient's default must be one of its
numeric literals. The species-file values are also checked
against the ``*NITROGEN PARAMETERS`` reads of ``MZ_GROSUB`` (their order is the file's order).

The Fortran is read from the pristine source tree (``AGRI_JAX_DSSAT_SRC``, default
``$AGRI_JAX_DATA/n/dssat486_src``; its ``MZ_CERES.for`` line count is asserted), never from the engine's
``source``, whose dump patches shift the line numbers; the species file from the engine's data
directory (the file of the run). Skips (``allow_skip``) when the pristine tree is absent (it is not
part of the repository).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE, dscsm_paths
from agrijax.processes.crop.ceres_maize.n_coefficients import coefficient_table

DATA = Path(os.environ.get("AGRI_JAX_DATA", "~/agri_jax_data")).expanduser()
#: the pristine DSSAT-CSM v4.8.6.0 source tree, whose line numbers the citations give (the engine's own
#: ``source`` carries the dump patches, which shift ``MZ_CERES.for``)
SOURCE = Path(os.environ.get("AGRI_JAX_DSSAT_SRC", str(DATA / "n" / "dssat486_src"))).expanduser()
#: the engine's data directory (``Data/...`` rows: the species file of the run)
DATA_DIR = dscsm_paths(Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser())[1]
#: line count of the pristine ``Plant/CERES-Maize/MZ_CERES.for``
PRISTINE_MZ_CERES_LINES = 1161
_NUM = re.compile(r"(?<![A-Za-z_0-9])(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+|\d+)")

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs the pristine DSSAT-CSM v4.8.6.0 source tree (not in the repository)"
    ),
    pytest.mark.skipif(
        not (SOURCE / "Plant" / "CERES-Maize").is_dir(),
        reason=f"pristine DSSAT-CSM source not found under {SOURCE}",
    ),
]

ROWS = coefficient_table()


def _path(rel: str) -> Path:
    return DATA_DIR / rel.removeprefix("Data/") if rel.startswith("Data/") else SOURCE / rel


def test_source_is_the_pristine_tree() -> None:
    text = (SOURCE / "Plant" / "CERES-Maize" / "MZ_CERES.for").read_text(errors="replace")
    assert len(text.splitlines()) == PRISTINE_MZ_CERES_LINES, SOURCE


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def _line(rel: str, lineno: int) -> str:
    return _path(rel).read_text(errors="replace").splitlines()[lineno - 1]


@pytest.mark.parametrize("row", ROWS, ids=[r["path"] for r in ROWS])
def test_default_equals_cited_literal(row) -> None:
    assert row["ref_version"] == "dssat-4.8.6.0"
    line = _line(row["file"], int(row["line"]))
    assert line[:1] not in "!cC*", f"{row['source']} is a comment line: {line!r}"
    assert _norm(row["fortran"]) in _norm(line.split("!")[0]), (row["source"], line.strip(), row["fortran"])
    literals = [float(x) for x in _NUM.findall(row["fortran"])]
    assert float(row["value"]) in literals, (row["path"], row["value"], row["fortran"])


def test_species_rows_are_the_nitrogen_section_in_read_order() -> None:
    spe = [r for r in ROWS if r["file"].endswith("MZCER048.SPE")]
    names = [r["fortran"].split()[0] for r in spe]
    assert names == ["TMNC", "TANCE", "RCNP", "RANCE", "CTCNP1", "CTCNP2"]
    lines = _path(spe[0]["file"]).read_text(errors="replace").splitlines()
    head = next(i for i, ln in enumerate(lines, 1) if ln.startswith("*NITROGEN"))
    assert [int(r["line"]) for r in spe] == list(range(head + 1, head + 7))
    grosub = (SOURCE / "Plant/CERES-Maize/MZ_GROSUB.for").read_text(errors="replace")
    order = [m.group(1) for m in re.finditer(r"READ\(C80,'\(9X,F8\.\d\)',IOSTAT=ERR\)\s+(\w+)", grosub)]
    assert order[: len(names)] == names

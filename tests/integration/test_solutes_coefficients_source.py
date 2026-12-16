"""Every coefficient of the inorganic soil nitrogen (:mod:`agrijax.processes.solutes.coefficients`)
equals a literal of the DSSAT-CSM v4.8.6.0 source statement it quotes, on the line it cites, in the
pristine source tree.

For each row the cited line of the tree (``AGRI_JAX_DSSAT_SRC``, default
``<data-dir>/n/dssat486_src``) must hold the quoted statement (case and whitespace aside, trailing
``!`` comments dropped), must not be a comment line, and the coefficient's default (its magnitude
for negative values) must be one of the numeric literals of that statement. Also against the tree:

* the record ``OxLayerType`` (``Utilities/ModuleDefs.for:268-275``) has exactly the 12 fields of the
  fixture the oxidation layer's carried state is pinned to (``tests/unit/test_solutes_oxlayer.py``);
* ``SOILDYN``'s defaults of the soil chemistry the records cite (``BD`` 1.2, ``PH`` 7 outside
  ``(1, 10]``, ``CEC`` 15.5, ``ADCOEF`` 0; ``SOILDYN.for:510-560``) and its estimate of a missing
  organic carbon (``SOILDYN.for:676, 702``), and the the soil-nitrogen season test harness reads ``DSSAT48.INP`` with the same
  defaults;
* the fertiliser types with an inhibitor that the the soil-nitrogen season test harness refuses (``INHIBITOR_FERTYPES``) are
  exactly those of the reference's ``FERCH048.SDA`` (``<engine>/source/Data/StandardData``, the
  engine of ``agrijax.port.run_fortran``) with ``UIEFF`` or ``NIEFF`` above the threshold of
  ``Management/Fert_Place.for:485, 497``.

Skips (``allow_skip``) when the source tree is absent (it is not part of the repository).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import solutes_season_harness as harness

from agrijax.core.coefficients import coefficient_table
from agrijax.processes.solutes.coefficients import SOILNI_COEFFICIENTS

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT-CSM v4.8.6.0 source tree (not in the repository)")

_NUM = re.compile(r"(?<![A-Za-z_0-9])(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)")
ROWS = coefficient_table(SOILNI_COEFFICIENTS)
#: the fields of OxLayerType (Utilities/ModuleDefs.for:268-275), as the oxidation layer's fixture
OXLAYER_TYPE_FIELDS = (
    "IBP", "OXU", "OXH4", "OXN3", "OXLT", "OXMIN4", "OXMIN3", "DLTOXU", "DLTOXH4", "DLTOXN3", "ALGACT",
    "DAILYCALC",
)  # fmt: skip
#: SOILDYN's defaults of the soil chemistry: (line, statement)
SOILDYN_DEFAULTS = (
    (510, "IF (BD(L) .LT. 0.001) THEN"),
    (511, "BD(L) = 1.2"),
    (523, "IF (PH(L) .LE. 1.0 .OR. PH(L) .GT. 10.0) THEN"),
    (524, "PH(L) = 7.0"),
    (535, "IF (CEC(L) .LE. 0.0) THEN"),
    (536, "CEC(L) = 15.5"),
    (559, "IF (ADCOEF(L) .LE. 0.0) THEN"),
    (560, "ADCOEF(L) = 0.0"),
)

#: SOILDYN's estimate of a missing organic carbon: (line, statement)
SOILDYN_OC_ESTIMATE = (
    (676, "IF (OC(L) .LT. 1.E-3 .AND. ISWWAT == 'Y') THEN"),
    (702, "OC(L) = (0.15 * (CLAY(L) + SILT(L)) + 0.69) / 10."),
)


@pytest.fixture(scope="module")
def source(data_dir: Path) -> Path:
    root = Path(os.environ.get("AGRI_JAX_DSSAT_SRC", str(data_dir / "n" / "dssat486_src"))).expanduser()
    if not (root / "Soil" / "Inorganic_N" / "SOILNI.for").is_file():
        pytest.skip(f"no DSSAT-CSM v4.8.6.0 source under {root}")
    return root


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def _lines(root: Path, rel: str) -> list[str]:
    return (root / rel).read_text(encoding="latin-1").replace("\r\n", "\n").splitlines()


def test_every_coefficient_cites_a_statement() -> None:
    assert len(ROWS) >= 70
    for r in ROWS:
        assert r["fortran"], r["path"]
        assert "DSSAT-CSM v4.8.6.0" in r["source"], r["path"]


@pytest.mark.parametrize("row", ROWS, ids=[r["path"] for r in ROWS])
def test_default_equals_cited_fortran_literal(row, source: Path) -> None:
    assert row["ref_version"] == "dssat-4.8.6.0", row["path"]
    where = f"{row['file']}:{row['line']}"
    line = _lines(source, row["file"])[int(row["line"]) - 1]
    assert line[:1] not in "!cC*", f"{where} is a comment line: {line!r}"
    code = line.split("!")[0]
    assert _norm(row["fortran"]) in _norm(code), f"{where}: {line.strip()!r} lacks {row['fortran']!r}"
    lits = {float(m) for m in _NUM.findall(row["fortran"])}
    assert abs(float(row["value"])) in lits, (where, row["value"], sorted(lits))


def test_oxlayer_type_fields(source: Path) -> None:
    lines = _lines(source, "Utilities/ModuleDefs.for")
    assert _norm(lines[267]) == _norm("TYPE OxLayerType")
    assert _norm(lines[274]) == _norm("END TYPE OxLayerType")
    names: list[str] = []
    for ln in lines[268:274]:
        decl = ln.split("!")[0].strip()
        names += [n.strip().upper() for n in re.sub(r"^(INTEGER|REAL|LOGICAL)\s+", "", decl).split(",")]
    assert tuple(names) == OXLAYER_TYPE_FIELDS


def test_soildyn_defaults(source: Path) -> None:
    lines = _lines(source, "Soil/SoilUtilities/SOILDYN.for")
    for lineno, statement in SOILDYN_DEFAULTS:
        assert _norm(statement) in _norm(lines[lineno - 1].split("!")[0]), (lineno, lines[lineno - 1])

    assert (harness.PH_MIN, harness.PH_MAX, harness.PH_DEFAULT, harness.CEC_DEFAULT) == (1.0, 10.0, 7.0, 15.5)
    for lineno, statement in SOILDYN_OC_ESTIMATE:
        assert _norm(statement) in _norm(lines[lineno - 1].split("!")[0]), (lineno, lines[lineno - 1])
    assert (harness.OC_MIN, harness.OC_TEXTURE, harness.OC_BASE, harness.OC_DIV) == (1e-3, 0.15, 0.69, 10.0)


#: the inhibitor tests of Fert_Place (line, statement)
FERT_PLACE_INHIBITORS = (
    (485, "IF (FertFile(FerType) % UIEFF .GT. 1.E-6) THEN"),
    (497, "IF (FertFile(FerType) % NIEFF .GT. 1.E-6) THEN"),
)


def test_inhibitor_fertiliser_types(source: Path) -> None:
    lines = _lines(source, "Management/Fert_Place.for")
    for lineno, statement in FERT_PLACE_INHIBITORS:
        assert _norm(statement) in _norm(lines[lineno - 1].split("!")[0]), (lineno, lines[lineno - 1])
    from agrijax.port import run_fortran

    fert = run_fortran.DSSAT_ENGINE / "source" / "Data" / "StandardData" / "FERCH048.SDA"
    if not fert.is_file():
        pytest.skip(f"no {fert}")
    assert harness.INHIBITOR_EFF_MIN == 1e-6
    assert harness.inhibitor_fertypes(fert) == harness.INHIBITOR_FERTYPES

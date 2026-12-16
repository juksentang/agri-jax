"""Every coefficient of ``SOILDYN``'s texture defaults and texture estimate of a missing organic carbon
in :data:`agrijax.io.dssat.native_n.DSSAT_N_INPUT` (0.15, 0.69, 10, 30, 100.001, -0.001, 100 and the
1e-3 threshold) equals a literal of the DSSAT-CSM v4.8.6.0 statement it cites, on its line of the
pristine source tree.

For each coefficient the cited line of the tree (``AGRI_JAX_DSSAT_SRC``, default
``<data-dir>/n/dssat486_src``) lies in ``SOILDYN``, is not a comment line, names the variables the
coefficient acts on, and holds the coefficient's value (its magnitude for negative values) as a numeric
literal of its statement (fixed-form continuation lines included). No statement is quoted in the
repository: the check reads the tree at test time.

Skips (``allow_skip``) when the source tree is absent (it is not part of the repository).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_dssat_native_coefficients_source import _code, _lines, _numbers, _unit_at

from agrijax.core.coefficients import iter_coefficients
from agrijax.io.dssat.native_n import DSSAT_N_INPUT, SOILDYN_FOR

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT-CSM v4.8.6.0 source tree (not in the repository)")

#: the texture and organic-carbon coefficients and the variables their statement must name
SOILDYN_TEXTURE_OC = {
    "texture_sum_max": ("CLAY(L)", "SILT(L)", "SAND(L)", ".GT."),
    "texture_low": ("CLAY(L)", ".LE."),
    "texture_high": ("CLAY(L)", ".GT."),
    "clay_default": ("CLAY(L)",),
    "clay_cap": ("CLAY(L)", "SILT(L)", ".GT."),
    "silt_default": ("SILT(L)",),
    "silt_cap": ("SILT(L)", "CLAY(L)", ".GT."),
    "oc_missing": ("OC(L)", ".LT.", "ISWWAT"),
    "oc_texture_slope": ("OC(L)", "CLAY(L)", "SILT(L)"),
    "oc_texture_base": ("OC(L)", "CLAY(L)", "SILT(L)"),
    "oc_texture_div": ("OC(L)", "CLAY(L)", "SILT(L)"),
}
ROWS = [
    (p, f.metadata["provenance"], v)
    for p, f, v in iter_coefficients(DSSAT_N_INPUT)
    if p in SOILDYN_TEXTURE_OC
]


@pytest.fixture(scope="module")
def source(data_dir: Path) -> Path:
    root = Path(os.environ.get("AGRI_JAX_DSSAT_SRC", str(data_dir / "n" / "dssat486_src"))).expanduser()
    if not (root / SOILDYN_FOR).is_file():
        pytest.skip(f"no DSSAT-CSM v4.8.6.0 source under {root}")
    return root


def test_every_texture_coefficient_is_declared() -> None:
    assert sorted(p for p, _, _ in ROWS) == sorted(SOILDYN_TEXTURE_OC)
    for p, prov, _ in ROWS:
        assert (
            prov.ref_version == "dssat-4.8.6.0" and prov.file == SOILDYN_FOR and prov.routine == "SOILDYN"
        ), p


@pytest.mark.parametrize(("path", "prov", "value"), ROWS, ids=[r[0] for r in ROWS])
def test_default_equals_cited_fortran_literal(path: str, prov, value: float, source: Path) -> None:
    lines = _lines(source / prov.file)
    where = f"{prov.file}:{prov.line}"
    line = lines[prov.line - 1]
    assert line[:1] not in "!cC*" and not line.lstrip().startswith("!"), (
        f"{where} is a comment line: {line!r}"
    )
    assert _unit_at(lines, prov.line) == "SOILDYN", where
    code = _code(lines, prov.line)
    flat = code.replace(" ", "").upper()
    for name in SOILDYN_TEXTURE_OC[path]:
        assert name.replace(" ", "") in flat, f"{where}: {line.strip()!r} lacks {name!r} ({path})"
    assert abs(float(value)) in _numbers(code), (path, value, where, sorted(_numbers(code)))

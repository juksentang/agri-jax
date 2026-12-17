"""The residue refusal names the residue processes only for a residue that is applied (``RAMT > 0``):
a level whose rows all carry no amount adds nothing (``OM_Place``) and is refused as not validated; a
row without an amount does not decide whether a level leaves residue on the surface. Synthetic FileX
(``tests/fixtures/dssat/n/NTST9001.MZX``, residue amounts edited), no data."""

from __future__ import annotations

from pathlib import Path

import pytest

from agrijax.io.dssat import read_filex
from agrijax.io.dssat.native_management import unsupported_features
from agrijax.io.dssat.native_n import read_fertilizer_materials

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
#: treatment 6 applies residue level 1 (one row, 1000 kg/ha incorporated at 15 cm); treatment 13
#: level 2 (RE003 2000 kg/ha half on the surface, then RE001 500 kg/ha without a depth)
APPLIED, HALF_SURFACE = 6, 13
NO_AMOUNT = "without an amount (RAMT = 0 on every row)"
PROCESSES = "organic residue applications (MR level; SoilOrg residue, mulch, SOILDYN)"
SURFACE = "applied residue left on the surface"


def _x(tmp: Path, *edits: tuple[str, str]) -> dict:
    s = (FIX / "NTST9001.MZX").read_text()
    for a, b in edits:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    p = tmp / "NTST9001.MZX"
    p.write_text(s)
    return read_filex(p)


def _why(x: dict, trno: int, nitrogen: str) -> list[str]:
    return unsupported_features(
        x, trno, nitrogen=nitrogen, fertilizer_materials=read_fertilizer_materials(FIX / "FERCH_TEST.SDA")
    )


@pytest.mark.parametrize("nitrogen", ["off", "ceres"])
def test_a_level_without_an_amount_is_refused_without_naming_the_processes(tmp_path: Path, nitrogen) -> None:
    x = _x(tmp_path, (" 1 90095 RE001  1000", " 1 90095 RE001     0"))
    why = _why(x, APPLIED, nitrogen)
    assert len(why) == 1 and NO_AMOUNT in why[0] and "MR = 1" in why[0]
    assert not any(PROCESSES in w or SURFACE in w for w in why)


def test_an_applied_level_names_the_processes(tmp_path: Path) -> None:
    x = _x(tmp_path)
    assert any(PROCESSES in w for w in _why(x, APPLIED, "off"))
    assert not any(NO_AMOUNT in w for w in _why(x, APPLIED, "off"))
    assert any(SURFACE in w for w in _why(x, HALF_SURFACE, "ceres"))


def test_a_surface_row_without_an_amount_does_not_refuse_the_surface(tmp_path: Path) -> None:
    """Level 2 with its half-surface row at RAMT = 0 and its second row incorporated at 20 cm: the
    residue applied is incorporated only, so the refusal is not the surface mulch's."""
    x = _x(
        tmp_path,
        (" 2 90095 RE003  2000   -99   -99   -99    50", " 2 90095 RE003     0   -99   -99   -99    50"),
        (
            " 2 90100 RE001   500   0.8   -99   -99   -99    20",
            " 2 90100 RE001   500   0.8   -99   -99   100    20",
        ),
    )
    why = _why(x, HALF_SURFACE, "ceres")
    assert not any(SURFACE in w for w in why), why
    assert not any(NO_AMOUNT in w for w in why), why

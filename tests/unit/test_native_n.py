"""The raw nitrogen reads of :mod:`agrijax.io.dssat.native_n` on synthetic fixtures, data-free.

* the soil-file nitrogen columns as ``IPSOIL_Inp`` reads them: ``-99`` kept, the failed ``SADC`` read
  that sets every earlier layer to ``-99``, no ``SADC`` column -> 0, ``SLNF`` outside ``[0, 1]`` or
  missing -> 1, an ``SLNF`` that does not read stops;
* :func:`soil_n_properties`: ``INSOIL``'s and ``SOILDYN``'s defaults of ``BD``, ``PH``, ``CEC``,
  ``ADCOEF`` and the ``DSSAT48.INP`` round trip (hand values); ``SOILDYN``'s texture defaults and its
  texture estimate of a missing ``OC`` on a soil file without ``SLOC`` (``NTEST_NOOC.SOL``), a present
  ``OC`` unchanged;
* the initial ``NO3``/``NH4`` as ``SoilNi_init`` reads them (layer matching, the ``-99`` -> 0.01 rule,
  the print widths by magnitude), no layers and no level;
* the initial residue as ``SoilOrg_init`` reads it;
* ``RESCH``-format tables (a synthetic file, not the DSSAT one): the read, ``IPSOIL``'s lookup by crop
  and residue type, its unit and missing-value rules and its defaults for a missing file, a missing
  version and an unknown crop;
* the ``FERCH048.SDA`` rows of the fixture (NO3 / NH4 / urea shares, element flags, inhibitors,
  controlled release) and the applications of a FileX level (``F5.0`` amounts, the day-loop rule);
* the ``*RESIDUES`` level as ``OM_Place`` reads it back (``IPRES``'s defaults: a depth without an
  incorporation percentage is 100 %, an incorporated residue at least 15 cm deep, a missing nitrogen
  content the type's ``SCN``; format 79's widths).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from agrijax.io.dssat import read_filex, read_sol
from agrijax.io.dssat.native_n import (
    DSSAT_RESIDUE_INPUT,
    fertilizer_applications,
    initial_mineral_n,
    initial_residue,
    ipsoil,
    read_fertilizer_materials,
    read_residue_table,
    residue_applications,
    residue_option,
    soil_n_properties,
    sol_n_columns,
    yrdoy_add,
)
from agrijax.io.dssat.native_soil import native_soil

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
F = np.float32


@pytest.fixture(scope="module")
def profiles():
    return read_sol(FIX / "NTEST.SOL", dssat_spans=True)


@pytest.fixture(scope="module")
def fx():
    return read_filex(FIX / "NTST9001.MZX")


def _f(*v: float) -> np.ndarray:
    return np.asarray(v, dtype=F)


# ------------------------------------------------------------------------------ soil file
def test_sol_columns_as_read(profiles) -> None:
    c = sol_n_columns(profiles["NT00000001"])
    np.testing.assert_array_equal(c.zlayr, _f(5, 15, 30, 60, 100))
    np.testing.assert_array_equal(c.bd, _f(1.30, 0.0, -99, 1.50, 1.55))
    np.testing.assert_array_equal(c.oc, _f(1.20, 0.80, 0.50, -99, 0.10))
    np.testing.assert_array_equal(c.totn, _f(0.12, 0.08, -99, 0.03, 0.02))
    np.testing.assert_array_equal(c.ph, _f(6.5, -99, 11.0, 0.5, 10.0))
    np.testing.assert_array_equal(c.cec, _f(12.0, 0.0, -99, 25.0, 30.5))
    np.testing.assert_array_equal(c.adcoef, _f(0.50, 0.20, 0.0, -99, 1.0))
    np.testing.assert_array_equal(c.clay, _f(20, 20, 20, 20, 20))
    np.testing.assert_array_equal(c.silt, _f(30, 30, 30, 30, 30))
    assert c.slnf == F(1.0)  # 1.50 is outside [0, 1]


def test_sol_without_sadc_and_slnf(profiles) -> None:
    c = sol_n_columns(profiles["NT00000002"])
    np.testing.assert_array_equal(c.adcoef, _f(0, 0))  # no SADC column: ADCOEF = 0
    assert c.slnf == F(1.0)  # SLNF -99


def test_failed_sadc_read_sets_the_earlier_layers_missing(profiles) -> None:
    p = profiles["NT00000003"]
    assert p.unread == {"SADC": [2]}
    c = sol_n_columns(p)
    np.testing.assert_array_equal(c.adcoef, _f(-99, -99, -99, 0.30))
    assert c.slnf == F(0.8)


def test_slnf_that_does_not_read_stops(profiles) -> None:
    p = copy.deepcopy(profiles["NT00000002"])
    p.surface["SLNF"] = ""
    with pytest.raises(ValueError, match="SLNF"):
        sol_n_columns(p)


def test_soil_properties_defaults(profiles) -> None:
    p = profiles["NT00000001"]
    s = native_soil(p, "3")  # the soil file's own layers: LMATCH is the identity
    q = soil_n_properties(sol_n_columns(p), s)
    np.testing.assert_array_equal(q.bd, _f(1.30, 1.2, 1.2, 1.50, 1.55))  # INSOIL: not positive -> 1.2
    # present OC unchanged; the missing one of 30-60 cm is SOILDYN's texture estimate (SOILDYN.for:702,
    # REAL*4): (0.15 * (20 + 30) + 0.69) / 10 = 0.81900007
    np.testing.assert_array_equal(q.oc, _f(1.2, 0.8, 0.5, 0.81900007, 0.1))
    np.testing.assert_array_equal(q.oc_estimated, [False, False, False, True, False])
    np.testing.assert_array_equal(q.clay, _f(20, 20, 20, 20, 20))  # valid texture: unchanged
    np.testing.assert_array_equal(q.silt, _f(30, 30, 30, 30, 30))
    np.testing.assert_array_equal(q.totn, _f(0.12, 0.08, -9.0, 0.03, 0.02))  # INSOIL floor -9
    # -99 -> 7 (INSOIL), 11 and 0.5 -> 7 (SOILDYN, outside (1, 10]), 10 kept
    np.testing.assert_array_equal(q.ph, _f(6.5, 7.0, 7.0, 7.0, 10.0))
    np.testing.assert_array_equal(q.cec, _f(12.0, 15.5, 15.5, 25.0, 30.5))  # not positive -> 15.5
    np.testing.assert_array_equal(q.adcoef, _f(0.5, 0.2, 0.0, 0.0, 1.0))  # not positive -> 0
    assert q.dmod == F(1.0) and q.nl == 5


def test_soil_properties_on_split_layers(profiles) -> None:
    """``LYRSET2`` splits the 30-60 and 60-100 cm layers; the depth average of ``LMATCH`` and the
    ``F6.2`` print give the value read back."""
    p = profiles["NT00000002"]
    s = native_soil(p, "2")
    q = soil_n_properties(sol_n_columns(p), s)
    assert q.nl == s.nl
    ds = np.asarray(s.ds)
    # layers above 20 cm come from the first soil-file layer, below from the second
    np.testing.assert_array_equal(q.ph, np.where(ds <= 20, F(7.5), F(8.0)))
    np.testing.assert_array_equal(q.cec, np.where(ds <= 20, F(10.0), F(14.0)))


def test_soil_without_organic_carbon() -> None:
    """A soil file without an ``SLOC`` column: every layer's ``OC`` is ``SOILDYN``'s texture estimate
    (SOILDYN.for:674-711) on the texture after its defaults (:627-655; hand values)."""
    ps = read_sol(FIX / "NTEST_NOOC.SOL", dssat_spans=True)
    p = ps["NT00000004"]
    c = sol_n_columns(p)
    np.testing.assert_array_equal(c.oc, _f(-99, -99, -99, -99, -99))  # no column: missing
    q = soil_n_properties(c, native_soil(p, "3"))
    # 20/30 valid; -99/40 -> clay 30 (:636); 60/50 sum > 100.001 -> -99/-99 (:630-631) -> 30/30;
    # 85/-99 -> silt 30 capped to 100 - 85 (:646, :650); -99/80 -> clay 30 capped to 100 - 80 (:636, :640)
    np.testing.assert_array_equal(q.clay, _f(20, 30, 30, 85, 20))
    np.testing.assert_array_equal(q.silt, _f(30, 40, 30, 15, 80))
    # (0.15 * (CLAY + SILT) + 0.69) / 10 in REAL*4 (:702): clay + silt 50, 70, 60, 100, 100
    np.testing.assert_array_equal(q.oc, _f(0.81900007, 1.119, 0.969, 1.569, 1.569))
    assert q.oc_estimated.all()
    # nor texture columns: 30 and 30 (:636, :646) in every layer
    p = ps["NT00000005"]
    q = soil_n_properties(sol_n_columns(p), native_soil(p, "3"))
    np.testing.assert_array_equal(q.clay, _f(30, 30))
    np.testing.assert_array_equal(q.silt, _f(30, 30))
    np.testing.assert_array_equal(q.oc, _f(0.969, 0.969))


def test_oc_printed_zero_is_estimated(profiles) -> None:
    """An ``OC`` that ``DSSAT48.INP`` prints 0.000 (``F5.3``, optempy2k.for:558-560) is below 1e-3 and
    estimated; 5e-4 prints 0.001 and is kept."""
    p = copy.deepcopy(profiles["NT00000001"])
    for oc1, want in ((4e-4, F(0.81900007)), (5e-4, F(0.001)), (0.0, F(0.81900007))):
        p.layers.loc[p.layers.index[0], "SLOC"] = oc1
        q = soil_n_properties(sol_n_columns(p), native_soil(p, "3"))
        assert q.oc[0] == want, (oc1, q.oc[0])


# ------------------------------------------------------------------------ initial conditions
def test_initial_mineral_n(fx, profiles) -> None:
    s = native_soil(profiles["NT00000001"], "3")
    no3, nh4 = initial_mineral_n(fx, 1, s)
    # 5-15 cm: half of 0-10 cm (2.5) and half of 10-30 cm (12.3); 23.47 printed F6.1 -> 23.5
    np.testing.assert_array_equal(no3, _f(2.5, 7.4, 12.3, 0.7, 23.5))
    # a layer overlapping the missing 10-30 cm NH4 is missing -> 0.01; 0 stays 0
    np.testing.assert_array_equal(nh4, _f(0.45, 0.01, 0.01, 0.0, 3.3))
    no3, nh4 = initial_mineral_n(fx, 2, s)  # a level without layer rows: -99 kept -> 0.01
    np.testing.assert_array_equal(no3, np.full(5, F(0.01)))
    np.testing.assert_array_equal(nh4, np.full(5, F(0.01)))
    no3, nh4 = initial_mineral_n(fx, 3, s)  # no level: zero
    assert not no3.any() and not nh4.any()


def test_initial_mineral_n_print_widths(fx, profiles) -> None:
    s = native_soil(profiles["NT00000001"], "3")
    x = copy.deepcopy(fx)
    rows = x["INITIAL CONDITIONS"][1]["rows"]
    for r, v in zip(rows, (0.1234, 5.678, 12.34, 99.96), strict=True):
        r["SNO3"] = v
    no3, _ = initial_mineral_n(x, 1, s)
    # F6.3 below 1, F6.2 below 10, F6.1 above; 5-15 cm is the mean of 0.1234 and 5.678
    mid = F((F(0.1234) * F(5) + F(5.678) * F(5)) / F(10))
    assert no3[0] == F(0.123) and no3[2] == F(5.68) and no3[3] == F(12.3) and no3[4] == F(100.0)
    assert no3[1] == F(f"{float(mid):.2f}")
    rows[0]["SNO3"] = 100.5
    with pytest.raises(ValueError, match="above"):
        initial_mineral_n(x, 1, s)


def test_initial_residue(fx) -> None:
    r = initial_residue(fx, 1)
    assert (r.prev_crop, r.icrt, r.icnod, r.icres, r.icren, r.icrep, r.icrip, r.icrid) == (
        "MZ", F(150), F(0), F(1200), F(0.75), F(0), F(100), F(20),
    )  # fmt: skip
    r = initial_residue(fx, 2)  # all -99: ICRIP -> 100, but no depth -> ICRIP 0
    assert (r.icrt, r.icres, r.icren, r.icrip, r.icrid) == (F(0), F(0), F(0), F(0), F(0))
    r = initial_residue(fx, 3)  # no level
    assert (r.prev_crop, r.icres, r.icrip, r.icrid) == ("  ", F(0), F(0), F(0))
    assert initial_residue(fx, 7).icrip == F(50)


# ------------------------------------------------------------------------------ RESCH
def test_residue_table_rows() -> None:
    t = read_residue_table(FIX / "RESCH_TEST.SDA")
    assert len(t) == 50
    assert [r.restype for r in t[:4]] == ["RE101", "RE201", "RE301", "RE501"]  # RE401 does not read
    assert t[4].restype == "RE001" and t[4].crop is None and t[4].am == F(32.0)  # defaults after


def test_ipsoil_lookup_and_rules() -> None:
    t = read_residue_table(FIX / "RESCH_TEST.SDA")
    z = ipsoil(t, crop="ZZ")  # the first ZZ row
    assert (z.restype, z.am, z.prlig, z.rcn, z.rcp) == ("RE201", F(25), F(0.08), F(1.2), F(0.05))
    # PRCHO, PRCEL rescaled to 1 - PRLIG
    red = F(F(F(1) - F(0.08)) / F(F(0.2) + F(0.7)))
    assert z.prcho == F(F(0.2) * red) and z.prcel == F(F(0.7) * red)
    x = ipsoil(t, crop="XX")  # AM given in ha kg-1
    assert x.am == F(F(0.0003) * F(1e5)) and x.watfac == F(4.0)
    for crop in ("MZ", "YY", "  "):  # unknown, unread or blank: the first row
        assert ipsoil(t, crop=crop).restype == "RE101"
    assert ipsoil(t, restype="RE301").am == x.am
    assert ipsoil(t, restype="RE001").am == F(32.0)  # not in the file: the default rows
    d = ipsoil(t, crop="ZZ")
    assert (d.dminr, d.dsnc, d.rdcho, d.rdcel, d.rdlig) == (F(8.3e-5), F(20), F(0.2), F(0.05), F(0.0095))


def test_ipsoil_defaults_without_a_file(tmp_path: Path) -> None:
    r = ipsoil(read_residue_table(None), crop="MZ")
    assert (r.restype, r.am, r.watfac, r.extfac, r.scn, r.rcn, r.prlig) == (
        "RE001", F(32), F(3.8), F(0.8), F(1.0), F(1.0), F(0.1),
    )  # fmt: skip
    with pytest.raises(FileNotFoundError, match=r"none\.SDA"):  # a file given but absent is not "no file"
        read_residue_table(tmp_path / "none.SDA")
    old = tmp_path / "RESCH047.SDA"
    old.write_text((FIX / "RESCH_TEST.SDA").read_text().replace("4.8.6.0", "4.7.5.0"))
    assert ipsoil(read_residue_table(old), crop="ZZ").restype == "RE001"  # wrong version


# ------------------------------------------------------------------------------ FERCH, FileX
def test_fertilizer_materials() -> None:
    m = read_fertilizer_materials(FIX / "FERCH_TEST.SDA")
    shares = {k: (float(v.no3_pct), float(v.nh4_pct), float(v.urea_pct)) for k, v in m.items()}
    assert shares[1] == (50, 50, 0) and shares[4] == (0, 100, 0) and shares[5] == (0, 0, 100)
    assert shares[27] == (50, 50, 0)
    for k in (1, 4, 5, 27):
        assert m[k].has_n and m[k].uieff == 0 and m[k].nieff == 0 and m[k].nrl50 == 0, k
    assert m[27].has_p and m[27].has_k and not m[1].has_p  # "var" content
    assert m[201].nrl50 > 0 and m[202].uieff > 0 and m[203].nieff > 0


def test_fertilizer_applications(fx) -> None:
    m = read_fertilizer_materials(FIX / "FERCH_TEST.SDA")
    days = [1990090]
    while days[-1] < 1991060:
        days.append(yrdoy_add(days[-1], 1))
    a = fertilizer_applications(fx, 2, days, m)
    assert [(x.yrdoy, x.fertype, x.metfer, x.ferdep, x.anfer) for x in a] == [
        (1990100, 5, 2, F(15), F(60)), (1990110, 5, 2, F(5), F(40)),
    ]  # fmt: skip
    a = fertilizer_applications(fx, 5, days, m)
    assert a[1].anfer == F(33)  # 33.4 printed F5.0
    assert fertilizer_applications(fx, 4, days, m)[0].yrdoy == 1990355
    assert fertilizer_applications(fx, 12, days, m) == []
    x = copy.deepcopy(fx)
    rows = x["FERTILIZERS (INORGANIC)"][2]["rows"]
    rows.reverse()  # the 90110 record first: the 90100 one is never applied (the day loop leaves)
    assert [y.yrdoy for y in fertilizer_applications(x, 2, days, m)] == [1990110]
    rows[0]["FMCD"] = "FE998"
    with pytest.raises(ValueError, match="not in FERCH"):
        fertilizer_applications(x, 2, days, m)


def test_yrdoy_add() -> None:
    assert yrdoy_add(1990355, 21) == 1991011
    assert yrdoy_add(1992350, 21) == 1993005  # 1992 is a leap year
    assert yrdoy_add(1982097, 10) == 1982107


def test_residue_applications() -> None:
    x = read_filex(FIX / "NTST9001.MZX")
    table = read_residue_table(FIX / "RESCH_TEST.SDA")
    assert residue_option(x, 1) == "N" and residue_applications(x, 1, table, first_day=1990090) == []
    (a,) = residue_applications(x, 6, table, first_day=1990090)
    assert (a.resday, a.restype, float(a.residue), float(a.resn), float(a.rip), float(a.resdep)) == (
        1990095, "RE001", 1000.0, 1.0, 100.0, 15.0,
    )  # fmt: skip
    assert not a.surface_share
    b, c = residue_applications(x, 13, table, first_day=1990090)
    # RE003: 50 % at 10 cm -> 15 cm (IPRES), nitrogen missing -> the type's SCN (no RE003 row: the first)
    assert (b.restype, float(b.rip), float(b.resdep)) == ("RE003", 50.0, 15.0) and b.surface_share
    assert b.resn == ipsoil(table, restype="RE003").scn
    # RE001: incorporation missing with a depth -> 100 %
    assert (c.resday, float(c.rip), float(c.resdep), float(c.resn)) == (1990100, 100.0, 20.0, np.float32(0.8))
    assert DSSAT_RESIDUE_INPUT.rdep_min == 15.0

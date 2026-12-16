"""The fertiliser placement of ``Fert_Place`` and the urea window of ``SoilNi``
(:mod:`agrijax.sites.soil_n_inputs`) on fixtures, data-free.

* every placed method (AP001-AP004, AP007, AP009) at 0, 5, 15 and 20 cm: the hand-computed layer
  fractions and mixing efficiency, the mass of the application preserved to 1e-6 relative, the NO3 /
  NH4 / urea shares of the material, the surface share in the oxidation layer;
* the urea window: the flush on the day whose day of year is that of the application + 21 d (also
  across 31 December), moved by a second urea application inside the window, never before the first
  urea application, ``IUON`` from the application to the flush, the same day of year flushing again
  a year later; ``LFD10``, the fertiliser-day flag that resets ``DailyCalc``, ``UNINCO``;
* refusals: inhibitors, controlled release, two applications on one day, an unplaced method.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agrijax.io.dssat import read_filex, read_sol
from agrijax.io.dssat.native_management import unsupported_features
from agrijax.io.dssat.native_n import FertilizerApplication, read_fertilizer_materials, yrdoy_add
from agrijax.io.dssat.native_soil import NL, native_soil
from agrijax.sites.soil_n_inputs import fert_layers, fert_place, idlayr, soil_n_inputs, urea_window

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n"
F = np.float32
DLAYR = np.asarray([5, 10, 15, 15, 15, 30, 30], dtype=F)  # bottoms 5, 15, 30, 45, 60, 90, 120
NLAYR = 7


@pytest.fixture(scope="module")
def materials():
    return read_fertilizer_materials(FIX / "FERCH_TEST.SDA")


def _days(first: int, last: int) -> list[int]:
    out = [first]
    while out[-1] < last:
        out.append(yrdoy_add(out[-1], 1))
    return out


def _app(day: int, ftype: int, meth: int, dep: float, amt: float) -> FertilizerApplication:
    return FertilizerApplication(day, ftype, meth, F(dep), F(amt), F(0), F(0), 0)


# ------------------------------------------------------------------------------ FertLayers
# method -> depth -> (FMIXEFF, KMAX, fractions of the first layers)
EXPECTED = {
    1: {d: (0.0, 1, [1.0]) for d in (0, 5, 15, 20)},
    3: {d: (0.0, 1, [1.0]) for d in (0, 5, 15, 20)},
    2: {0: (1.0, 1, [1.0]), 5: (1.0, 1, [1.0]), 15: (1.0, 2, [5 / 15, 10 / 15]), 20: (1.0, 3, [5 / 20, 10 / 20, 5 / 20])},
    4: {0: (1.0, 1, [1.0]), 5: (1.0, 1, [1.0]), 15: (1.0, 2, [5 / 15, 10 / 15]), 20: (1.0, 3, [5 / 20, 10 / 20, 5 / 20])},
    # deep placement: the layer holding the depth, never layer 1
    7: {0: (1.0, 2, [0, 1.0]), 5: (1.0, 2, [0, 1.0]), 15: (1.0, 2, [0, 1.0]), 20: (1.0, 3, [0, 0, 1.0])},
    9: {0: (1.0, 2, [0, 1.0]), 5: (1.0, 2, [0, 1.0]), 15: (1.0, 2, [0, 1.0]), 20: (1.0, 3, [0, 0, 1.0])},
}  # fmt: skip


@pytest.mark.parametrize("meth", sorted(EXPECTED))
@pytest.mark.parametrize("depth", [0, 5, 15, 20])
def test_layer_fractions(meth: int, depth: int) -> None:
    fmix, kmax, prof = fert_layers(DLAYR, NLAYR, F(depth), meth)
    want_mix, want_k, want = EXPECTED[meth][depth]
    assert (float(fmix), kmax) == (want_mix, want_k)
    full = np.zeros(NL, dtype=F)
    full[: len(want)] = np.asarray(want, dtype=F)
    np.testing.assert_allclose(prof, full, rtol=1e-6, atol=0)
    assert prof.dtype == F and abs(float(prof.sum()) - 1.0) < 1e-6


def test_idlayr() -> None:
    assert [idlayr(DLAYR, NLAYR, F(d)) for d in (0, 5, 5.5, 15, 120, 500)] == [1, 1, 2, 2, 7, 7]


@pytest.mark.parametrize("meth", sorted(EXPECTED))
@pytest.mark.parametrize("depth", [0, 5, 15, 20])
@pytest.mark.parametrize("ftype", [1, 4, 5, 27])
def test_mass_and_species(materials, meth: int, depth: int, ftype: int) -> None:
    amt = 47.0
    p = fert_place([_app(1990100, ftype, meth, depth, amt)], [1990099, 1990100], materials, DLAYR, NLAYR)
    m = materials[ftype]
    soil = {k: getattr(p, f"add_{k}")[1] for k in ("no3", "nh4", "urea")}
    total = sum(float(v.sum()) for v in soil.values())
    assert abs(total - amt) <= 1e-6 * amt
    for k, pct in (("no3", m.no3_pct), ("nh4", m.nh4_pct), ("urea", m.urea_pct)):
        share = F(F(F(amt) * pct) / F(100))
        assert abs(float(soil[k].sum()) - float(share)) <= 1e-6 * amt, k
    surface = meth in (1, 3)
    ox = (float(p.add_oxu[1]), float(p.add_oxh4[1]), float(p.add_oxn3[1]))
    if surface:  # the whole application is the oxidation-layer share and sits in layer 1
        assert ox == (float(soil["urea"][0]), float(soil["nh4"][0]), float(soil["no3"][0]))
        assert not any(v[1:].any() for v in soil.values())
    else:
        assert ox == (0.0, 0.0, 0.0)
    assert not p.fert_day[0] and p.fert_day[1] and p.fertype.tolist() == [0, ftype]
    assert p.uninco.tolist() == [False, surface]


def test_oxidation_layer_split(materials) -> None:
    """AP003 with FE027 (50 % NO3, 50 % NH4): ``ADDOXH4 = ADDOXN3 = 10`` and the same in layer 1."""
    p = fert_place([_app(1990120, 27, 3, 0, 20)], [1990120], materials, DLAYR, NLAYR)
    assert (float(p.add_oxu[0]), float(p.add_oxh4[0]), float(p.add_oxn3[0])) == (0.0, 10.0, 10.0)
    assert (float(p.add_nh4[0, 0]), float(p.add_no3[0, 0]), float(p.add_urea[0, 0])) == (10.0, 10.0, 0.0)


# ------------------------------------------------------------------------------ urea window
def test_urea_window_across_the_year_end(materials) -> None:
    days = _days(1990340, 1991030)
    p = fert_place([_app(1990355, 5, 9, 5, 40)], days, materials, DLAYR, NLAYR)
    iuon, flush, lfd10 = urea_window(days, p.add_urea, p.fert_day, NLAYR)
    i_app, i_flush = days.index(1990355), days.index(1991011)  # day of year 355 + 21 -> 11
    assert np.nonzero(flush)[0].tolist() == [i_flush]
    assert not iuon[:i_app].any() and iuon[i_app:i_flush].all() and not iuon[i_flush:].any()
    assert (lfd10[:i_app] == 1990340).all() and (lfd10[i_app:] == 1990365).all()  # 355 + 10 (1990: 365 d)


def test_second_urea_application_moves_the_flush(materials) -> None:
    days = _days(1990090, 1990160)
    apps = [_app(1990100, 5, 2, 15, 60), _app(1990110, 5, 2, 5, 40)]
    p = fert_place(apps, days, materials, DLAYR, NLAYR)
    iuon, flush, lfd10 = urea_window(days, p.add_urea, p.fert_day, NLAYR)
    assert [days[i] for i in np.nonzero(flush)[0]] == [1990131]  # 110 + 21, not 100 + 21
    i0, i1 = days.index(1990100), days.index(1990131)
    assert not iuon[:i0].any() and iuon[i0:i1].all() and not iuon[i1:].any()
    # LFD10 = YRSIM until the first fertiliser day, then that day + 10, moved by the second
    assert lfd10[:i0].tolist() == [1990090] * i0
    assert lfd10[days.index(1990105)] == 1990110 and lfd10[days.index(1990115)] == 1990120
    # the DailyCalc reset (SOILNI.for:389) runs on every fertiliser day: the fert_day flag
    assert [days[i] for i in np.nonzero(p.fert_day)[0]] == [1990100, 1990110]


def test_no_flush_before_the_first_urea_application(materials) -> None:
    days = _days(1990001, 1991365)
    p = fert_place([_app(1990100, 1, 1, 0, 30)], days, materials, DLAYR, NLAYR)  # no urea
    iuon, flush, _ = urea_window(days, p.add_urea, p.fert_day, NLAYR)
    assert not flush.any() and not iuon.any()  # IUOF = 0 is no day of year


def test_the_same_day_of_year_flushes_a_year_later(materials) -> None:
    """``IUOF`` is a day of year and is not reset at the flush (SOILNI.for:432-442)."""
    days = _days(1990090, 1991200)
    p = fert_place([_app(1990100, 5, 2, 5, 30)], days, materials, DLAYR, NLAYR)
    iuon, flush, _ = urea_window(days, p.add_urea, p.fert_day, NLAYR)
    assert [days[i] for i in np.nonzero(flush)[0]] == [1990121, 1991121]
    assert iuon.sum() == 21


def test_uninco(materials) -> None:
    days = _days(1990090, 1990200)
    inc = fert_place(
        [_app(1990100, 5, 2, 15, 60), _app(1990110, 4, 4, 20, 50)], days, materials, DLAYR, NLAYR
    )
    assert not inc.uninco.any()  # AP002 / AP004 only
    mixed = fert_place(
        [_app(1990120, 27, 3, 0, 20), _app(1990130, 1, 2, 5, 33)], days, materials, DLAYR, NLAYR
    )
    first = days.index(1990120)
    assert not mixed.uninco[:first].any() and mixed.uninco[first:].all()


def test_soil_n_inputs_window_on_the_fixture() -> None:
    """The same rules end to end from the FileX: treatment 4 (deep urea on 1990355) and 5 (AP003 then
    AP002)."""
    sol = read_sol(FIX / "NTEST.SOL", dssat_spans=True)["NT00000001"]
    s = native_soil(sol, "3")
    days = _days(1990090, 1991040)
    _, a = soil_n_inputs(FIX / "NTST9001.MZX", 4, sol, s, days=days, fertilizer_file=FIX / "FERCH_TEST.SDA")
    assert [days[i] for i in np.nonzero(np.asarray(a.urea_flush))[0]] == [1991011]
    assert float(np.asarray(a.add_urea)[days.index(1990355), 1]) == 40.0  # 5 cm deep -> layer 2
    _, a = soil_n_inputs(FIX / "NTST9001.MZX", 5, sol, s, days=days, fertilizer_file=FIX / "FERCH_TEST.SDA")
    u = np.asarray(a.uninco)
    assert not u[: days.index(1990120)].any() and u[days.index(1990120) :].all()
    assert int(np.asarray(a.fertype)[-1]) == 1 and not np.asarray(a.iuon).any()


# ------------------------------------------------------------------------------ refusals
def test_refused_materials_and_placements(materials) -> None:
    x = read_filex(FIX / "NTST9001.MZX")
    expect = {8: "inhibitor", 9: "same-day", 10: "controlled release", 11: "AP005"}
    for t, word in expect.items():
        bad = unsupported_features(x, t, nitrogen="ceres", fertilizer_materials=materials)
        assert len(bad) == 1 and word in bad[0], (t, bad)
    for t in (1, 2, 3, 4, 5, 12):
        assert unsupported_features(x, t, nitrogen="ceres", fertilizer_materials=materials) == [], t
    for ftype in (201, 202, 203):
        with pytest.raises(NotImplementedError):
            fert_place([_app(1990100, ftype, 2, 10, 30)], [1990100], materials, DLAYR, NLAYR)
    with pytest.raises(NotImplementedError, match="same-day"):
        fert_place(
            [_app(1990100, 1, 2, 10, 30), _app(1990100, 5, 2, 10, 30)], [1990100], materials, DLAYR, NLAYR
        )
    with pytest.raises(NotImplementedError):
        fert_layers(DLAYR, NLAYR, F(10), 5)
    with pytest.raises(NotImplementedError, match="flood"):
        fert_place([], [1990100], materials, DLAYR, NLAYR, flood=10.0)

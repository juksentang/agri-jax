"""lag tests of the nitrogen day: every lag of
:data:`~agrijax.iface.contract.dssat_day_n.N_DAY_LAGS` beyond the maize day's nine (whose lags are
checked by the maize day's tests) on the per-call dumps of the instrumented DSSAT-CSM v4.8.6.0 (per-call dumps,
the dump set; ``$AGRI_JAX_DATA/n/dumps/routines/<key>/<ROUTINE>/``).

* ``crops.<slot>.n_uptake`` <- ``crops.<slot>.roots.rlv`` (``MZ_GROSUB`` calls ``MZ_NUPTAK`` at
  MZ_GROSUB.for:1771 before ``MZ_ROOTGR`` updates ``RLV``, MZ_CERES.for:661 before :740): the ``RLV``
  ``MZ_NUPTAK`` receives on day ``d`` is the ``MZ_ROOTGR`` INTEGR exit of the previous call day, bit for
  bit, on every call; the uptake from it reproduces the call (REAL*4, the dump tests of
  ``test_ceres_maize_n_dssat.py``); the same-day ``RLV`` (that day's ``MZ_ROOTGR`` exit) fails on the
  named day set (emergence to silking, ``RLV`` change above 1 % in a layer with uptake above
  0.01 kg N/ha), which must hold at least 20 days per treatment (fewer is a test error).

The lags of the second form (:data:`~agrijax.iface.contract.dssat_day_n.N_SOIL_LAGS`, the soil
modules' reads of the previous day) on the ``SoilNi`` and ``SoilOrg`` call dumps of the same treatments
(``$AGRI_JAX_DATA/n/dumps/tables/ceres_n486/cases/{SOILNI,SOILORG,MZ_NUPTAK}/<key>.npz``, the entry
and exit of every call) and the ``SPAM`` entry table (``<key>_spam_n_on.npz``): the value the reader
receives in its RATE call of day ``d`` is, bit for bit, the producer's value after day ``d - 1``
(``SoilNi`` / ``SoilOrg`` INTEGR of ``d - 1``, which run after ``d - 1``'s ``SPAM`` RATE and so see
its ``ST``, ``ES`` and ``UPFLOW``; the last ``MZ_NUPTAK`` call of ``d - 1``), and the producer's value
after day ``d`` differs on a named number of days (fewer is a test error). The same-day reads of the
second form (``MNR``, ``IMM`` of the day's ``SoilOrg`` RATE; ``MSALB`` of the day's ``SOILDYN`` RATE)
are equal to the day's value. ``STEMP`` has no call dump: its start-of-day ``SW`` is ``SPAM``'s entry
``SW``, the ``SW`` of the previous day's ``SoilNi`` INTEGR.

Skips (``allow_skip``) where the dumps are not present; with ``AGRI_JAX_NO_SKIP=1`` a missing dump
fails.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import jax
import numpy as np
import pytest
import test_ceres_maize_n_dssat as nd

from agrijax.iface.contract import DSSAT_DAY_LAGS
from agrijax.iface.contract.dssat_day_n import N_CARRIED_LAGS, N_DAY_LAGS, N_SOIL_LAGS

pytestmark = [
    pytest.mark.allow_skip(
        reason="the nitrogen dumps are kept outside the repository (produced on the cluster)"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the integration tier runs with jax_enable_x64"),
]

#: the dump test of every lag of the nitrogen day beyond the maize day's, by ``(reader, path)``
LAG_TESTS: dict[tuple[str, str], str] = {
    ("crops.{slot}.n_uptake", "crops.{slot}.roots.rlv"): "test_n_uptake_reads_yesterdays_rlv",
}


#: the dump test of every lag of the second form's soil modules, by ``(reader, path)``
SOIL_LAG_TESTS: dict[tuple[str, str], str] = {
    ("soil_om.rate", "iface.crop_residue.{slot}"): "test_soilorg_reads_yesterdays_senescence",
    ("soil_om.rate", "iface.soil_n_conc"): "test_soilorg_reads_yesterdays_concentrations",
    ("soil_om.rate", "soil_water.theta"): "test_soil_modules_read_the_start_of_day_sw",
    ("soil_om.rate", "iface.soil_temp_dssat.st"): "test_soil_modules_read_yesterdays_st",
    ("solutes.rate", "soil_water.theta"): "test_soil_modules_read_the_start_of_day_sw",
    ("solutes.rate", "iface.soil_temp_dssat.st"): "test_soil_modules_read_yesterdays_st",
    ("solutes.rate", "iface.som_n_flux.ssomc"): "test_soilni_reads_yesterdays_carbon_pools",
    ("solutes.rate", "iface.som_n_flux.litc"): "test_soilni_reads_yesterdays_carbon_pools",
    ("solutes.rate", "iface.som_n_flux.somlitc"): "test_soilni_reads_yesterdays_carbon_pools",
    ("solutes.rate", "iface.root_n_uptake.{slot}"): "test_soilni_reads_yesterdays_uptake",
    ("solutes.rate", "iface.canopy.{slot}.lai"): "test_soilni_reads_yesterdays_xhlai",
    ("solutes.rate", "iface.evaporation.soil_evaporation"): "test_soilni_reads_yesterdays_es",
    ("solutes.rate", "iface.evaporation.soil_evaporation_layers"): "test_soilni_reads_yesterdays_esr_upflow",
    ("soil_heat.stemp", "soil_water.theta"): "test_stemp_reads_the_start_of_day_sw",
}
#: a lag must show on at least this many days of a treatment where the producer's value moves
MIN_LAG_DAYS = 20


def test_every_soil_lag_has_a_dump_test() -> None:
    assert {(lag.reader, lag.path) for lag in N_SOIL_LAGS} == set(SOIL_LAG_TESTS)
    assert all(callable(globals()[name]) for name in SOIL_LAG_TESTS.values())


def test_every_nitrogen_lag_has_a_dump_test() -> None:
    extra = [lag for lag in N_DAY_LAGS if lag not in DSSAT_DAY_LAGS]
    assert {(lag.reader, lag.path) for lag in extra} == set(LAG_TESTS)
    assert all(callable(globals()[name]) for name in LAG_TESTS.values())
    assert set(extra) == set(N_CARRIED_LAGS)


@pytest.fixture(scope="module")
def dump_root(data_dir: Path) -> Path:
    return nd._root(data_dir)


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_n_uptake_reads_yesterdays_rlv(dump_root: Path, trt: str) -> None:
    calls = {c.date: c for c in nd._cases(dump_root, trt, "MZ_NUPTAK")}
    roots = {
        c.date: c for c in nd._cases(dump_root, trt, "MZ_ROOTGR") if int(c.entry["DYNAMIC"]) == nd.INTEGR
    }
    grosub = {
        c.date: c for c in nd._cases(dump_root, trt, "MZ_GROSUB") if int(c.entry["DYNAMIC"]) == nd.INTEGR
    }
    days = sorted(roots)
    prev = {d: days[i - 1] for i, d in enumerate(days) if i > 0}
    carried = 0
    for d, case in sorted(calls.items()):
        if d not in grosub or d not in prev:
            continue
        nl = int(case.entry["NLAYR"])
        yesterday = nd._f(roots[prev[d]], "out", "RLV")[:nl]
        assert nd._f(case, "in", "RLV")[:nl].tobytes() == yesterday.tobytes(), (
            f"{trt} {d}: RLV is not carried"
        )
        assert not nd._nuptak_fails(case, rlv=nd._f(roots[prev[d]], "out", "RLV")), f"{trt} {d}"
        carried += 1
    assert carried > 60, f"{trt}: only {carried} MZ_NUPTAK calls with a previous MZ_ROOTGR call"
    named: list[int] = []
    for d, case in sorted(calls.items()):
        g, r = grosub.get(d), roots.get(d)
        if g is None or r is None or d > int(np.asarray(g.entry["STGDOY"])[2]):
            continue
        nl = int(case.entry["NLAYR"])
        before, after = nd._f(case, "in", "RLV")[:nl], nd._f(r, "out", "RLV")[:nl]
        up = nd._f(case, "out", "UNO3")[:nl] + nd._f(case, "out", "UNH4")[:nl]
        rel = np.abs(after - before) / np.maximum(np.abs(before), 1e-30)
        if np.any((rel > 0.01) & (up > 0.01)):
            named.append(d)
    assert len(named) >= nd.MIN_PHASE_DAYS, f"{trt}: named set has {len(named)} days (test error)"
    passed_wrong = [d for d in named if not nd._nuptak_fails(calls[d], rlv=nd._f(roots[d], "out", "RLV"))]
    assert passed_wrong == [], f"{trt}: the same-day RLV passes on {passed_wrong}"


# ------------------------------------------------------------------------ the second form's lags
RATE = 3  # Utilities/ModuleDefs.for:73


class _Calls:
    """One routine's call dump of one treatment: ``by(dynamic, side, name)`` gives ``{date: value}``
    (REAL*4) of the last call of each date with that ``DYNAMIC``."""

    def __init__(self, data_dir: Path, routine: str, trt: str) -> None:
        from solutes_season_harness import call_dump

        c = call_dump(data_dir, routine, trt)
        if c is None:
            pytest.fail(
                f"{trt}: no {routine} call dump (the dumps must cover every treatment of the dump set)"
            )
        self.c = c

    def by(self, dynamic: int | None, side: str, name: str) -> dict[int, np.ndarray]:
        c = self.c
        idx = range(c.date.size) if dynamic is None else c.calls(dynamic)
        arr = np.asarray(c[f"{side}.{name}"])  # one read of the lazy npz member
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        return {int(c.date[i]): arr[i] for i in idx}  # the last call of a date wins


def _lagged(reader: dict[int, np.ndarray], producer: dict[int, np.ndarray], what: str) -> int:
    """Assert ``reader[d] == producer[previous date]`` bit for bit on every date with a previous one;
    return the number of dates on which ``producer[d]`` (the same day's value) differs from it."""
    days = sorted(producer)
    prev = {d: days[i - 1] for i, d in enumerate(days) if i > 0}
    n = moved = 0
    for d, v in sorted(reader.items()):
        if d not in prev:
            continue
        w = producer[prev[d]]
        m = min(v.size, w.size)
        assert v.reshape(-1)[:m].tobytes() == w.reshape(-1)[:m].tobytes(), (
            f"{what} {d}: not the value of {prev[d]}"
        )
        n += 1
        if d in producer and producer[d].reshape(-1)[:m].tobytes() != v.reshape(-1)[:m].tobytes():
            moved += 1
    assert n > 60, f"{what}: only {n} calls with a previous day"
    return moved


def _same_day(reader: dict[int, np.ndarray], producer: dict[int, np.ndarray], what: str) -> None:
    for d, v in sorted(reader.items()):
        w = producer[d]
        m = min(v.size, w.size)
        assert v.reshape(-1)[:m].tobytes() == w.reshape(-1)[:m].tobytes(), f"{what} {d}: not the day's value"


@pytest.fixture(scope="module")
def soil_calls(data_dir: Path):
    cache: dict[tuple[str, str], _Calls] = {}

    def get(routine: str, trt: str) -> _Calls:
        if (routine, trt) not in cache:
            cache[routine, trt] = _Calls(data_dir, routine, trt)
        return cache[routine, trt]

    return get


def _nuptak_exit(calls: _Calls, name: str) -> dict[int, np.ndarray]:
    return calls.by(None, "out", name)


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilorg_reads_yesterdays_senescence(soil_calls, trt: str) -> None:
    """``SoilOrg`` RATE's ``SENESCE`` is the crop's of the day before (the crop runs after SOIL)."""
    om, nu = soil_calls("SOILORG", trt), soil_calls("MZ_NUPTAK", trt)
    moved = _lagged(om.by(RATE, "in", "SENESCE%RESE"), _nuptak_exit(nu, "SENESCE%RESE"), f"{trt} SENESCE")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the same-day senescence differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilorg_reads_yesterdays_concentrations(soil_calls, trt: str) -> None:
    """``SoilOrg`` RATE's ``NO3``, ``NH4``, ``KG2PPM`` are those of the previous day's ``SoilNi`` INTEGR."""
    om, ni = soil_calls("SOILORG", trt), soil_calls("SOILNI", trt)
    for name in ("NO3", "NH4", "KG2PPM"):
        moved = _lagged(om.by(RATE, "in", name), ni.by(nd.INTEGR, "out", name), f"{trt} {name}")
        if name != "KG2PPM":  # KG2PPM moves only with SOILDYN's bulk density
            assert moved >= MIN_LAG_DAYS, f"{trt} {name}: the same-day value differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soil_modules_read_the_start_of_day_sw(soil_calls, trt: str) -> None:
    """``SoilOrg`` and ``SoilNi`` RATE read the ``SW`` of the previous day's soil INTEGR (the start of the
    day, before the day's ``WATBAL`` INTEGR)."""
    om, ni = soil_calls("SOILORG", trt), soil_calls("SOILNI", trt)
    sw_ni = ni.by(RATE, "in", "SW")
    _same_day(om.by(RATE, "in", "SW"), sw_ni, f"{trt} SoilOrg SW")
    moved = _lagged(sw_ni, ni.by(nd.INTEGR, "in", "SW"), f"{trt} SW")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the end-of-day SW differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soil_modules_read_yesterdays_st(soil_calls, trt: str) -> None:
    """``SoilOrg`` and ``SoilNi`` RATE read the ``ST`` of the previous day's ``STEMP`` (SPAM RATE runs
    after SOIL RATE; the previous day's SOIL INTEGR sees it)."""
    om, ni = soil_calls("SOILORG", trt), soil_calls("SOILNI", trt)
    st_ni = ni.by(RATE, "in", "ST")
    _same_day(om.by(RATE, "in", "ST"), st_ni, f"{trt} SoilOrg ST")
    moved = _lagged(st_ni, ni.by(nd.INTEGR, "in", "ST"), f"{trt} ST")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the same-day ST differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilni_reads_yesterdays_carbon_pools(soil_calls, trt: str) -> None:
    """``SoilNi`` RATE's ``SSOMC``, ``LITC`` (hence ``SomLitC``, their sum) are those of the previous
    day's ``SoilOrg`` INTEGR; its ``MNR``, ``IMM`` are the same day's ``SoilOrg`` RATE's (no lag)."""
    om, ni = soil_calls("SOILORG", trt), soil_calls("SOILNI", trt)
    for name in ("SSOMC", "LITC"):
        moved = _lagged(ni.by(RATE, "in", name), om.by(nd.INTEGR, "out", name), f"{trt} {name}")
        assert moved >= MIN_LAG_DAYS, f"{trt} {name}: the same-day value differs on only {moved} days"
    for name in ("MNR", "IMM"):
        _same_day(ni.by(RATE, "in", name), om.by(RATE, "out", name), f"{trt} {name}")


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilni_reads_yesterdays_uptake(soil_calls, trt: str) -> None:
    """``SoilNi`` RATE subtracts the uptake of the previous day's last ``MZ_NUPTAK`` call (the named days
    are those of the nitrate uptake: the ammonium uptake is 0 on most days of some treatments)."""
    ni, nu = soil_calls("SOILNI", trt), soil_calls("MZ_NUPTAK", trt)
    moved = {
        name: _lagged(ni.by(RATE, "in", name), _nuptak_exit(nu, name), f"{trt} {name}")
        for name in ("UNO3", "UNH4")
    }
    assert moved["UNO3"] >= MIN_LAG_DAYS, f"{trt}: the same-day uptake differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilni_reads_yesterdays_xhlai(soil_calls, trt: str) -> None:
    """``SoilNi`` RATE and INTEGR of a day read the same ``XHLAI`` (PLANT INTEGR runs after SOIL INTEGR),
    the canopy after the previous day: the next day's value (after this day's PLANT) differs on the
    named days. ``MSALB`` of the day's ``SOILDYN`` RATE: RATE and INTEGR read the same value (no lag)."""
    ni = soil_calls("SOILNI", trt)
    rate = ni.by(RATE, "in", "XHLAI")
    _same_day(rate, ni.by(nd.INTEGR, "in", "XHLAI"), f"{trt} XHLAI")
    days = sorted(rate)
    moved = sum(rate[a].tobytes() != rate[b].tobytes() for a, b in itertools.pairwise(days))
    assert moved >= MIN_LAG_DAYS, f"{trt}: XHLAI moves on only {moved} days"
    _same_day(ni.by(RATE, "in", "SOILPROP%MSALB"), ni.by(nd.INTEGR, "in", "SOILPROP%MSALB"), f"{trt} MSALB")


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilni_reads_yesterdays_es(soil_calls, trt: str) -> None:
    """``SoilNi`` RATE's ``ES`` (read by ``OXLAYER``) is the previous day's ``SPAM`` soil evaporation."""
    ni = soil_calls("SOILNI", trt)
    moved = _lagged(ni.by(RATE, "in", "ES"), ni.by(nd.INTEGR, "in", "ES"), f"{trt} ES")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the same-day ES differs on only {moved} days"


def _mesev(ni: _Calls) -> str:
    v = np.asarray(ni.c["in.ISWITCH%MESEV"]).reshape(-1)[0]
    return (v.decode() if isinstance(v, bytes) else str(v)).strip().upper()


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_soilni_reads_yesterdays_esr_upflow(soil_calls, trt: str) -> None:
    """``MESEV = S``: ``SoilNi`` RATE's ``UPFLOW`` is the previous day's ``ESR_SoilEvap`` ``UPFLOW`` (WATBAL
    RATE calls no ``UP_FLOW``, ``Soil/SoilWater/WATBAL.for:412-425``); ``MESEV = R``: the day's
    ``WATBAL`` RATE ``UP_FLOW`` (same day, no dump of it here: the treatment is skipped)."""
    ni = soil_calls("SOILNI", trt)
    if _mesev(ni) != "S":
        pytest.skip(f"{trt}: MESEV = {_mesev(ni)} (UPFLOW of the day's WATBAL RATE, no lag)")
    moved = _lagged(ni.by(RATE, "in", "UPFLOW"), ni.by(nd.INTEGR, "in", "UPFLOW"), f"{trt} UPFLOW")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the same-day UPFLOW differs on only {moved} days"


@pytest.mark.parametrize("trt", nd.DUMP_SET)
def test_stemp_reads_the_start_of_day_sw(data_dir: Path, soil_calls, trt: str) -> None:
    """``STEMP`` (first in SPAM RATE) reads ``SPAM``'s entry ``SW``: the ``SW`` of the previous day's
    ``SoilNi`` INTEGR (``<key>_spam_n_on.npz``; ``STEMP`` itself has no call dump)."""
    import day_dssat486_n_harness as h

    sp = h.load_table(data_dir, trt, "spam_n_on")
    spam = {int(d): np.asarray(v, np.float32) for d, v in zip(sp["date"], sp["SW"], strict=True)}
    ni = soil_calls("SOILNI", trt)
    moved = _lagged(spam, ni.by(nd.INTEGR, "in", "SW"), f"{trt} SPAM SW")
    assert moved >= MIN_LAG_DAYS, f"{trt}: the end-of-day SW differs on only {moved} days"

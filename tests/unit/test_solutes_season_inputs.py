"""The whole-season drivers of the inorganic soil nitrogen (``tests/integration/solutes_season_harness.py``),
without data.

* every input of ``solutes.rate`` and ``solutes.integr`` (their forcing fields, the fields of
  ``SoilNAdditions`` they read, the ports P7, PC3, P6, PD2, PN5 and P22, the carried ``KG2PPM``, the
  ``SoilNInitial`` constants ``PH``, ``CEC``, ``ADCOEF``, the carried ``SWEF``) has a row of the driver
  table with its port, table, field and phase; the oxidation layer's (``YRDOY``, ``ES``, ``SRAD``,
  ``TMAX``, ``TMIN`` of the forcing, ``XHLAI`` "P6 ``lai``, lag 1", ``MSALB`` "PD2, same day") all at
  the RATE call, ``KG2PPM`` "own state, carried", its ``OC(1)`` and ``BD1`` at SEASINIT, and
  ``solutes.integr`` reads no more than ``KG2PPM`` of the phase ``soil_integr``;
* on synthetic tables with the reference's keys the harness builds every input from its named field,
  and a table without one of them fails; a fertiliser type with an inhibitor (``NIData``/``UIData``,
  not ported) fails; the season starts from ``soilni_init`` on ``KG2PPM = 10 / (BD DLAYR)`` of the
  first row;
* ``DSSAT48.INP`` as ``SoilNi_init`` and ``SOILDYN`` read it: the initial concentrations with their
  written decimals, ``PH``, ``CEC``, ``ADCOEF`` with ``SOILDYN``'s defaults, ``OC`` with its texture
  estimate, the padded layers; the inhibitor fertiliser types of a fertiliser file;
* the uptake's fill rule on a synthetic season: 0 before the first call (before emergence), held
  across a day without a call between two calls (the low-``PLTPOP`` stage-5 return,
  ``MZ_GROSUB.for:1434``), the maturity day's uptake the last call's, 0 after it (stage 6,
  ``MZ_GROSUB.for:1594``);
* the ``SoilNiBal.OUT`` reader;
* the urea switches: ``IUON`` from an application with urea until the day 21 days later, the flush day,
  ``LFD10`` 10 days after each fertiliser day.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integration"))

from solutes_season_harness import (
    DRIVER_TABLE,
    INHIBITOR_FERTYPES,
    inhibitor_fertypes,
    inp_initial,
    read_inp_initial_n,
    read_inp_soil,
    read_soilnibal,
    season_inputs,
    uptake_fill,
    urea_switches,
)

from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial
from agrijax.processes.solutes.integrate import INTEGR_FORCING, INTEGR_READS
from agrijax.processes.solutes.model import RATE_FORCING, RATE_READS
from agrijax.processes.solutes.state import SolutesForcing

NL, N = 6, 12
F32 = np.float32


def _tables(drop: tuple[str, str] | None = None) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    dates = 2001100 + np.arange(N)
    lay = lambda: rng.uniform(0.1, 0.3, (N, NL)).astype(F32)  # noqa: E731
    adds = np.zeros((N, NL), F32)
    adds[2, 0] = 30.0
    sd = {
        "SW": lay(), "ST": lay() * 50, "DRN": lay(), "UPFLOW": lay() - 0.2, "RAIN_W": rng.uniform(0, 5, N).astype(F32),
        "SNOW": np.zeros(N, F32), "SP_BD": np.full((N, NL), 1.4, F32), "SP_DLAYR": np.full((N, NL), 10.0, F32),
        "SP_KG2PPM": np.full((N, NL), 10 / 14, F32), "FERTDATA%ADDSNO3": adds, "FERTDATA%ADDSNH4": adds * 0,
        "FERTDATA%ADDUREA": adds, "FERTDATA%ADDOXU": np.zeros(N, F32), "FERTDATA%ADDOXH4": np.zeros(N, F32),
        "FERTDATA%ADDOXN3": np.zeros(N, F32), "FERTDATA%FERTYPE": np.full(N, 5, np.int32),
        "FERTDATA%UNINCO": np.zeros(N, bool), "MNR": rng.uniform(0, 0.1, (N, NL + 1, 3)).astype(F32),
        "IMM": rng.uniform(0, 0.1, (N, NL + 1, 3)).astype(F32), "SSOMC": np.full((N, NL + 1), 2e4, F32),
        "LITC": np.full((N, NL + 1), 300.0, F32), "ES": rng.uniform(0, 4, N).astype(F32),
        "SRAD_W": rng.uniform(5, 25, N).astype(F32), "TMAX_W": rng.uniform(25, 32, N).astype(F32),
        "TMIN_W": rng.uniform(10, 18, N).astype(F32), "XHLAI": rng.uniform(0, 3, N).astype(F32), "date": dates,
    }  # fmt: skip
    sp = {"LL": lay() * 0.5, "DUL": lay(), "SAT": lay() + 0.2, "KG2PPM": np.full((N, NL), 10 / 14, F32),
          "DLAYR": np.full((N, NL), 10.0, F32), "NLAYR": np.full(N, NL - 1, np.int32), "date": dates}  # fmt: skip
    sn = {"SNO3": lay() * 10, "SNH4": lay(), "UREA": lay() * 0, "NO3": lay(), "NH4": lay(), "date": dates}
    pl = {"UNO3": lay()[4:9], "UNH4": lay()[4:9], "date": dates[4:9]}
    t = {
        "soil_drivers": sd,
        "soil_props_on": sp,
        "soil_n": sn,
        "plant_drivers": pl,
        "spam_n_on": {"XHLAI": rng.uniform(0, 3, N).astype(F32), "date": dates},
        "spam_in": {"MSALB_S": rng.uniform(0.1, 0.2, N).astype(F32), "date": dates},
    }
    if drop is not None:
        del t[drop[0]][drop[1]]
    return t


def _initial() -> SoilNInitial:
    z = np.zeros(NL, F32)
    return SoilNInitial(no3_init=z, nh4_init=z, ph=z + 6.5, cec=z + 10, adcoef=z, oc=z + 1.2)


def test_every_input_has_a_driver() -> None:
    reads = {f.split(".")[0] for f in (*RATE_FORCING, *INTEGR_FORCING)}
    forcing_fields = {f.name for f in dataclasses.fields(SolutesForcing)}
    assert reads <= forcing_fields
    for f in (*RATE_FORCING, *INTEGR_FORCING):
        if f.startswith("additions."):
            continue
        assert f"forcing.{f}" in DRIVER_TABLE, f
    for f in dataclasses.fields(SoilNAdditions):
        assert f"additions.{f.name}" in DRIVER_TABLE, f.name
    ports = {
        "sw": "P7",
        "soil_temp.": "PC3",
        "canopy.": "P6",
        "albedo.": "PD2",
        "som_flux.": "PN5",
        "uptake.": "P22",
    }
    for path in (*RATE_READS, *INTEGR_READS):
        for prefix, port in ports.items():  # "sw" is a path, the others record prefixes ("swef" is own)
            if path == prefix or (prefix.endswith(".") and path.startswith(prefix)):
                assert path in DRIVER_TABLE and DRIVER_TABLE[path].port.startswith(port + " "), path
    assert {"sw", "soil_temp.st", "canopy.lai", "albedo.msalb", "kg2ppm"} <= set(RATE_READS)
    assert not {"sw", "st", "kg2ppm", "xhlai", "msalb"} & {f.split(".")[0] for f in RATE_FORCING}
    for k in ("initial.ph", "initial.cec", "initial.adcoef", "initial.oc", "seasinit.bd", "state.swef"):
        assert k in DRIVER_TABLE
    # the oxidation layer: every input at the RATE call, OC(1) and BD1 at SEASINIT
    for f in ("yrdoy", "es", "srad", "tmax", "tmin"):
        assert f in RATE_FORCING and DRIVER_TABLE[f"forcing.{f}"].phase.startswith("RATE"), f
    assert DRIVER_TABLE["canopy.lai"].phase.startswith("P6 lai, lag 1")
    assert DRIVER_TABLE["albedo.msalb"].phase.startswith("PD2, same day")
    assert DRIVER_TABLE["kg2ppm"].phase.startswith("own state, carried")
    assert DRIVER_TABLE["kg2ppm"].port == "own state" and DRIVER_TABLE["seasinit.kg2ppm"].port == "own state"
    for f in ("add_oxu", "add_oxh4", "add_oxn3", "fertype", "lfd10", "uninco"):
        assert f"additions.{f}" in RATE_FORCING and "RATE" in DRIVER_TABLE[f"additions.{f}"].phase, f
    assert DRIVER_TABLE["initial.oc"].phase == "SEASINIT" and "SEASINIT" in DRIVER_TABLE["seasinit.bd"].phase
    assert INTEGR_FORCING == ("kg2ppm_integr",)
    for k, d in DRIVER_TABLE.items():
        assert d.table and d.field and d.phase and d.port, k


def test_harness_builds_every_input_from_its_field() -> None:
    season = season_inputs(_tables(), _initial())
    assert season.sw is not None and season.sw.shape == (N, NL)
    assert season.soil_temp is not None and season.canopy is not None and season.albedo is not None
    act = np.arange(NL) < NL - 1
    np.testing.assert_array_equal(
        np.asarray(season.forcing.dul[0]), _tables()["soil_props_on"]["DUL"][0] * act
    )
    np.testing.assert_array_equal(
        np.asarray(season.forcing.dul[1]), _tables()["soil_props_on"]["DUL"][0] * act
    )
    assert bool(season.forcing.additions.fert_day[2]) and bool(season.forcing.additions.iuon[2])
    t = _tables()
    np.testing.assert_array_equal(np.asarray(season.sw), t["soil_drivers"]["SW"] * act)
    np.testing.assert_array_equal(np.asarray(season.soil_temp.st), t["soil_drivers"]["ST"] * act)
    np.testing.assert_array_equal(np.asarray(season.albedo.msalb), t["spam_in"]["MSALB_S"])
    np.testing.assert_array_equal(np.asarray(season.canopy.lai)[:, 0], t["spam_n_on"]["XHLAI"])
    np.testing.assert_array_equal(np.asarray(season.forcing.yrdoy), t["soil_drivers"]["date"])
    assert float(season.state0.bd1) == F32(1.4) and float(season.state0.oc1) == F32(1.2)
    s0 = season.state0
    kg = F32(10.0) / (F32(1.4) * F32(10.0))  # SOILDYN SEASINIT on the first row (REAL*4)
    np.testing.assert_array_equal(np.asarray(s0.kg2ppm), np.where(act, kg, F32(0.0)))
    np.testing.assert_allclose(np.asarray(s0.sno3), np.where(act, 1e-6 / (10 / 14), 0.0), rtol=1e-6)
    assert (
        float(s0.cumsumfert) == 0.0 and not np.any(np.asarray(s0.dlag)) and not np.any(np.asarray(s0.tfnity))
    )
    used = [
        (d.table, d.field)
        for d in DRIVER_TABLE.values()
        if d.table in ("soil_drivers", "soil_props_on", "plant_drivers", "spam_in", "spam_n_on")
    ]
    for table, field in used:
        for name in field.split(", "):
            with pytest.raises(KeyError):
                season_inputs(_tables((table, name)), _initial())


@pytest.mark.parametrize("fertype", sorted(INHIBITOR_FERTYPES))
def test_an_inhibitor_fertiliser_fails(fertype: int) -> None:
    t = _tables()
    t["soil_drivers"]["FERTDATA%FERTYPE"][3] = fertype
    with pytest.raises(AssertionError, match="inhibitor"):
        season_inputs(t, _initial())


def test_uptake_fill_rule() -> None:
    dates = 2001100 + np.arange(16)
    # emergence day 3; no call on 5 (the stage-5 return of MZ_GROSUB.for:1434); last call 8; the
    # maturity day 9 returns before MZ_NUPTAK, stage 6 from day 10 on (MZ_GROSUB.for:1594)
    calls = np.r_[3, 4, 6, 7, 8] + 2001100
    vals = np.arange(1, 6, dtype=F32)[:, None] * np.ones((1, 2), F32)
    up = uptake_fill(dates, {"UNO3": vals, "UNH4": vals * 0.5, "date": calls})
    got = up.no3[:, 0]
    want = np.zeros(16, F32)
    want[4:6] = [1, 2]  # RATE of d subtracts d-1's uptake
    want[6] = 2  # held: no call on day 5
    want[7:10] = [3, 4, 5]  # the maturity day (9) subtracts the last call's; 0 from day 10 on
    np.testing.assert_array_equal(got, want)
    stage5_return, maturity, stage6 = 2001105, 2001109, range(2001110, 2001116)
    assert up.held == [stage5_return + 1]  # the RATE after the day without a call keeps the last
    assert got[maturity - 2001100] == 5 and all(d in up.zero for d in stage6)
    assert 2001100 in up.zero and 2001101 in up.zero  # SEASINIT and before emergence


def test_urea_switches() -> None:
    import datetime as dt

    days = [dt.date(2001, 12, 1) + dt.timedelta(days=k) for k in range(60)]
    dates = np.array([d.year * 1000 + d.timetuple().tm_yday for d in days])
    add = np.zeros((60, 3), F32)
    add[25, 0] = 20.0  # 2001-12-26 (2001360): LFD10 and the flush fall in the next year
    sw = urea_switches(dates, add * 0, add * 0, add, int(dates[0]))
    assert sw.fert_day[25] and sw.fert_day.sum() == 1
    on = np.flatnonzero(sw.iuon)
    assert on[0] == 25 and on[-1] == 45  # flushed 21 days after the application (day 46)
    assert sw.urea_flush[46] and sw.urea_flush.sum() == 1
    assert sw.lfd10[0] == dates[0] and sw.lfd10[25] == 2002005


#: a DSSAT48.INP excerpt as optempy2k writes it (two layers, the second with pH and CEC missing)
INP = "\n".join(
    [
        "*INITIAL CONDITIONS",
        "   MZ    1999115   200     0  1.00  1.00 -99.0     0  0.00  0.00  100.    0.",
        "      5. 0.189  0.40 0.077",
        "     15. 0.189   0.0  12.5",
        "*PLANTING DETAILS",
        "*SOIL" + " " * 15,
        " XXXX950008  AEES, AMES  -99    110. SOME LOAM",
        " -99         -99          42.000  -0.099 TAXON",
        " -99    0.09   9.8  0.40   84.  0.50  1.00 IB001 IB001 IB001 -99",
        "    5.       0.110 0.300 0.361 1.000  3.30  1.45 2.030  21.0 -99.0 -99.0  -9.0  6.40-99.00 10.80  0.20",
        "   15.       0.110 0.300 0.361 1.000  3.30  1.45 2.030  21.0 -99.0 -99.0  -9.0-99.00-99.00-99.00-99.00",
        "",
        "    5.-99.00 -99.0",
        "",
    ]
)


def test_inp_initial(tmp_path: Path) -> None:
    p = tmp_path / "DSSAT48.INP"
    p.write_text(INP)
    soil = read_inp_soil(p)
    np.testing.assert_array_equal(soil["DS"], np.array([5.0, 15.0], F32))
    ini = inp_initial(p, 4)
    np.testing.assert_array_equal(np.asarray(ini.no3_init), np.array([0.077, 12.5, 0, 0], F32))
    np.testing.assert_array_equal(np.asarray(ini.nh4_init), np.array([0.4, 0, 0, 0], F32))
    np.testing.assert_array_equal(np.asarray(ini.ph), np.array([6.4, 7.0, -99, -99], F32))  # SOILDYN default
    np.testing.assert_array_equal(np.asarray(ini.cec), np.array([10.8, 15.5, -99, -99], F32))
    np.testing.assert_array_equal(np.asarray(ini.adcoef), np.array([0.2, 0, 0, 0], F32))
    assert ini.oc is not None
    np.testing.assert_array_equal(np.asarray(ini.oc), np.array([2.03, 2.03, 0, 0], F32))
    # a missing OC: SOILDYN's estimate (0.15 (CLAY + SILT) + 0.69) / 10 (SOILDYN.for:702)
    p.write_text(INP.replace(" 1.45 2.030  21.0 -99.0", " 1.45 -99.0  21.0  30.0", 1))
    want = (F32(0.15) * (F32(21.0) + F32(30.0)) + F32(0.69)) / F32(10.0)
    np.testing.assert_array_equal(read_inp_soil(p)["OC"], np.array([want, 2.03], F32))
    with pytest.raises(AssertionError, match="3 layers"):
        read_inp_initial_n(p, 3)


def test_inhibitor_fertypes(tmp_path: Path) -> None:
    head = "@CDE  Description" + " " * 27 + "NO3%  NH4% Urea% UIEFF UIDUR NIEFF NIDUR\n"

    def row(code: int, ui: int, ni: int) -> str:
        return f"FE{code:03d} {'name':<35}   {0:5d} {0:5d} {100:5d} {ui:5d} {25:5d} {ni:5d} {30:5d}\n"

    p = tmp_path / "FERCH048.SDA"
    p.write_text("*Fertilizer\n" + head + row(5, 0, 0) + "!" + row(7, 50, 0)[1:] + row(202, 50, 0)
                 + "\n" + row(203, 0, 50) + "*END\n" + row(204, 50, 50))  # fmt: skip
    assert inhibitor_fertypes(p) == frozenset({202, 203})


def test_read_soilnibal(tmp_path: Path) -> None:
    text = (
        "!SOIL INORGANIC N BALANCE                         Initial               Final\n"
        "!                                                2002/060            2002/190\n"
        "!   Soil NO3                                        52.14              121.67\n"
        "!   Fertilizer N                                   126.00\n"
        "!   N leached                                                           17.35\n"
        "!   Balance                                                            -0.000\n"
    )
    p = tmp_path / "SoilNiBal.OUT"
    p.write_text(text)
    bal = read_soilnibal(p)
    assert bal["dates"] == (2002060.0, 2002190.0)
    assert bal["Soil NO3"] == (52.14, 121.67) and bal["Fertilizer N"] == (126.0, None)
    assert bal["N leached"] == (None, 17.35) and bal["Balance"] == (None, -0.0)

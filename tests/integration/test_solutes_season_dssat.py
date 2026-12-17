"""Whole seasons of the inorganic soil nitrogen (``solutes.init``, then ``solutes.rate`` +
``solutes.integr`` every day) against the printed DSSAT-CSM v4.8.6.0 reference, on every treatment
of the N-on treatment set.

The season is driven by ``solutes_season_harness.py`` from the reference's daily replay tables
(``<key>_{soil_drivers,plant_drivers,soil_n,spam_n_on,soil_props_on}.npz``, every input with its table,
field and phase in ``DRIVER_TABLE``; the soil albedo of the oxidation layer from the N-on water
table ``<key>_spam_in``) and from the treatment's model input file ``DSSAT48.INP`` (the initial
``NO3``/``NH4`` as ``SoilNi_init`` reads them, ``PH``, ``CEC``, ``ADCOEF``, ``OC`` as ``SOILDYN`` reads
them). It starts from ``soilni_init`` on the SEASINIT soil, as the reference does, and runs every
day of each season, the oxidation layer's days (``UNINCO``) included.

* the inputs: every treatment has its tables, its printed run and a ``DSSAT48.INP`` whose layers are
  the layers of the tables;
* the start: on the dumped treatments the initial concentrations, ``PH``, ``CEC``, ``ADCOEF``, the
  SEASINIT soil and soil temperature and the initialised pools equal the dumped ``SoilNi_init``
  call bit for bit, ``OC`` and ``BD1`` (``SP_BD(1)`` of the first row) the SEASINIT entry of
  ``SoilNi``; on every treatment ``OC(1)`` of ``DSSAT48.INP`` is the first row's ``OC1``;
* the drivers: on the dumped treatments every table-derived RATE input (the ports' ``SW`` (P7), ``ST``
  (PC3), ``XHLAI`` (P6 ``lai`` of the day before), ``MSALB`` (PD2); the carried ``KG2PPM``; ``DRN``,
  ``UPFLOW``, ``RAIN``, ``SNOW``, the ``SOILPROP`` ``LL``, ``DUL``, ``SAT``, ``BD``, ``DLAYR``, the
  additions, ``FERTDAY``, and ``IUON``, ``IUOF``, ``LFD10`` as the hydrolysis reads them: the exit
  values; the oxidation layer's ``YRDOY``, ``ES``, ``SRAD``, ``TMAX``, ``TMIN``, ``FERTYPE``, ``ADDOX*``)
  equals the dumped ``SoilNi`` RATE call bit for bit; the uptake's fill rule (0 without an
  ``MZ_NUPTAK`` call the day before, held across a day without a call, the maturity day's) equals the
  dumped ``UNO3``/``UNH4``, held days included;
* the sources of the ports and of the carried state, on every treatment: ``KG2PPM`` at the RATE entry
  of day d (``soil_drivers``) is the INTEGR-exit ``KG2PPM`` of day d - 1 (``soil_props_on``, and PN7's
  ``soil_n`` ``SP_KG2PPM``) and the carried ``solutes.kg2ppm`` after day d - 1, bit for bit; on day 1 it
  is the SEASINIT ``KG2PPM = 10 / (BD DLAYR)`` that ``soilni_init`` forms, which also equals the dumped
  SEASINIT ``SOILPROP % KG2PPM`` (``SoilNi`` and ``SoilNi_init``) on the dumped treatments and
  ``soil_props_on`` row 0 on every treatment; the P6 ``lai`` of day d - 1 (the crop's ``XHLAI`` as
  ``SPAM`` RATE of day d reads it, ``spam_n_on``) is the ``XHLAI`` of the ``SoilNi`` RATE entry of day d
  on every day, the maturity day, the day after it and the harvest day (the last row) named;
* ``SoilNi.OUT``: daily ``NIAD``, ``NITD``, ``NHTD`` and the per-layer ``NO3``/``NH4`` concentrations
  (``NI1D``.., ``NH1D``..) within 1 % where the value is at least 100 print units and one print unit
  otherwise, and at the last compared day the season totals ``NAPC`` (fertiliser), ``NMNC``
  (mineralised), ``NIMC`` (immobilised), ``NLCC`` (leached), ``NUCM`` (uptake) and ``NDNC``
  (denitrified) within one print unit;
* the carried ``OC(1)`` (``SOILDYN`` INTEGR, ``SOILDYN.for:1202``) after each RATE call equals the
  next day's ``OC1`` row bit for bit on every treatment;
* ``SoilNiBal.OUT`` on every season: the Initial and Final soil ``NO3``,
  ``NH4``, urea, the fertiliser, mineralised, immobilised, leached, tile-drain and uptake terms within
  one print unit (0.01 kg[N] ha-1); the nitrogen gases (in the soil and emitted as N2O, N2 and NO;
  ``N2Oemit`` is not ported) as their sum against the gases produced, within one print unit plus the
  rounding of the four printed terms; ``NH3 loss`` is the season's ``TOTAML`` within one print unit
  (UFGA8201 t06: 5.09 kg[N] ha-1 within 0.01) and the unreleased fertiliser 0. The
  harvest residue is not a term of this balance (it enters the organic pools and ``SoilNBalSum``,
  S/SoilUtilities/SoilNBalSum.for:98), so the Final column is the state after the last INTEGR.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from solutes_season_harness import (
    DUMPED,
    INP_RUNS,
    N_ON_SET,
    N_SETS,
    RATE,
    REF_TRT,
    SEASINIT,
    Printed,
    Season,
    call_dump,
    inp_initial,
    load_tables,
    read_inp_soil,
    read_soilni_out,
    read_soilnibal,
    run_season,
    season_inputs,
    uptake_fill,
)

from agrijax.port.data_layout import data_path, public_keys

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen reference data (cluster)")

F32 = np.float32
#: the season totals of SoilNi.OUT and the port's accumulators (state field, factor)
TOTALS = {"NAPC": ("cumsumfert", 1.0), "NMNC": ("cminern", 1.0), "NIMC": ("cimmobn", 1.0),
          "NLCC": ("cleach", 1.0), "NUCM": ("wtnup", 10.0), "NDNC": ("cnox", 1.0)}  # fmt: skip
#: SoilNiBal.OUT terms: label -> ((column, state field, factor), ...); column 0 is Initial (the
#: pools of the start state; the fertiliser and mineralised totals are printed there), 1 Final
BALANCE: dict[str, tuple[tuple[int, str, float], ...]] = {
    "Soil NO3": ((0, "sno3", 1.0), (1, "sno3", 1.0)),
    "Soil NH4": ((0, "snh4", 1.0), (1, "snh4", 1.0)),
    "Soil Urea": ((0, "urea", 1.0), (1, "urea", 1.0)),
    "Fertilizer N": ((0, "cumsumfert", 1.0),),
    "Mineralized N": ((0, "cminern", 1.0),),
    "N immobilized": ((1, "cimmobn", 1.0),),
    "N leached": ((1, "cleach", 1.0),),
    "N loss to tile drainage": ((1, "cntiledr", 1.0),),
    "N Uptake From Soil": ((1, "wtnup", 10.0),),
    "NH3 loss": ((1, "totaml", 1.0),),
}
#: the named seasonal ammonia loss (SoilNiBal.OUT of the one-treatment run, kg[N] ha-1)
NH3_NAMED = {"UFGA8201_t06": 5.09}
#: the pools whose Initial value is the start state
POOLS = ("sno3", "snh4", "urea")
#: stored and emitted gases of SoilNiBal.OUT, and the port's produced gases
GASES_PRINTED = ("Soil N gases", "N2O loss", "N2 loss", "NO loss")
GASES_PORT = ("cn2odenit", "cn2onitrif", "cn2", "cnoflux")
#: print unit of SoilNiBal.OUT (two decimals)
BAL_UNIT = 0.01


def _treatments(data_dir: Path) -> list[str]:
    p = data_dir / N_SETS / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    return list(public_keys(data_dir, json.loads(p.read_text()))[N_ON_SET])


def _within(got: np.ndarray, want: np.ndarray, dec: np.ndarray) -> np.ndarray:
    unit = 10.0 ** (-dec.astype(float))
    tol = np.where(np.abs(want) >= 100 * unit, 0.01 * np.abs(want), unit)
    return np.abs(got - want) <= tol + 1e-9


def _total(x: Any, field: str, i: int | None = None) -> float:
    v = np.asarray(getattr(x, field), np.float64)
    return float(np.sum(v if i is None else v[i]))


def _inp(data_dir: Path, key: str) -> Path:
    return data_path(data_dir, INP_RUNS) / key / "DSSAT48.INP"


def _season(data_dir: Path, key: str) -> tuple[Printed, Season]:
    t = load_tables(data_dir, key)
    out = data_dir / REF_TRT / key / "SoilNi.OUT"
    assert t is not None and out.is_file(), key
    pr = read_soilni_out(out)
    initial = inp_initial(_inp(data_dir, key), t["soil_drivers"]["SW"].shape[-1])
    return pr, season_inputs(t, initial)


def test_every_treatment_has_its_inputs(data_dir: Path) -> None:
    """Every treatment of the N-on set has its tables, its printed run and a ``DSSAT48.INP`` with the
    layers of the tables (``NLAYR`` and the depths of ``soil_props_on`` row 0)."""
    bad: list[str] = []
    keys = _treatments(data_dir)
    for key in keys:
        t = load_tables(data_dir, key)
        if (
            t is None
            or not (data_dir / REF_TRT / key / "SoilNi.OUT").is_file()
            or not _inp(data_dir, key).is_file()
        ):
            bad.append(f"{key}: tables, SoilNi.OUT or DSSAT48.INP missing")
            continue
        ds = read_inp_soil(_inp(data_dir, key))["DS"]
        sp = t["soil_props_on"]
        nl = int(sp["NLAYR"][0])
        dlayr = np.asarray(sp["DLAYR"][0], F32)[:nl]
        if ds.size != nl or not np.array_equal(np.diff(np.r_[F32(0.0), ds]), dlayr):
            bad.append(f"{key}: DSSAT48.INP depths {ds} vs DLAYR {dlayr}")
        oc1 = read_inp_soil(_inp(data_dir, key))["OC"][0]
        if oc1 != F32(t["soil_drivers"]["OC1"][0]):
            bad.append(
                f"{key}: DSSAT48.INP OC(1) {oc1} vs OC1 of the first row {t['soil_drivers']['OC1'][0]}"
            )
    print(f"inputs of {len(keys)} N-on treatments")
    assert not bad, "\n".join(bad)


def test_season_start_on_dumped(data_dir: Path) -> None:
    """The initial concentrations and soil chemistry of ``DSSAT48.INP``, the SEASINIT soil (``soil_props_on`` row 0, soil
    temperature 0) and ``soilni_init`` on them equal the dumped ``SoilNi_init`` call."""
    n = 0
    bad: list[str] = []
    for key in DUMPED:
        c = call_dump(data_dir, "SOILNI_INIT", key)
        if c is None or load_tables(data_dir, key) is None or not (data_dir / REF_TRT / key).is_dir():
            continue
        n += 1
        _, season = _season(data_dir, key)
        nl = int(np.asarray(c["out.NLAYR"]).reshape(-1)[0])
        d = lambda k: np.asarray(c[k][0], F32)[:nl]  # noqa: B023, E731
        s0, ini = season.state0, season.params.initial
        pairs = {
            "NO3": (np.maximum(np.asarray(ini.no3_init)[:nl], F32(1e-6)), d("out.NO3")),
            "NH4": (np.maximum(np.asarray(ini.nh4_init)[:nl], F32(1e-6)), d("out.NH4")),
            "PH": (np.asarray(ini.ph), np.asarray(c["in.SOILPROP%PH"][0], F32)),
            "CEC": (np.asarray(ini.cec), np.asarray(c["in.SOILPROP%CEC"][0], F32)),
            "ADCOEF": (np.asarray(ini.adcoef), np.asarray(c["in.SOILPROP%ADCOEF"][0], F32)),
            "ST": (np.zeros(nl, F32), d("in.ST")),
            "KG2PPM": (np.asarray(s0.soil_n_conc.kg2ppm)[:nl], d("out.KG2PPM")),
            "KG2PPM (in)": (np.asarray(s0.kg2ppm)[:nl], d("in.SOILPROP%KG2PPM")),
            "SNO3": (np.asarray(s0.sno3)[:nl], d("out.SNO3")),
            "SNH4": (np.asarray(s0.snh4)[:nl], d("out.SNH4")),
            "TFNITY": (np.asarray(s0.tfnity)[:nl], d("out.TFNITY")),
        }
        s = call_dump(data_dir, "SOILNI", key)
        if s is not None:
            (j0,) = s.calls(SEASINIT)[:1]
            pairs["OC"] = (np.asarray(ini.oc)[:nl], np.asarray(s["in.SOILPROP%OC"][int(j0)], F32)[:nl])
            pairs["SEASINIT KG2PPM"] = (
                np.asarray(s0.kg2ppm)[:nl],
                np.asarray(s["in.SOILPROP%KG2PPM"][int(j0)], F32)[:nl],
            )
            pairs["BD1"] = (np.asarray(s0.bd1), np.asarray(s["out.BD1"][int(j0)], F32))
        bad += [f"{key} {k}: {g} vs {w}" for k, (g, w) in pairs.items() if not np.array_equal(g, w)]
        assert np.all(np.asarray(s0.dlag) == 0) and np.all(np.asarray(s0.ndays_wet) == 0)
    if not n:
        pytest.skip("no SoilNi_init dumps")
    assert not bad, "\n".join(bad)


def test_table_inputs_on_dumped(data_dir: Path) -> None:
    """Every table-derived RATE input equals the dumped ``SoilNi`` RATE call of the day."""
    bad: list[str] = []
    n = 0
    for key in DUMPED:
        t = load_tables(data_dir, key)
        s = call_dump(data_dir, "SOILNI", key)
        if t is None or s is None:
            continue
        season = season_inputs(t, inp_initial(_inp(data_dir, key), t["soil_drivers"]["SW"].shape[-1]))
        f, a = season.forcing, season.forcing.additions
        assert season.sw is not None and season.soil_temp is not None
        assert season.canopy is not None and season.albedo is not None
        for i, day in enumerate(season.dates):
            d = int(day)
            j = s.at(d, RATE)
            if j is None:
                bad.append(f"{key} {d}: no RATE call")
                continue
            n += 1
            nl = int(s["in.SOILPROP%NLAYR"][j])
            lay = lambda k: np.asarray(s[k][j], F32)[:nl]  # noqa: B023, E731
            want: dict[str, Any] = {
                "SW": lay("in.SW"), "ST": lay("in.ST"), "DRN": lay("in.DRN"), "UPFLOW": lay("in.UPFLOW"),
                "RAIN": F32(s["in.WEATHER%RAIN"][j]), "SNOW": F32(s["in.SNOW"][j]),
                "LL": lay("in.SOILPROP%LL"), "DUL": lay("in.SOILPROP%DUL"), "SAT": lay("in.SOILPROP%SAT"),
                "BD": lay("in.SOILPROP%BD"), "DLAYR": lay("in.SOILPROP%DLAYR"),
                "KG2PPM": lay("in.SOILPROP%KG2PPM"), "ADDSNO3": lay("in.FERTDATA%ADDSNO3"),
                "ADDSNH4": lay("in.FERTDATA%ADDSNH4"), "ADDUREA": lay("in.FERTDATA%ADDUREA"),
                "UNINCO": bool(s["in.FERTDATA%UNINCO"][j]), "FERTDAY": int(s["in.FERTDATA%FERTDAY"][j]) == d,
                "IUON": bool(s["out.IUON"][j]), "IUOF": d % 1000 == int(s["out.IUOF"][j]),
                "LFD10": int(s["out.LFD10"][j]), "YRDOY": d, "ES": F32(s["in.ES"][j]),
                "SRAD": F32(s["in.WEATHER%SRAD"][j]), "TMAX": F32(s["in.WEATHER%TMAX"][j]),
                "TMIN": F32(s["in.WEATHER%TMIN"][j]), "XHLAI": F32(s["in.XHLAI"][j]),
                "MSALB": F32(s["in.SOILPROP%MSALB"][j]), "FERTYPE": int(s["in.FERTDATA%FERTYPE"][j]),
                "ADDOXU": F32(s["in.FERTDATA%ADDOXU"][j]), "ADDOXH4": F32(s["in.FERTDATA%ADDOXH4"][j]),
                "ADDOXN3": F32(s["in.FERTDATA%ADDOXN3"][j]),
            }  # fmt: skip
            # the carried KG2PPM: the previous INTEGR's (the first day: soilni_init's SEASINIT value)
            kg = season.state0.kg2ppm if i == 0 else f.kg2ppm_integr[i - 1]
            got: dict[str, Any] = {
                "SW": season.sw[i], "ST": season.soil_temp.st[i], "DRN": f.drn[i], "UPFLOW": f.upflow[i],
                "RAIN": f.rain[i], "SNOW": f.snow[i], "LL": f.ll[i], "DUL": f.dul[i], "SAT": f.sat[i], "BD": f.bd[i],
                "DLAYR": f.dlayr[i], "KG2PPM": kg, "ADDSNO3": a.add_no3[i], "ADDSNH4": a.add_nh4[i],
                "ADDUREA": a.add_urea[i], "UNINCO": a.uninco[i], "FERTDAY": a.fert_day[i], "IUON": a.iuon[i],
                "IUOF": a.urea_flush[i], "LFD10": a.lfd10[i], "YRDOY": f.yrdoy[i], "ES": f.es[i],
                "SRAD": f.srad[i], "TMAX": f.tmax[i], "TMIN": f.tmin[i], "XHLAI": season.canopy.lai[i, 0],
                "MSALB": season.albedo.msalb[i], "FERTYPE": a.fertype[i], "ADDOXU": a.add_oxu[i],
                "ADDOXH4": a.add_oxh4[i], "ADDOXN3": a.add_oxn3[i],
            }  # fmt: skip
            for k, w in want.items():
                g = np.asarray(got[k])
                g = g[:nl] if g.ndim else g
                if not np.array_equal(g, np.asarray(w)):
                    bad.append(f"{key} {d} {k}: {g} vs {w}")
    if not n:
        pytest.skip("no tables")
    assert not bad, f"{len(bad)} differences:\n" + "\n".join(bad[:40])


def test_kg2ppm_is_carried(data_dir: Path) -> None:
    """``KG2PPM`` of the RATE entry of day d (``soil_drivers`` ``SP_KG2PPM``) is the INTEGR-exit
    ``KG2PPM`` of day d - 1 (``soil_props_on`` ``KG2PPM``, ``soil_n`` ``SP_KG2PPM``) and the carried
    ``solutes.kg2ppm`` after day d - 1, bit for bit on every treatment; day 1 reads the SEASINIT value
    ``soilni_init`` forms, ``10 / (BD DLAYR)`` of the first row, which is ``soil_props_on`` row 0."""
    bad: list[str] = []
    keys = _treatments(data_dir)
    n_days = 0
    for key in keys:
        _, season = _season(data_dir, key)
        t = load_tables(data_dir, key)
        assert t is not None
        nlayr = np.asarray(t["soil_props_on"]["NLAYR"])
        act = np.arange(t["soil_drivers"]["SW"].shape[-1])[None, :] < nlayr[:, None]
        m = lambda x: np.where(act, np.asarray(x, F32), F32(0.0))  # noqa: B023, E731
        rate_in = m(t["soil_drivers"]["SP_KG2PPM"])
        integr_out = m(t["soil_props_on"]["KG2PPM"])
        pn7 = m(t["soil_n"]["SP_KG2PPM"])
        days = run_season(season)
        carried = np.asarray(days.kg2ppm)
        seasinit = np.asarray(season.state0.kg2ppm)
        n_days += rate_in.shape[0]
        checks = {
            "RATE entry of day 1 vs SEASINIT": (rate_in[0], seasinit),
            "soil_props_on row 0 vs SEASINIT": (integr_out[0], seasinit),
            "RATE entry of day d vs INTEGR exit of d-1": (rate_in[1:], integr_out[:-1]),
            "RATE entry of day d vs PN7 of d-1": (rate_in[1:], pn7[:-1]),
            "RATE entry of day d vs carried after d-1": (rate_in[1:], carried[:-1]),
        }
        for name, (g, w) in checks.items():
            if not np.array_equal(g, w):
                rows = np.unique(np.nonzero(np.atleast_2d(g != w))[0])
                bad.append(f"{key} {name}: {rows.size} rows differ, first {rows[:5]}")
    print(f"KG2PPM carried: {len(keys)} treatments, {n_days} RATE days")
    assert len(keys) == 43
    assert not bad, "\n".join(bad[:40])


def test_canopy_lai_is_yesterdays_xhlai(data_dir: Path) -> None:
    """The P6 ``lai`` of day d - 1 (``spam_n_on`` ``XHLAI``: the crop's ``XHLAI`` as ``SPAM`` RATE of day
    d reads it) is the ``XHLAI`` of the ``SoilNi`` RATE entry of day d (``soil_drivers``) bit for bit on
    every day of every treatment, the maturity day (the day after the last ``MZ_NUPTAK`` call), the
    day after it and the harvest day (the last row of the season) among them."""
    bad: list[str] = []
    named: dict[str, tuple[int, int, int]] = {}
    keys = _treatments(data_dir)
    for key in keys:
        _, season = _season(data_dir, key)
        t = load_tables(data_dir, key)
        assert t is not None and season.canopy is not None
        want = np.asarray(t["soil_drivers"]["XHLAI"], F32)
        got = np.asarray(season.canopy.lai)[:, 0]
        diff = np.nonzero(got != want)[0]
        if diff.size:
            bad.append(f"{key}: {diff.size} days differ, first {[int(season.dates[i]) for i in diff[:5]]}")
        dates = season.dates
        pdates = t["plant_drivers"]["date"]
        k = int(np.searchsorted(dates, pdates[-1])) if pdates.size else dates.size
        if k + 2 < dates.size:
            named[key] = (int(dates[k + 1]), int(dates[k + 2]), int(dates[-1]))
    print(f"P6 lai lag 1: {len(keys)} treatments; (maturity, day after, harvest) {named}")
    assert len(keys) == 43 and len(named) == len(keys), sorted(set(keys) - set(named))
    assert not bad, "\n".join(bad[:40])


def test_uptake_fill_rule_on_dumped(data_dir: Path) -> None:
    """The fill rule on every dumped RATE call; the maturity days (the day after the last
    ``MZ_NUPTAK`` call) are named: the RATE of the maturity day subtracts the last call's uptake and
    the RATE of the day after subtracts 0 (no hold after maturity)."""
    bad: list[str] = []
    n = n_held = 0
    maturity: dict[str, int] = {}
    for key in DUMPED:
        t = load_tables(data_dir, key)
        s = call_dump(data_dir, "SOILNI", key)
        if t is None or s is None:
            continue
        dates = t["soil_drivers"]["date"]
        up = uptake_fill(dates, t["plant_drivers"])
        for i, d in enumerate(dates):
            j = s.at(int(d), RATE)
            if j is None:
                continue
            n += 1
            if not (np.array_equal(up.no3[i], np.asarray(s["in.UNO3"][j], F32))
                    and np.array_equal(up.nh4[i], np.asarray(s["in.UNH4"][j], F32))):  # fmt: skip
                bad.append(f"{key} {int(d)}")
        n_held += len(up.held)
        pdates = t["plant_drivers"]["date"]
        k = int(np.searchsorted(dates, pdates[-1])) if pdates.size else dates.size
        if k + 2 < dates.size and s.at(int(dates[k + 2]), RATE) is not None:
            mat, after = int(dates[k + 1]), s.at(int(dates[k + 2]), RATE)
            maturity[key] = mat
            if np.any(np.asarray(s["in.UNO3"][after])) or np.any(np.asarray(s["in.UNH4"][after])):
                bad.append(f"{key}: the RATE after the maturity day {mat} subtracts an uptake")
        print(f"{key}: uptake held on {up.held}, 0 without a call on {len(up.zero)} days")
    if not n:
        pytest.skip("no tables")
    assert not bad, "\n".join(bad[:30])
    assert n_held > 0, "no held day on the dumps: the held branch is not compared"
    print(f"maturity days (the next RATE subtracts 0): {maturity}")
    assert maturity, "no maturity day on the dumps: the rule after maturity is not compared"


def _balance(data_dir: Path, key: str, season: Season, days: Any) -> list[str]:
    path = data_dir / REF_TRT / key / "SoilNiBal.OUT"
    assert path.is_file(), path
    bal = read_soilnibal(path)
    last = len(season.dates) - 1
    ini_d, fin_d = bal["dates"]
    if (int(ini_d or 0), int(fin_d or 0)) != (int(season.dates[0]), int(season.dates[last])):
        return [f"{key} SoilNiBal dates {bal['dates']} vs {season.dates[0]}..{season.dates[last]}"]
    bad: list[str] = []
    for label, terms in BALANCE.items():
        for col, field, fac in terms:
            want = bal[label][col]
            assert want is not None, (key, label, col)
            start = col == 0 and field in POOLS
            g = (_total(season.state0, field) if start else _total(days, field, last)) * fac
            if abs(g - want) > BAL_UNIT + 1e-9:
                bad.append(f"{key} SoilNiBal {label} ({('Initial', 'Final')[col]}): {g:.4f} vs {want}")
    if bal["Unreleased fert N"][1] != 0.0:
        bad.append(
            f"{key} SoilNiBal Unreleased fert N: {bal['Unreleased fert N'][1]} (not ported, expected 0)"
        )
    if key in NH3_NAMED:
        g = _total(days, "totaml", last)
        if bal["NH3 loss"][1] != NH3_NAMED[key] or abs(g - NH3_NAMED[key]) > BAL_UNIT + 1e-9:
            bad.append(f"{key} NH3 loss {g:.4f} vs named {NH3_NAMED[key]} (printed {bal['NH3 loss'][1]})")
    printed = sum(float(bal[k][1] or 0.0) for k in GASES_PRINTED)
    produced = sum(_total(days, k, last) for k in GASES_PORT)
    if abs(produced - printed) > BAL_UNIT + len(GASES_PRINTED) * BAL_UNIT / 2 + 1e-9:
        bad.append(f"{key} SoilNiBal gases: produced {produced:.4f} vs printed {printed:.2f}")
    return bad


def test_whole_seasons(data_dir: Path) -> None:
    keys = _treatments(data_dir)
    bad: list[str] = []
    with_ox: dict[str, int] = {}
    balanced: list[str] = []
    n_days = 0
    worst_oc = 0.0
    for key in keys:
        pr, season = _season(data_dir, key)
        days = run_season(season)
        row = {int(d): i for i, d in enumerate(pr.dates)}
        uninco = np.asarray(season.forcing.additions.uninco)
        stop = uninco.size
        if uninco.any():
            with_ox[key] = int(uninco.sum())
        # the carried OC(1): after the RATE of day d it is OC1 of the next row (SOILDYN INTEGR of day d)
        oc_next = np.asarray(load_tables(data_dir, key)["soil_drivers"]["OC1"], F32)[1:]  # type: ignore[index]
        oc_got = np.asarray(days.oc1, F32)[:-1]
        rel = np.abs(oc_got.astype(np.float64) - oc_next) / np.maximum(np.abs(oc_next), 1e-30)
        worst_oc = max(worst_oc, float(rel.max()) if rel.size else 0.0)
        if rel.size and float(rel.max()) > 0.0:  # bit-exact: the carry is one REAL*4 update a day
            i = int(np.argmax(rel))
            bad.append(f"{key} OC(1) after RATE of {int(season.dates[i])}: {oc_got[i]} vs {oc_next[i]}")
        nl_print = sum(1 for c in pr.values if c.startswith("NI") and c[2:].rstrip("D").isdigit())
        last = None
        for i in range(stop):
            d = int(season.dates[i])
            if d not in row:
                continue
            r = row[d]
            last = (i, r)
            n_days += 1
            sno3, snh4 = np.asarray(days.sno3[i], np.float64), np.asarray(days.snh4[i], np.float64)
            got = {"NIAD": sno3.sum() + snh4.sum(), "NITD": sno3.sum(), "NHTD": snh4.sum()}
            no3 = np.asarray(days.soil_n_conc.no3_ppm[i], np.float64)
            nh4 = np.asarray(days.soil_n_conc.nh4_ppm[i], np.float64)
            for L in range(nl_print):
                tag = f"{L + 1}D" if L < 9 else f"{L + 1}"
                got[f"NI{tag}"] = no3[L]
                got[f"NH{tag}"] = nh4[L]
            for col, g in got.items():
                if col in pr.values and not _within(np.array(g), pr.values[col][r], pr.decimals[col][r]):
                    bad.append(f"{key} {d} {col}: {g:.4f} vs {pr.values[col][r]}")
        if last is not None:
            i, r = last
            for col, (field, fac) in TOTALS.items():
                g = _total(days, field, i) * fac
                unit = 10.0 ** (-pr.decimals[col][r])
                if abs(g - pr.values[col][r]) > unit + 1e-9:
                    bad.append(f"{key} season {col}: {g:.3f} vs {pr.values[col][r]}")
        bad += _balance(data_dir, key, season, days)
        balanced.append(key)
    print(f"whole seasons: {len(keys)} treatments, {n_days} days compared, SoilNiBal on "
          f"{len(balanced)}; UNINCO days: {with_ox}; OC(1) largest relative difference {worst_oc:.2e}")  # fmt: skip
    assert len(balanced) == len(keys) and len(with_ox) == 14, (len(balanced), sorted(with_ox))
    assert not bad, f"{len(bad)} differences:\n" + "\n".join(bad[:60])

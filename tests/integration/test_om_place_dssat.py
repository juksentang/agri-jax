"""``OM_Place`` (host-side, ``agrijax.sites.soil_om_inputs``) and the organic matter of a season with an
incorporated residue application against DSSAT-CSM v4.8.6.0.

The reference: six runs of the nitrogen-on treatments with a fully incorporated residue (2000 kg ha-1
of ``RE001`` or ``RE107``, 100 % to 15 cm; ``<data-dir>/n/runs_residue``: ``exp/<run>/`` the edited FileX,
``ref/<run>/`` the printed run, ``dumps/cases/<ROUTINE>/<run>.npz`` the call dumps,
``tables/<run>_*.npz`` the replay tables of the same layout as the nitrogen-on set's). On each run:

* ``OM_Place``: the applications read from the FileX (``residue_applications``) placed by
  :func:`~agrijax.sites.soil_om_inputs.om_place` give the dumped ``OMAData`` of every ``OM_Place``
  RATE exit (``ResWt``, ``ResE(:, N)`` of the surface and the layers, ``ResDat`` of the day, the season
  totals ``CumResWt``, ``CumResE(N)``) to REAL*4, and on the residue day the ``IPSOIL`` chemistry of
  the residue type equals the ``PRCHO``, ``PRCEL``, ``PRLIG`` of the ``SoilOrg`` RATE exit;
* every ``SoilOrg`` RATE and INTEGR call (the residue day among them) fed its entry values gives its
  dumped exit to REAL*4 (the criteria of ``test_soil_om_dssat.py``), ``MULCHMASS = 0`` on every call;
* the producer admits the run (a fully incorporated residue, ``nitrogen="ceres"``) and the whole
  season of ``soil_om`` driven by the run's replay tables gives every printed column of its
  ``SoilOrg.OUT`` and the terms and the balance row of its ``SoilNoBal.OUT`` (the criteria of
  ``test_soil_om_season_dssat.py``: one ``F10.2`` unit, ``balance_tol``).

Skips (``allow_skip``) without the reference data or the engine mirror ``AGRI_JAX_DSSAT`` (cluster).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from soil_om_harness import INTEGR, RATE, CallDump, integr_inputs, om_season, rate_inputs, run_om
from test_soil_om_dssat import F32_REL, _cmp, _guards, _rate_pairs
from test_soil_om_season_dssat import (
    TERM_UNIT,
    _at,
    _columns,
    _read_nobal,
    _read_out,
    _within,
    balance_ratios,
    balance_tol,
)

from agrijax.io.dssat import read_filex
from agrijax.io.dssat.native_management import switches, treatment_levels
from agrijax.io.dssat.native_n import read_residue_table, residue_applications, residue_option
from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
from agrijax.port.data_layout import data_name, data_path
from agrijax.processes.soil_om.balance import organic_n_balance
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import soilorg_rate
from agrijax.sites.soil_om_inputs import om_place

pytestmark = pytest.mark.allow_skip(reason="needs the incorporated-residue reference runs (cluster)")

RUNS = "n/runs_residue"
F32 = np.float32


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def runs(data_dir: Path) -> dict[str, dict]:
    p = data_path(data_dir, RUNS) / "ref" / "manifest.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    r = json.loads(p.read_text())["runs"]
    assert len(r) == 6, sorted(r)
    return r


def _dump(data_dir: Path, routine: str, run: str) -> CallDump:
    p = data_path(data_dir, RUNS) / "dumps" / "cases" / routine / f"{run}.npz"
    assert p.is_file(), p
    return CallDump(p)


def _filex(data_dir: Path, run: str, meta: dict) -> Path:
    exp = meta["exp"]
    return data_path(data_dir, RUNS) / "exp" / run / exp / f"{exp}.MZX"


def _ok(got: object, want: object, scale: float) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= F32_REL * np.abs(w) + 2.0 * float(np.spacing(F32(max(scale, 1e-30))))


def test_om_place_exit(data_dir: Path, eng: Path, runs: dict[str, dict]) -> None:
    bad: list[str] = []
    n_days = 0
    std = eng / "source" / "Data" / "StandardData"
    table = read_residue_table(std / "RESCH048.SDA")
    for run, meta in runs.items():
        fx = _filex(data_dir, run, meta)
        x = read_filex(fx)
        trno = int(meta["trno"])
        c = _dump(data_dir, "OM_PLACE", run)
        so = _dump(data_dir, "SOILORG", run)
        fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
        prof = find_soil_profile(
            str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
        )
        soil = native_soil(prof, switches(x, trno).mesol)
        rows = c.calls(RATE)
        days = [int(d) for d in c.date[rows]]
        apps = residue_applications(x, trno, table, first_day=int(c["in.YRSIM"][int(rows[0])]))
        assert apps and not any(a.surface_share for a in apps), (run, apps)
        om = om_place(apps, residue_option(x, trno), days, np.asarray(soil.dlayr, F32), soil.nl, table)
        nl = soil.nl
        hit = 0
        for t, j in enumerate(rows):
            j = int(j)
            n_days += 1
            for name, got, want in (
                ("RESWT", om.res_wt[t, : nl + 1], c["out.OMADATA%RESWT"][j, : nl + 1]),
                ("RESE", om.res_n[t, : nl + 1], c["out.OMADATA%RESE"][j, : nl + 1, 0]),
                ("CUMRESWT", om.cum_res_wt[t], c["out.OMADATA%CUMRESWT"][j]),
                ("CUMRESE", om.cum_res_n[t], c["out.OMADATA%CUMRESE"][j, 0]),
            ):
                w = np.asarray(want)
                if not _ok(got, w, float(np.max(np.abs(w)))).all():
                    bad.append(f"{run} {days[t]} {name}: {np.asarray(got)} vs {w}")
            res_day = int(c["out.OMADATA%RESDAT"][j]) == days[t]
            if bool(om.res_day[t]) != res_day:
                bad.append(f"{run} {days[t]} RESDAT: {bool(om.res_day[t])} vs {res_day}")
            if res_day:
                hit += 1
                js = so.at(days[t], RATE)
                assert js is not None, (run, days[t])
                want = [so[f"out.{k}"][js] for k in ("PRCHO", "PRCEL", "PRLIG")]
                if not np.array_equal(om.res_frac[t], np.asarray(want, F32)):
                    bad.append(f"{run} {days[t]} residue chemistry {om.res_frac[t]} vs {want}")
                rtype = c["out.OMADATA%RESTYPE"][j]
                rtype = rtype.decode() if isinstance(rtype, bytes) else str(rtype)
                if int(om.restype[t]) != int(rtype.strip()[2:5]):
                    bad.append(f"{run} {days[t]} RESTYPE {int(om.restype[t])} vs {rtype}")
        if hit != len(apps):
            bad.append(f"{run}: {hit} residue days, {len(apps)} applications")
    print(f"OM_Place: {len(runs)} runs, {n_days} RATE days")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])


def test_soilorg_calls_on_the_residue_runs(data_dir: Path, runs: dict[str, dict]) -> None:
    bad: list[str] = []
    n_values = 0
    residue_calls = 0
    for run in runs:
        s = _dump(data_dir, "SOILORG", run)
        for j in s.calls(RATE):
            j = int(j)
            _guards(bad, run, s, j)
            nl = int(s["in.SOILPROP%NLAYR"][j])
            if int(s["in.CONTROL%YRDOY"][j]) == int(s["in.OMADATA%RESDAT"][j]):
                residue_calls += 1
            out = soilorg_rate.fn(*rate_inputs(s, j))
            w = lambda k, s=s, j=j: s[f"out.{k}"][j]  # noqa: E731
            for name, got, want, scale in _rate_pairs(out, w, nl):
                if not name.endswith("/pool"):
                    n_values += _cmp(bad, f"{run} {int(s.date[j])} RATE {name}", got, want, scale)
        for j in s.calls(INTEGR):
            j = int(j)
            _guards(bad, run, s, j)
            nl = int(s["in.SOILPROP%NLAYR"][j])
            out = soilorg_integr.fn(*integr_inputs(s, j))
            w = lambda k, s=s, j=j: s[f"out.{k}"][j]  # noqa: E731
            for name, got, want in (
                ("FPOOL", out.fpool[:nl], w("FPOOL")[:nl]), ("FON", out.fon[:nl], w("FON")[:nl]),
                ("SSOMC", out.ssomc[:nl], w("SSOMC")[1 : nl + 1]),
                ("SSOME", out.ssome[:nl], w("SSOME")[1 : nl + 1, 0]),
                ("PN5 SOMLITC", out.som_flux.somlitc[: nl + 1], w("SOMLITC")[: nl + 1]),
                ("MULCHMASS", out.mulchmass, w("MULCH%MULCHMASS")),
            ):  # fmt: skip
                n_values += _cmp(bad, f"{run} {int(s.date[j])} INTEGR {name}", got, want)
    print(f"SoilOrg on the residue runs: {n_values} values, {residue_calls} residue-day RATE calls")
    assert residue_calls == len(runs), residue_calls
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])


def test_whole_runs(data_dir: Path, eng: Path, runs: dict[str, dict]) -> None:
    bad: list[str] = []
    balance: list[tuple[str, float, float, float, float]] = []
    n_rows = 0
    for run, meta in runs.items():
        season = om_season(
            data_dir,
            eng,
            run,
            tables=Path(data_name(data_dir, RUNS)) / "tables",
            filex=_filex(data_dir, run, meta),
            trno=int(meta["trno"]),
        )
        assert season is not None, run
        assert np.asarray(season.forcing.additions.res_day).any(), run
        s0, _, integ = run_om(season)
        assert np.all(np.asarray(integ.mulchmass) == 0.0), run
        dates, vals, unit = _read_out(data_path(data_dir, RUNS) / "ref" / run / "SoilOrg.OUT")
        pos = {int(d): i for i, d in enumerate(season.dates)}
        cw = np.asarray(season.forcing.additions.cum_res_wt)
        cn = np.asarray(season.forcing.additions.cum_res_n)
        for r, d in enumerate(dates):
            if vals["DAS"][r] == 0:
                s, cwt, cnt, dsd = s0, 0.0, 0.0, np.asarray(season.ds0)
            else:
                i = pos.get(int(d))
                if i is None:
                    continue
                s, cwt, cnt, dsd = _at(integ, i), float(cw[i]), float(cn[i]), season.ref["DS"][i]
            n_rows += 1
            for col, v in _columns(s, cwt, cnt, dsd, season.nlayr).items():
                if col in vals and not _within(v, float(vals[col][r]), float(unit[col][r])):
                    bad.append(f"{run} {int(d)} {col}: {v:.4f} vs {float(vals[col][r])}")
        last = _at(integ, season.dates.size - 1)
        cum_n = float(np.asarray(season.forcing.additions.cum_res_n)[-1])
        bal = organic_n_balance(last, cum_res_n=cum_n, last_senesced_n=season.last_senesced_n)
        printed = _read_nobal(data_path(data_dir, RUNS) / "ref" / run / "SoilNoBal.OUT")
        for label, got, col in (
            ("Soil Humus N", bal.humus_n_final, 1), ("Soil Litter N", bal.litter_n_final, 1),
            ("N from Organic Applications", bal.applied_n, 0), ("N immobilized", bal.immobilised_n, 0),
            ("N mineralized", bal.mineralised_n, 1),
        ):  # fmt: skip
            want = printed[label][col]
            assert want is not None, (run, label)
            if abs(float(got) - want) > TERM_UNIT + 1e-9:
                bad.append(f"{run} SoilNoBal {label}: {float(got):.4f} vs {want}")
        ti, tf = printed["Total N balance"]
        want = printed["Balance"][1]
        assert ti is not None and tf is not None and want is not None, run
        got = float(bal.balance) - season.last_senesced_n
        balance.append((run, got, want, ti, tf))
        if abs(got - want) > balance_tol(ti, tf) + 1e-9:
            bad.append(f"{run} SoilNoBal Balance: {got:.4f} vs {want} (criterion {balance_tol(ti, tf):.4f})")
    print(f"residue runs, whole seasons: {len(runs)} runs, {n_rows} SoilOrg.OUT rows")
    print(balance_ratios(balance))
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:60])

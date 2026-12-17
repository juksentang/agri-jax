"""the free-run test: the DSSAT-CSM v4.8.6.0 nitrogen day with computed soil nitrogen (the second form,
``day_dssat486_n(..., soil_n="computed")``) run free on the native inputs against ``dscsm048`` with
nitrogen on (:func:`day_dssat486_n_harness.build_soil` with ``source="native"``: the water side from the
public files, :func:`~agrijax.sites.dssat_free_run.free_run_inputs` with ``source="native"``, and the
labelled nitrogen-on ``SOILPROP`` replay of the soil forcing; the soil modules' season inputs from the
FileX, the soil file and the standard data).

Per treatment (``<data-dir>/n/validation/n_day/n_day_free_{default,all}.json``):

* the season's grain weight within 2 % of ``HWAM``, the emergence, silking and maturity dates equal, the
  daily ``NSTD``, ``GNAD`` and the seasonal ``NUCM`` within one print unit or 1 % (the criteria of
  the replayed-soil free run);
* the season's nitrogen ledger (:func:`day_dssat486_n_harness.n_ledger`: the inorganic, organic and
  plant nitrogen with the fertiliser, residue and seed inputs and the gaseous and leaching losses)
  closing on every day to :data:`LEDGER_ATOL` in float64;
* the seasonal ``NUCM`` (uptake), ``NLCM`` (leaching) and ``NICM`` (inorganic nitrogen applied) of the
  one-treatment reference run (``$AGRI_JAX_DATA/n/ref_n_on_trt/<key>/Summary.OUT``) within
  :data:`SEASONAL_BOUND` (the measured bound and a margin);
* the date-shift record (``sets/date_shifts.json``): on SIAZ9501 t03 and SIAZ9601 t07 the maturity date of the
  nitrogen-on run, set by the early-maturity rule of ``MZ_GROSUB`` (``CARBO``, ``CMAT``, ``EMAT``,
  MZ_GROSUB.for:1492-1507), is the reference's, and the computed ``CMAT`` and ``EMAT`` equal the
  reference's ``X_CMAT``, ``X_EMAT`` (``<key>_grosub_n_on.npz``) on every day of the table before the
  maturity stage, ``CARBO`` ``X_CARBO`` within :data:`CARBO_REL`.

Gate on the seven treatments of the default tier and, in the slow tier, on all 43 nitrogen-on treatments: the
failures equal :data:`KNOWN` (measured exceptions), both ways.

Two measurements of the slow tier, reported and not gated (their own module-scoped fixtures):

* the **static soil** (``n_day_free_static_all.json``, the 43): the day on the soil file's static soil
  (:func:`day_dssat486_n_harness.build_soil` with ``soilprop="static"``: no table of the nitrogen-on
  reference read) against ``dscsm048`` with the criteria above, its difference to the replayed-soil run,
  and for both soils the yield against the ``dscsm048`` check of a calibration
  (:data:`agrijax.calib.workflow.DSSAT_YIELD_RTOL`) with the silking and maturity dates;
* a **perturbed cultivar** (``n_day_free_perturbed_default.json``, the default 7): one ``dscsm048`` run
  with ``NITRO = Y`` at the cultivar of :func:`day_dssat486_n_harness.perturbed_cultivar` per
  treatment, and the day at the same cultivar on the static and on the replayed soil (the published
  cultivar's run days and tables) against it. A cultivar that lengthens the season is not measured on
  the replayed soil (no table beyond the published maturity): a row whose perturbed maturity is later
  than the published one, or whose day does not reach maturity on the day axis, is written
  ``censored`` and fails the test by name.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

from agrijax.calib.workflow import DSSAT_YIELD_RTOL
from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.io.dssat import read_summary
from agrijax.port.data_layout import data_path
from agrijax.sites.dssat_free_run import free_run_inputs, run_reference

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the daily nitrogen ledger's closure [kg N ha-1] (float64)
LEDGER_ATOL = 1e-6
#: the seasonal totals against Summary.OUT [kg N ha-1]: one print unit (Summary.OUT prints integers),
#: above the largest difference measured on the 43 treatments of the nitrogen-on set (NUCM 0.47, NLCM 0.45, NICM 2.3e-5)
SEASONAL_BOUND = {"NUCM": 1.0, "NLCM": 1.0, "NICM": 1.0}
#: measured exceptions of the gate, ``{run: {criterion: reason}}`` (none)
KNOWN: dict[str, dict[str, str]] = {}
#: the gated criteria of a row
GATED = ("yield_ok", "dates_ok", "NSTD", "NUCM", "GNAD", "ledger_ok", "seasonal_ok", "date_shift_ok")
#: the date-shift treatments (``sets/date_shifts.json``)
DATE_SHIFT_KEYS = ("SIAZ9501_t03", "SIAZ9601_t07")
DATE_SHIFT_FILE = "n/sets/date_shifts.json"
#: CARBO of the free run against the reference's (relative, floor 1e-3 g plant-1): the free run's drift
#: of the day's assimilate, the 1 % of the nitrogen readouts (measured on SIAZ9501 t03 and SIAZ9601 t07:
#: at most 4.0e-3 before maturity); CMAT and EMAT, the counters the rule decides on, are compared exactly
CARBO_REL = 0.01


def _seasonal(data_dir: Path, r: h.NSoilRun, o: dict[str, Any]) -> dict[str, Any]:
    _, trno = h.split_key(r.key)
    s = read_summary(data_dir / "n" / "ref_n_on_trt" / r.key / "Summary.OUT")
    row = s[s["TRNO"] == trno].iloc[0]
    n = r.n_days - 1
    ni = o["solutes"]
    ours = {
        "NUCM": float(o["wtnup"][n, 0]) * KG_HA_PER_G_M2,
        "NLCM": float(np.asarray(ni.cleach)[n]),
        "NICM": float(np.asarray(ni.cumsumfert)[n]),
    }
    out = {}
    for k, v in ours.items():
        ref = float(row[k])
        out[k] = {"ours": v, "ref": ref, "diff": v - ref, "ok": abs(v - ref) <= SEASONAL_BOUND[k] + 1e-9}
    return {"seasonal": out, "seasonal_ok": all(v["ok"] for v in out.values())}


def _date_shift(data_dir: Path, r: h.NSoilRun, o: dict[str, Any]) -> dict[str, Any]:
    if r.key not in DATE_SHIFT_KEYS:
        return {"date_shift_ok": True}
    shifts = json.loads(data_path(data_dir, DATE_SHIFT_FILE).read_text())[r.key]
    g = h.load_table(data_dir, r.key, "grosub_n_on")
    pos = {int(d): i for i, d in enumerate(r.days)}
    # the days of the rule: before the maturity stage (on the ISTAGE 6 days the reference's MZ_GROSUB
    # leaves CARBO = 0 and the season ends; the computed state keeps the last day's, which nothing reads)
    has = np.asarray(g["HAS_X"]).reshape(-1).astype(bool) & (np.asarray(g["X_ISTAGE"]).reshape(-1) < 6)
    bad: list[str] = []
    n = 0
    worst = 0.0
    for j, d in enumerate(np.asarray(g["date"])):
        i = pos.get(int(d))
        if i is None or not has[j]:
            continue
        n += 1
        c_ref = float(np.asarray(g["X_CARBO"]).reshape(-1)[j])
        c = float(np.asarray(o["carbo"])[i].reshape(-1)[0])
        rel = abs(c - c_ref) / max(abs(c_ref), 1e-3)
        worst = max(worst, rel)
        if rel > CARBO_REL:
            bad.append(f"{int(d)} CARBO {c} vs {c_ref}")
        for name, ref in (("cmat", "X_CMAT"), ("emat", "X_EMAT")):
            v, w = float(np.asarray(o[name])[i].reshape(-1)[0]), float(np.asarray(g[ref]).reshape(-1)[j])
            if v != w:
                bad.append(f"{int(d)} {name.upper()} {v} vs {w}")
    mdat = shifts["runs"]["n_on"]["MDAT"]
    mat = h.dates_of(o["istage"][: r.n_days, 0], r.days, h.summary_row(r.out, h.split_key(r.key)[1]))
    ok = not bad and n > 0 and mat["maturity"]["diff_days"] in (0, None)
    return {
        "date_shift": {"days": n, "bad": bad[:20], "carbo_max_rel": worst, "mdat_ref": mdat,
                "shift_days": shifts["mdat_shift_days"], "maturity": mat["maturity"]},
        "date_shift_ok": ok,
    }  # fmt: skip


def free_row(r: h.NSoilRun, o: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """The report row of the season ``o`` (:func:`day_dssat486_n_harness.simulate_soil`) of ``r``."""
    row = h.compare(r, o)
    res = np.abs(np.asarray(o["ledger_residual"], np.float64)[: r.n_days])
    pools_last = {p: float(np.asarray(v)[r.n_days - 1]) for p, v in o["ledger_pools"].items()}
    row.update(
        ledger_max_abs=float(res.max()), ledger_worst_day=int(r.days[int(res.argmax())]),
        ledger_ok=bool(res.max() <= LEDGER_ATOL), ledger_pools_last=pools_last,
        ledger_in={c: float(np.asarray(v)[r.n_days - 1]) for c, v in o["ledger_in"].items()},
        ledger_out={c: float(np.asarray(v)[r.n_days - 1]) for c, v in o["ledger_out"].items()},
    )  # fmt: skip
    row.update(_seasonal(data_dir, r, o))
    row.update(_date_shift(data_dir, r, o))
    return row


def evaluate_free(keys: list[str], data_dir: Path, work: Path, jobs: int) -> list[dict[str, Any]]:
    outs = h.references(keys, work, jobs)
    rows = []
    for k in keys:
        r = h.build_soil(k, outs[k], data_dir, source="native")
        o, _ = h.simulate_soil(r)
        rows.append(free_row(r, o, data_dir))
    return rows


@pytest.fixture(scope="module", params=["default", pytest.param("all", marks=pytest.mark.slow)])
def table(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    name = h.DEFAULT_SET if request.param == "default" else h.N_SET
    keys = h.set_keys(data_dir, name)
    assert len(keys) == (h.N_DEFAULT if request.param == "default" else h.N_ON_COUNT)
    if request.param == "default":  # the date-shift treatments are gated in the default tier too
        keys = [*keys, *(k for k in DATE_SHIFT_KEYS if k not in keys)]
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = evaluate_free(keys, data_dir, tmp_path_factory.mktemp("n_free"), jobs)
    h.write_report(rows, data_dir, f"n_day_free_{request.param}.json")
    return request.param, rows


def _failures(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in GATED:
        v = row[c]
        ok = v if isinstance(v, bool) else v["ok"]
        if not ok:
            out[c] = (
                v if not isinstance(v, bool) else {k: row[k] for k in row if k.startswith(c.split("_")[0])}
            )
    return out


def _print(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        print(r["run"], "yield_rel", r["yield_rel"], "ledger", r["ledger_max_abs"], "seasonal",
              {k: round(v["diff"], 4) for k, v in r["seasonal"].items()}, "date_shift", r.get("date_shift"))  # fmt: skip


def test_runs_are_finite(table) -> None:
    _, rows = table
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]


def test_default_tier_gate(table) -> None:
    which, rows = table
    if which != "default":
        pytest.skip("the slow tier is gated by test_nitrogen_on_set_gate")
    _print(rows)
    bad = {r["run"]: f for r in rows if (f := _failures(r))}
    known = {k: v for k, v in KNOWN.items() if k in {r["run"] for r in rows}}
    assert {k: sorted(v) for k, v in bad.items()} == {k: sorted(v) for k, v in known.items()}, bad


def test_nitrogen_on_set_gate(table) -> None:
    """The 43 of the nitrogen-on set: the failing criteria of each treatment equal :data:`KNOWN`, both ways (a listed
    exception that no longer fails fails too)."""
    which, rows = table
    if which != "all":
        pytest.skip("the default tier is gated by test_default_tier_gate")
    _print(rows)
    assert len(rows) == h.N_ON_COUNT
    bad = {r["run"]: f for r in rows if (f := _failures(r))}
    print("ledger max", max(r["ledger_max_abs"] for r in rows))
    print("seasonal max", {c: max(abs(r["seasonal"][c]["diff"]) for r in rows) for c in SEASONAL_BOUND})
    assert {k: sorted(v) for k, v in bad.items()} == {k: sorted(v) for k, v in KNOWN.items()}, bad


# ------------------------------------------------------------------ the two measurements (reported)
#: the replayed-soil quantities the static-soil row is compared with
STATIC_DIFF = ("NUCM", "NLCM", "NICM")
#: the two dates of the dscsm048 check of a calibration (``calib/workflow.py``, ``_dssat_check``)
CHECK_DATES = (("silking", "ADAT"), ("maturity", "MDAT"))


def _check(row: dict[str, Any]) -> dict[str, Any]:
    """The ``dscsm048`` check of a calibration on a row: ``|HWAM - HWAM_dscsm048| / HWAM_dscsm048``
    (the denominator at least 1 kg ha-1, as the check), within :data:`DSSAT_YIELD_RTOL`, and the silking
    and maturity dates equal."""
    rel = abs(row["yield"] - row["hwam"]) / max(abs(row["hwam"]), 1.0)
    dates = all(row["dates"][d]["diff_days"] in (0, None) for d, _ in CHECK_DATES)
    return {"hwam_rel": rel, "within_rtol": bool(rel <= DSSAT_YIELD_RTOL), "dates_equal": bool(dates),
            "agree": bool(rel <= DSSAT_YIELD_RTOL and dates)}  # fmt: skip


def _static_build(key: str, out: Path, data_dir: Path) -> h.NSoilRun:
    """The static-soil inputs of ``key`` built with the nitrogen-on tables and run directories absent
    (the harness's paths to them moved to directories that do not exist) and the ``SOILPROP`` replay of
    the water side (:func:`day_dssat486_n_harness.native_water`) refused."""

    def refused(*a: Any, **k: Any) -> Any:
        raise AssertionError("the static soil read the nitrogen-on SOILPROP replay")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(h, "TABLES", Path("n") / "absent" / "tables")
        mp.setattr(h, "N_ON", Path("n") / "absent" / "n_on")
        mp.setattr(h, "native_water", refused)
        assert not (data_dir / h.TABLES).exists() and not (data_dir / h.N_ON).exists()
        r = h.build_soil(key, out, data_dir, source="native", soilprop="static")
    assert r.tables == {} and not r.x.soildyn, key
    exp, trno = h.split_key(key)
    days = free_run_inputs(h.MAIZE / f"{exp}.MZX", trno, out, source="native").days
    assert np.array_equal(r.days, days), key
    return r


def _reference_summary(data_dir: Path, key: str) -> Any:
    _, trno = h.split_key(key)
    s = read_summary(data_dir / "n" / "ref_n_on_trt" / key / "Summary.OUT")
    return s[s["TRNO"] == trno].iloc[0]


@pytest.fixture(scope="module")
def published_runs(data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The fresh ``dscsm048`` ``NITRO = Y`` runs of the 43 at the published cultivar
    (:func:`day_dssat486_n_harness.references`), each with ``HWAM``, ``ADAT``, ``MDAT`` equal to the
    one-treatment reference run's ``Summary.OUT``."""
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.N_SET)
    assert len(keys) == h.N_ON_COUNT
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    outs = h.references(keys, tmp_path_factory.mktemp("n_published"), jobs)
    for k, out in outs.items():
        fresh, ref = h.summary_row(out, h.split_key(k)[1]), _reference_summary(data_dir, k)
        for c in ("HWAM", "ADAT", "MDAT"):
            assert float(fresh[c]) == float(ref[c]), (k, c, float(fresh[c]), float(ref[c]))
    return outs


def _brief(row: dict[str, Any]) -> dict[str, Any]:
    return {"yield": row["yield"], "hwam": row["hwam"], "yield_rel": row["yield_rel"], "dates": row["dates"],
            "seasonal": row["seasonal"], "ledger_max_abs": row["ledger_max_abs"], "check": _check(row)}  # fmt: skip


@pytest.fixture(scope="module")
def static_table(published_runs: dict[str, Path], data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for k, out in published_runs.items():
        rs = _static_build(k, out, data_dir)
        static = free_row(rs, h.simulate_soil(rs)[0], data_dir)
        rr = h.build_soil(k, out, data_dir, source="native")
        replay = free_row(rr, h.simulate_soil(rr)[0], data_dir)
        diff: dict[str, Any] = {
            "hwam": static["yield"] - replay["yield"],
            "dates_days": {d: (None if static["dates"][d]["ours"] < 0 or replay["dates"][d]["ours"] < 0
                               else h._yrdoy_diff(static["dates"][d]["ours"], replay["dates"][d]["ours"]))
                           for d in static["dates"]},
            "ledger_max_abs": static["ledger_max_abs"] - replay["ledger_max_abs"],
            **{c: static["seasonal"][c]["ours"] - replay["seasonal"][c]["ours"] for c in STATIC_DIFF},
        }  # fmt: skip
        rows.append({**static, "soilprop": "static", "replay": _brief(replay), "static_minus_replay": diff,
                     "check": {"static": _check(static), "replay": _check(replay)}})  # fmt: skip
    h.write_report(rows, data_dir, "n_day_free_static_all.json")
    return rows


@pytest.mark.slow
def test_static_soil_reported(static_table) -> None:
    """The static soil on the 43 (reported, not gated): the free-run test criteria against ``dscsm048``, the
    difference to the replayed soil and the ``dscsm048`` check of a calibration on both soils."""
    rows = static_table
    assert len(rows) == h.N_ON_COUNT
    for r in rows:
        c = r["check"]
        print(r["run"], "static", sorted(_failures(r)), "rel", c["static"]["hwam_rel"], c["static"]["dates_equal"],
              "replay rel", c["replay"]["hwam_rel"], c["replay"]["dates_equal"], "d", r["static_minus_replay"])  # fmt: skip
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]


def _perturbed_reference(key: str, values: dict[str, float], work: Path) -> tuple[Any, dict[str, Any]]:
    """``dscsm048`` with ``NITRO = Y`` at the cultivar ``values`` (the row :data:`PERTURB_ID` written
    into a copy of the engine's ``MZCER048.CUL`` with the published row's ecotype): its ``Summary.OUT``
    row and whether the run read the new row (``DSSAT48.INP``, which ``MZ_PHENOL`` reads, names it and
    holds its values)."""
    from agrijax.io.dssat.cultivar_write import write_cultivar
    from agrijax.sites.dssat_free_run import dssat_data_dir
    from agrijax.sites.dssat_inputs import read_inp

    exp, trno = h.split_key(key)
    ingeno = h.PERTURB_INGENO[key]
    cul = work / key / "cul" / "MZCER048.CUL"
    w = write_cultivar(dssat_data_dir(h.DSSAT_ENGINE) / "Genotype" / "MZCER048.CUL", cul, h.PERTURB_ID,
                       "perturbed", values, base=ingeno)  # fmt: skip
    assert w.written == values and not w.out_of_range, (key, w.written, w.out_of_range)
    out = run_reference(h.MAIZE / f"{exp}.MZX", trno, work / key / "run", cultivar=(ingeno, h.PERTURB_ID),
                        cul_file=cul, nitrogen=True)  # fmt: skip
    read = read_inp(str(out / "DSSAT48.INP"))["cultivar"]
    assert isinstance(read, dict)
    new_row = {
        "id_read": h.PERTURB_ID in (out / "DSSAT48.INP").read_text(errors="replace"),
        "values_read": {k: float(read[k]) for k in values},
    }
    new_row["ok"] = new_row["id_read"] and new_row["values_read"] == values
    return h.summary_row(out, trno), new_row


def _at_maturity(r: h.NSoilRun, o: dict[str, Any], ref: Any) -> dict[str, Any]:
    """The day's season at a perturbed cultivar against the perturbed ``dscsm048`` row ``ref``: the grain
    weight on the day's maturity day (the last day of the axis when it is not reached), the dates, the
    seasonal nitrogen and the ``dscsm048`` check."""
    n = r.n_days
    dates = h.dates_of(o["istage"][:n, 0], r.days, ref)
    hit = np.nonzero(o["istage"][:n, 0] == h.DATES[-1][1])[0]
    i = int(hit[0]) if hit.size else n - 1
    y, hwam = float(o["gwad"][i, 0]), float(ref["HWAM"])
    row = {"yield": y, "yield_last_day": float(o["gwad"][n - 1, 0]), "hwam": hwam, "dates": dates,
           "reaches_maturity": bool(hit.size),
           "seasonal": {"NUCM": {"ours": float(o["wtnup"][i, 0]) * KG_HA_PER_G_M2, "ref": float(ref["NUCM"])},
                        "NLCM": {"ours": float(np.asarray(o["solutes"].cleach)[i]), "ref": float(ref["NLCM"])},
                        "NICM": {"ours": float(np.asarray(o["solutes"].cumsumfert)[i]), "ref": float(ref["NICM"])}}}  # fmt: skip
    row["yield_rel"] = abs(y - hwam) / hwam if hwam > 0 else None
    row["check"] = _check(row)
    return row


def _leaves(tree: Any) -> dict[str, Any]:
    from agrijax.core.state import leaf_paths

    return dict(zip(leaf_paths(tree), (np.asarray(v) for v in jax.tree_util.tree_leaves(tree)), strict=True))


def _same_but_cultivar(
    a: Any, b: Any, what: str, moved: frozenset[str] | set[str] = frozenset(), *, exact: bool = False
) -> None:
    """Only leaves in ``moved`` may differ; with ``exact`` every one of them must."""
    la, lb = _leaves(a), _leaves(b)
    assert set(la) == set(lb), what
    diff = sorted(k for k in la if la[k].tobytes() != lb[k].tobytes() or la[k].dtype != lb[k].dtype)
    assert set(diff) <= moved, (what, sorted(set(diff) - moved))
    if exact:
        assert set(diff) == moved, (what, sorted(moved - set(diff)))


@pytest.fixture(scope="module")
def perturbed_table(
    published_runs: dict[str, Path], data_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> list[dict[str, Any]]:
    from agrijax.calib.ceres import CERES_SPECS
    from agrijax.io.dssat.genotype import read_cul
    from agrijax.sites.dssat_free_run import CULTIVAR_FIELDS, dssat_data_dir, with_cultivar

    keys = h.set_keys(data_dir, h.DEFAULT_SET)
    assert len(keys) == h.N_DEFAULT and set(keys) == set(h.PERTURB_INGENO), sorted(keys)
    engine_cul = read_cul(dssat_data_dir(h.DSSAT_ENGINE) / "Genotype" / "MZCER048.CUL")
    fixture_cul = read_cul(FIXTURE_CUL)
    work = tmp_path_factory.mktemp("n_perturbed")
    moved = {f"crop.cultivar.{CULTIVAR_FIELDS[k]}" for k in CULTIVAR_FIELDS}
    rows = []
    for k in keys:
        out = published_runs[k]
        ingeno = h.PERTURB_INGENO[k]
        published = {c: float(engine_cul.loc[ingeno, c]) for c in CULTIVAR_FIELDS}
        assert published == {c: float(fixture_cul.loc[ingeno, c]) for c in CULTIVAR_FIELDS}, (k, ingeno)
        values = h.perturbed_cultivar(published, CERES_SPECS)
        ref, new_row = _perturbed_reference(k, values, work)
        pub_ref = h.summary_row(out, h.split_key(k)[1])
        row: dict[str, Any] = {"run": k, "ingeno": ingeno, "published": published, "perturbed": values,
                               "dscsm048": {c: float(ref[c]) for c in ("HWAM", "EDAT", "ADAT", "MDAT", "NUCM",
                                                                       "NLCM", "NICM")},
                               "read_new_row": new_row, "published_mdat": int(pub_ref["MDAT"]),
                               "perturbed_mdat_not_later": int(ref["MDAT"]) <= int(pub_ref["MDAT"])}  # fmt: skip
        censored: list[str] = []
        if not row["perturbed_mdat_not_later"]:
            censored.append("dscsm048 maturity later than the published")
        for soilprop in h.SOILPROPS:
            r = _static_build(k, out, data_dir) if soilprop == "static" else h.build_soil(k, out, data_dir,
                                                                                         source="native")  # fmt: skip
            assert r.x.cultivar == ingeno, (k, r.x.cultivar)
            p = h.soil_params_of(r)
            pp = with_cultivar(p, values)
            _same_but_cultivar(p, pp, f"{k} params", moved, exact=True)
            # the forcing is not compared: soil_forcing_of(r) takes no params, so simulate_soil(r, pp)
            # runs on the published build's forcing itself
            _same_but_cultivar(h.soil_state_of(r, p), h.soil_state_of(r, pp), f"{k} state")
            res = _at_maturity(r, h.simulate_soil(r, pp)[0], ref)
            if not res["reaches_maturity"]:
                censored.append(f"{soilprop}: the day does not reach maturity on the day axis")
            row[soilprop] = res
        row["censored"] = bool(censored)
        row["censored_why"] = censored
        rows.append(row)
    h.write_report(rows, data_dir, "n_day_free_perturbed_default.json")
    return rows


#: the published ``MZCER048.CUL`` rows the perturbation starts from (the engine's, asserted equal)
FIXTURE_CUL = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "MZCER048.CUL"


@pytest.mark.slow
def test_perturbed_cultivar_reported(perturbed_table) -> None:
    """A perturbed cultivar on the default 7 (reported, not gated): the day on the static and the
    replayed soil against ``dscsm048`` at that cultivar; a censored row fails by name."""
    rows = perturbed_table
    assert len(rows) == h.N_DEFAULT
    for r in rows:
        print(r["run"], r["perturbed"], {s: (r[s]["check"], r[s]["dates"]) for s in h.SOILPROPS})
    assert all(r["read_new_row"]["ok"] for r in rows), {r["run"]: r["read_new_row"] for r in rows}
    assert not [r["run"] for r in rows if r["censored"]], {
        r["run"]: r["censored_why"] for r in rows if r["censored"]
    }

"""The nitrogen day with ``SOILDYN`` computed in the day (``soilprop="computed"``) against DSSAT-CSM
v4.8.6.0 on the 43 maize treatments of the nitrogen measurement (the set ``maize_n``).

* **The record against DSSAT's.** Each field of the computed record PS1 (``DLAYR``, ``DS``, ``LL``,
  ``DUL``, ``SAT``, ``SWCN``, ``BD``, ``KG2PPM``, ``OC``, ...) on every day against the instrumented
  build's nitrogen-on ``SOILPROP`` table (the record at each day's INTEGR exit), reported per field and
  per run: the largest absolute and relative difference, the days equal, the first day that differs.
  Gated: the season's first record equals DSSAT's in ``REAL*4`` (the baseline of the soil file and
  ``SOILDYN``'s initialisation); every later difference is reported with its cause (the day's
  ``SomLit``, the input of ``SOILDYN``'s block, computed by the nitrogen day rather than DSSAT's:
  :mod:`tests.integration.test_soil_dyn_season_dssat` shows the block equal to DSSAT's bit for bit on
  DSSAT's own ``SomLit``).
* **The free seasons.** The 43 seasons from DSSAT's public files only (no table read, the replay of the
  water side refused), the soil properties computed: yield, the dates, the seasonal and daily nitrogen
  against ``dscsm048`` with ``NITRO = Y`` (the criteria and the gate of the replayed-soil free run,
  :mod:`tests.integration.test_day_dssat486_n_free`, with no exception), the daily nitrogen ledger
  closed, and the static soil of the same seasons for the before/after table
  (``n_day_free_soildyn_all.json``).
* **The builder.** :class:`~agrijax.sites.ceres_n_free_run.CeresNFreeRun` with ``soilprop="computed"``
  equals the harness's computed form, every daily output bit for bit, on the default tier.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest
import test_day_dssat486_n_free as fr

from agrijax.core.runtime import run_sites
from agrijax.sites import ceres_n_free_run as cnf
from agrijax.sites.dssat_free_run import stack_trees

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the fields of the record compared with DSSAT's ``SOILPROP`` table (those the table holds)
FIELDS = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "kg2ppm", "oc", "cn", "swcon")
#: the fields of the first record that are the baseline (not formed at the first INTEGR)
BASELINE = ("dlayr", "ds", "ll", "dul", "sat", "swcn", "bd", "cn", "swcon")
#: the report's relative threshold of a run's yield worth naming (the brief: every run over 0.1 %)
NAME_REL = 1e-3


def _computed_build(key: str, out: Path, data_dir: Path) -> h.NSoilRun:
    """The computed-soil inputs of ``key`` from the public files: the nitrogen-on tables and run
    directories moved to directories that do not exist and the water side's ``SOILPROP`` replay
    refused."""

    def refused(*a: Any, **k: Any) -> Any:
        raise AssertionError("the computed soil read the nitrogen-on SOILPROP replay")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(h, "TABLES", Path("n") / "absent" / "tables")
        mp.setattr(h, "N_ON", Path("n") / "absent" / "n_on")
        mp.setattr(h, "native_water", refused)
        r = h.build_soil(key, out, data_dir, source="native", soilprop="computed")
    assert r.tables == {} and not r.x.soildyn and r.soildyn_base, key
    return r


def _record_diff(series: dict[str, np.ndarray], rec: Any, n: int) -> dict[str, Any]:
    """Per field: the computed record ``rec`` (``[days, ...]``) against DSSAT's ``series`` on the
    first ``n`` days."""
    out: dict[str, Any] = {}
    for f in FIELDS:
        if f not in series:
            continue
        ref = np.asarray(series[f], np.float64)[:n]
        ours = np.asarray(getattr(rec, f), np.float64)[:n].reshape(ref.shape)
        d = np.abs(ours - ref)
        day_bad = np.any(d.reshape(n, -1) > 0, axis=1)
        scale = np.maximum(np.abs(ref), 1e-300)
        out[f] = {
            "max_abs": float(d.max()) if d.size else 0.0,
            "max_rel": float((d / scale).max()) if d.size else 0.0,
            "days_equal": int(n - day_bad.sum()),
            "first_day_differs": int(np.argmax(day_bad)) if day_bad.any() else None,
            "first_equal_f32": bool(np.array_equal(ours[0].astype(np.float32), ref[0].astype(np.float32))),
        }
    return out


def _rel(ours: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    m = min(ours.shape[-1], ref.shape[-1])
    d = np.abs(ours[..., :m] - ref[..., :m])
    return {"max_abs": float(d.max()), "max_rel": float((d / np.maximum(np.abs(ref[..., :m]), 1e-300)).max()),
            "days_equal_f32": int(np.sum(np.all(ours[..., :m].astype(np.float32) == ref[..., :m].astype(np.float32),
                                                 axis=-1)))}  # fmt: skip


def _causes(o: dict[str, Any], tables: dict[str, Any], r: h.NSoilRun) -> dict[str, Any]:
    """The inputs of ``SOILDYN`` against DSSAT's, the causes behind the record's differences: ``SomLit``
    (PS2, read by RATE: the nitrogen day's ``SoilOrg`` INTEGR exit of day t-1 against the table's
    ``RATE_SOMLIT`` of day t), ``SomLitC`` (PN5, read by INTEGR: the day's exit against the soil drivers'
    ``OM_SOMLITC``), and ``KG2PPM`` of the record against ``10 / (BD DLAYR)`` evaluated in ``REAL*4``
    on the record's own ``BD`` and ``DLAYR`` (the store's precision against the evaluation's)."""
    out: dict[str, Any] = {}
    n = r.n_days
    sp, sd = tables["soil_props_on"], tables["soil_drivers"]
    if "RATE_SOMLIT" in sp:
        at = h.rows_of(sp["date"], r.days, f"{r.key} soil_props_on")
        ref = np.asarray(sp["RATE_SOMLIT"], np.float64)[at][1:]
        ours = np.asarray(o["soil_om"].somlit, np.float64)[: n - 1].reshape(n - 1, -1)
        out["somlit"] = _rel(ours, ref.reshape(n - 1, -1))
    if "OM_SOMLITC" in sd:
        at = h.rows_of(sd["date"], r.days, f"{r.key} soil_drivers")
        ref = np.asarray(sd["OM_SOMLITC"], np.float64)[at].reshape(n, -1)
        ours = np.asarray(o["som_flux"].somlitc, np.float64)[:n].reshape(n, -1)
        out["somlitc"] = _rel(ours, ref)
    rec = o["soil_prop"]
    f = np.float32
    bd, dl = np.asarray(rec.bd, f)[:n], np.asarray(rec.dlayr, f)[:n]
    k32 = np.where(dl > 0, f(10.0) / np.where(dl > 0, bd * dl, f(1.0)), f(0.0))
    k = np.asarray(rec.kg2ppm, np.float64)[:n]
    out["kg2ppm_vs_real4_evaluation"] = _rel(k, k32.astype(np.float64))
    return out


@pytest.fixture(scope="module")
def soildyn_table(data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.N_SET)
    assert len(keys) == h.N_ON_COUNT
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    outs = h.references(keys, tmp_path_factory.mktemp("n_soildyn"), jobs)
    rows = []
    for k in keys:
        out = outs[k]
        rc = _computed_build(k, out, data_dir)
        oc, _ = h.simulate_soil(rc)
        row = fr.free_row(rc, oc, data_dir)
        rs = fr._static_build(k, out, data_dir)
        static = fr.free_row(rs, h.simulate_soil(rs)[0], data_dir)
        rr = h.build_soil(k, out, data_dir, source="native")  # the replay: DSSAT's recorded series
        replay = fr.free_row(rr, h.simulate_soil(rr)[0], data_dir)
        assert rr.soil_series is not None, k
        row.update(
            soilprop="computed",
            record=_record_diff(rr.soil_series, oc["soil_prop"], rc.n_days),
            causes=_causes(oc, rr.tables, rc),
            static=fr._brief(static),
            replay=fr._brief(replay),
            check={"computed": fr._check(row), "static": fr._check(static), "replay": fr._check(replay)},
        )
        rows.append(row)
    h.write_report(rows, data_dir, "n_day_free_soildyn_all.json")
    return rows


def _dates_equal(row: dict[str, Any]) -> bool:
    return all(v["diff_days"] in (0, None) for v in row["dates"].values())


@pytest.mark.slow
def test_the_free_seasons_on_the_computed_soil(soildyn_table) -> None:
    """The 43 seasons from public files only with ``SOILDYN`` computed: printed against the static and
    the replayed soil (every run over :data:`NAME_REL`), then gated with the replayed-soil free run's
    criteria (no exception)."""
    rows = soildyn_table
    assert len(rows) == h.N_ON_COUNT
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]
    for r in rows:
        print(
            r["run"], "computed", f"{r['yield_rel']:.3e}", _dates_equal(r), "static",
            f"{r['static']['yield_rel']:.3e}", "replay", f"{r['replay']['yield_rel']:.3e}",
            "ledger", f"{r['ledger_max_abs']:.2e}", "named" if r["yield_rel"] > NAME_REL else "",
        )  # fmt: skip
    for name in ("computed", "static", "replay"):
        rel = [r["yield_rel"] if name == "computed" else r[name]["yield_rel"] for r in rows]
        print(name, "max", max(rel), "median", float(np.median(rel)), "within 2 %", sum(x <= 0.02 for x in rel),
              "within 0.1 %", sum(x <= NAME_REL for x in rel))  # fmt: skip
    bad = {r["run"]: sorted(f) for r in rows if (f := fr._failures(r))}
    assert bad == {}, bad


@pytest.mark.slow
def test_the_record_against_dssats(soildyn_table) -> None:
    """Each field of the record on every day against DSSAT's ``SOILPROP`` table (reported, with the
    causes: :func:`_causes`); gated: the fields of the season's first record that are the soil file's
    baseline (:data:`BASELINE`) equal DSSAT's in ``REAL*4``. ``OC`` of the first record is formed at the
    day's INTEGR from ``SomLitC`` and ``KG2PPM`` from ``BD`` and ``DLAYR``: reported with their causes."""
    rows = soildyn_table
    worst: dict[str, tuple[float, str]] = {}
    for r in rows:
        for f, v in r["record"].items():
            if v["max_rel"] > worst.get(f, (-1.0, ""))[0]:
                worst[f] = (v["max_rel"], r["run"])
        print(r["run"], {f: (f"{v['max_rel']:.2e}", v["days_equal"], v["first_day_differs"]) for f, v in r["record"].items()},
              "causes", r["causes"])  # fmt: skip
    print("worst per field", worst)
    first = {
        r["run"]: [f for f, v in r["record"].items() if f in BASELINE and not v["first_equal_f32"]]
        for r in rows
    }
    assert {k: v for k, v in first.items() if v} == {}


def test_the_builder_equals_the_harness(data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """:class:`~agrijax.sites.ceres_n_free_run.CeresNFreeRun` with ``soilprop="computed"`` (public files,
    ``out=None``) against the harness's computed form on the default tier: params, state, forcing and
    every daily output bit for bit."""
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.DEFAULT_SET)
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    outs = h.references(keys, tmp_path_factory.mktemp("n_soildyn_builder"), jobs)
    for k in keys:
        r = _computed_build(k, outs[k], data_dir)
        exp, trno = h.split_key(k)
        run = cnf.ceres_n_free_run_inputs(
            h.MAIZE / f"{exp}.MZX", trno, None, None, engine=h.DSSAT_ENGINE, soilprop="computed"
        )
        assert run.soilprop_form == "computed", k
        p_h = h.soil_params_of(r)
        assert fr_differ(run.params(), p_h) == [], k
        assert fr_differ(run.state(run.params()), h.soil_state_of(r, p_h)) == [], k
        o = run.simulate()
        oh = run_sites(
            h.soil_model(r.x.mesev, "computed"),
            stack_trees([p_h]),
            stack_trees([h.soil_forcing_of(r)]),
            stack_trees([h.soil_state_of(r, p_h)]),
        )
        oh = {n: jax.tree.map(lambda a: np.asarray(a)[0], v) for n, v in oh.items()}
        m = min(run.n_days, r.n_days)  # the builder's native days and the harness's (the reference run's)
        assert np.array_equal(np.asarray(run.days)[:m], np.asarray(r.days)[:m]), k
        cut = lambda t, m=m: jax.tree.map(lambda x: np.asarray(x)[:m], t)  # noqa: E731
        assert fr_differ(cut(run.forcing()), cut(h.soil_forcing_of(r))) == [], k
        assert fr_differ(cut(o), cut(oh)) == [], (k, run.n_days, r.n_days)


def fr_differ(a: Any, b: Any) -> list[str]:
    """The leaves of ``a`` and ``b`` that differ in shape, dtype or bytes."""
    la = {jax.tree_util.keystr(p): np.asarray(v) for p, v in jax.tree_util.tree_flatten_with_path(a)[0]}
    lb = {jax.tree_util.keystr(p): np.asarray(v) for p, v in jax.tree_util.tree_flatten_with_path(b)[0]}
    out = sorted(set(la) ^ set(lb))
    for k in sorted(set(la) & set(lb)):
        x, y = la[k], lb[k]
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            out.append(k)
    return out

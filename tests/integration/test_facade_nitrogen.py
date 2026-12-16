"""The facade with nitrogen on (``exp.run(treatment, nitrogen="ceres")``, :mod:`agrijax.facade_nitrogen`)
against ``dscsm048`` with ``NITRO = Y`` and against the nitrogen day's harness, on the public files only.

Per treatment of the nitrogen measurement (``n/sets/sets.json``: the default tier's seven, and in the slow
tier all 43 nitrogen-on treatments), the facade's season (the builder on the public files without a DSSAT run, the
static soil properties, :data:`~agrijax.dssat.PAD_DAYS` days of real weather after the nitrogen-off
season) is compared with:

* **the harness's free run on the public files** (``day_dssat486_n_harness.build_soil`` with
  ``source="native"`` and ``soilprop="static"`` on the run directory of a fresh ``NITRO = Y`` reference
  run): the params, the morning state and the forcing on the days both have (the harness's season is
  the reference run's days, the facade's the model's own, its real weather extension included) bit for
  bit, leaf by leaf; the harness's compiled second form (``soil_model``, run over the facade's number
  of days) gives every daily output bit for bit on those days; and the harness's unrolled season
  (``simulate_soil``: the day's processes one by one with the nitrogen ledger between them, a program
  other than the compiled day, so the rounding may differ in the last bits) gives the daily outputs
  within :data:`HARNESS_RTOL` of the series' largest value and the stage equal every day (measured on
  the 43: at most 3.8e-15 relative); unless :data:`HARNESS_KNOWN` names a measured cause;
* **dscsm048 with nitrogen on** (``Summary.OUT``): the grain yield within :data:`YIELD_REL` (the maize
  free-run criterion) and the emergence, silking and maturity dates equal, except :data:`KNOWN`; on the
  treatments whose yield agrees within :data:`YIELD_REL_TIGHT`, the seasonal nitrogen (``NUCM``,
  ``CNAM``, ``GNAM``, ``NIAM``, ``NLCM``) within :data:`SEASONAL_GATE` and the daily nitrogen series
  (``NSTD``, ``NUPC``, ``CNAD``, ``GNAD``, ``NIAD``, ``NLCC``) within :data:`DAILY_GATE_UNITS` print
  units of :data:`DAILY_UNIT` (the other treatments are reported, not gated: their crop already
  differs); everything reported in ``<data-dir>/n/validation/n_day/facade_n_{default,all}.json``;
* the slow tier also checks the measured spread that :class:`~agrijax.facade_nitrogen.NitrogenSoilWarning`
  quotes (:data:`agrijax.facade_nitrogen.MEASURED`) against its own rows.

Also: ``exp.reference(treatment, nitrogen=True)`` and the comparisons of the season with it, and the
module's user code (the code block at the top of :mod:`agrijax.facade_nitrogen`) executed as written
with every nitrogen-on table of an instrumented build refused (public files only).
"""

from __future__ import annotations

import os
import re
import textwrap
import warnings
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

import agrijax as aj
from agrijax import facade_nitrogen as fn
from agrijax.core.runtime import run_sites
from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.port.run_fortran import dscsm_paths
from agrijax.sites import ceres_n_free_run as cnf
from agrijax.sites.dssat_free_run import stack_trees

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen sets of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the grain yield against dscsm048's HWAM (the maize free-run acceptance)
YIELD_REL = 0.02
#: the tighter band the warning also quotes
YIELD_REL_TIGHT = 1e-3
#: measured exceptions against dscsm048, ``{run: reason}``: the static soil properties (the organic-matter
#: block of SOILDYN is not ported); filled from the slow tier's measurement
KNOWN: dict[str, str] = {
    "FLSC8101_t02": "static soil properties: yield beyond 2 %",
    "SIAZ9501_t03": "static soil properties: yield beyond 2 %, maturity one day early",
}
#: measured exceptions of the equality with the harness, ``{run: reason}`` (none)
HARNESS_KNOWN: dict[str, str] = {}
#: the facade's daily outputs against the harness's unrolled season on the same inputs, relative to the
#: series' largest value (measured on the 43: at most 3.8e-15, the rounding of two programs)
HARNESS_RTOL = 1e-13
#: the daily outputs compared with the harness (crop, water, plant and soil nitrogen)
HARNESS_OUTPUTS = ("lai", "cwad", "gwad", "istage", "soil_sw", "wtnup", "wtncan", "wtnsd", "nstres")
HARNESS_SOLUTES = ("sno3", "snh4", "cleach")
#: the daily nitrogen series against DSSAT's files: one print unit of each column
DAILY_UNIT = {"nstd": 0.001, "nupc": 0.1, "cnad": 0.1, "gnad": 0.1, "niad": 0.1, "nlcc": 0.1}
#: the daily gate on the treatments whose yield agrees within :data:`YIELD_REL_TIGHT`, in print units
#: of :data:`DAILY_UNIT` (measured on the 43: at most 1.5, NSTD and GNAD of SIAZ9501 t08)
DAILY_GATE_UNITS = 2.0
#: the seasonal gate on those treatments [kg N ha-1]: one print unit of ``Summary.OUT`` (integers;
#: measured at most 0.5, the rounding of the print)
SEASONAL_GATE = 1.0


def _leaves(tree: Any) -> dict[str, np.ndarray]:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in flat}


def _differing(a: Any, b: Any) -> list[str]:
    la, lb = _leaves(a), _leaves(b)
    out = sorted(set(la) ^ set(lb))
    for k in sorted(set(la) & set(lb)):
        x, y = la[k], lb[k]
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            out.append(k)
    return out


def _harness(key: str, season: Any, out: Path, data_dir: Path) -> dict[str, Any]:
    """The facade's season against the harness's static-soil free run on the same public files."""
    r = h.build_soil(key, out, data_dir, source="native", soilprop="static")
    run = season.inputs
    p_h = h.soil_params_of(r)
    o_h, _ = h.simulate_soil(r)
    m = min(r.n_days, len(season.daily))
    assert np.array_equal(np.asarray(r.days)[:m], season.daily["yrdoy"].to_numpy()[:m]), key
    o = season.outputs
    pairs = {k: (o[k], o_h[k]) for k in HARNESS_OUTPUTS}
    pairs.update(
        {f"solutes.{k}": (getattr(o["solutes"], k), getattr(o_h["solutes"], k)) for k in HARNESS_SOLUTES}
    )
    n = len(np.asarray(o["lai"]))  # the facade's days (its real weather extension included)
    oc = run_sites(  # the harness's compiled second form on the harness's inputs, the facade's length
        h.soil_model(r.x.mesev),
        stack_trees([p_h]),
        stack_trees([h.soil_forcing_of(r, n)]),
        stack_trees([h.soil_state_of(r, p_h)]),
    )
    cut = lambda t: jax.tree.map(lambda v: np.asarray(v)[:m], t)  # noqa: E731
    compiled_differ = _differing(
        {k: cut(v) for k, v in o.items()},
        {k: cut(jax.tree.map(lambda a: np.asarray(a)[0], v)) for k, v in oc.items()},
    )
    worst: dict[str, float] = {}
    rel: dict[str, float] = {}
    for k, (x, y) in pairs.items():
        a, b = np.asarray(x, float)[:m], np.asarray(y, float)[:m]
        worst[k] = float(np.max(np.abs(a - b))) if a.size else 0.0
        rel[k] = worst[k] / max(float(np.max(np.abs(b))), 1e-300) if b.size else 0.0
    forcing = _differing(  # the facade's forcing over its real days (the extension included), cut to m
        jax.tree.map(lambda v: np.asarray(v)[:m], run.forcing(max(run.n_days, m))),
        jax.tree.map(lambda v: np.asarray(v)[:m], h.soil_forcing_of(r)),
    )
    return {
        "days_compared": m,
        "params_differ": _differing(run.params(), p_h),
        "state_differ": _differing(run.state(run.params()), h.soil_state_of(r, p_h)),
        "forcing_differ": forcing,
        "outputs_max_abs": worst,
        "outputs_max_rel": rel,
        "compiled_differ": compiled_differ,
        "bit_equal": all(v == 0.0 for v in worst.values()),
        "within": worst["istage"] == 0.0 and all(v <= HARNESS_RTOL for v in rel.values()),
    }


def _against_dssat(key: str, season: Any, out: Path) -> dict[str, Any]:
    _, trno = h.split_key(key)
    row = h.summary_row(out, trno)
    hwam = float(row["HWAM"])
    y = float(season.summary["HWAM"])
    rel = abs(y - hwam) / hwam if hwam > 0 else None
    d = season.daily
    ist = np.asarray(season.outputs["istage"])[: len(d)].reshape(len(d), -1)[:, 0]
    dates = h.dates_of(ist, d["yrdoy"].to_numpy(), row)
    seasonal = {
        k: {
            "ours": float(season.summary[k]),
            "ref": float(row[k]),
            "diff": float(season.summary[k]) - float(row[k]),
        }
        for k in fn.SUMMARY_N
        if k in row.index
    }
    ref_d = fn.reference_daily(out, trno)
    mm = d.merge(ref_d, on="yrdoy", suffixes=("", "_dssat"))
    daily = {}
    for k, unit in DAILY_UNIT.items():
        a, b = mm[k].to_numpy(float), mm[f"{k}_dssat"].to_numpy(float)
        ok = np.isfinite(b)
        diff = np.abs(a[ok] - b[ok])
        daily[k] = {"days": int(ok.sum()), "max_abs": float(diff.max()) if diff.size else 0.0,
                    "max_units": float(diff.max() / unit) if diff.size else 0.0}  # fmt: skip
    return {
        "hwam": hwam,
        "yield": y,
        "yield_rel": rel,
        "yield_ok": rel is not None and rel <= YIELD_REL,
        "yield_tight": rel is not None and rel <= YIELD_REL_TIGHT,
        "dates": dates,
        "dates_ok": all(v["diff_days"] in (0, None) for v in dates.values()),
        "seasonal": seasonal,
        "daily_n": daily,
        "nucm_from_wtnup": float(np.asarray(season.outputs["wtnup"])[len(d) - 1, 0]) * KG_HA_PER_G_M2,
    }


def evaluate(keys: list[str], data_dir: Path, work: Path, jobs: int) -> list[dict[str, Any]]:
    outs = h.references(keys, work, jobs)
    exps: dict[str, Any] = {}
    rows = []
    for k in keys:
        name, trno = h.split_key(k)
        if name not in exps:
            exps[name] = aj.dssat.experiment(name, data_root=h.DSSAT_ENGINE)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            s = exps[name].run(trno, nitrogen="ceres")
        warned = [str(w.message) for w in got if issubclass(w.category, fn.NitrogenSoilWarning)]
        row = {"run": k, "end": s.end, "n_days": len(s.daily), "warned": warned}
        row["finite"] = bool(
            all(np.all(np.isfinite(s.daily[c].to_numpy(float))) for c in s.daily.columns[1:])
        )
        row.update(_against_dssat(k, s, outs[k]))
        row["harness"] = _harness(k, s, outs[k], data_dir)
        rows.append(row)
        print(k, "rel", row["yield_rel"], "dates", {d: v["diff_days"] for d, v in row["dates"].items()},
              "harness", row["harness"]["within"], row["harness"]["outputs_max_abs"]["gwad"])  # fmt: skip
    return rows


@pytest.fixture(scope="module", params=["default", pytest.param("all", marks=pytest.mark.slow)])
def table(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    if not dscsm_paths(h.DSSAT_ENGINE)[0].is_file():
        pytest.skip(f"dscsm048 not found under {h.DSSAT_ENGINE}")
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    name = h.DEFAULT_SET if request.param == "default" else h.N_SET
    keys = h.set_keys(data_dir, name)
    assert len(keys) == (h.N_DEFAULT if request.param == "default" else h.N_ON_COUNT)
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = evaluate(keys, data_dir, tmp_path_factory.mktemp("n_facade"), jobs)
    h.write_report(rows, data_dir, f"facade_n_{request.param}.json")
    return request.param, rows


def test_every_season_is_finite_and_warns_once(table) -> None:
    _, rows = table
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]
    for r in rows:
        assert len(r["warned"]) == 1 and r["run"] in r["warned"][0], r["run"]


def test_against_dscsm048_with_nitrogen_on(table) -> None:
    """Yield within 2 % and the dates equal on every treatment but :data:`KNOWN`, both ways."""
    _, rows = table
    bad = {r["run"] for r in rows if not (r["yield_ok"] and r["dates_ok"])}
    known = {k for k in KNOWN if k in {r["run"] for r in rows}}
    assert bad == known, {r["run"]: (r["yield_rel"], r["dates"]) for r in rows if r["run"] in bad ^ known}


def test_equals_the_harness_free_run_on_public_files(table) -> None:
    """The facade's season is the harness's static-soil free run on the days both have: the inputs and
    the compiled run's outputs bit for bit, the unrolled season's outputs within :data:`HARNESS_RTOL` and
    the stage equal."""
    _, rows = table
    bad = {r["run"]: r["harness"] for r in rows if not r["harness"]["within"] or r["harness"]["params_differ"]
           or r["harness"]["state_differ"] or r["harness"]["forcing_differ"]
           or r["harness"]["compiled_differ"]}  # fmt: skip
    print("harness max rel", max(max(r["harness"]["outputs_max_rel"].values()) for r in rows))
    assert set(bad) == {k for k in HARNESS_KNOWN if k in {r["run"] for r in rows}}, bad


def test_nitrogen_against_dscsm048_where_the_yield_agrees(table) -> None:
    """On the treatments whose yield agrees within :data:`YIELD_REL_TIGHT`: the seasonal nitrogen within
    :data:`SEASONAL_GATE` and the daily nitrogen series within :data:`DAILY_GATE_UNITS` print units."""
    _, rows = table
    tight = [r for r in rows if r["yield_tight"]]
    assert tight
    bad = {}
    for r in tight:
        s = {k: v["diff"] for k, v in r["seasonal"].items() if abs(v["diff"]) > SEASONAL_GATE}
        d = {k: v["max_units"] for k, v in r["daily_n"].items() if v["max_units"] > DAILY_GATE_UNITS}
        if s or d or set(r["seasonal"]) != set(fn.SUMMARY_N):
            bad[r["run"]] = {"seasonal": s, "daily": d, "names": sorted(r["seasonal"])}
    assert not bad, bad


def test_the_warning_quotes_the_measurement(table) -> None:
    which, rows = table
    if which != "all":
        pytest.skip("the measured spread is the 43 of the slow tier")
    m = fn.MEASURED
    assert m["treatments"] == len(rows)
    assert m["within_2pct"] == sum(r["yield_ok"] for r in rows)
    assert m["within_0p1pct"] == sum(r["yield_tight"] for r in rows)
    beyond = {r["run"]: r["yield_rel"] for r in rows if not r["yield_ok"]}
    assert set(m["beyond_2pct"]) == set(beyond), beyond
    for k, rel in beyond.items():
        assert m["beyond_2pct"][k].startswith(f"{100 * rel:.1f} %"), (k, rel)


# ------------------------------------------------------------------ the reference with nitrogen on
def test_reference_with_nitrogen_and_the_comparisons() -> None:
    if not dscsm_paths(h.DSSAT_ENGINE)[0].is_file():
        pytest.skip(f"dscsm048 not found under {h.DSSAT_ENGINE}")
    exp = aj.dssat.experiment("UFGA8201", data_root=h.DSSAT_ENGINE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fn.NitrogenSoilWarning)
        s = exp.run(1, nitrogen="ceres")
    ref = exp.reference(1, nitrogen=True)
    assert (
        ref.nitrogen and set(fn.DAILY_N) <= set(ref.daily.columns) and set(fn.SUMMARY_N) <= set(ref.summary)
    )
    cs = s.compare_summary(ref)
    assert set(fn.SUMMARY_N) <= set(cs.index) and cs.loc["MDAT", "difference"] == 0
    assert abs(cs.loc["HWAM", "difference"]) <= YIELD_REL
    cd = s.compare_daily(ref)
    assert set(fn.DAILY_N) <= set(cd.index) and (cd["days"] > 0).all()
    off = exp.reference(1)
    assert not off.nitrogen and not set(fn.DAILY_N) & set(off.daily.columns)
    assert not set(fn.DAILY_N) & set(s.compare_daily(off).index)


# ------------------------------------------------------------------ the module's user code
def _user_code() -> str:
    m = re.search(r"::\n\n((?:    .*\n|\n)+)", fn.__doc__ or "")
    assert m is not None, "the module docstring has no code block"
    return textwrap.dedent(m.group(1))


def test_the_modules_user_code_runs_from_public_files(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = h.DSSAT_ENGINE
    if not dscsm_paths(eng)[0].is_file():
        pytest.skip(f"dscsm048 not found under {eng}")

    def refused(*a: Any, **k: Any) -> Any:
        raise AssertionError("the facade read a nitrogen-on table of an instrumented build")

    monkeypatch.setenv("AGRI_JAX_DSSAT", str(eng))
    monkeypatch.setattr(aj.dssat, "data", lambda root=None: eng)  # the machine has no network
    monkeypatch.setattr(cnf, "_load_table", refused)
    monkeypatch.setattr(cnf, "missing_n_tables", refused)
    ns: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(_user_code(), "facade_nitrogen.__doc__", "exec"), ns)
    s = ns["season"]
    assert s.nitrogen == "ceres" and s.inputs.out is None and s.inputs.notes["soilprop"] == "static"
    assert len(ns["batch"].table) == 2 and ns["ref"].nitrogen

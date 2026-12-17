"""The facade with nitrogen on (``exp.run(treatment, nitrogen="ceres")``, :mod:`agrijax.facade_nitrogen`)
against ``dscsm048`` with ``NITRO = Y`` and against the nitrogen day's harness, on the public files only.

Per treatment (the default tier: the seven of ``n/sets/sets.json``'s default set; the slow tier: every
treatment of DSSAT's built-in maize example files, 76 in 12 files, those the facade refuses listed with
the reason in :data:`REFUSED`), the facade's season (the builder on the public files without a DSSAT run,
the soil properties computed in the day, :data:`~agrijax.dssat.PAD_DAYS` days of real weather after the
nitrogen-off season) is compared with:

* **the harness's free run on the public files** (on the 43 of ``maize_n``: ``day_dssat486_n_harness.
  build_soil`` with ``source="native"`` and ``soilprop="computed"`` on the run directory of a fresh ``NITRO = Y`` reference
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
* the slow tier also runs ``soil="static"`` (the labelled deviation) on the 43 against the same
  references and checks the measured spreads that :class:`~agrijax.facade_nitrogen.NitrogenSoilWarning`
  quotes (:data:`agrijax.facade_nitrogen.MEASURED`, both soils) and the measured set
  (:data:`agrijax.facade_nitrogen.MEASURED_RUNS`) against its own rows.

Also: ``exp.reference(treatment, nitrogen="ceres")`` and the comparisons of the season with it, and the
module's user code (the code block at the top of :mod:`agrijax.facade_nitrogen`) executed as written
with every nitrogen-on table of an instrumented build refused (public files only).
"""

from __future__ import annotations

import os
import re
import textwrap
import traceback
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
from agrijax.io.dssat.filex import read_filex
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
#: measured exceptions against dscsm048 with the computed soil, ``{run: reason}``; filled from the slow
#: tier's measurement
KNOWN: dict[str, str] = {}
#: the same with ``soil="static"`` (the labelled deviation) on the 43: the static soil properties
KNOWN_STATIC: dict[str, str] = {
    "FLSC8101_t02": "static soil properties: yield beyond 2 %",
    "SIAZ9501_t03": "static soil properties: yield beyond 2 %, maturity one day early",
}
#: the built-in maize example files and their treatment count (DSSAT v4.8.6 ``example_data/Maize``)
MAIZE_FILES = {
    "BRPI0202": 8, "EBPL8501": 4, "FLSC8101": 2, "GAGR0201": 6, "GHWA0401": 9, "IBWA8301": 6,
    "IUAF9901": 4, "IUAF9902": 7, "IUAF9903": 7, "SIAZ9501": 8, "SIAZ9601": 9, "UFGA8201": 6,
}  # fmt: skip
#: the start of every refusal of a treatment needing a process the nitrogen day does not port
_NOT_PORTED = "NativeInputError: {k}: needs a DSSAT process Agri-JAX does not implement: "
#: the treatments the facade refuses with nitrogen on, ``{run: the start of the refusal}`` (measured,
#: the slow tier: 31 of the 76)
REFUSED: dict[str, str] = {
    "EBPL8501_t01": _NOT_PORTED.format(k="EBPL8501_t01") + "organic residue level MR = 1 without an amount",
    "EBPL8501_t02": _NOT_PORTED.format(k="EBPL8501_t02") + "organic residue applications",
    **{k: _NOT_PORTED.format(k=k) + "crop CR = FA" for k in ("EBPL8501_t03", "EBPL8501_t04")},
    **{
        k: _NOT_PORTED.format(k=k) + "IRRIG = A: automatic or days-after-planting irrigation"
        for k in (f"GAGR0201_t{t:02d}" for t in range(1, 7))
    },
    **{
        k: _NOT_PORTED.format(k=k) + "MESOM = P: CENTURY organic matter"
        for k in (f"GHWA0401_t{t:02d}" for t in range(1, 10))
    },
    **{
        k: _NOT_PORTED.format(k=k) + "ISWDIS = Y with pest damage observed"
        for k in (f"{e}_t{t:02d}" for e in ("IUAF9902", "IUAF9903") for t in range(2, 8))
    },
}
#: the exceptions of a refusal (a plain error that says why); anything else is a failure
REFUSAL_TYPES = (NotImplementedError, ValueError)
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
#: of :data:`DAILY_UNIT` (measured on the 45 with the computed soil: at most 1.06, the README's figure)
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
    """The facade's season against the harness's computed-soil free run on the same public files."""
    r = h.build_soil(key, out, data_dir, source="native", soilprop="computed")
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
        h.soil_model(r.x.mesev, "computed"),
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


def maize_keys() -> list[str]:
    """Every treatment of DSSAT's built-in maize example files (:data:`MAIZE_FILES`)."""
    keys = []
    for name, n in MAIZE_FILES.items():
        trs = sorted(int(t["N"]) for t in read_filex(h.MAIZE / f"{name}.MZX")["TREATMENTS"])
        assert len(trs) == n, (name, trs)
        keys += [f"{name}_t{t:02d}" for t in trs]
    return keys


def _reference(k: str, work: Path) -> Path | str:
    try:
        return h.reference(k, work)
    except Exception as e:  # reported in the row: a treatment dscsm048 does not run is not measured
        return f"{type(e).__name__}: {e}"


def evaluate(
    keys: list[str], data_dir: Path, work: Path, jobs: int, harness: set[str], static: set[str]
) -> list[dict[str, Any]]:
    """The rows of ``keys``: the facade's season against dscsm048, against the harness on ``harness``,
    and with ``soil="static"`` on ``static``; a refusal is a row with its reason."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        outs = dict(zip(keys, ex.map(lambda k: _reference(k, work), keys), strict=True))
    exps: dict[str, Any] = {}
    rows = []
    for k in keys:
        name, trno = h.split_key(k)
        if name not in exps:
            exps[name] = aj.dssat.experiment(name, data_root=h.DSSAT_ENGINE)
        row: dict[str, Any] = {"run": k}
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            try:
                s = exps[name].run(trno, nitrogen="ceres")
            except Exception as e:
                row["refused"] = f"{type(e).__name__}: {e}"
                row["refusal_type_ok"] = isinstance(e, REFUSAL_TYPES)
                if not row["refusal_type_ok"]:
                    row["traceback"] = traceback.format_exc()
                rows.append(row)
                print(k, "refused", row["refused"][:200])
                continue
        row["warned"] = [str(w.message) for w in got if issubclass(w.category, fn.NitrogenSoilWarning)]
        row.update({"end": s.end, "n_days": len(s.daily)})
        row["finite"] = bool(
            all(np.all(np.isfinite(s.daily[c].to_numpy(float))) for c in s.daily.columns[1:])
        )
        out = outs[k]
        if isinstance(out, str):
            row["reference_failed"] = out
            rows.append(row)
            print(k, "reference failed", out[:200])
            continue
        row.update(_against_dssat(k, s, out))
        if k in harness:
            row["harness"] = _harness(k, s, out, data_dir)
        if k in static:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", fn.NitrogenSoilWarning)
                ss = exps[name].run(trno, nitrogen="ceres", soil="static")
            st = _against_dssat(k, ss, out)
            row["static"] = {n: st[n] for n in ("yield", "yield_rel", "yield_ok", "yield_tight", "dates",
                                                "dates_ok")}  # fmt: skip
        rows.append(row)
        print(k, "rel", row["yield_rel"], "dates", {d: v["diff_days"] for d, v in row["dates"].items()},
              "static", row.get("static", {}).get("yield_rel"),
              "harness", row.get("harness", {}).get("within"))  # fmt: skip
    return rows


def _measured(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows compared with dscsm048 (not refused, the reference ran)."""
    return [r for r in rows if "yield_rel" in r]


@pytest.fixture(scope="module", params=["default", pytest.param("all", marks=pytest.mark.slow)])
def table(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    if not dscsm_paths(h.DSSAT_ENGINE)[0].is_file():
        pytest.skip(f"dscsm048 not found under {h.DSSAT_ENGINE}")
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    a_n = set(h.set_keys(data_dir, h.N_SET))
    assert len(a_n) == h.N_ON_COUNT
    if request.param == "default":
        keys = h.set_keys(data_dir, h.DEFAULT_SET)
        assert len(keys) == h.N_DEFAULT
        static: set[str] = set()
    else:
        keys = maize_keys()
        assert len(keys) == sum(MAIZE_FILES.values()) and a_n <= set(keys)
        static = a_n
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = evaluate(keys, data_dir, tmp_path_factory.mktemp("facade_nitrogen"), jobs, a_n, static)
    h.write_report(rows, data_dir, f"facade_n_{request.param}.json")
    return request.param, rows


def test_the_refusals_say_why(table) -> None:
    """The refused treatments are :data:`REFUSED`, each a plain error whose message starts as listed;
    every reference run ran."""
    _, rows = table
    ref = {r["run"]: r for r in rows if "refused" in r}
    assert all(r["refusal_type_ok"] for r in ref.values()), {k: r.get("traceback") for k, r in ref.items()}
    asked = {r["run"] for r in rows}
    assert set(ref) == {k for k in REFUSED if k in asked}, {k: r["refused"] for k, r in ref.items()}
    for k, why in REFUSED.items():
        if k not in asked:
            continue
        assert ref[k]["refused"].startswith(why), (k, ref[k]["refused"])
    assert not [r["run"] for r in rows if "reference_failed" in r]


def test_every_season_is_finite_and_warns_as_measured(table) -> None:
    """Finite; one warning where :func:`~agrijax.facade_nitrogen.warning_text` has one (outside the
    measured set or beyond 2 %), none on a measured treatment's own season."""
    _, rows = table
    ran = [r for r in rows if "refused" not in r]
    assert all(r["finite"] for r in ran), [r["run"] for r in ran if not r["finite"]]
    for r in ran:
        want = fn.warning_text(r["run"])
        assert r["warned"] == ([] if want is None else [want]), r["run"]


def test_against_dscsm048_with_nitrogen_on(table) -> None:
    """Yield within 2 % and the dates equal on every treatment but :data:`KNOWN`, both ways; with
    ``soil="static"`` on the 43 the same but :data:`KNOWN_STATIC`."""
    _, rows = table
    rows = _measured(rows)
    bad = {r["run"] for r in rows if not (r["yield_ok"] and r["dates_ok"])}
    known = {k for k in KNOWN if k in {r["run"] for r in rows}}
    assert bad == known, {r["run"]: (r["yield_rel"], r["dates"]) for r in rows if r["run"] in bad ^ known}
    st = [r for r in rows if "static" in r]
    bad_s = {r["run"] for r in st if not (r["static"]["yield_ok"] and r["static"]["dates_ok"])}
    known_s = {k for k in KNOWN_STATIC if k in {r["run"] for r in st}}
    assert bad_s == known_s, {r["run"]: r["static"] for r in st if r["run"] in bad_s ^ known_s}


def test_equals_the_harness_free_run_on_public_files(table) -> None:
    """The facade's season is the harness's static-soil free run on the days both have: the inputs and
    the compiled run's outputs bit for bit, the unrolled season's outputs within :data:`HARNESS_RTOL` and
    the stage equal."""
    _, rows = table
    rows = [r for r in rows if "harness" in r]
    assert rows
    bad = {r["run"]: r["harness"] for r in rows if not r["harness"]["within"] or r["harness"]["params_differ"]
           or r["harness"]["state_differ"] or r["harness"]["forcing_differ"]
           or r["harness"]["compiled_differ"]}  # fmt: skip
    print("harness max rel", max(max(r["harness"]["outputs_max_rel"].values()) for r in rows))
    assert set(bad) == {k for k in HARNESS_KNOWN if k in {r["run"] for r in rows}}, bad


def test_nitrogen_against_dscsm048_where_the_yield_agrees(table) -> None:
    """On the treatments whose yield agrees within :data:`YIELD_REL_TIGHT`: the seasonal nitrogen within
    :data:`SEASONAL_GATE` and the daily nitrogen series within :data:`DAILY_GATE_UNITS` print units."""
    _, rows = table
    tight = [r for r in _measured(rows) if r["yield_tight"]]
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
        pytest.skip("the measured spread is the slow tier's")
    rows = _measured(rows)
    assert fn.MEASURED_RUNS == {r["run"] for r in rows}
    for soil, rs in (("computed", rows), ("static", [{**r, **r["static"]} for r in rows if "static" in r])):
        m = fn.MEASURED[soil]
        assert m["treatments"] == len(rs), soil
        assert m["within_2pct"] == sum(r["yield_ok"] for r in rs), soil
        assert m["within_0p1pct"] == sum(r["yield_tight"] for r in rs), soil
        beyond = {r["run"]: r["yield_rel"] for r in rs if not r["yield_ok"]}
        assert set(m["beyond_2pct"]) == set(beyond), (soil, beyond)
        for k, rel in beyond.items():
            assert m["beyond_2pct"][k].startswith(f"{100 * rel:.1f} %"), (soil, k, rel)


def _e(x: float) -> str:
    """``2.6e-4`` (the README's spelling of ``f"{x:.1e}"``)."""
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{x:.1e}")


def test_the_readme_and_the_docstring_quote_the_measurement(table) -> None:
    """The figures of the README's nitrogen table and of :mod:`agrijax.facade_nitrogen`'s docstring are
    this measurement's (rounded up where they are bounds)."""
    which, rows = table
    if which != "all":
        pytest.skip("the README figures are the slow tier's")
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    doc = " ".join((fn.__doc__ or "").split())
    ran = _measured(rows)
    n, total = len(ran), len(rows)
    rel = sorted(r["yield_rel"] for r in ran)
    up = lambda x: f"{np.ceil(100 * x) / 100:.2f}"  # noqa: E731
    seasonal = max(abs(v["diff"]) for r in ran for v in r["seasonal"].values())
    daily = max(v["max_units"] for r in ran for v in r["daily_n"].values())
    st = [r["static"] for r in ran if "static" in r]
    worst = max(ran, key=lambda r: r["yield_rel"])["run"].replace("_t", " t")
    want_readme = [
        f"{n} of the {total} in the 12 maize files, the other {total - n} are refused",
        f"{n} whole seasons run free",
        f"within 0.1 % of DSSAT's in {sum(r['yield_tight'] for r in ran)} of {n} (largest {_e(rel[-1])}, "
        f"median {_e(float(np.median(rel)))} relative)",
        f"dates equal in {sum(r['dates_ok'] for r in ran)} of {n}",
        f"within {up(seasonal)} kg N ha⁻¹",
        f"within {up(daily)} print units",
        f"yield within 2 % in {sum(s['yield_ok'] for s in st)} of {len(st)} and within 0.1 % in "
        f"{sum(s['yield_tight'] for s in st)}",
        f"on {n} seasons.",
        f"outside the {n} measured treatments",
    ]
    want_doc = [
        f"({n} of the {total} of DSSAT v4.8.6's 12 maize files",
        f"the other {total - n} are refused",
        f"all {n} yields within 0.1 % (largest {_e(rel[-1])}, {worst})",
    ]
    assert not [w for w in want_readme if w not in readme], [w for w in want_readme if w not in readme]
    assert not [w for w in want_doc if w not in doc], [w for w in want_doc if w not in doc]


# ------------------------------------------------------------------ the reference with nitrogen on
def test_reference_with_nitrogen_and_the_comparisons() -> None:
    if not dscsm_paths(h.DSSAT_ENGINE)[0].is_file():
        pytest.skip(f"dscsm048 not found under {h.DSSAT_ENGINE}")
    exp = aj.dssat.experiment("UFGA8201", data_root=h.DSSAT_ENGINE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fn.NitrogenSoilWarning)
        s = exp.run(1, nitrogen="ceres")
    ref = exp.reference(1, nitrogen="ceres")
    assert (
        ref.nitrogen == "ceres"
        and set(fn.DAILY_N) <= set(ref.daily.columns)
        and set(fn.SUMMARY_N) <= set(ref.summary)
    )
    cs = s.compare_summary(ref)
    assert set(fn.SUMMARY_N) <= set(cs.index) and cs.loc["MDAT", "difference"] == 0
    assert abs(cs.loc["HWAM", "difference"]) <= YIELD_REL
    cd = s.compare_daily(ref)
    assert set(fn.DAILY_N) <= set(cd.index) and (cd["days"] > 0).all()
    off = exp.reference(1)
    assert off.nitrogen == "off" and not set(fn.DAILY_N) & set(off.daily.columns)
    assert not set(fn.DAILY_N) & set(s.compare_daily(off).index)


# ------------------------------------------------------------------ the weather file of a scenario
def test_scenarios_read_the_weather_file_the_experiment_names() -> None:
    """IBWA8301's ``WSTA`` is ``IBWA8302`` (eight characters: the file ``IBWA8302.WTH``, 1983-326 to
    1984-113): its own season builds, nitrogen off and on; another year is refused naming the file and
    the days it holds."""
    if not (h.MAIZE / "IBWA8301.MZX").is_file():
        pytest.skip(f"no IBWA8301.MZX under {h.MAIZE}")
    exp = aj.dssat.experiment("IBWA8301", data_root=h.DSSAT_ENGINE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fn.NitrogenSoilWarning)
        for nit in ("off", "ceres"):
            sc = exp.scenarios(1, nitrogen=nit)
            assert len(sc.table) == 1 and int(sc.table["year"].iloc[0]) == 1983, nit
        with pytest.raises(ValueError, match=r"IBWA8302\.WTH holds 1983326-1984113, not the start 1984"):
            exp.scenarios(1, years=[1984], nitrogen="ceres")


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
    assert s.nitrogen == "ceres" and s.inputs.out is None and s.inputs.notes["soilprop"] == "computed"
    assert len(ns["batch"].table) == 2 and ns["ref"].nitrogen == "ceres"

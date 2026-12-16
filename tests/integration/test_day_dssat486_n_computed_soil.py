"""the computed-soil free run: the second form of the DSSAT-CSM v4.8.6.0 nitrogen day (computed soil organic matter,
inorganic soil nitrogen and soil temperature) run free against ``dscsm048`` with nitrogen on, on the
nitrogen-on water-side forcing of the first form's the replayed-soil free run (:mod:`day_dssat486_n_harness`,
:func:`~day_dssat486_n_harness.build_soil`: the soil modules' season inputs from the FileX, the soil file
and the standard data, the labelled nitrogen-on ``SOILPROP`` replay).

Per treatment (``<data-dir>/n/validation/n_day/n_day_computed_soil_{default,all}.json``):

* the crop as the replayed-soil free run: the season's grain weight within 2 % of ``HWAM``, the emergence, silking and
  maturity dates equal, the daily ``NSTD``, ``GNAD`` and the seasonal ``NUCM`` within one print unit or
  1 %; ``NUPC``, ``VN%D`` reported;
* ``SoilNi.OUT`` with the criteria of the soil-nitrogen season test (``test_solutes_season_dssat.py``: daily ``NIAD``, ``NITD``,
  ``NHTD`` and the layer concentrations within 1 % at 100 print units and more, one print unit below;
  the season totals at the last compared day within one print unit, the crop's uptake ``NUCM`` within
  one print unit or 1 % as the crop's readouts) and ``SoilOrg.OUT`` with those of
  the organic-matter season test (``test_soil_om_season_dssat.py``: every printed column within 1 % or one print unit);
* the day's ``ST`` at every ``SoilNi`` RATE entry (yesterday's ``STEMP``; the first day ``STEMP``
  SEASINIT's) against the ``ST`` of the soil-driver table on every layer within :data:`ST_BOUND`
  (one print unit of ``SoilTemp.OUT``, the bound of the ``STEMP`` printed-output test), the
  largest difference recorded;
* what ``solutes.rate`` reads at its entry against the the soil-nitrogen season test drivers
  (``solutes_season_harness.season_inputs``, the reference's entry values): the fields of its forcing
  view from the forcing (weather, ``SOILPROP``, additions) bit for bit; its carried ``KG2PPM`` against
  the reference's ``SOILPROP % KG2PPM`` at the ``SoilNi`` RATE entry bit for bit after the first day
  (the first day, SEASINIT's ``10 / (BD DLAYR)`` formed in float64, within
  :data:`KG2PPM_SEASINIT_F32_ULPS` after rounding to float32); the values of the day's computed state
  (the view's ``DRN``, ``UPFLOW``, ``SNOW``, ``ES`` and the ports' ``SW`` P7, ``ST`` PC3, ``XHLAI``
  P6, ``MSALB`` PD2) reported with their largest difference; the ``ES`` round trip (``SPAM``'s mm value -> PD1 cm -> ``10 PD1``, the view's) against
  ``SPAM``'s mm value, reported in mm d-1 and in float64 ulps (measured on the nitrogen-on set: at most 8.9e-16 mm d-1;
  ``SPAM``'s store is not a port, so the view reads PD1).

Gate on the seven treatments of the default tier and, in the slow tier, on all 43 nitrogen-on treatments:
the crop criteria, the soil-temperature bound, the forcing fields bit for bit, ``SoilNi.OUT`` and
``SoilOrg.OUT``; the failures equal :data:`KNOWN` (measured exceptions), both ways.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the day's ST against the reference's [degC] (one print unit of SoilTemp.OUT)
ST_BOUND = h.ST_BOUND
#: measured exceptions of the gate, ``{run: {criterion: reason}}`` (none)
KNOWN: dict[str, dict[str, str]] = {}
#: the gated criteria of a row
GATED = ("yield_ok", "dates_ok", "NSTD", "NUCM", "GNAD", "st_ok", "forcing_exact", "soilni_ok", "soilorg_ok")
#: the forcing view's fields that come from the day's forcing (compared bit for bit) and from its
#: computed state (reported)
FORCING_FIELDS = ("rain", "srad", "tmax", "tmin", "yrdoy", "bd", "dlayr", "ll", "dul", "sat", "kg2ppm_integr")
#: the entry values that follow the day's computed state: the view's (``drn``, ``upflow``, ``snow``,
#: ``es``) and the ports ``solutes.rate`` reads itself (``sw`` P7, ``st`` PC3, ``xhlai`` P6 ``lai``,
#: ``msalb`` PD2), against the the soil-nitrogen season test drivers' fields and port records
STATE_FIELDS = ("sw", "st", "drn", "upflow", "snow", "es", "xhlai", "msalb")
#: the carried KG2PPM of the first day is SoilNi SEASINIT's 10 / (BD DLAYR) (SOILDYN.for:997), formed in
#: float64 on the REAL*4 BD and DLAYR; the reference forms it in REAL*4, so the first day is compared
#: after rounding to float32 (within this many float32 ulps), the later days (yesterday's SOILDYN
#: INTEGR value stored by solutes.integr) bit for bit
KG2PPM_SEASINIT_F32_ULPS = 1.0
#: the season totals of SoilNi.OUT that the day's crop computes (the uptake, ``WTNUP``): compared with the
#: crop's criterion, one print unit or 1 % (the soil-nitrogen season test drives them from the reference; here they follow the
#: computed crop, measured within 0.022 kg ha-1 of 300 on the 43)
CROP_TOTALS = ("NUCM",)
ADDITION_FIELDS = ("fert_day", "add_no3", "add_nh4", "add_urea", "iuon", "urea_flush", "lfd10", "uninco",
                   "add_oxu", "add_oxh4", "add_oxn3", "fertype")  # fmt: skip


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_n_d2_{name}", Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _computed_soil_drivers(data_dir: Path, r: h.NSoilRun) -> Any:
    from solutes_season_harness import inp_initial, load_tables, season_inputs

    t = load_tables(data_dir, r.key)
    assert t is not None, r.key
    return season_inputs(t, inp_initial(r.out / "DSSAT48.INP", h.NL))


def _driver_value(drv: Any, name: str) -> Any:
    """The the soil-nitrogen season test driver of entry value ``name``: a port record of the season (P7, PC3, P6, PD2) or a field
    of its ``SolutesForcing``."""
    ports = {
        "sw": lambda: drv.sw, "st": lambda: drv.soil_temp.st, "xhlai": lambda: np.asarray(drv.canopy.lai)[:, 0],
        "msalb": lambda: drv.albedo.msalb,
    }  # fmt: skip
    return ports[name]() if name in ports else getattr(drv.forcing, name)


def _kg2ppm_rows(r: h.NSoilRun, views: h.RateEntry) -> dict[str, Any]:
    """The carried KG2PPM at each ``solutes.rate`` entry against the reference's ``SOILPROP % KG2PPM``
    at its ``SoilNi`` RATE entry (soil-driver table): bit for bit after the first day, the first day
    (SEASINIT) within :data:`KG2PPM_SEASINIT_F32_ULPS` after rounding to float32."""
    nl = r.x.nl
    sd = r.tables["soil_drivers"]
    at = h.rows_of(np.asarray(sd["date"]), r.days, f"{r.key} soil_drivers")
    want = np.asarray(sd["SP_KG2PPM"], np.float64)[at, :nl]
    got = np.asarray(views.kg2ppm, np.float64)
    later_exact = bool(np.array_equal(got[1:], want[1:]))
    g32, w32 = got[0].astype(np.float32), want[0].astype(np.float32)
    ulps = np.abs(g32.astype(np.float64) - w32) / np.maximum(
        np.spacing(np.abs(w32)).astype(np.float64), 1e-300
    )
    first_ulps = float(ulps.max()) if ulps.size else 0.0
    return {
        "kg2ppm_later_exact": later_exact,
        "kg2ppm_later_max_abs": float(np.max(np.abs(got[1:] - want[1:]))) if got.size > nl else 0.0,
        "kg2ppm_seasinit_f32_ulps": first_ulps,
        "kg2ppm_seasinit_max_rel": float(
            np.max(np.abs(got[0] - want[0]) / np.maximum(np.abs(want[0]), 1e-300))
        ),
        "kg2ppm_ok": later_exact and first_ulps <= KG2PPM_SEASINIT_F32_ULPS,
    }


def _forcing_rows(r: h.NSoilRun, views: h.RateEntry, drv: Any) -> dict[str, Any]:
    nl = r.x.nl
    at = h.rows_of(np.asarray(drv.dates), r.days, f"{r.key} soil drivers")
    exact: dict[str, bool] = {}
    diff: dict[str, float] = {}

    def cmp(name: str, got: Any, want: Any) -> None:
        g = np.asarray(got, np.float64)
        w = np.asarray(want, np.float64)[at]
        if w.ndim == 2:
            w = w[:, :nl]
        exact[name] = bool(np.array_equal(g, w))
        diff[name] = float(np.max(np.abs(g - w))) if g.size else 0.0

    for k in (*FORCING_FIELDS, *STATE_FIELDS):
        cmp(k, h.rate_entry_value(views, k), _driver_value(drv, k))
    for k in ADDITION_FIELDS:
        cmp(f"additions.{k}", getattr(views.forcing.additions, k), getattr(drv.forcing.additions, k))
    kg = _kg2ppm_rows(r, views)
    forcing_ok = (
        all(exact[k] for k in FORCING_FIELDS)
        and all(exact[f"additions.{k}"] for k in ADDITION_FIELDS)
        and kg["kg2ppm_ok"]
    )
    return {"exact": exact, "max_abs": diff, **kg, "forcing_exact": forcing_ok}


def _soilni_rows(data_dir: Path, r: h.NSoilRun, o: dict[str, Any]) -> dict[str, Any]:
    from solutes_season_harness import read_soilni_out

    season_n = _load("test_solutes_season_dssat")
    pr = read_soilni_out(data_dir / "n" / "ref_n_on_trt" / r.key / "SoilNi.OUT")
    row = {int(d): i for i, d in enumerate(pr.dates)}
    ni = o["solutes"]
    bad: list[str] = []
    nl_print = sum(1 for c in pr.values if c.startswith("NI") and c[2:].rstrip("D").isdigit())
    last = None
    for i, d in enumerate(r.days):
        if int(d) not in row:
            continue
        k = row[int(d)]
        last = (i, k)
        sno3, snh4 = np.asarray(o["sno3"][i], np.float64), np.asarray(o["snh4"][i], np.float64)
        got: dict[str, float] = {
            "NIAD": float(sno3.sum() + snh4.sum()), "NITD": float(sno3.sum()), "NHTD": float(snh4.sum())
        }  # fmt: skip
        for L in range(min(nl_print, r.x.nl)):
            tag = f"{L + 1}D" if L < 9 else f"{L + 1}"
            got[f"NI{tag}"] = float(o["no3_ppm"][i][L])
            got[f"NH{tag}"] = float(o["nh4_ppm"][i][L])
        for col, g in got.items():
            if col in pr.values and not season_n._within(np.array(g), pr.values[col][k], pr.decimals[col][k]):
                bad.append(f"{int(d)} {col}: {g:.4f} vs {pr.values[col][k]}")
    if last is not None:
        i, k = last
        for col, (field, fac) in season_n.TOTALS.items():
            g = float(np.sum(np.asarray(getattr(ni, field), np.float64)[i])) * fac
            unit = 10.0 ** (-pr.decimals[col][k])
            if col in CROP_TOTALS:  # the crop's computed uptake: the crop's criterion (1 print unit or 1 %)
                unit = max(unit, h.N_REL * abs(float(pr.values[col][k])))
            if abs(g - pr.values[col][k]) > unit + 1e-9:
                bad.append(f"season {col}: {g:.3f} vs {pr.values[col][k]}")
    return {"soilni_ok": not bad, "soilni_bad": bad[:20], "soilni_n_bad": len(bad)}


def _soilorg_rows(data_dir: Path, r: h.NSoilRun, o: dict[str, Any], s0: Any) -> dict[str, Any]:
    season_om = _load("test_soil_om_season_dssat")
    dates, vals, unit = season_om._read_out(data_dir / "n" / "ref_n_on_trt" / r.key / "SoilOrg.OUT")
    pos = {int(d): i for i, d in enumerate(r.days)}
    nl = r.x.nl
    add = r.n_soil.om_additions
    cw, cn = np.asarray(add.cum_res_wt), np.asarray(add.cum_res_n)
    sp = r.tables["soilprop_n_on"]
    at_sp = {int(d): i for i, d in enumerate(np.asarray(sp["date"]))}
    om, flux = o["soil_om"], o["som_flux"]
    bad: list[str] = []
    for k, d in enumerate(dates):
        if vals["DAS"][k] == 0:
            s, cwt, cnt, ds = s0, 0.0, 0.0, np.asarray(r.seasinit.ds)
        else:
            i = pos.get(int(d))
            if i is None:
                continue
            s = jax.tree.map(lambda x, i=i: x[i], om).replace(
                som_flux=jax.tree.map(lambda x, i=i: x[i], flux)
            )
            cwt, cnt = float(cw[i]), float(cn[i])
            ds = np.asarray(sp["DS"], np.float32)[at_sp[int(d)]]
        for col, v in season_om._columns(s, cwt, cnt, ds, nl).items():
            if col in vals and not season_om._within(v, float(vals[col][k]), float(unit[col][k])):
                bad.append(f"{int(d)} {col}: {v:.4f} vs {float(vals[col][k])}")
    return {"soilorg_ok": not bad, "soilorg_bad": bad[:20], "soilorg_n_bad": len(bad)}


def _es_effect(r: h.NSoilRun, o: dict[str, Any]) -> dict[str, Any]:
    """The ES round trip's effect on ``SoilNi`` (``OXLAYER`` reads ``ES``): the season with
    ``solutes.rate`` on SPAM's mm value against the season on the view's ``10 PD1``, over every leaf of
    the ``solutes`` state on every day (largest absolute difference, and relative to the leaf's largest
    magnitude), and the substitution's check (``10 PD1`` through the substituted entry equal to the
    model's own entry bit for bit)."""

    def leaves(out: dict[str, Any]) -> list[Any]:
        return jax.tree_util.tree_leaves(out["solutes"])

    pd1, _ = h.simulate_soil(r, es_view="pd1")
    spam, _ = h.simulate_soil(r, es_view="spam")
    same = all(np.array_equal(a, b) for a, b in zip(leaves(o), leaves(pd1), strict=True))
    d_abs = d_rel = 0.0
    for a, b in zip(leaves(pd1), leaves(spam), strict=True):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.size:
            d = np.abs(a - b)
            d_abs = max(d_abs, float(d.max()))
            d_rel = max(d_rel, float(d.max() / max(float(np.abs(a).max()), np.finfo(np.float64).tiny)))
    return {"es_substitution_exact": same, "es_spam_effect_max_abs": d_abs, "es_spam_effect_max_rel": d_rel}


def evaluate_soil(
    keys: list[str], data_dir: Path, work: Path, jobs: int, *, es_effect: bool = False
) -> list[dict[str, Any]]:
    outs = h.references(keys, work, jobs)
    rows = []
    for k in keys:
        r = h.build_soil(k, outs[k], data_dir)
        o, views = h.simulate_soil(r)
        row = h.compare(r, o)
        sd = r.tables["soil_drivers"]
        at = h.rows_of(np.asarray(sd["date"]), r.days, f"{k} soil_drivers")
        st_ref = np.asarray(sd["ST"], np.float64)[at, : r.x.nl]
        d_st = np.abs(np.asarray(views.st, np.float64) - st_ref)
        row.update(
            st_max_abs=float(d_st.max()), st_n_out=int((d_st > ST_BOUND + 1e-9).sum()),
            st_ok=bool((d_st <= ST_BOUND + 1e-9).all()),
        )  # fmt: skip
        drv = _computed_soil_drivers(data_dir, r)
        fr = _forcing_rows(r, views, drv)
        # the ES round trip: SPAM's mm value -> PD1 cm -> 10 PD1 (the view's), against the mm value
        es_rt = np.asarray(views.forcing.es, np.float64) - np.asarray(o["spam_es_mm"], np.float64)
        ulp = np.spacing(np.abs(np.asarray(o["spam_es_mm"], np.float64)))
        fr.update(es_round_trip_ulps=float(np.max(np.abs(es_rt) / np.maximum(ulp, 1e-300))))
        fr.update(es_round_trip_exact=bool(not es_rt.any()), es_round_trip_max_abs=float(np.abs(es_rt).max()))
        # SPAM's mm value against the reference's entry ES (the free day's difference, as the view's)
        es_ref = np.asarray(drv.forcing.es, np.float64)[h.rows_of(np.asarray(drv.dates), r.days, k)]
        fr.update(spam_es_vs_reference_max_abs=float(np.abs(np.asarray(o["spam_es_mm"]) - es_ref).max()))
        if es_effect:
            fr.update(_es_effect(r, o))
        row.update(forcing_exact=fr["forcing_exact"], forcing_view=fr)
        g0 = h.soil_state_of(r, h.soil_params_of(r))
        s0 = g0["soil_om"].replace(som_flux=g0["iface"]["som_n_flux"])
        row.update(_soilni_rows(data_dir, r, o))
        row.update(_soilorg_rows(data_dir, r, o, s0))
        rows.append(row)
    return rows


@pytest.fixture(scope="module", params=["default", pytest.param("all", marks=pytest.mark.slow)])
def table(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    name = h.DEFAULT_SET if request.param == "default" else h.N_SET
    keys = h.set_keys(data_dir, name)
    assert len(keys) == (h.N_DEFAULT if request.param == "default" else h.N_ON_COUNT)
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = evaluate_soil(
        keys, data_dir, tmp_path_factory.mktemp("n_d2"), jobs, es_effect=request.param == "default"
    )
    h.write_report(rows, data_dir, f"n_day_computed_soil_{request.param}.json")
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


def test_runs_are_finite(table) -> None:
    _, rows = table
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]


def test_default_tier_gate(table) -> None:
    which, rows = table
    if which != "default":
        pytest.skip("the slow tier is gated by test_nitrogen_on_set_gate")
    for r in rows:
        fv = r["forcing_view"]
        print(
            r["run"],
            "ST max",
            r["st_max_abs"],
            "ES round trip",
            fv["es_round_trip_max_abs"],
            "view",
            fv["max_abs"],
            "KG2PPM later exact",
            fv["kg2ppm_later_exact"],
            "SEASINIT f32 ulps",
            fv["kg2ppm_seasinit_f32_ulps"],
            "rel",
            fv["kg2ppm_seasinit_max_rel"],
        )
        print("ES via SPAM's mm value: SoilNi max |d|", fv["es_spam_effect_max_abs"], "rel",
              fv["es_spam_effect_max_rel"], "; SPAM ES vs reference", fv["spam_es_vs_reference_max_abs"])  # fmt: skip
    assert all(r["forcing_view"]["es_substitution_exact"] for r in rows)
    bad = {r["run"]: f for r in rows if (f := _failures(r))}
    known = {k: v for k, v in KNOWN.items() if k in {r["run"] for r in rows}}
    assert {k: sorted(v) for k, v in bad.items()} == {k: sorted(v) for k, v in known.items()}, bad


def test_nitrogen_on_set_gate(table) -> None:
    """The 43 of the nitrogen-on set: the failing criteria of each treatment equal :data:`KNOWN`, both ways (a listed
    exception that no longer fails fails too)."""
    which, rows = table
    if which != "all":
        pytest.skip("the default tier is gated by test_default_tier_gate")
    bad = {r["run"]: f for r in rows if (f := _failures(r))}
    print({k: sorted(v) for k, v in bad.items()})
    print("ST max", max(r["st_max_abs"] for r in rows))
    print("ES round trip max", max(r["forcing_view"]["es_round_trip_max_abs"] for r in rows))
    print("view max", {k: max(r["forcing_view"]["max_abs"][k] for r in rows) for k in STATE_FIELDS})
    print("KG2PPM later exact", all(r["forcing_view"]["kg2ppm_later_exact"] for r in rows), "SEASINIT f32 ulps max",
          max(r["forcing_view"]["kg2ppm_seasinit_f32_ulps"] for r in rows))  # fmt: skip
    assert len(rows) == h.N_ON_COUNT
    assert {k: sorted(v) for k, v in bad.items()} == {k: sorted(v) for k, v in KNOWN.items()}, bad

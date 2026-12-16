"""The nitrogen day's free-run builder (:func:`agrijax.sites.ceres_n_free_run.ceres_n_free_run_inputs`)
and simulator (:class:`agrijax.calib.dssat_day_n.NDaySimulator`) against the nitrogen day's harness and
``dscsm048`` with ``NITRO = Y``.

Default tier (the seven treatments of ``n/sets/sets.json``'s ``default_tier``; fresh ``NITRO = Y``
reference runs at the published cultivar, whose ``HWAM``, ``ADAT``, ``MDAT`` equal the one-treatment
runs ``n/ref_n_on_trt/<key>/Summary.OUT``, which hold no ``DSSAT48.INP``):

* one equality, both soil forms: the builder on the engine's example FileX and the run directory equals
  the harness's ``build_soil(key, out, data_dir, source="native", soilprop=...)`` leaf by leaf (params,
  forcing, morning state) for ``"replay"`` and ``"static"``; the harness reads the staged nitrogen-on
  FileX of the data directory, the builder the example file, so the equality also shows that the
  ``NITRO`` switch enters none of the nitrogen-side records;
* the weather file and its header: the run's (``WEATHERW`` of ``DSSAT48.INP``) and the FileX's
  (``<WSTA><YY>01.WTH``) are the same, and the harness's;
* the admitted set of ``calibrate(nitrogen="ceres")`` is the measured set of ``sets.json`` (key
  ``A_N``) minus :data:`KNOWN` (empty);
* the simulator's season readout equals the harness's ``simulate_soil`` (yield within
  :data:`REPLAY_ROW_RTOL`, emergence, silking and maturity equal) with one simulator per treatment, and
  one simulator over the seven gives each treatment its single-run values (dates and end status equal,
  the yield within :data:`GROUP_RTOL`); SIAZ9501 t03 alone with 40 more padded days equals its build.

Slow tier, the path ``calibrate`` takes: the 43 of the measured set through ``_reference_inputs_n`` (its
own fresh ``dscsm048`` run), the builder and the simulator, against the one-treatment ``NITRO = Y`` runs'
``Summary.OUT`` (dates equal, ``HWAM`` within ``DSSAT_YIELD_RTOL``) and against the accepted replay rows
(``validation/n_day/accept_c8424e2/vn4_free_all.json``, opened only with its sha256
:data:`ACCEPTED_SHA256`: the yield within :data:`REPLAY_ROW_RTOL`, ``ADAT`` and ``MDAT`` equal), run
singly and in one simulator over all 43 (each row within :data:`GROUP_RTOL` of its single-run value; one
batch group holds runs of unequal length); the rows go to
``<data-dir>/n/validation/n_day/calib_n_tables_all.json`` with its ``.meta.json``. ``NUCM`` is not
compared: the simulator reads no nitrogen output.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

import agrijax.calib.workflow as wf
from agrijax.calib.dssat_day import (
    CROP_END,
    CUL_ORDER,
    E_DATE,
    E_FINAL,
    E_STATUS,
    END_NAMES,
    ISTAGE_EMERGENCE,
    ISTAGE_MATURITY,
    ISTAGE_SILKING,
    OUT_NAMES,
    PAD_DAYS,
    Entry,
)
from agrijax.calib.dssat_day_n import NDaySimulator
from agrijax.io.dssat import read_summary
from agrijax.sites.ceres_n_free_run import ceres_n_free_run_inputs, n_weather_header

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: treatments of the measured set taken out of ``calib.workflow.CERES_N_ADMITTED`` with a measured cause (none)
KNOWN: dict[str, str] = {}
#: one simulator over several runs against the single-run simulators: the padded days lie after each
#: run's last real day and no run reads another, so the difference is zero or the rounding of the
#: batched program
GROUP_RTOL = 1e-12
#: the simulator's grain weight against the harness's ``simulate_soil`` and the accepted replay rows:
#: the simulator's vmapped program is not the harness's scan, so bit equality is not assumed
REPLAY_ROW_RTOL = 1e-9
#: the accepted replay rows of the 43 (the nitrogen day's accepted gate) and their sha256
ACCEPTED = Path("n") / "validation" / "n_day" / "accept_c8424e2" / "vn4_free_all.json"
ACCEPTED_SHA256 = "a2a3c564265191d449a4e2a91f41c3510d42cc331a993db2f632a96c4a878db1"
#: the one-treatment NITRO = Y reference runs
N_ON_RUNS = Path("n") / "ref_n_on_trt"
#: the report of the slow tier
REPORT = "calib_n_tables_all.json"
#: the treatment built alone with longer padding, and how many more padded days
LONG_PAD_KEY = "SIAZ9501_t03"
LONG_PAD = 40
#: the readout entries: emergence, silking, maturity (first day of the stage), the end of the crop,
#: the grain weight at the end of the crop and the end status
ENTRIES = (
    Entry(E_DATE, ISTAGE_EMERGENCE),
    Entry(E_DATE, ISTAGE_SILKING),
    Entry(E_DATE, ISTAGE_MATURITY),
    Entry(E_DATE, CROP_END),
    Entry(E_FINAL, OUT_NAMES.index("gwad")),
    Entry(E_STATUS, 0),
)
_DATE_COLS = (("emergence", 0), ("silking", 1), ("maturity", 2))


def leaves(tree: Any) -> dict[str, np.ndarray]:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in flat}


def _differences(a: Any, b: Any, what: str) -> list[str]:
    la, lb = leaves(a), leaves(b)
    out = [f"{what} {k}: only one side" for k in sorted(set(la) ^ set(lb))]
    for k in sorted(set(la) & set(lb)):
        x, y = la[k], lb[k]
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y, equal_nan=True):
            d = (
                ""
                if x.shape != y.shape
                else f" max |d| {np.max(np.abs(x.astype(float) - y.astype(float))):.3e}"
            )
            out.append(f"{what} {k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}{d}")
    return out


def _reference_row(data_dir: Path, key: str) -> Any:
    _, trno = h.split_key(key)
    s = read_summary(data_dir / N_ON_RUNS / key / "Summary.OUT")
    return s[s["TRNO"] == trno].iloc[0]


def _jobs() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))


def _keys(data_dir: Path, name: str) -> list[str]:
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, name)
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    miss += [str(p) for k in keys if not (p := data_dir / N_ON_RUNS / k / "Summary.OUT").is_file()]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    return keys


def readout(sim: NDaySimulator, i: int, run: Any) -> dict[str, Any]:
    """Run ``i`` of ``sim`` at the published cultivar: the dates (``YYYYDDD``, ``-99`` when censored), the
    end of the crop, the grain weight and the end status."""
    theta = np.asarray([[run.published()[n] for n in CUL_ORDER]])
    y = sim(theta, np.asarray([i]))[0]
    days = run.days

    def day(v: float) -> int:
        j = int(v)
        return int(days[j]) if 0 <= j < days.shape[0] else -99

    return {
        "dates": {name: day(y[c]) for name, c in _DATE_COLS},
        "end": day(y[3]),
        "yield": float(y[4]),
        "status": END_NAMES[int(y[5])],
    }


def _same(a: dict[str, Any], b: dict[str, Any], rtol: float) -> list[str]:
    bad = [f"{k}: {a['dates'][k]} vs {b['dates'][k]}" for k in a["dates"] if a["dates"][k] != b["dates"][k]]
    for c in ("end", "status"):
        if c in a and c in b and a[c] != b[c]:
            bad.append(f"{c} {a[c]} vs {b[c]}")
    if abs(a["yield"] - b["yield"]) > rtol * max(abs(b["yield"]), 1.0):
        bad.append(f"yield {a['yield']} vs {b['yield']}")
    return bad


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0)


# ------------------------------------------------------------------ default tier
@pytest.fixture(scope="module")
def default_runs(data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    keys = _keys(data_dir, h.DEFAULT_SET)
    assert len(keys) == h.N_DEFAULT
    outs = h.references(keys, tmp_path_factory.mktemp("n_calib_default"), _jobs())
    for k, out in outs.items():
        fresh, ref = h.summary_row(out, h.split_key(k)[1]), _reference_row(data_dir, k)
        for c in ("HWAM", "ADAT", "MDAT"):
            assert float(fresh[c]) == float(ref[c]), (k, c)
    return outs


def _build(key: str, out: Path, data_dir: Path, soilprop: str) -> Any:
    exp, trno = h.split_key(key)
    fx = h.MAIZE / f"{exp}.MZX"
    return ceres_n_free_run_inputs(fx, trno, out, data_dir, engine=h.DSSAT_ENGINE, soilprop=soilprop)


@pytest.mark.parametrize("soilprop", h.SOILPROPS)
def test_builder_equals_the_harness(default_runs: dict[str, Path], data_dir: Path, soilprop: str) -> None:
    bad: list[str] = []
    for k, out in default_runs.items():
        run = _build(k, out, data_dir, soilprop)
        ref = h.build_soil(k, out, data_dir, source="native", soilprop=soilprop)
        assert run.n_days == ref.n_days and np.array_equal(run.days, ref.days), k
        assert run.notes["soilprop"] == soilprop and bool(run.tables) == (soilprop == "replay"), k
        p_ref = h.soil_params_of(ref)
        p = run.params()
        bad += _differences(p, p_ref, f"{k} params")
        bad += _differences(run.forcing(), h.soil_forcing_of(ref), f"{k} forcing")
        bad += _differences(run.state(p), h.soil_state_of(ref, p_ref), f"{k} state")
    assert not bad, bad[:20]


def test_weather_file_and_header(default_runs: dict[str, Path]) -> None:
    for k, out in default_runs.items():
        exp, trno = h.split_key(k)
        fx = h.MAIZE / f"{exp}.MZX"
        by_run = n_weather_header(fx, trno, out, engine=h.DSSAT_ENGINE)
        by_filex = n_weather_header(fx, trno, None, engine=h.DSSAT_ENGINE)
        harness = h.weather_header(out)
        assert by_run == by_filex == harness, (k, by_run, by_filex, harness)


def test_admitted_set_is_the_measured_one(data_dir: Path) -> None:
    keys = set(_keys(data_dir, h.N_SET))
    assert len(keys) == h.N_ON_COUNT
    assert set(wf.CERES_N_ADMITTED) <= keys
    assert keys - set(wf.CERES_N_ADMITTED) == set(KNOWN)


@pytest.fixture(scope="module")
def default_replay(default_runs: dict[str, Path], data_dir: Path) -> dict[str, Any]:
    return {k: _build(k, out, data_dir, "replay") for k, out in default_runs.items()}


def test_simulator_readout(default_replay: dict[str, Any], data_dir: Path) -> None:
    keys = list(default_replay)
    runs = [default_replay[k] for k in keys]
    single: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    for k, run in zip(keys, runs, strict=True):
        o, _ = h.simulate_soil(h.build_soil(k, run.out, data_dir, source="native"))
        # the harness's season: the yield on the last season day, the first day of each stage
        n = run.n_days
        ist = np.asarray(o["istage"])[:n, 0]
        first = {name: int(run.days[np.nonzero(ist == c)[0][0]]) if np.any(ist == c) else -99
                 for name, c in (("emergence", ISTAGE_EMERGENCE), ("silking", ISTAGE_SILKING),
                                 ("maturity", ISTAGE_MATURITY))}  # fmt: skip
        ref = {"dates": first, "yield": float(np.asarray(o["gwad"])[n - 1, 0])}
        single[k] = readout(NDaySimulator([run], [ENTRIES]), 0, run)
        bad += [f"{k} single vs harness: {m}" for m in _same(single[k], ref, REPLAY_ROW_RTOL)]
        print(k, "harness vs single yield rel", _rel(single[k]["yield"], ref["yield"]), single[k])
    sim = NDaySimulator(runs, [ENTRIES] * len(runs))
    print("groups (nl, mesev): n_days", {g: [runs[i].n_days for i in idx] for g, idx in sim.groups.items()},
          "padded", sim.n_days)  # fmt: skip
    worst = 0.0
    for i, k in enumerate(keys):
        got = readout(sim, i, runs[i])
        worst = max(worst, _rel(got["yield"], single[k]["yield"]))
        bad += [f"{k} group vs single: {m}" for m in _same(got, single[k], GROUP_RTOL)]
    print("group vs single: largest yield rel", worst)
    # a shorter run in a group with a run 40 days longer: the same values
    run = default_replay[LONG_PAD_KEY]
    longer = readout(NDaySimulator([run], [ENTRIES], pad_days=PAD_DAYS + LONG_PAD), 0, run)
    rel = _rel(longer["yield"], single[LONG_PAD_KEY]["yield"])
    print(LONG_PAD_KEY, "pad", PAD_DAYS + LONG_PAD, "vs", PAD_DAYS, "yield rel", rel)
    bad += [f"{LONG_PAD_KEY} longer padding: {m}" for m in _same(longer, single[LONG_PAD_KEY], GROUP_RTOL)]
    assert not bad, bad


# ------------------------------------------------------------------ slow: the path calibrate takes
@pytest.mark.slow
def test_the_nitrogen_on_set_through_the_calibrate_path(
    data_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from agrijax.calib.workflow import DSSAT_YIELD_RTOL

    keys = _keys(data_dir, h.N_SET)
    assert len(keys) == h.N_ON_COUNT
    acc = data_dir / ACCEPTED
    assert acc.is_file(), acc
    assert hashlib.sha256(acc.read_bytes()).hexdigest() == ACCEPTED_SHA256, acc
    accepted = {r["run"]: r for r in json.loads(acc.read_text())}
    assert set(accepted) == set(keys)
    work = tmp_path_factory.mktemp("n_calib_all")
    t0 = time.perf_counter()

    def inputs(k: str) -> Any:
        exp, trno = h.split_key(k)
        fx = h.MAIZE / f"{exp}.MZX"
        return wf._reference_inputs_n(fx, trno, work / k, data_dir, h.DSSAT_ENGINE, h.DSSAT_ENGINE)

    with ThreadPoolExecutor(max_workers=max(1, _jobs())) as ex:
        runs = list(ex.map(inputs, keys))
    print(f"inputs of the 43: {time.perf_counter() - t0:.1f} s")
    rows: list[dict[str, Any]] = []
    bad: list[str] = []
    single: dict[str, dict[str, Any]] = {}
    t1 = time.perf_counter()
    for k, run in zip(keys, runs, strict=True):
        single[k] = readout(NDaySimulator([run], [ENTRIES]), 0, run)
    print(f"43 single-run simulators: {time.perf_counter() - t1:.1f} s")
    t2 = time.perf_counter()
    sim = NDaySimulator(runs, [ENTRIES] * len(runs))
    grouped = {k: readout(sim, i, runs[i]) for i, k in enumerate(keys)}
    print(f"one simulator over the 43: {time.perf_counter() - t2:.1f} s")
    groups = {f"{g[0]} {g[1]}": [runs[i].n_days for i in idx] for g, idx in sim.groups.items()}
    print("groups (nl mesev): n_days", groups, "padded", {f"{g[0]} {g[1]}": n for g, n in sim.n_days.items()})
    assert any(len(set(v)) > 1 for v in groups.values()), groups
    worst = {"dssat": 0.0, "replay": 0.0, "group": 0.0}
    for k, run in zip(keys, runs, strict=True):
        s, g, a = single[k], grouped[k], accepted[k]
        ref = _reference_row(data_dir, k)
        hwam = float(ref["HWAM"])
        rel_dssat = _rel(s["yield"], hwam)
        dates_dssat = s["dates"]["silking"] == int(ref["ADAT"]) and s["end"] == int(ref["MDAT"])
        rel_replay = _rel(s["yield"], float(a["yield"]))
        dates_replay = all(s["dates"][d] == a["dates"][d]["ours"] for d in ("silking", "maturity"))
        rel_group = _rel(g["yield"], s["yield"])
        worst = {"dssat": max(worst["dssat"], rel_dssat), "replay": max(worst["replay"], rel_replay),
                 "group": max(worst["group"], rel_group)}  # fmt: skip
        row = {
            "run": k, "n_days": run.n_days, "n_layer": run.nl, "mesev": run.mesev, "hwam": hwam,
            "yield": s["yield"], "yield_rel": rel_dssat, "dates": s["dates"], "end": s["end"],
            "adat_ref": int(ref["ADAT"]), "mdat_ref": int(ref["MDAT"]), "status": s["status"],
            "dssat_ok": bool(dates_dssat and rel_dssat <= DSSAT_YIELD_RTOL),
            "replay_yield": float(a["yield"]), "replay_rel": rel_replay,
            "replay_ok": bool(dates_replay and rel_replay <= REPLAY_ROW_RTOL),
            "group_yield": g["yield"], "group_rel": rel_group,
            "group_ok": not _same(g, s, GROUP_RTOL),
        }  # fmt: skip
        rows.append(row)
        for c in ("dssat_ok", "replay_ok", "group_ok"):
            if not row[c]:
                bad.append(f"{k} {c}: {row}")
    print("largest relative yield difference", worst)
    h.write_report(rows, data_dir, REPORT)
    assert not bad, bad

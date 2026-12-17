"""``calibrate(nitrogen="ceres")`` end to end on synthetic targets and against ``dscsm048`` (of
``AGRI_JAX_DSSAT``; the public files only, the soil properties computed in the day, no table of an
instrumented build; slow).

Two treatments refused with nitrogen off for their nitrogen stress: IBWA8301 t01 (cultivar IB0063; one
calibration on the treatment alone) and UFGA8201 t01 (IB0035; with UFGA8201 :data:`HOLDOUT` held out,
calibrated with ``inputs="native"`` and again with ``inputs="auto"`` in the same process). Every call
runs with ``dssat_check=True``: ``dscsm048`` with ``NITRO = Y`` and the written row against the
calibrated prediction (``HWAM`` within :data:`agrijax.calib.workflow.DSSAT_YIELD_RTOL`, ``ADAT`` and
``MDAT`` equal, the new row read).

* **Truth.** The season-shortening cultivar of the nitrogen day's harness
  (``day_dssat486_n_harness.perturbed_cultivar`` on the published row and
  :data:`agrijax.calib.ceres.CERES_SPECS`: P1, P2, P5, PHINT down and G2, G3 up by 5 %, at the decimals
  DSSAT reads, inside the bounds); it is asserted uncensored on every treatment.
* **Targets.** The inputs of each treatment through ``_reference_inputs_n`` (``dscsm048`` with
  ``NITRO = Y`` at the published cultivar, the builder on its run directory and the public files, the
  soil computed in the day) and one
  :class:`~agrijax.calib.dssat_day_n.NDaySimulator` per treatment at the truth give ``ADAT``, ``MDAT``,
  ``HWAM``, ``CWAM``, ``H#AM`` and ``LAID`` on days 20, 40, 60, 80 after planting (the default targets),
  written as ``<EXP>.MZA`` / ``<EXP>.MZT`` beside a byte copy of the engine's example FileX in a
  temporary directory; ``calibrate`` is given the copy with the real data directory and engine. No DSSAT
  observation and no patch of the workflow.
* **Criterion** (fixed): the six target codes; the objective at the written coefficients and at the truth
  below :data:`LOSS_FACTOR` times the published cultivar's; the calibrated prediction's ``HWAM`` within
  :data:`YIELD_REL` of the truth's and its ``ADAT``, ``MDAT`` the truth's; the notes of the call. On
  UFGA8201: the held-out objective improves, the predictions of both treatments equal single-run
  simulators at the written coefficients, the written row is in the ``.CUL`` file and reads back as the
  result's coefficients; the ``inputs="auto"`` call gives the same result; the DSSAT check agrees.

Each call prints its wall time and seconds per evaluation; a miss prints the per-start table.
"""

from __future__ import annotations

import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

import agrijax.calib.workflow as wf
from agrijax.calib.ceres import CERES_SPECS
from agrijax.calib.dssat_day import CUL_ORDER, E_DAY, END_MATURED, OUT_NAMES, Entry
from agrijax.calib.dssat_day_n import NDaySimulator
from agrijax.calib.fit import (
    PROBES,
    CalibrationWarning,
    CultivarProblem,
    Observed,
    Treatment,
    _Evaluator,
    _index_to_yrdoy,
    _Objective,
)
from agrijax.io.dssat.genotype import read_cul
from agrijax.io.dssat.observed import read_observed
from agrijax.sites.dssat_free_run import treatment_key

pytestmark = [
    pytest.mark.slow,
    pytest.mark.allow_skip(reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT)"),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the calibration runs in float64"),
]

#: the UFGA8201 treatment held out: among t02-t06 the one whose NITRO = Y run's day count differs most
#: from t01's, the lowest number on a tie, t04 when all are equal (the six one-treatment runs of
#: n/ref_n_on_trt: 129 days each, planting 1982057 to maturity 1982185)
HOLDOUT = 4
#: the calls: experiment, calibrated treatment, held-out treatment (None: none), the inputs spellings
CASES = {"IBWA8301": (1, None, ("native",)), "UFGA8201": (1, HOLDOUT, ("native", "auto"))}
#: the LAI targets: days after planting
LAI_DAYS = (20, 40, 60, 80)
#: the search (the starts and budget of the twin test of tests/unit/test_calib_workflow.py)
STARTS, BUDGET, SEED = 3, 900, 0
#: the criterion: the objective at the written coefficients and at the truth below this times the
#: published cultivar's (the twin test's), the calibrated yield within 2 % of the truth's (the round-trip
#: bound of tests/integration/test_calib_workflow_dssat.py)
LOSS_FACTOR = 0.1
YIELD_REL = 0.02
#: one simulator over two runs against the single-run simulators (test_ceres_n_free_run_dssat.py)
GROUP_RTOL = 1e-12
#: the reconstructed objective of the published cultivar against calibrate's (same targets, same model)
LOSS_RTOL = 1e-9
I_LAI = OUT_NAMES.index("lai")
TARGETS = ("ADAT", "MDAT", "HWAM", "CWAM", "H#AM", "LAID")


@pytest.fixture(scope="module")
def ready(data_dir: Path) -> Path:
    if not h.DSCSM.is_file():
        pytest.skip(f"dscsm048 not found at {h.DSCSM}")
    return data_dir


def _entries(run: Any) -> list[Entry]:
    """The probes and the targets of a run: ADAT, MDAT, HWAM, CWAM, H#AM and LAID after planting."""
    ip = int(np.nonzero(run.days == int(np.asarray(run.params_crop.yrplt).reshape(-1)[0]))[0][0])
    return [e for _, e in PROBES] + [Entry(E_DAY, I_LAI, ip + d) for d in LAI_DAYS]


def _theta(values: dict[str, float]) -> np.ndarray:
    return np.asarray([[float(values[n]) for n in CUL_ORDER]])


def _yy(yrdoy: int) -> int:
    return int(yrdoy) % 100000


#: the columns of the synthetic A and T files and their widths (each header name right-aligned on the
#: end of its values, as the DSSAT observed-file reader splits the fields by the header)
A_COLS = (("TRNO", 6), ("ADAT", 6), ("MDAT", 6), ("HWAM", 10), ("CWAM", 10), ("H#AM", 10))
T_COLS = (("TRNO", 6), ("DATE", 6), ("LAID", 8))


def _table(cols: tuple[tuple[str, int], ...], rows: list[tuple[Any, ...]]) -> str:
    head = "".join(n.rjust(w) for n, w in cols)
    body = "".join(
        "".join(
            (f"{v:.3f}" if isinstance(v, float) else str(v)).rjust(w)
            for v, (_, w) in zip(r, cols, strict=True)
        )
        + "\n"
        for r in rows
    )
    return "@" + head[1:] + "\n" + body


def _setup(exp: str, trnos: list[int], data_dir: Path, work: Path) -> dict[str, Any]:
    """The runs, the truth, its values and the copy of the FileX with the synthetic A and T files."""
    runs = [
        wf._reference_inputs_n(h.MAIZE / f"{exp}.MZX", t, work / treatment_key(exp, t), data_dir,
                               h.DSSAT_ENGINE, h.DSSAT_ENGINE)
        for t in trnos
    ]  # fmt: skip
    published = runs[0].published()
    truth = h.perturbed_cultivar(published, CERES_SPECS)
    a_rows: list[tuple[Any, ...]] = []
    t_rows: list[tuple[Any, ...]] = []
    values: dict[str, Any] = {}
    for t, run in zip(trnos, runs, strict=True):
        ents = _entries(run)
        y = NDaySimulator([run], [ents])(_theta(truth), np.asarray([0]))[0]
        assert int(y[6]) == END_MATURED, (run.key, "truth censored or failed", y[6])
        assert int(y[1]) <= run.n_days - 1, run.key
        days = run.days
        v = {
            "ADAT": int(days[int(y[0])]), "MDAT": int(days[int(y[1])]), "HWAM": float(y[3]), "CWAM": float(y[4]),
            "H#AM": float(y[5]), "LAID": [(int(days[e.t]), float(y[len(PROBES) + j])) for j, e in enumerate(ents[len(PROBES):])],
        }  # fmt: skip
        values[run.key] = v
        a_rows.append((t, _yy(v["ADAT"]), _yy(v["MDAT"]), v["HWAM"], v["CWAM"], v["H#AM"]))
        t_rows += [(t, _yy(d), lai) for d, lai in v["LAID"]]
    d = work / "copy"
    d.mkdir()
    shutil.copy2(h.MAIZE / f"{exp}.MZX", d / f"{exp}.MZX")
    assert (d / f"{exp}.MZX").read_bytes() == (h.MAIZE / f"{exp}.MZX").read_bytes()
    (d / f"{exp}.MZA").write_text(
        f"*EXP. DATA (A): {exp}MZ synthetic targets at a perturbed cultivar\n\n" + _table(A_COLS, a_rows)
    )
    (d / f"{exp}.MZT").write_text(
        f"*EXP. DATA (T): {exp}MZ synthetic targets at a perturbed cultivar\n\n" + _table(T_COLS, t_rows)
    )
    return {"runs": runs, "truth": truth, "published": published, "values": values, "filex": d / f"{exp}.MZX"}


def _loss(setup: dict[str, Any], theta: dict[str, float], tset: list[int]) -> float:
    """calibrate's objective on the treatments ``tset`` at ``theta``, rebuilt from the same targets and
    model (:func:`agrijax.calib.workflow._observations`, the fit's objective)."""
    obs = read_observed(setup["filex"])
    trs, observed = [], []
    for b, run in enumerate(setup["runs"]):
        rows, err, _, _, _ = wf._observations(obs, run, list(wf.BASE_TARGETS))
        assert not err
        trs.append(Treatment(run.key, run.days, tuple([e for _, e in PROBES] + [e for _, e, _, _ in rows])))
        observed += [Observed(b, c, len(PROBES) + j, v, dd) for j, (c, _, v, dd) in enumerate(rows)]
    sim = NDaySimulator(setup["runs"], [t.entries for t in trs])
    pb = CultivarProblem(simulate=sim, treatments=trs, observed=observed, published=_theta(setup["published"])[0],
                         written=lambda th: th)  # fmt: skip
    (loss,) = _Evaluator(pb, tset).losses(_theta(theta), _Objective(pb, tset))
    return float(loss[0])


def _single(run: Any, theta: dict[str, float]) -> dict[str, float]:
    y = NDaySimulator([run], [[e for _, e in PROBES]])(_theta(theta), np.asarray([0]))[0]
    return {"ADAT": float(_index_to_yrdoy(run.days, y[0])), "MDAT": float(_index_to_yrdoy(run.days, y[1])),
            "HWAM": float(y[3]), "END": float(y[6])}  # fmt: skip


def _calibrate(exp: str, setup: dict[str, Any], data_dir: Path, trno: int, holdout: int | None, inputs: str,
               cul: Path | None) -> tuple[Any, float]:  # fmt: skip
    from agrijax.calib import calibrate

    kw: dict[str, Any] = {"treatments": [trno], "nitrogen": "ceres", "inputs": inputs, "method": "cma",
                          "starts": STARTS, "budget": BUDGET, "seed": SEED, "dssat_check": True}  # fmt: skip
    if holdout is not None:
        kw.update(holdout=[holdout], write_cul=cul)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = calibrate(setup["filex"], data_dir=data_dir, engine=h.DSSAT_ENGINE, **kw)
    wall = time.perf_counter() - t0
    n_eval = int(res.calls.get("candidates", 0)) or STARTS * BUDGET
    print(f"{exp} t{trno:02d} inputs={inputs}: wall {wall:.1f} s, {res.calls}, "
          f"{wall / max(n_eval, 1):.4f} s per evaluation")  # fmt: skip
    print("warnings:", [str(w.message) for w in rec if issubclass(w.category, CalibrationWarning)])
    print("dssat check:", res.dssat_check)
    return res, wall


@pytest.mark.parametrize("exp", sorted(CASES))
def test_calibrate_nitrogen(exp: str, ready: Path, tmp_path: Path) -> None:
    trno, holdout, spellings = CASES[exp]
    root = Path(os.environ.get("AGRI_JAX_RUN_ROOT") or tmp_path)
    work = Path(root) / f"cn_{exp}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    trnos = [trno] if holdout is None else [trno, holdout]
    setup = _setup(exp, trnos, ready, work)
    key = treatment_key(exp, trno)
    truth = setup["truth"]
    print(exp, "published", setup["published"], "truth", truth, "values", setup["values"])
    results = {}
    for inputs in spellings:
        cul = tmp_path / f"cul_{inputs}" / "MZCER048.CUL" if holdout is not None else None
        res, _ = _calibrate(exp, setup, ready, trno, holdout, inputs, cul)
        results[inputs] = res
        miss: list[str] = []
        if set(res.targets) != set(TARGETS):
            miss.append(f"targets {sorted(res.targets)}")
        lo = res.loss
        if not lo["published"] > 0.0:
            miss.append(f"published loss {lo['published']}")
        loss_pub = _loss(setup, setup["published"], [0])
        if abs(loss_pub - lo["published"]) > LOSS_RTOL * max(abs(lo["published"]), 1.0):
            miss.append(f"rebuilt published loss {loss_pub} vs {lo['published']}")
        loss_truth = _loss(setup, truth, [0])
        print(exp, inputs, "loss", lo, "at the truth", loss_truth)
        if not lo["written"] < LOSS_FACTOR * lo["published"]:
            miss.append(f"written loss {lo['written']} not below {LOSS_FACTOR} x {lo['published']}")
        if not loss_truth < LOSS_FACTOR * lo["published"]:
            miss.append(f"truth loss {loss_truth} not below {LOSS_FACTOR} x {lo['published']}")
        pred = res.predictions["calibrated"][key]
        tv = setup["values"][key]
        if abs(pred["HWAM"] - tv["HWAM"]) > YIELD_REL * tv["HWAM"]:
            miss.append(f"HWAM {pred['HWAM']} vs truth {tv['HWAM']}")
        if int(pred["ADAT"]) != tv["ADAT"] or int(pred["MDAT"]) != tv["MDAT"]:
            miss.append(f"dates {pred['ADAT']}, {pred['MDAT']} vs truth {tv['ADAT']}, {tv['MDAT']}")
        for n in wf.CERES_N_NOTES:
            if n not in res.notes:
                miss.append(f"note {n!r} missing")
        if res.inputs != "native":
            miss.append(f"inputs {res.inputs}")
        chk = res.dssat_check
        if chk is None or not chk["agree"]:
            miss.append(f"dssat check {chk}")
        if holdout is not None:
            hk = treatment_key(exp, holdout)
            ho = res.holdout
            if ho is None or list(ho["treatments"]) != [hk]:
                miss.append(f"holdout {None if ho is None else ho['treatments']}")
            elif not ho["loss_written"] < ho["loss_published"]:
                miss.append(f"holdout loss {ho['loss_written']} vs published {ho['loss_published']}")
            for run in setup["runs"]:
                one = _single(run, res.params)
                got = res.predictions["calibrated"][run.key]
                for c in ("ADAT", "MDAT", "END"):
                    if float(got[c]) != one[c]:
                        miss.append(f"{run.key} {c} {got[c]} vs single run {one[c]}")
                if abs(got["HWAM"] - one["HWAM"]) > GROUP_RTOL * max(abs(one["HWAM"]), 1.0):
                    miss.append(f"{run.key} HWAM {got['HWAM']} vs single run {one['HWAM']}")
            assert cul is not None
            if res.cul_line is None or res.cul_line not in cul.read_text(errors="replace"):
                miss.append("the written row is not in the .CUL file")
            else:
                row = read_cul(cul).loc[str(res.cul_id)]
                back = {n: float(row[n]) for n in CUL_ORDER}
                if back != {n: float(res.params[n]) for n in CUL_ORDER}:
                    miss.append(f"read back {back} vs {res.params}")
        print("per start:", res.per_start)
        print(res)
        assert not miss, miss
    if "auto" in results:
        a, t = results["auto"], results["native"]
        assert a.params == t.params and a.loss["written"] == t.loss["written"]
        assert a.holdout is not None and t.holdout is not None
        assert a.holdout["loss_written"] == t.holdout["loss_written"] and a.cul_line == t.cul_line
    assert all(r.context is not None and r.context["nitrogen"] == "ceres" for r in results.values())

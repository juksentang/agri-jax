"""The soil record PS1 the maize free-run day carries against DSSAT-CSM v4.8.6.0's ``SOILPROP``.

On the 65 runs of the free-run acceptance (58 maize treatments of the DSSAT examples and the
nitrogen-off CA-TPA seasons; the default tier a handful, the slow tier all), built by the builder
(:func:`~agrijax.sites.dssat_free_run.free_run_inputs`, ``source="tables"``: the slot's daily series
``forcing["soil_dyn"]`` and the first record :meth:`FreeRunInputs.soil_record`) and run as the day
(the record after each day, as ``soil_dyn.integr`` writes it), against the reference's record at the
INTEGR exit of every day as the instrumented engine dumps it (``$AGRI_JAX_DATA/soil_dyn/record/maize/<run>.npz``,
``integr.SOILPROP%<F>``):

* ``DLAYR``, ``DS``, ``LL``, ``DUL``, ``SAT``, ``SWCN``, ``CN`` and ``SWCON``, copied from the
  tables (``WATBAL`` INTEGR's row of the day, ``wb_integr_in``), bit for bit as ``REAL*4`` on every
  day both have, the season's last day included;
* ``BD`` (no table holds it: the soil file's, the baseline) and the formed ``KG2PPM`` and ``POROS``:
  on the runs whose reference record keeps them constant, ``BD`` bit for bit, ``KG2PPM`` and
  ``POROS`` (formed in float64, rounded to ``REAL*4``) within one unit in the last place, the cells
  off by one counted;
* ``OC``, the named exception: the reference forms it again every day at INTEGR from the litter and
  organic-matter carbon, ``OC = SomLitC * 1e-5 / (BD DLAYR) * 100`` (``SOILDYN.for:1201-1203``), so
  it changes over the season in every run, while the replayed record carries the soil file's ``OC``
  (the baseline; no table of the replay holds the daily ``OC``). Asserted: the reference's ``OC``
  changes in every compared run (the exception holds where it is claimed); not compared;
* the first day: the record the day starts with equals the first RATE-phase row of the tables
  (``WATBAL`` RATE's ``SOILPROP``), bit for bit as ``REAL*4``.

The counts of cells compared and of the exceptions are printed (``-s``) and written to
``<data-dir>/validation/aj_dint/soil_prop_record[_small].json``.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import day_dssat486_free_harness as h
import jax
import numpy as np
import pytest
import test_dssat_native_inputs as ni

from agrijax.core.runtime import run_sites
from agrijax.core.state import get_path
from agrijax.models.day_dssat486 import SLOT, day_dssat486, day_processes
from agrijax.port.data_layout import data_path
from agrijax.port.run_fortran import DSSAT_ENGINE, dscsm_paths
from agrijax.sites.dssat_free_run import FreeRunInputs, free_run_inputs, stack_trees

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs the dumped SOILPROP record ($AGRI_JAX_DATA/soil_dyn/record), the instrumented-engine "
        "tables (WATBAL, SPAM), dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT), the DSSAT example data and the CA-TPA case"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

RECORD = "soil_dyn/record/maize"
#: the fields copied from the tables (layered, then the two scalars)
COPIED = ("DLAYR", "DS", "LL", "DUL", "SAT", "SWCN", "CN", "SWCON")
SCALARS = ("CN", "SWCON")
#: the baseline field and the formed ones (compared where the reference keeps them constant)
BASELINE = ("BD",)
FORMED = ("KG2PPM", "POROS")
#: the named exception: re-formed daily by the reference from SomLitC (SOILDYN.for:1201-1203), the
#: soil file's value in the replayed record; asserted to change in the reference, not compared
REFORMED_DAILY = ("OC",)
#: the formed fields: at most this many REAL*4 units off (formed in float64, rounded once)
FORMED_ULPS = 1
SMALL = [
    ("UFGA8201", 1),
    ("UFGA8201", 3),
    ("IUAF9901", 1),
    ("GHWA0401", 1),
    ("GHWA0401", 5),
    ("CTPA1501", 1),
]


def _bits(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).astype(np.float32).view(np.uint32)


def _ulps(a: Any, b: Any) -> np.ndarray:
    a32 = np.asarray(a, dtype=np.float64).astype(np.float32).view(np.int32).astype(np.int64)
    b32 = np.asarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.abs(a32 - b32)


def _record_outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
    rec = get_path(state, "iface.soil_prop")
    return {f.upper(): getattr(rec, f.lower()) for f in (*COPIED, *BASELINE, *FORMED, *REFORMED_DAILY)}


def _records(runs: list[FreeRunInputs]) -> dict[str, dict[str, np.ndarray]]:
    """PS1 after each day of each run (``[days, layers]``; the scalars ``[days]``), the runs grouped
    by layer count and soil evaporation and padded to one length (the padding is not read)."""
    groups: dict[tuple[int, str], list[FreeRunInputs]] = defaultdict(list)
    for x in runs:
        groups[(x.nl, x.mesev)].append(x)
    out: dict[str, dict[str, np.ndarray]] = {}
    for (_, mesev), xs in groups.items():
        model = day_dssat486(SLOT).compile(
            day_processes(SLOT, mesev=mesev), outputs=_record_outputs, exact_lags=True
        )
        n = max(x.n_days for x in xs)
        ps = [x.params() for x in xs]
        o = run_sites(
            model,
            stack_trees(ps),
            stack_trees([x.forcing(n) for x in xs]),
            stack_trees([x.state(p) for x, p in zip(xs, ps, strict=True)]),
        )
        for b, x in enumerate(xs):
            out[x.key] = {k: np.asarray(v)[b, : x.n_days] for k, v in o.items()}
    return out


def _rate_rows(data_dir: Path, key: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return ni._table(data_dir / h.DSW / key / "wb_rate_in.npz")


def _lay(a: Any, f: str, nl: int) -> np.ndarray:
    a = np.asarray(a)
    if f in SCALARS:
        return a.reshape(a.shape[0], -1)[:, :1] if a.ndim > 1 else a.reshape(-1, 1)
    return a[:, :nl]


def _compare(x: FreeRunInputs, ours: dict[str, np.ndarray], r4: dict[str, np.ndarray], data_dir: Path):
    nl = x.nl
    days = np.asarray(x.days, dtype=np.int64)
    pos4 = {int(d): j for j, d in enumerate(np.asarray(r4["date"]).tolist())}
    common = [t for t, d in enumerate(days.tolist()) if int(d) in pos4]
    assert common, (x.key, "no common day")
    it = np.asarray(common)
    j4 = np.asarray([pos4[int(days[t])] for t in common])
    last_t = int(days.shape[0]) - 1
    rd, ri = _rate_rows(data_dir, x.key)
    row: dict[str, Any] = {
        "run": x.key,
        "days": len(common),
        "last_day_compared": last_t in common,
        "copied": {},
        "baseline": {},
        "reformed_daily": {},
    }
    for f in COPIED:
        mine = _lay(ours[f], f, nl)[it]
        ref = _lay(r4[f"integr.SOILPROP%{f}"], f, nl)[j4]
        diff = _bits(mine) != _bits(ref)
        row["copied"][f] = {"cells": int(diff.size), "differ": int(diff.sum())}
        # every common day, the season's last included: bit for bit
        assert not np.any(diff), (
            x.key,
            f,
            it[np.nonzero(np.any(diff.reshape(diff.shape[0], -1), axis=1))[0]][:5],
        )
    for f in REFORMED_DAILY:
        ref = _lay(r4[f"integr.SOILPROP%{f}"], f, nl)[j4]
        changes = bool(np.any(ref != ref[:1]))
        row["reformed_daily"][f] = {"changes_in_record": changes, "cells": int(ref.size)}
        assert changes, (
            x.key,
            f,
            "named as re-formed daily (SOILDYN.for:1201-1203) but constant in the record",
        )
    for f in (*BASELINE, *FORMED):
        k4 = f"integr.SOILPROP%{f}"
        if k4 not in r4:
            row["baseline"][f] = "not in the record"
            continue
        ref = _lay(r4[k4], f, nl)[j4]
        if np.any(ref != ref[:1]):
            row["baseline"][f] = "changes in the record"
            continue
        mine = _lay(ours[f], f, nl)[it]
        u = _ulps(mine, ref)
        row["baseline"][f] = {
            "cells": int(u.size),
            "one_unit": int(np.sum(u == 1)),
            "max_units": int(u.max()),
        }
        limit = 0 if f in BASELINE else FORMED_ULPS
        assert int(u.max()) <= limit, (x.key, f, int(u.max()))
    # the first day: the record the day starts with is the first RATE-phase row
    rec0 = x.soil_record()
    r0 = {int(d): i for i, d in enumerate(np.asarray(rd).tolist())}[int(days[0])]
    for f in COPIED:
        tab = _lay(ri[f"SP_{f}"], f, nl)[r0]
        mine = np.asarray(getattr(rec0, f.lower())).reshape(-1)[: tab.shape[-1]]
        np.testing.assert_array_equal(_bits(mine), _bits(tab), err_msg=f"{x.key} {f}: the first record")
    row["first_day_cells"] = int(sum(_lay(ri[f"SP_{f}"], f, nl)[r0].size for f in COPIED))
    return row


@pytest.fixture(scope="module", params=["small", pytest.param("all", marks=pytest.mark.slow)])
def compared(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    exe, _ = dscsm_paths(DSSAT_ENGINE)
    if not exe.is_file() or not ni.MAIZE.is_dir():
        pytest.skip(f"dscsm048 / DSSAT example data not found under {DSSAT_ENGINE}")
    for sub in (h.DSW, h.DET, h.A12, h.CATPA_CASE, RECORD):
        if not data_path(data_dir, sub).is_dir():
            pytest.skip(f"{data_path(data_dir, sub)} not found")
    keys = SMALL if request.param == "small" else ni._keys(data_dir)
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    root = Path(os.environ.get("AGRI_JAX_RUN_ROOT") or tmp_path_factory.mktemp("record"))
    outs = h.run_references(keys, root / f"ps_{request.param}", data_dir, jobs)
    runs = []
    for exp, t in keys:
        pth = ni._paths(exp, data_dir)
        kw = {k: v for k, v in pth.items() if k != "filex"}
        runs.append(free_run_inputs(pth["filex"], t, outs[h.key_of(exp, t)], data_dir, source="tables", **kw))
    records = _records(runs)
    rows = []
    for x in runs:
        r4 = dict(np.load(data_path(data_dir, RECORD) / f"{x.key}.npz"))
        rows.append(_compare(x, records[x.key], r4, data_dir))
    report = {
        "runs": len(rows),
        "replayed": sorted(x.key for x in runs if x.soildyn),
        "cells": {f: sum(r["copied"][f]["cells"] for r in rows) for f in COPIED},
        "last_day_compared": sum(bool(r["last_day_compared"]) for r in rows),
        "first_day_cells": sum(r["first_day_cells"] for r in rows),
        "rows": rows,
    }
    name = "soil_prop_record.json" if request.param == "all" else "soil_prop_record_small.json"
    dest = data_dir / "validation" / "aj_dint" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if request.param == "all":
        assert len(rows) == 65
    return report


def test_ps1_is_the_references_soilprop_on_every_day(compared) -> None:
    """Every assertion is in the fixture (run by run); here the comparison is not vacuous."""
    assert compared["replayed"], "no run with a SOILDYN replay among the compared"
    assert all(c > 0 for c in compared["cells"].values())
    # the record changes over the season in the replayed runs: the compared days are not one row
    rows = {r["run"]: r for r in compared["rows"]}
    assert all(rows[k]["days"] > 1 for k in compared["replayed"])


def test_the_baseline_fields_are_compared_where_the_reference_keeps_them(compared) -> None:
    for f in (*BASELINE, *FORMED):
        done = [r for r in compared["rows"] if isinstance(r["baseline"].get(f), dict)]
        assert done, (f, {r["run"]: r["baseline"].get(f) for r in compared["rows"]})


def test_oc_is_the_named_exception_and_changes_in_every_run(compared) -> None:
    """``OC`` is re-formed daily by the reference (``SOILDYN.for:1201-1203``): it changes in every
    compared run, so a comparison against the constant baseline could never hold; the fixture
    asserts the change run by run, here every run was checked."""
    for f in REFORMED_DAILY:
        assert all(r["reformed_daily"][f]["changes_in_record"] for r in compared["rows"]), f
        assert all(f not in r["baseline"] for r in compared["rows"]), f

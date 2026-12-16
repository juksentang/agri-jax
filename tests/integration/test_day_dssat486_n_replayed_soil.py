"""the replayed-soil free run: the first form of the DSSAT-CSM v4.8.6.0 nitrogen day run free against ``dscsm048`` with
nitrogen on: the tipping bucket with the whole nitrogen-on water-side forcing, the soil mineral
nitrogen replayed, the plant nitrogen computed (:mod:`day_dssat486_n_harness`).

Gate, on the seven treatments of the default tier (``sets.json`` ``default_tier``): the season's grain
weight within 2 % of ``HWAM``, the emergence, silking and maturity dates equal, the daily ``NSTD``, the
seasonal ``NUCM`` and the daily ``GNAD`` within one print unit or 1 % (:data:`KNOWN` lists measured
exceptions, none). This is the check of the day's adapters, lags and contract against DSSAT: the crop
alone is checked by the plant-nitrogen replay test (``test_ceres_n_replay_dssat.py``). The slow tier
runs all 43 nitrogen-on treatments and reports them
(``<data-dir>/n/validation/n_day/n_day_replayed_soil_{default,all}.json``, by tier); every run must be
finite and its water ledger close.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import pytest

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the daily water ledger closes to this [mm] (the maize free run's bound, LEDGER_ATOL_MM)
LEDGER_ATOL_MM = 1e-11
#: measured exceptions of the gate, ``{run: {criterion: reason}}`` (none)
KNOWN: dict[str, dict[str, str]] = {}
#: the gated criteria of a row
GATED = ("yield_ok", "dates_ok", "NSTD", "NUCM", "GNAD")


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
    rows = h.evaluate(keys, data_dir, tmp_path_factory.mktemp("n_d1"), jobs)
    h.write_report(rows, data_dir, f"n_day_replayed_soil_{request.param}.json")
    return request.param, rows


def _failures(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in GATED:
        v = row[c]
        ok = v if isinstance(v, bool) else v["ok"]
        if not ok:
            out[c] = v if not isinstance(v, bool) else row.get(c.replace("_ok", ""), row)
    return out


def test_runs_are_finite_and_the_water_ledger_closes(table) -> None:
    _, rows = table
    assert all(r["finite"] for r in rows), [r["run"] for r in rows if not r["finite"]]
    bad = {
        r["run"]: r["ledger_max_abs_residual_mm"]
        for r in rows
        if r["ledger_max_abs_residual_mm"] > LEDGER_ATOL_MM
    }
    assert not bad, bad


def test_default_tier_gate(table) -> None:
    which, rows = table
    if which != "default":
        pytest.skip("the slow tier is reported, not gated")
    bad = {r["run"]: f for r in rows if (f := _failures(r))}
    known = {k: v for k, v in KNOWN.items() if k in {r["run"] for r in rows}}
    assert {k: sorted(v) for k, v in bad.items()} == {k: sorted(v) for k, v in known.items()}, bad


def test_nitrogen_on_set_reported(table) -> None:
    which, rows = table
    if which != "all":
        pytest.skip("the default tier is gated")
    summary = {r["run"]: sorted(_failures(r)) for r in rows}
    print({k: v for k, v in summary.items() if v})
    assert len(rows) == h.N_ON_COUNT

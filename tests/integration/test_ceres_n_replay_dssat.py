"""the plant-nitrogen replay test: the CERES-Maize crop with plant nitrogen, isolated from the soil, against ``dscsm048`` with
nitrogen on, driven by nitrogen-on drivers only (:mod:`ceres_n_crop_harness`: the nitrogen-on SPAM
exit ``EOP`` / ``TRWUP``, the full-precision layer water content, the soil mineral nitrogen after the
soil INTEGR; the printed reference ``PlantGro.OUT``, ``PlantN.OUT``, ``Summary.OUT`` of the
one-treatment nitrogen-on run).

Criteria on every treatment (default tier: the seven of ``sets.json`` ``default_tier``; slow tier: the
43 of the nitrogen-on set): LAI and CWAD within one print unit or 1 % on every day, the grain weight within 0.5 % of
``HWAM``, the emergence, silking and maturity dates equal, and ``NSTD``, ``VN%D``, ``NUPC``, ``GNAD``
within one print unit or 1 % on every day (:data:`KNOWN`: measured exceptions with their reason). The
crop's static-soil deviation is reported per treatment (``<data-dir>/n/validation/n_day/plant_n_replay_*.json``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ceres_n_crop_harness as ch
import day_dssat486_n_harness as h
import jax
import pytest

pytestmark = [
    pytest.mark.allow_skip(
        reason="needs dscsm048 v4.8.6.0 (AGRI_JAX_DSSAT) and the nitrogen-on tables of $AGRI_JAX_DATA/n"
    ),
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the reference comparison runs in float64"),
]

#: the gated criteria of a row
GATED = ("yield_ok", "dates_ok", "LAID", "CWAD", "NSTD", "VN%D", "NUPC", "GNAD")
#: measured exceptions, ``{run: {criterion: reason}}`` (none: the criteria hold on all 43)
KNOWN: dict[str, dict[str, str]] = {}


@pytest.fixture(scope="module", params=["default", pytest.param("all", marks=pytest.mark.slow)])
def table(request: pytest.FixtureRequest, data_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.DEFAULT_SET if request.param == "default" else h.N_SET)
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = ch.evaluate(keys, data_dir, tmp_path_factory.mktemp("plant_n"), jobs)
    h.write_report(rows, data_dir, f"plant_n_replay_{request.param}.json")
    return rows


def _failures(row: dict[str, Any]) -> list[str]:
    return [c for c in GATED if not (row[c] if isinstance(row[c], bool) else row[c]["ok"])]


def test_crop_with_plant_nitrogen_meets_the_criteria(table) -> None:
    bad = {r["run"]: _failures(r) for r in table if _failures(r)}
    known = {k: sorted(v) for k, v in KNOWN.items() if k in {r["run"] for r in table}}
    assert {k: sorted(v) for k, v in bad.items()} == known, {
        r["run"]: {c: r[c] for c in _failures(r)} for r in table if _failures(r)
    }


def test_static_soil_deviation_is_reported(table) -> None:
    assert all(r["static_soil_deviation"] >= 0.0 for r in table)
    print({r["run"]: round(r["static_soil_deviation"], 6) for r in table})

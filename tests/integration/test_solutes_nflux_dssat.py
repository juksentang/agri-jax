"""``NFLUX`` (``agrijax.processes.solutes.nflux``) against DSSAT-CSM v4.8.6.0, both calls.

Every dumped ``NFLUX`` call of the dumped treatments (``cases/NFLUX/<EXP>_t<NN>.npz``): the urea call while
urea is present (``NSOURCE = 1``, ``S/Inorganic_N/SOILNI.for:856-862``) and the nitrate call of every
day (``NSOURCE = 2``, ``:864-868``), fed the dumped entry (``NORIG``, ``DLTN``, ``SW``, ``DRN``,
``UPFLOW``, ``BD``, ``DLAYR``, ``DUL``, ``ADCOEF``) give the dumped exit ``DLTN``, ``NDOWN``, ``NUP`` and
the leached ``NDOWN(NLAYR)`` (``TLEACHD`` and ``CLEACH`` grow by it) to REAL*4 (eager float32, as
``test_solutes_rate_dssat.py``). No dumped treatment has a tile drain (``TDLNO``), asserted.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from solutes_season_harness import DUMPED, call_dump

from agrijax.processes.solutes.nflux import nflux

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

F32_REL = 2e-6
F32 = np.float32


def _ok(got: Any, want: Any, scale: float) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= F32_REL * np.abs(w) + float(np.spacing(F32(max(scale, 1e-30))))


def test_nflux_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n = {1: 0, 2: 0}
    for key in DUMPED:
        c = call_dump(data_dir, "NFLUX", key)
        if c is None:
            continue
        for j in range(c.date.size):
            nl = int(c["in.NLAYR"][j])
            assert int(c["in.TDLNO"][j]) <= 0 or int(c["in.TDLNO"][j]) > nl, f"{key}: a tile drain"
            a = lambda k: jnp.asarray(np.asarray(c[f"in.{k}"][j], F32)[:nl])  # noqa: B023, E731
            src = int(c["in.NSOURCE"][j])
            out = nflux(
                a("NORIG"), a("DLTN"), urea=src == 1, adcoef=a("ADCOEF"), bd=a("BD"), dlayr=a("DLAYR"),
                drn=a("DRN"), dul=a("DUL"), upflow=a("UPFLOW"), sw=a("SW"), active=jnp.ones(nl, bool),
            )  # fmt: skip
            n[src] += 1
            scale = float(np.max(np.abs(np.asarray(c["in.NORIG"][j])[:nl])))
            for field, name in (("dltn", "DLTN"), ("ndown", "NDOWN"), ("nup", "NUP")):
                w = np.asarray(c[f"out.{name}"][j])[:nl]
                if not _ok(getattr(out, field), w, max(scale, float(np.max(np.abs(w))))).all():
                    bad.append(f"{key} {int(c.date[j])} NSOURCE {src} {name}")
            leach = float(c["out.TLEACHD"][j]) - float(c["in.TLEACHD"][j])
            if not _ok(out.leach, leach, scale).all():
                bad.append(f"{key} {int(c.date[j])} NSOURCE {src} leaching {float(out.leach)} vs {leach}")
    if not n[2]:
        pytest.skip("no NFLUX dumps")
    print(f"NFLUX: {n[1]} urea calls, {n[2]} nitrate calls")
    assert n[1] > 0, "no urea call on the dumps"
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])

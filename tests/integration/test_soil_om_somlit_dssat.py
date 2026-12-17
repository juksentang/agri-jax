"""The organic matter the replayed soil properties are formed from: the computed ``SomLit`` /
``SomLitC`` of ``soil_om`` equal what ``SOILDYN`` reads (DSSAT-CSM v4.8.6.0).

``SOILDYN`` RATE forms the organic-matter change ``dSOM`` of its soil-property update from
``SomLit`` (S/SoilUtilities/SOILDYN.for:1026-1052) and keeps ``SomLitC``; the nitrogen side replays
the resulting ``BD``, ``DLAYR``, ``DUL``, ``LL``, ``SAT``, ``KG2PPM`` (the ``soil_props_on`` table, as
decided). This test makes the replay consistent with the computed organic matter: on the dumped
treatments ``soil_om`` runs the season chained (``soilorg_init``, then ``soilorg_rate`` and
``soilorg_integr`` every day on its own pools, the ports and the soil of each dumped call), and
the ``SomLit`` / ``SomLitC`` of its last ``SoilOrg`` integration before each ``SOILDYN`` RATE call
equal that call's entry ``SOMLIT`` / ``SOMLITC`` (``cases/SOILDYN/<key>.npz``) to REAL*4 (relative
:data:`CHAIN_REL`, the rounding of a season of REAL*4 integration steps, and two ulp of the scale).

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from soil_om_harness import DUMPED, call_dump, chained_season

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

F32 = np.float32
RATE = 3
#: relative tolerance of a season chain of REAL*4 steps (each step one rounding of the reference's)
CHAIN_REL = 1e-5


def _ok(got: Any, want: Any, scale: float) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= CHAIN_REL * np.abs(w) + 2.0 * float(np.spacing(F32(max(scale, 1e-30))))


def test_somlit_equals_soildyn_rate_entry(data_dir: Path) -> None:
    keys = [k for k in DUMPED if call_dump(data_dir, "SOILDYN", k) is not None]
    if not keys:
        pytest.skip(f"no SOILDYN dumps under {data_dir}")
    bad: list[str] = []
    n = 0
    worst = 0.0
    for key in keys:
        sd = call_dump(data_dir, "SOILDYN", key)
        chain = chained_season(data_dir, key)
        assert sd is not None and chain is not None, key
        dates, somlit, somlitc, nlayr = chain
        for j in sd.calls(RATE):
            j = int(j)
            d = int(sd.date[j])
            # the last integration before day d's SOILDYN RATE: the SEASINIT pass (keyed 10 d - 5) or the
            # INTEGR call of day d - 1 (keyed 10 (d - 1) + 5)
            i = int(np.searchsorted(dates, 10 * d, side="left")) - 1
            if i < 0:
                continue
            nl = int(nlayr)
            for name, got, want in (
                ("SOMLIT", somlit[i, :nl], sd["in.SOMLIT"][j, :nl]),
                ("SOMLITC", somlitc[i, : nl + 1], sd["in.SOMLITC"][j, : nl + 1]),
            ):
                w = np.asarray(want)
                ok = _ok(got, w, float(np.max(np.abs(w))))
                worst = max(
                    worst,
                    float(np.max(np.abs(np.asarray(got, np.float64) - w) / np.maximum(np.abs(w), 1e-30))),
                )
                n += int(ok.size)
                if not ok.all():
                    bad.append(f"{key} {d} {name}: max diff {float(np.max(np.abs(np.asarray(got) - w))):.3e}")
    print(
        f"SomLit/SomLitC against the SOILDYN RATE entry: {n} values, largest relative difference {worst:.2e}"
    )
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])

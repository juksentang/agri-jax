"""``SoilNi`` INTEGR (``agrijax.processes.solutes.integrate``) against DSSAT-CSM v4.8.6.0.

Every dumped ``SoilNi`` INTEGR call of the dumped treatments, the oxidation layer's days (``UNINCO``)
included: fed the entry pools, the day's rates ``DLTSNO3``, ``DLTSNH4``, ``DLTUREA``, today's
``MNR``/``IMM``, the day's nitrification, N2O and NO, the phase-``soil_integr`` ``KG2PPM`` (``SOILPROP``
at the INTEGR entry, after today's ``SOILDYN`` INTEGR) and the entry ``OXLAYR``, the entry
``solutes.integr`` gives the exit ``SNO3``, ``SNH4``, ``UREA``, ``NO3``, ``NH4`` (P19, PN7), the season
totals ``CMINERN``, ``CIMMOBN``, ``CNITRIFY``, ``CN2ONITRIF``, ``CNOFLUX`` and the integrated
``OXLAYR % OXU``, ``OXH4``, ``OXN3`` (``DLTOX*`` set to 0) to REAL*4 (eager float32). The INTEGR entry's
rates equal the exit rates of the same day's RATE call (nothing between them changes them).

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from solutes_season_harness import DUMPED, INTEGR, RATE, call_dump, integr_inputs

from agrijax.processes.solutes.integrate import soilni_integr

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

F32_REL = 2e-6
F32 = np.float32
INTEGR_VARS = {"sno3": "SNO3", "snh4": "SNH4", "urea": "UREA", "cminern": "CMINERN", "cimmobn": "CIMMOBN",
               "cnitrify": "CNITRIFY", "cn2onitrif": "CN2ONITRIF", "cnoflux": "CNOFLUX", "oxu": "OXLAYR%OXU",
               "oxh4": "OXLAYR%OXH4", "oxn3": "OXLAYR%OXN3", "dltoxu": "OXLAYR%DLTOXU",
               "dltoxh4": "OXLAYR%DLTOXH4", "dltoxn3": "OXLAYR%DLTOXN3"}  # fmt: skip


def _ok(got: Any, want: Any, scale: float) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= F32_REL * np.abs(w) + float(np.spacing(F32(max(scale, 1e-30))))


def test_soilni_integr_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n, uninco = 0, 0
    for key in DUMPED:
        s = call_dump(data_dir, "SOILNI", key)
        if s is None:
            continue
        ox = call_dump(data_dir, "OXLAYER", key)
        for j in s.calls(INTEGR):
            j = int(j)
            uninco += bool(s["in.FERTDATA%UNINCO"][j])
            nl = int(s["in.SOILPROP%NLAYR"][j])
            jr = s.at(int(s.date[j]), RATE)
            if jr is not None:
                for v in ("DLTSNO3", "DLTSNH4", "DLTUREA"):
                    if not np.array_equal(np.asarray(s[f"in.{v}"][j]), np.asarray(s[f"out.{v}"][jr])):
                        bad.append(f"{key} {int(s.date[j])}: INTEGR entry {v} != RATE exit")
            out = soilni_integr.fn(*integr_inputs(s, j, ox))
            n += 1
            for field, name in INTEGR_VARS.items():
                w = np.asarray(s[f"out.{name}"][j])
                g = np.asarray(getattr(out, field))
                if w.ndim:
                    w, g = w[:nl], g[:nl]
                scale = float(np.max(np.abs(w))) if w.size else 0.0
                if not _ok(g, w, scale).all():
                    bad.append(f"{key} {int(s.date[j])} {name}: max diff {float(np.max(np.abs(g - w))):.3e}")
            for got, name in ((out.soil_n_conc.no3_ppm, "NO3"), (out.soil_n_conc.nh4_ppm, "NH4"),
                              (out.soil_n.no3, "SNO3"), (out.soil_n.nh4, "SNH4")):  # fmt: skip
                w = np.asarray(s[f"out.{name}"][j])[:nl]
                if not _ok(np.asarray(got)[:nl], w, float(np.max(np.abs(w)))).all():
                    bad.append(f"{key} {int(s.date[j])} {name} (record)")
    if not n:
        pytest.skip("no SoilNi dumps")
    print(f"SoilNi INTEGR: {n} calls, {uninco} of them oxidation-layer days")
    assert uninco > 100, uninco
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])

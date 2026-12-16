"""``SoilNi_init`` and ``SoilNi`` SEASINIT (``agrijax.processes.solutes.init``) against DSSAT-CSM
v4.8.6.0.

* every dumped ``SoilNi_init`` call of the dumped treatments: fed the exit concentrations (the reference
  reads them from the FileX inside the call; the floor ``max(., 1e-6)`` is idempotent) and the entry
  ``KG2PPM``, ``ST``, the port gives the exit ``SNO3``, ``SNH4``, ``UREA``, ``TFNITY`` to REAL*4;
* the ``SoilNi`` SEASINIT call: ``solutes_initial`` on the entry ``DLAYR`` and ``BD`` (it forms
  ``KG2PPM = 10 / (BD DLAYR)`` and reads ``ST`` as the constant 0) gives the entry ``KG2PPM`` bit for bit,
  the entry ``ST`` is 0, and it gives the exit ``SNO3``, ``SNH4``, ``UREA``, ``NO3``, ``NH4``, ``TFNITY``
  and ``SWEF``, and the oxidation layer's SEASINIT
  (``FLOOD_CHEM`` then ``OXLAYER``, ``SOILNI.for:294-307``) the exits of the day's ``OXLAYER`` call:
  ``OXLT``, ``OXFAC``, ``ALGACT``, ``OXPH``, ``TOTAML``, ``OXNI``, ``BD1``, the ``OXLAYR`` record
  (``ALGACT`` of ``FLOOD_CHEM``, ``OXU``, ``OXH4``, ``OXN3``, ``OXLT``, ``DailyCalc``) and the entry
  ``OC(1)``;
* ``SWEF`` and ``TFNITY``, carried: the SEASINIT ``SWEF`` equals the entry ``SWEF`` of every later
  ``SoilNi`` call (the daily ``DLAYR(1)`` moves with the soil organic matter and is not used), and the
  SEASINIT ``TFNITY`` the entry ``TFNITY`` of the first RATE call.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from solutes_season_harness import DUMPED, RATE, SEASINIT, call_dump

from agrijax.iface.nitrogen import SoilNInitial
from agrijax.processes.solutes.init import SEASINIT_ST, soilni_init_layers, solutes_initial
from agrijax.processes.solutes.oxlayer import oxfac
from agrijax.processes.solutes.state import SolutesParams

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

F32_REL = 2e-6
F32 = np.float32


def _ok(got: Any, want: Any) -> bool:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    scale = float(np.max(np.abs(w))) if w.size else 0.0
    return bool(np.all(np.abs(g - w) <= F32_REL * np.abs(w) + float(np.spacing(F32(max(scale, 1e-30))))))


def test_soilni_init_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    for key in DUMPED:
        c = call_dump(data_dir, "SOILNI_INIT", key)
        if c is None:
            continue
        for j in range(c.date.size):
            nl = int(c["in.SOILPROP%NLAYR"][j])
            a = lambda k: jnp.asarray(np.asarray(c[k][j], F32)[:nl])  # noqa: B023, E731
            got = soilni_init_layers(
                a("out.NO3"), a("out.NH4"), a("in.SOILPROP%KG2PPM"), a("in.ST"), jnp.ones(nl, bool)
            )
            n += 1
            for field, name in (("sno3", "SNO3"), ("snh4", "SNH4"), ("urea", "UREA"), ("tfnity", "TFNITY"),
                                ("no3", "NO3"), ("nh4", "NH4")):  # fmt: skip
                if not _ok(getattr(got, field), np.asarray(c[f"out.{name}"][j])[:nl]):
                    bad.append(f"{key} {name}")
    if not n:
        pytest.skip("no SoilNi_init dumps")
    assert not bad, "\n".join(bad)


def test_seasinit_and_carried_constants(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    for key in DUMPED:
        s = call_dump(data_dir, "SOILNI", key)
        i = call_dump(data_dir, "SOILNI_INIT", key)
        if s is None or i is None:
            continue
        (j0,) = s.calls(SEASINIT)[:1]
        j0 = int(j0)
        nl = int(s["in.SOILPROP%NLAYR"][j0])
        n_layer = s["in.SNO3"].shape[-1]
        act = np.arange(n_layer) < nl
        sp = lambda k: np.where(act, np.asarray(s[f"in.SOILPROP%{k}"][j0], F32), F32(0))  # noqa: B023, E731
        no3 = np.asarray(i["out.NO3"][0], F32)
        nh4 = np.asarray(i["out.NH4"][0], F32)
        params = SolutesParams(
            initial=SoilNInitial(
                no3_init=jnp.asarray(no3), nh4_init=jnp.asarray(nh4), ph=jnp.asarray(sp("PH")),
                cec=jnp.asarray(sp("CEC")), adcoef=jnp.asarray(sp("ADCOEF")), oc=jnp.asarray(sp("OC")),
            )
        )  # fmt: skip
        state = solutes_initial(params, sp("DLAYR"), bd=sp("BD"), dtype=jnp.float32)
        n += 1
        if not np.array_equal(np.asarray(state.kg2ppm), sp("KG2PPM")):
            bad.append(f"{key} SEASINIT KG2PPM: {np.asarray(state.kg2ppm)[:nl]} vs {sp('KG2PPM')[:nl]}")
        if not np.all(np.asarray(s["in.ST"][j0], F32)[:nl] == F32(SEASINIT_ST)):
            bad.append(f"{key} SEASINIT ST: {np.asarray(s['in.ST'][j0])[:nl]} vs the constant {SEASINIT_ST}")
        for got, name in ((state.sno3, "SNO3"), (state.snh4, "SNH4"), (state.urea, "UREA"),
                          (state.tfnity, "TFNITY"), (state.soil_n_conc.no3_ppm, "NO3"),
                          (state.soil_n_conc.nh4_ppm, "NH4")):  # fmt: skip
            if not _ok(np.asarray(got)[:nl], np.asarray(s[f"out.{name}"][j0])[:nl]):
                bad.append(f"{key} SEASINIT {name}")
        # the oxidation layer (FLOOD_CHEM and OXLAYER SEASINIT): the exits of the day's OXLAYER call
        ox = call_dump(data_dir, "OXLAYER", key)
        if ox is not None:
            (k0,) = ox.calls(SEASINIT)[:1]
            k0 = int(k0)
            fac = float(oxfac(state.bd1, state.oxlt))
            pairs = (
                ("OXLT", state.oxlt), ("OXFAC", fac), ("ALGACT", state.algact), ("OXPH", state.oxph),
                ("TOTAML", state.totaml), ("OXNI", state.oxni), ("BD1", state.bd1),
                ("OXLAYR%ALGACT", state.oxlayr_algact), ("OXLAYR%OXU", state.oxu), ("OXLAYR%OXH4", state.oxh4),
                ("OXLAYR%OXN3", state.oxn3), ("OXLAYR%OXLT", state.oxlt),
            )  # fmt: skip
            for name, got in pairs:
                if not _ok(np.asarray(got), np.asarray(ox[f"out.{name}"][k0])):
                    bad.append(
                        f"{key} OXLAYER SEASINIT {name}: {float(got)} vs {float(ox[f'out.{name}'][k0])}"
                    )
            if float(state.oc1) != float(ox["in.SOILPROP%OC"][k0][0]):
                bad.append(f"{key}: OC(1) at the OXLAYER SEASINIT entry")
            if bool(state.daily_calc) != bool(ox["out.OXLAYR%DAILYCALC"][k0]):
                bad.append(f"{key}: OXLAYR % DailyCalc at SEASINIT")
        if float(state.swef) != float(s["out.SWEF"][j0]):
            bad.append(f"{key} SWEF {float(state.swef)} vs {float(s['out.SWEF'][j0])}")
        later = np.asarray(s["in.SWEF"])[j0 + 1 :]  # every call after the SEASINIT one
        if not np.all(later == F32(state.swef)):
            bad.append(f"{key}: SWEF not carried unchanged")
        j1 = int(s.calls(RATE)[0])
        if not np.array_equal(np.asarray(state.tfnity)[:nl], np.asarray(s["in.TFNITY"][j1])[:nl]):
            bad.append(f"{key}: TFNITY at the first RATE entry")
    if not n:
        pytest.skip("no SoilNi dumps")
    assert not bad, "\n".join(bad)

"""The oxidation layer ``OXLAYER`` (``agrijax.processes.solutes.oxlayer``), without flood water.

* ``UNINCO`` false (``S/Inorganic_N/OXLAYER.for:170``): the RATE call leaves the carried state
  (the read-before-write ``SAVE`` names, the ``OxLayerType`` record and ``BD1``) and the outputs
  ``DLTSNO3``/``DLTSNH4``/``DLTUREA``, ``TOTAML`` unchanged, atol = rtol = 0, on 200 random states;
* the INTEGR call (``:437-465``) reads nothing of the day: ``solutes.integr``'s oxidation layer
  (``OXU``, ``OXH4``, ``OXN3``, ``DLTOX*``) is unchanged, atol = rtol = 0, when the forcing's ``ES``,
  ``SRAD``, ``TMAX``, ``TMIN`` or the ports' ``SW`` (P7), ``ST`` (PC3), ``XHLAI`` (P6 ``lai``),
  ``MSALB`` (PD2) change one at a time, on 200 random states, and none of the ports is a declared
  read of ``solutes.integr``;
* the masked 12-step scan equals a plain-Python transcription of ``OXLAYER.for:150-447`` (with
  ``EQUIL2``, ``tests/unit/test_solutes_equil2.py``) on 200 random states in each ``DailyCalc``
  mode (hour 6 alone, and hours 1-12), to 1e-12 in float64: the rates, the carried state and every
  saved local the call writes, from an entry frame of random saved locals (those not read before
  they are written); the SEASINIT branch (``:119-142``, with ``FLOOD_CHEM``'s
  ``Flood_Chem.for:123-131``) likewise;
* finite gradients of the day's ammonia loss and top-layer rates across the mode switch
  (``ALGACT`` = 0.2, ``OXLAYER.for:220``) in both gradient modes, the jump carried in the ``ste`` mode
  by the registered :class:`~agrijax.core.process.GradientConvention` of ``solutes.rate``;
* the carried set: :data:`~agrijax.processes.solutes.state.OXLAYER_CARRIED` is (i) the
  read-before-write ``SAVE`` names of ``OXLAYER`` in the reference's index (a fixture of it below)
  and (ii) the 12 fields of ``OxLayerType`` (the fixture of
  ``tests/integration/test_solutes_coefficients_source.py``, checked there against the tree), with
  ``BD1`` of ``SoilNi``; every ``field:`` entry is a field of the state and of
  :class:`~agrijax.processes.solutes.oxlayer.OxCarry`, in both precisions.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.unit.test_solutes_equil2 import EQUIL2_SAVED, equil2_t

from agrijax.core.grad import gradient_mode
from agrijax.core.process import registry
from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo
from agrijax.processes.solutes import model as _model  # noqa: F401  (registers solutes.rate)
from agrijax.processes.solutes.init import solutes_initial
from agrijax.processes.solutes.integrate import INTEGR_FORCING, INTEGR_READS, soilni_integr
from agrijax.processes.solutes.oxlayer import (
    OXLAYER_LOOP_LOCALS,
    OXLAYER_RATE_LOCALS,
    OxCarry,
    oxlayer_integr,
    oxlayer_rate,
    oxlayer_seasinit,
)
from agrijax.processes.solutes.state import (
    OXLAYER_CARRIED,
    SOILNI_CARRIED,
    SolutesForcing,
    SolutesParams,
    SolutesState,
)

pytestmark = pytest.mark.allow_skip(
    reason="the float64 cases need jax_enable_x64 (skipped in the float32 tier)"
)

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 needs x64")

#: the read-before-write SAVE names of OXLAYER in the reference's index (port_index/soil_n.json,
#: ``saved_vars`` with ``read_before_assigned``; 92 SAVE names, OXLAYER.for:24)
INDEX_READ_BEFORE_WRITE = ("ALGACT", "AMLOS1", "FPI", "HES", "OXH3C", "OXNI", "OXPH", "OXPH1", "STI")
#: the fields of OxLayerType (Utilities/ModuleDefs.for:268-275)
OXLAYER_TYPE_FIELDS = (
    "IBP", "OXU", "OXH4", "OXN3", "OXLT", "OXMIN4", "OXMIN3", "DLTOXU", "DLTOXH4", "DLTOXN3", "ALGACT",
    "DAILYCALC",
)  # fmt: skip
#: the OxCarry field of each OxLayerType field
OXLAYR_FIELD = {
    "IBP": "ibp", "OXU": "oxu", "OXH4": "oxh4", "OXN3": "oxn3", "OXLT": "oxlt", "OXMIN4": "oxmin4",
    "OXMIN3": "oxmin3", "DLTOXU": "dltoxu", "DLTOXH4": "dltoxh4", "DLTOXN3": "dltoxn3",
    "ALGACT": "oxlayr_algact", "DAILYCALC": "daily_calc",
}  # fmt: skip
#: the forcing of the RATE call
DAY_ARGS = (
    "urea1", "sno31", "snh41", "dlturea1", "dltsno31", "dltsnh41", "add_oxu", "add_oxh4", "add_oxn3", "sw1",
    "sat1", "dul1", "ll1", "dlayr1", "ph1", "oc1", "surcec", "st1", "es", "srad", "tmax", "tmin", "xhlai",
    "msalb",
)  # fmt: skip
#: the read-before-write saved locals that every call writes first (an entry frame of random values
#: must not matter for them)
FRAME_LOCALS = ("HES", "OXH3C", "OXPH1", "STI", "AMLOS1")


# ---------------------------------------------------------------------------------- transcription
def oxlayer_t(f: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
    """Transcription of OXLAYER RATE (OXLAYER.for:150-431) and INTEGR (:437-450) with ``FLOOD = 0``
    from the SAVE frame ``f`` and the arguments ``a``; returns the saved locals after RATE plus
    ``DLTUREA1``, ``DLTSNO31``, ``DLTSNH41``, ``ALI`` and ``INTEGR_*``."""
    v = dict(f)
    v.update(OXLT=a["oxlt"], OXU=a["oxu"], OXH4=a["oxh4"], OXN3=a["oxn3"], DLTOXU=a["dltoxu"],
             DLTOXH4=a["dltoxh4"], DLTOXN3=a["dltoxn3"], OXMIN3=a["oxmin3"], OXMIN4=a["oxmin4"], IBP=a["ibp"],
             DAILYCALC=a["daily_calc"])  # fmt: skip
    bd1, sw1, sat1, dul1, ll1, dlayr1, ph1 = (
        a[k] for k in ("bd1", "sw1", "sat1", "dul1", "ll1", "dlayr1", "ph1")
    )
    out = dict(DLTUREA1=a["dlturea1"], DLTSNO31=a["dltsno31"], DLTSNH41=a["dltsnh41"], ALI=a["ali"])
    v["OXFAC"] = 1.0 / (bd1 * v["OXLT"] * 1.0e-01)
    v["TMPUREA"] = a["urea1"] + a["dlturea1"]
    v["TMPNO3"] = a["sno31"] + a["dltsno31"]
    v["TMPNH4"] = a["snh41"] + a["dltsnh41"]
    v["TMPOXU"] = v["OXU"] + v["DLTOXU"] + a["add_oxu"]
    v["TMPOXN3"] = v["OXN3"] + v["DLTOXN3"] + a["add_oxn3"]
    v["TMPOXH4"] = v["OXH4"] + v["DLTOXH4"] + a["add_oxh4"]
    v["OXH4C"] = v["TMPOXH4"] * v["OXFAC"]
    v["OXN3C"] = v["TMPOXN3"] * v["OXFAC"]
    if a["uninco"]:
        v["DAILYCALC"] = not a["yrdoy"] < a["lfd10"]
        v["TMPOXU"] = min(v["TMPOXU"], v["TMPUREA"])
        v["TMPOXH4"] = min(v["TMPOXH4"], v["TMPNH4"])
        v["TMPOXN3"] = min(v["TMPOXN3"], v["TMPNO3"])
        v["SURAD"] = a["srad"] * (1.0 - a["msalb"]) * math.exp(-0.85 * a["xhlai"])
        v["OXALI"] = 1.0 - math.exp(-v["SURAD"] / 10.0)
        out["ALI"] = 1.0 - math.exp(-v["SURAD"] / 10.0) if sw1 == sat1 else 1.0
        st1 = a["st1"]
        if st1 < 30.0:
            v["STI"] = (st1 - 15.0) * 0.1
        elif st1 >= 30.0:
            v["STI"] = 1.0 - (st1 - 30.0) * 0.05
        v["STI"] = min(v["STI"], 1.0)
        v["SWI"] = 1.0
        if sw1 < dul1:
            v["SWI"] = (sat1 - dul1) / (sat1 - sw1)
        v["ELAG"] = min(v["OXNI"], v["FPI"], out["ALI"], v["STI"], v["SWI"])
        v["ALGACT"] = v["ELAG"] * (4.0 - v["ALGACT"]) * v["ALGACT"]
        if a["xhlai"] > 1.5:
            v["ALGACT"] = min(v["ALGACT"], out["ALI"])
        v["ALGACT"] = max(min(v["ALGACT"], 1.0), 0.05)
        v["AMPES"] = 0.38 * a["es"]
        v["AMLOSS"] = 0.0
        v["OXRNTRF"] = 0.0
        if v["ALGACT"] >= 0.2 or a["yrdoy"] < a["lfd10"]:
            v["DAILYCALC"] = False
        v["IHDAY"], v["IST"], v["IHR"] = (1, 6, 6) if v["DAILYCALC"] else (12, 1, 12)
        v["AK"] = min(max(0.25 + 0.075 * a["oc1"], 0.25), 1.0)
        for i in range(v["IST"], v["IHR"] + 1):
            v["K"] = 7 - i
            if i > 6:
                v["K"] = i - 6
            k = v["K"]
            v["HTMFAC"] = 0.931 + 0.114 * k - 0.0703 * k**2 + 0.0053 * k**3
            v["STEMP"] = a["tmin"] + v["HTMFAC"] * (a["tmax"] + 2.0 - a["tmin"])
            if i <= 6 or i > 9:
                v["HES"] = v["AMPES"] * math.sin(3.141593 * float(i) / 12.0) + 0.08
            v["HES"] = max(a["es"] / 24.0, abs(v["HES"]))
            if i == 6:
                v["OXNI"] = (v["OXH4C"] + v["OXN3C"]) / 10.0 + 0.10
            v["OXNI"] = min(v["OXNI"], 1.0)
            v["PHSHIFT"] = 0.75 + 2.0 * v["ALGACT"]
            ft = a["fertype"]
            if (0 <= ft <= 3 or ft == 8 or 11 <= ft <= 50) and v["OXH4C"] <= v["OXN3C"]:
                v["PHSHIFT"] = 0.6
            v["TEMPFU"] = max(min(0.04 * v["STEMP"] - 0.2, 1.0), 0.0)
            v["XL"] = dul1 - ll1 * 0.5
            v["XL2"] = sw1 - ll1 * 0.5
            v["MF"] = max(v["XL2"] / v["XL"], 0.0)
            v["SWF"] = v["MF"] + 0.20
            if sw1 >= dul1:
                v["SWF"] = 1.0
            v["SWF"] = max(min(v["SWF"], 1.0), 0.0)
            v["UALGCT"] = 0.25 * v["ALGACT"]
            v["OXUHYDR"] = max(v["AK"], v["UALGCT"]) * min(v["SWF"], v["TEMPFU"]) * v["TMPOXU"]
            v["OXUHYDR"] = min(v["TMPUREA"], v["OXUHYDR"])
            v["TMPOXU"] -= v["OXUHYDR"]
            v["TMPOXH4"] += v["OXUHYDR"]
            v["TMPUREA"] -= v["OXUHYDR"]
            v["TMPNH4"] += v["OXUHYDR"]
            if i <= 6:
                v["OXPH1"] = ph1 + v["PHSHIFT"] * math.sin(3.1412 * float(i) / 12.0)
            if v["MF"] > 1.5 and v["OXPH1"] < 7.2:
                v["OXPH1"] = 7.2
            if v["OXUHYDR"] > 0.001:
                v["OXUHYDC"] = v["OXUHYDR"] * v["OXFAC"]
                v["OXUHYDM"] = v["OXUHYDC"] * 0.001 / 14.0
                v["PHOXUHY"] = min(10.0, -math.log10(v["OXUHYDM"]))
                v["OXPH"] = v["OXPH1"] + v["OXALI"] * (10.0 - v["PHOXUHY"]) / 10.0
            v["OXPH"] = max(min(v["OXPH"], 9.0), ph1)
            v["TK"] = v["STEMP"] + 273.15
            v["OXH4C"] = v["TMPOXH4"] * v["OXFAC"]
            v["OXMINC"] = v["OXMIN4"] * v["OXFAC"]
            if i <= 6 or v["OXH3C"] >= v["OXH4C"]:
                v["OXH3C"] = v["OXH4C"] / (1.0 + 10.0 ** (0.09018 + 2729.92 / v["TK"] - v["OXPH"]))
            if v["OXH3C"] <= 0.00001 and v["OXH3C"] > 0.0:
                v["OXH3C"] = 0.0
            v["OXH3"] = v["OXH3C"] / v["OXFAC"]
            if v["OXH3"] > (v["TMPOXH4"] - v["OXMIN4"]):
                v["OXH3"] = v["TMPOXH4"] - v["OXMIN4"]
                v["OXH3C"] = v["OXH3"] * v["OXFAC"]
            v["WIND"] = 7.15 * v["HES"]
            v["ALOGHK"] = 158.559 - 8621.06 / v["TK"] - 25.6767 * math.log(v["TK"]) + 0.035388 * v["TK"]
            v["HK"] = math.exp(v["ALOGHK"])
            v["OXH3M"] = v["OXH3C"] * 0.001 / 14.0
            v["OXH3P"] = 10.0 * v["OXH3M"] / v["HK"]
            if v["OXH3P"] > 0.0:
                v["AMLOS1"] = 0.0012 * v["OXH3P"] + 0.0014 * v["WIND"] + 0.00086 * v["OXH3P"] ** 2 * v["WIND"]
            if v["OXH3P"] <= 0.0:
                v["AMLOS1"] = 0.0
            v["GLOS1"] = v["AMLOS1"]
            v["AMLOS1"] = min(v["AMLOS1"], v["TMPOXH4"] - v["OXMIN4"])
            v["AMLOSS"] += v["AMLOS1"]
            v["TOTAML"] += v["AMLOS1"]
            v["TMPOXH4"] -= v["AMLOS1"]
            v["OXH4C"] = v["TMPOXH4"] * v["OXFAC"]
            v["TMPNH4"] -= v["AMLOS1"]
            v["OXN"] = v["TMPOXH4"] + v["TMPOXU"] + v["TMPOXN3"]
            v["OXNC"] = v["OXN"] * v["OXFAC"]
            v["TFACTOR"] = math.exp(-6572 / v["TK"] + 21.4)
            v["WFP"] = sw1 / sat1
            if sw1 > dul1:
                v["WF2"] = -2.5 * v["WFP"] + 2.55
            elif v["WFP"] > 0.4:
                v["WF2"] = 1.0
            else:
                v["WF2"] = 3.15 * v["WFP"] - 0.1
            v["WF2"] = min(1.0, max(v["WF2"], 0.0))
            v["PHFACT"] = max(min(0.3 * v["OXPH"] - 1.8, 1.0), 0.0)
            v["RNTRFI"] = min(v["TFACTOR"] * v["WF2"] * v["PHFACT"] / 13.0, 0.90)
            v["HOXRNT"] = v["RNTRFI"] * v["TMPOXH4"] * v["OXLT"] / dlayr1
            if v["OXMIN4"] > v["TMPOXH4"]:
                v["TMPOXH4"] = v["OXMIN4"]
            if v["TMPOXH4"] - v["HOXRNT"] <= v["OXMIN4"]:
                v["HOXRNT"] = v["TMPOXH4"] - v["OXMIN4"]
            if v["HOXRNT"] > -0.00001 and v["HOXRNT"] < 0.00001:
                v["HOXRNT"] = 0.0
            v["HOXRNT"] = min(v["HOXRNT"], v["TMPOXH4"])
            v["TMPNH4"] -= v["HOXRNT"]
            v["TMPNO3"] += v["HOXRNT"]
            v["TMPOXH4"] -= v["HOXRNT"]
            v["TMPOXN3"] += v["HOXRNT"]
            v["OXRNTRF"] += v["HOXRNT"]
            eq = dict(bd1=bd1, surcec=a["surcec"], dlayr1=dlayr1, ihday=v["IHDAY"], oxlt=v["OXLT"],
                      oxmin3=v["OXMIN3"], oxmin4=v["OXMIN4"], sw1=sw1)  # fmt: skip
            for isi, ox, s in ((1, "TMPOXU", "TMPUREA"), (2, "TMPOXN3", "TMPNO3"), (3, "TMPOXH4", "TMPNH4")):
                v[ox], v[s], v["IBP"], _ = equil2_t(
                    f["EQUIL2"], isi=isi, ibp=v["IBP"], oxspec=v[ox], sspec=v[s], **eq
                )
        v["I"] = v["IHR"] + 1
        out["DLTUREA1"] = max(0.0, v["TMPUREA"]) - a["urea1"]
        out["DLTSNO31"] = max(0.0, v["TMPNO3"]) - a["sno31"]
        out["DLTSNH41"] = max(0.0, v["TMPNH4"]) - a["snh41"]
        v["DLTOXU"] = max(0.0, v["TMPOXU"]) - v["OXU"]
        v["DLTOXH4"] = max(0.0, v["TMPOXH4"]) - v["OXH4"]
        v["DLTOXN3"] = max(0.0, v["TMPOXN3"]) - v["OXN3"]
    # INTEGR (the OXLAYR record as RATE stored it: its own when UNINCO, else unchanged)
    d = (
        (v["DLTOXU"], v["DLTOXH4"], v["DLTOXN3"])
        if a["uninco"]
        else (a["dltoxu"], a["dltoxh4"], a["dltoxn3"])
    )
    out.update(INTEGR_OXU=a["oxu"] + d[0], INTEGR_OXH4=a["oxh4"] + d[1], INTEGR_OXN3=a["oxn3"] + d[2])
    return {**v, **out}


def oxlayer_seasinit_t(*, bd1, oc1, ph1, urea1, sno31, snh41, kg2ppm1) -> dict[str, float]:
    """Transcription of FLOOD_CHEM SEASINIT (Flood_Chem.for:123-131) and OXLAYER SEASINIT
    (OXLAYER.for:121-142) of a first season."""
    oxlt = max(0.001, 0.50 - 0.1 * oc1)
    oxfac = 1.0 / (bd1 * oxlt * 1.0e-01)
    return dict(oxlt=oxlt, oxu=urea1 * kg2ppm1 / oxfac, oxn3=sno31 * kg2ppm1 / oxfac,
                oxh4=snh41 * kg2ppm1 / oxfac, oxni=0.05, totaml=0.0, daily_calc=True, oxph=ph1, algact=0.1,
                oxlayr_algact=0.1, bd1=bd1)  # fmt: skip


# ---------------------------------------------------------------------------------- random states
def random_state(rng: np.random.Generator, daily: bool | None = None) -> dict[str, Any]:
    """One RATE call: a top layer of 5-20 cm, the oxidised layer of ``OXLAYER``'s SEASINIT, pools
    from 0 to 50 kg ha-1, the oxidised layer's share of them (sometimes above the pool), the weather
    and canopy of a crop season. ``daily``: after the fertiliser window with a low (True) or any
    (False) algal activity."""
    ll1 = rng.uniform(0.04, 0.16)
    dul1 = ll1 + rng.uniform(0.08, 0.2)
    sat1 = dul1 + rng.uniform(0.05, 0.2)
    sw1 = float(rng.choice([sat1, dul1, rng.uniform(0.5 * ll1, dul1), rng.uniform(dul1, sat1)]))
    oc1 = rng.uniform(0.2, 3.0)
    oxlt = max(0.001, 0.5 - 0.1 * oc1)
    pool = lambda: float(rng.choice([0.0, rng.uniform(0.0, 2.0), rng.uniform(0.0, 50.0)]))  # noqa: E731
    urea1, sno31, snh41 = pool(), pool(), pool()
    share = lambda p: float(rng.choice([0.0, rng.uniform(0.0, 0.1) * p, rng.uniform(0.0, 3.0)]))  # noqa: E731
    yrdoy = 2001100
    lfd = yrdoy + int(rng.integers(-15, 15)) if daily is None else yrdoy - int(rng.integers(0, 15))
    if daily is False:
        lfd = yrdoy + int(rng.integers(-15, 15))
    algact0 = float(rng.uniform(0.05, 0.1) if daily else rng.uniform(0.05, 0.9))
    oxni = float(rng.uniform(0.05, 0.3) if daily else rng.uniform(0.05, 1.0))
    tmin = rng.uniform(-2.0, 22.0)
    return dict(
        oxu=share(urea1), oxh4=share(snh41), oxn3=share(sno31), dltoxu=float(rng.uniform(-0.1, 0.1)),
        dltoxh4=float(rng.uniform(-0.1, 0.1)), dltoxn3=float(rng.uniform(-0.1, 0.1)), oxlt=oxlt, oxmin3=0.0,
        oxmin4=float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.0, 0.02)])), ibp=int(rng.choice([0, 1])),
        daily_calc=bool(rng.choice([True, False])), oxlayr_algact=0.1, algact=algact0, oxni=oxni,
        oxph=float(rng.uniform(5.0, 9.0)), totaml=float(rng.uniform(0.0, 5.0)), bd1=float(rng.uniform(0.9, 1.7)),
        uninco=True, yrdoy=yrdoy, lfd10=lfd, urea1=urea1, sno31=sno31, snh41=snh41,
        dlturea1=float(rng.uniform(-0.2, 0.2)) * urea1, dltsno31=float(rng.uniform(-0.2, 0.5)) * sno31,
        dltsnh41=float(rng.uniform(-0.2, 0.5)) * snh41, add_oxu=float(rng.choice([0.0, rng.uniform(0.0, 3.0)])),
        add_oxh4=float(rng.choice([0.0, rng.uniform(0.0, 1.0)])),
        add_oxn3=float(rng.choice([0.0, rng.uniform(0.0, 1.0)])),
        fertype=int(rng.choice([0, 1, 2, 3, 5, 8, 11, 12, 50, 51, 99])), sw1=sw1, sat1=float(sat1),
        dul1=float(dul1), ll1=float(ll1), dlayr1=float(rng.uniform(5.0, 20.0)), ph1=float(rng.uniform(4.5, 8.5)),
        oc1=float(oc1), surcec=float(rng.uniform(3.0, 40.0)), st1=float(rng.uniform(5.0, 40.0)),
        es=float(rng.uniform(0.0, 6.0)), srad=float(rng.uniform(2.0, 30.0)),
        tmax=float(tmin + rng.uniform(4.0, 16.0)), tmin=float(tmin),
        xhlai=float(rng.choice([0.0, rng.uniform(0.0, 1.5), rng.uniform(1.5, 4.5)])),
        msalb=float(rng.uniform(0.08, 0.25)), ali=0.0,
    )  # fmt: skip


def _frame(rng: np.random.Generator, st: dict[str, Any]) -> dict[str, Any]:
    """The SAVE frame at entry: the carried locals of the state, ``FPI``, random values for the
    other saved locals, and a NaN ``EQUIL2`` frame (``EQUIL2`` carries nothing)."""
    f: dict[str, Any] = {name: float(rng.uniform(-3.0, 3.0)) for name in OXLAYER_RATE_LOCALS}
    for name in ("K", "IBP", "IHDAY", "IST", "IHR", "I"):
        f[name] = int(rng.integers(0, 13))
    f.update(ALGACT=st["algact"], OXNI=st["oxni"], OXPH=st["oxph"], TOTAML=st["totaml"], FPI=0.5)
    f["EQUIL2"] = dict.fromkeys(EQUIL2_SAVED, math.nan)
    return f


def _carry(st: dict[str, Any], dtype: Any) -> OxCarry:
    def leaf(name: str) -> Any:
        if name == "ibp":
            return jnp.asarray(st[name], jnp.int32)
        if name == "daily_calc":
            return jnp.asarray(st[name], bool)
        return jnp.asarray(st[name], dtype)

    return OxCarry(*(leaf(n) for n in OxCarry._fields))


@functools.cache
def _rate_fn():
    def fn(carry, uninco, yrdoy, lfd10, fertype, frame, *day):
        return oxlayer_rate(
            carry, uninco=uninco, yrdoy=yrdoy, lfd10=lfd10, fertype=fertype, frame=frame,
            **dict(zip(DAY_ARGS, day, strict=True)),
        )  # fmt: skip

    return jax.jit(fn)


def _port(st: dict[str, Any], frame: dict[str, Any] | None, dtype: Any = jnp.float64):
    pf = None
    if frame is not None:  # every saved local: those a call does not write keep their entry value
        pf = {
            k: jnp.asarray(frame[k], jnp.int32 if isinstance(frame[k], int) else dtype)
            for k in OXLAYER_RATE_LOCALS
        }
    return _rate_fn()(
        _carry(st, dtype), jnp.asarray(st["uninco"]), jnp.asarray(st["yrdoy"], jnp.int32),
        jnp.asarray(st["lfd10"], jnp.int32), jnp.asarray(st["fertype"], jnp.int32), pf,
        *(jnp.asarray(st[k], dtype) for k in DAY_ARGS),
    )  # fmt: skip


def _close(g: float, w: float, scale: float) -> bool:
    return abs(g - w) <= 1e-12 * max(abs(w), scale) + 1e-280


# ---------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_uninco_false_leaves_everything(dtype) -> None:
    rng = np.random.default_rng(10)
    for _ in range(200):
        st = random_state(rng)
        st["uninco"] = False
        carry = _carry(st, dtype)
        out = _port(st, None, dtype)
        for name in OxCarry._fields:
            np.testing.assert_array_equal(
                np.asarray(getattr(out.carry, name)), np.asarray(getattr(carry, name))
            )
        for name in ("dlturea1", "dltsno31", "dltsnh41"):
            np.testing.assert_array_equal(
                np.asarray(getattr(out, name)), np.asarray(jnp.asarray(st[name], dtype))
            )
        assert float(out.amloss) == 0.0 and float(out.gain) == 0.0


def _integr_inputs(
    rng: np.random.Generator, dtype: Any
) -> tuple[SolutesState, SolutesParams, SolutesForcing]:
    nl = 4
    st = random_state(rng)
    s = SolutesState.zeros(nl, 1, dtype).replace(**_carry(st, dtype)._asdict())
    pools = jnp.asarray(rng.uniform(0.0, 20.0, nl), dtype)
    s = s.replace(sno3=pools, snh4=pools * 0.3, urea=pools * 0.1, dltsno3=pools * 0.01)
    lay = lambda: jnp.asarray(rng.uniform(0.1, 0.4, nl), dtype)  # noqa: E731
    sc = lambda lo, hi: jnp.asarray(rng.uniform(lo, hi), dtype)  # noqa: E731
    add = jax.tree_util.tree_map(lambda x: x[0], SoilNAdditions.none(1, nl, 2001100, dtype))
    lai = sc(0, 4)[None]
    s = s.replace(
        sw=lay(), soil_temp=DssatSoilTemperature(st=lay() * 60.0, srftemp=sc(0, 30)), kg2ppm=lay(),
        canopy=CanopyRecord(lai=lai, tlai=lai, height=lai * 0), albedo=SoilAlbedo(msalb=sc(0.1, 0.2), swalb=sc(0.1, 0.2)),
    )  # fmt: skip
    f = SolutesForcing(
        drn=lay(), upflow=lay(), rain=sc(0, 10), snow=sc(0, 0), bd=lay() * 4,
        dlayr=lay() * 50, ll=lay(), dul=lay(), sat=lay(), kg2ppm_integr=lay(), additions=add,
        yrdoy=jnp.asarray(2001100, jnp.int32), es=sc(0, 6), srad=sc(2, 30), tmax=sc(20, 35), tmin=sc(0, 18),
    )  # fmt: skip
    z = jnp.zeros((nl,), dtype)
    p = SolutesParams(
        initial=SoilNInitial(no3_init=z, nh4_init=z, ph=z + 6.0, cec=z + 10.0, adcoef=z, oc=z + 1.0)
    )
    return s, p, f


def test_integr_reads_nothing_of_the_day() -> None:
    day = ("es", "srad", "tmax", "tmin")
    ports = ("sw", "soil_temp.st", "canopy.lai", "albedo.msalb")
    assert not set(INTEGR_FORCING) & set(day), INTEGR_FORCING  # the declared reads hold none of them
    assert not set(INTEGR_READS) & set(ports), INTEGR_READS
    rng = np.random.default_rng(11)
    integr = jax.jit(soilni_integr.fn)
    ox = ("oxu", "oxh4", "oxn3", "dltoxu", "dltoxh4", "dltoxn3")
    for _ in range(200):
        s, p, f = _integr_inputs(rng, jnp.float32)
        base = integr(s, p, f)
        bump = lambda x: x + 1.7 + 0.3 * x  # noqa: E731
        moved = [(s, f.replace(**{name: bump(getattr(f, name))})) for name in day]
        moved += [
            (s.replace(sw=bump(s.sw)), f), (s.replace(soil_temp=s.soil_temp.replace(st=bump(s.soil_temp.st))), f),
            (s.replace(canopy=s.canopy.replace(lai=bump(s.canopy.lai))), f),
            (s.replace(albedo=s.albedo.replace(msalb=bump(s.albedo.msalb))), f),
        ]  # fmt: skip
        for s1, f1 in moved:
            changed = integr(s1, p, f1)
            for k in ox:
                np.testing.assert_array_equal(np.asarray(getattr(changed, k)), np.asarray(getattr(base, k)))


@X64
@pytest.mark.parametrize("daily", [True, False])
def test_scan_equals_the_transcription(daily: bool) -> None:
    rng = np.random.default_rng(12 + daily)
    bad: list[str] = []
    n_mode = 0
    for k in range(200):
        st = random_state(rng, daily=daily)
        frame = _frame(rng, st)
        want = oxlayer_t(frame, st)
        n_mode += bool(want["DAILYCALC"]) == daily
        out = _port(st, frame)
        scale = sum(abs(st[x]) for x in ("urea1", "sno31", "snh41", "oxu", "oxh4", "oxn3")) + 1.0
        got = {
            "DLTUREA1": out.dlturea1, "DLTSNO31": out.dltsno31, "DLTSNH41": out.dltsnh41, "ALI": out.ali,
            "AMLOSS": out.amloss, "ALGACT": out.carry.algact, "OXNI": out.carry.oxni, "OXPH": out.carry.oxph,
            "TOTAML": out.carry.totaml, "DLTOXU": out.carry.dltoxu, "DLTOXH4": out.carry.dltoxh4,
            "DLTOXN3": out.carry.dltoxn3,
        }  # fmt: skip
        got |= {name: out.locals[name] for name in OXLAYER_RATE_LOCALS}
        for name, g in got.items():
            w = float(want[name])
            if not _close(float(g), w, scale):
                bad.append(f"{k} {name}: {float(g)!r} vs {w!r}")
        if int(out.carry.ibp) != int(want["IBP"]) or bool(out.carry.daily_calc) != bool(want["DAILYCALC"]):
            bad.append(
                f"{k}: IBP/DAILYCALC {int(out.carry.ibp)}, {bool(out.carry.daily_calc)} vs {want['IBP']}"
            )
        nxt = oxlayer_integr(out.carry)
        for name, attr in (("INTEGR_OXU", "oxu"), ("INTEGR_OXH4", "oxh4"), ("INTEGR_OXN3", "oxn3")):
            if not _close(float(getattr(nxt, attr)), float(want[name]), scale):
                bad.append(f"{k} {name}: {float(getattr(nxt, attr))} vs {want[name]}")
        assert float(nxt.dltoxu) == 0.0 and float(nxt.dltoxh4) == 0.0 and float(nxt.dltoxn3) == 0.0
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])
    assert n_mode >= 150, f"only {n_mode} of 200 calls in the {'daily' if daily else 'hourly'} mode"


@X64
def test_seasinit_equals_the_transcription() -> None:
    rng = np.random.default_rng(14)
    for _ in range(50):
        kw = dict(bd1=rng.uniform(0.9, 1.7), oc1=rng.choice([0.0, rng.uniform(0.1, 6.0)]), ph1=rng.uniform(4, 9),
                  urea1=rng.uniform(0, 5), sno31=rng.uniform(0, 30), snh41=rng.uniform(0, 10),
                  kg2ppm1=rng.uniform(0.3, 2.0))  # fmt: skip
        got = oxlayer_seasinit(**{k: jnp.asarray(v, jnp.float64) for k, v in kw.items()})
        for name, w in oxlayer_seasinit_t(**{k: float(v) for k, v in kw.items()}).items():
            assert abs(float(getattr(got, name)) - float(w)) <= 1e-12 * max(abs(float(w)), 1e-3), (name, kw)
        assert float(got.dltoxu) == float(got.oxmin3) == float(got.oxmin4) == 0.0 and int(got.ibp) == 0


def _crossing_state() -> dict[str, Any]:
    """ELAG = STI binds: OXNI = FPI = 0.5, SW = DUL (SWI = ALI = 1), ST(1) near 18 degC."""
    st = random_state(np.random.default_rng(15), daily=True)
    st.update(algact=0.18, oxni=0.5, xhlai=0.3, sw1=st["dul1"], st1=17.9, urea1=12.0, snh41=8.0, sno31=6.0,
              oxu=1.5, oxh4=0.8, oxn3=0.4, add_oxu=2.0, tmax=31.0, tmin=17.0, es=3.0, oxmin4=0.0)  # fmt: skip
    return st


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_finite_gradients_across_the_switch(dtype) -> None:
    """``ST(1)`` moves ``ALGACT`` across 0.2 (the mode switch): the day's ammonia loss and top-layer
    rates jump there; their derivative is finite on both sides and at the crossing in both gradient
    modes, and the ste derivative on the crossing day carries the jump (exact: jnp.where's)."""
    st = _crossing_state()
    carry = _carry(st, dtype)

    def loss(st1):
        day = {k: jnp.asarray(st[k], dtype) for k in DAY_ARGS} | {"st1": st1}
        out = oxlayer_rate(
            carry, uninco=True, yrdoy=st["yrdoy"], lfd10=st["lfd10"], fertype=st["fertype"], **day
        )
        return out.amloss + out.dltsnh41 + 0.5 * out.dlturea1, out.carry.algact

    xs = jnp.asarray(np.linspace(17.0, 19.0, 41), dtype)
    v, algact = jax.jit(jax.vmap(loss))(xs)
    values = np.asarray(v).tolist()
    modes = (np.asarray(algact) >= 0.2).tolist()
    grads: dict[str, list[float]] = {}
    for mode in ("ste", "exact"):
        with gradient_mode(mode):
            g = jax.jit(jax.vmap(jax.grad(lambda y: loss(y)[0])))(xs)
        assert g.dtype == dtype and bool(jnp.all(jnp.isfinite(g))), (mode, g)
        grads[mode] = np.asarray(g).tolist()
    assert any(modes) and not all(modes), "the scan does not cross ALGACT = 0.2"
    jump = int(np.argmax(modes))
    assert abs(values[jump] - values[jump - 1]) > 1e-4, "no jump of the day's loss at the switch"
    diff = np.abs(np.asarray(grads["ste"]) - np.asarray(grads["exact"]))
    assert diff[jump] > 0.0, "the ste derivative does not carry the jump on the crossing day"
    assert np.all(diff[:jump] == 0.0), "the surrogate acts below the crossing"


def test_the_switch_is_a_registered_convention() -> None:
    info = registry["solutes/soilni_rate@dssat-4.8.6.0:faithful"].info
    assert info is not None
    sites = {(g.site, g.helper) for g in info.gradient_conventions}
    m = "agrijax.processes.solutes.oxlayer.oxlayer_rate"
    assert {
        (m, "event_ste"),
        (m, "select_ste"),
        ("agrijax.processes.solutes.oxlayer._hour_loop.hour.step", "select_ste"),
    } <= sites


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=X64)])
def test_carried_set(dtype) -> None:
    assert set(OXLAYER_CARRIED["OXLAYER"]) == set(INDEX_READ_BEFORE_WRITE)
    assert set(OXLAYER_CARRIED["OXLAYR"]) == set(OXLAYER_TYPE_FIELDS) and len(OXLAYER_TYPE_FIELDS) == 12
    assert SOILNI_CARRIED["SOILNI"]["BD1"].startswith("field: bd1")
    state_fields = {f.name for f in dataclasses.fields(SolutesState)}
    carried = set()
    for entries in (OXLAYER_CARRIED["OXLAYER"], OXLAYER_CARRIED["OXLAYR"]):
        for name, where in entries.items():
            assert where.strip(), name
            if where.startswith("field: "):
                f = where[len("field: ") :].split(" ")[0]
                assert f in state_fields and f in OxCarry._fields, (name, f)
                carried.add(f)
    assert {OXLAYR_FIELD[n] for n in OXLAYER_TYPE_FIELDS} <= carried
    assert set(INDEX_READ_BEFORE_WRITE) - {"FPI", "ALGACT", "OXNI", "OXPH"} == set(FRAME_LOCALS)
    assert set(OXLAYER_LOOP_LOCALS) <= set(OXLAYER_RATE_LOCALS)
    # the state carries OxCarry (with BD1) in the precision of the season
    nl = 4
    params = _integr_inputs(np.random.default_rng(0), dtype)[1]
    s = solutes_initial(params, jnp.full((nl,), 10.0, dtype), bd=jnp.full((nl,), 1.3, dtype), dtype=dtype)
    for name in OxCarry._fields:
        leaf = getattr(s, name)
        assert leaf.shape == (), name
        if name not in ("ibp", "daily_calc"):
            assert leaf.dtype == dtype, name

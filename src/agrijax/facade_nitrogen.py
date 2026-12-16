"""Maize with nitrogen on from the facade: ``nitrogen="ceres"``.

The code this adds to the quick start of :mod:`agrijax.dssat` (public files only, no DSSAT run)::

    import agrijax as aj
    exp = aj.dssat.experiment("UFGA8201")
    season = exp.run(treatment=1, nitrogen="ceres")       # the maize day with the CERES soil nitrogen
    season.daily[["date", "gwad", "nstd", "nupc", "niad"]] # grain, nitrogen stress, uptake, soil N
    season.summary                                       # HWAM ... and NUCM, CNAM, GNAM, NIAM, NLCM
    ref = exp.reference(treatment=1, nitrogen=True)       # dscsm048 with NITRO = Y
    season.compare_summary(ref)                          # dates, yield and nitrogen against DSSAT
    batch = exp.run_batch(1, {"G2": [700.0, 800.0]}, years=[1982], nitrogen="ceres")  # yield, dates

**What runs.** ``nitrogen="ceres"`` runs the DSSAT-CSM v4.8.6.0 maize day with nitrogen on
(:func:`agrijax.models.day_dssat486_n.day_dssat486_n`, ``soil_n="computed"``): the CERES soil organic
matter (``SoilOrg``), the inorganic soil nitrogen (``SoilNi``: mineralisation, nitrification,
denitrification, urea hydrolysis, leaching), the soil temperature (``STEMP``) and the plant nitrogen of
CERES-Maize (uptake, the nitrogen stress factors, tissue and grain nitrogen) beside the water and
crop processes of the nitrogen-off day. The inputs come from DSSAT's public files only
(:func:`agrijax.sites.ceres_n_free_run.ceres_n_free_run_inputs` with ``out=None`` and
``soilprop="static"``): the FileX (initial soil nitrogen, fertiliser and residue applications), the
``.SOL`` and DSSAT's standard data (``FERCH048.SDA``, ``RESCH048.SDA``). ``"off"`` (the default) is the
nitrogen-off day, unchanged. The spelling is :func:`agrijax.calibrate`'s ``nitrogen=``
(:data:`agrijax.calib.workflow.NITROGEN`).

**The limitation you meet.** With nitrogen on, DSSAT moves the soil's bulk density, water limits and
``KG2PPM`` with the soil organic matter every day (the organic-matter block of ``SOILDYN``,
``Soil/SoilUtilities/SOILDYN.for:1193-1416``). Agri-JAX does not simulate that block yet, so these
properties stay at the soil file's values for the whole season. Every run with ``nitrogen="ceres"``
says so once per treatment with a :class:`NitrogenSoilWarning` that gives the measured spread
(:data:`MEASURED`): on DSSAT's 43 maize example treatments with nitrogen on, run through this facade
against ``dscsm048`` with ``NITRO = Y``, the yields of FLSC8101 t02 and SIAZ9501 t03 differ by more
than 2 %; with DSSAT's own daily soil properties put in instead (a measurement that needs files of an
instrumented DSSAT build, not distributed), all 43 agree within 2.7e-4.

**Not supported with nitrogen on** (plain errors): float32 (the nitrogen day is validated in float64
only), the soil evaporation swap (validated on each experiment's own ``MESEV``), gradients
(:meth:`~agrijax.dssat.Experiment.gradient`, :meth:`~agrijax.dssat.Scenarios.sensitivity`, the weather
sensitivities: the nitrogen day's derivatives are not validated), a crop other than maize, and the
treatments the nitrogen day does not port (observed pest damage, ``METMP`` other than ``D``; the
builder's :class:`NotImplementedError`). :func:`agrijax.calibrate` with ``nitrogen="ceres"`` needs the
instrumented-build files of the measured soil properties and is refused without them.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1193-1416, Plant/CERES-Maize/MZ_OPNIT.for
(``PlantN.OUT``), Soil/Inorganic_N/OpSoilNi.for (``SoilNi.OUT``), BSD-3.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DAILY_N",
    "MEASURED",
    "NITROGEN",
    "SUMMARY_N",
    "NitrogenSoilWarning",
    "check",
    "refuse",
]

#: the nitrogen of a run (``nitrogen=``): ``"off"`` the nitrogen-off maize day, ``"ceres"`` the day with
#: nitrogen on and the CERES soil nitrogen (the values of :data:`agrijax.calib.workflow.NITROGEN`)
NITROGEN = ("off", "ceres")
#: the daily nitrogen series of a season run with ``nitrogen="ceres"`` (column: meaning [unit]); the
#: same names in the :attr:`~agrijax.dssat.Reference.daily` of ``reference(..., nitrogen=True)``
DAILY_N = {
    "nstd": "nitrogen stress factor, 1 - NSTRES [-]",
    "nupc": "cumulative nitrogen uptake [kg N ha-1]",
    "cnad": "tops nitrogen [kg N ha-1]",
    "gnad": "grain nitrogen [kg N ha-1]",
    "niad": "inorganic soil nitrogen in the profile, nitrate + ammonium [kg N ha-1]",
    "nlcc": "cumulative nitrogen leached below the profile [kg N ha-1]",
}
#: the DSSAT output file and column of each daily nitrogen series
DSSAT_DAILY_N = {
    "nstd": ("PlantGro.OUT", "NSTD"),
    "nupc": ("PlantN.OUT", "NUPC"),
    "cnad": ("PlantN.OUT", "CNAD"),
    "gnad": ("PlantN.OUT", "GNAD"),
    "niad": ("SoilNi.OUT", "NIAD"),
    "nlcc": ("SoilNi.OUT", "NLCC"),
}
#: the end-of-season nitrogen values (``Summary.OUT`` names) [kg N ha-1]: uptake, tops nitrogen and
#: grain nitrogen at the end of the crop, inorganic soil nitrogen at the end of the crop, nitrogen leached
SUMMARY_N = ("NUCM", "CNAM", "GNAM", "NIAM", "NLCM")
#: the daily series each summary value is read from (on the end of the crop); ``GNAM`` is not the daily
#: ``GNAD`` (``WTNSD = GRAINN PLTPOP``, MZ_GROSUB.for:1899) but ``GNUP = GRAINN EARS 10``
#: (MZ_OPHARV.for:481 ``VALUE(14) = GNUP``, MZ_GROSUB.for:2027), per ear: it differs from ``GNAD``
#: when plants are barren (``EARS < PLTPOP``)
_SUMMARY_OF = {"NUCM": "nupc", "CNAM": "cnad", "GNAM": "gnup", "NIAM": "niad", "NLCM": "nlcc"}

#: the measurement behind :class:`NitrogenSoilWarning`: this facade (public files only, static soil
#: properties) against ``dscsm048`` with ``NITRO = Y`` on DSSAT's 43 maize example treatments of the
#: nitrogen measurement (:data:`agrijax.calib.workflow.CERES_N_ADMITTED`), yield at maturity
#: (``tests/integration/test_facade_nitrogen.py``, slow tier)
MEASURED: dict[str, Any] = {
    "treatments": 43,
    "within_2pct": 41,
    "within_0p1pct": 34,
    "beyond_2pct": {"FLSC8101_t02": "3.1 %", "SIAZ9501_t03": "6.5 %, maturity one day early"},
}


class NitrogenSoilWarning(UserWarning):
    """A season with ``nitrogen="ceres"`` runs on the soil file's static soil properties (module
    docstring): the measured spread against DSSAT is in the message."""


def check(nitrogen: str, crop: Any) -> str:
    """``nitrogen`` checked against :data:`NITROGEN` and the crop record ``crop`` (its
    :attr:`~agrijax.crops.CropModel.nitrogen`); :class:`ValueError` otherwise."""
    if nitrogen not in NITROGEN:
        raise ValueError(f"nitrogen={nitrogen!r}: one of {NITROGEN}")
    if nitrogen not in crop.nitrogen:
        raise ValueError(
            f"nitrogen={nitrogen!r} is not available for {crop.describe()} (it offers {crop.nitrogen}); "
            "nitrogen on is implemented for CERES-Maize"
        )
    return nitrogen


def refuse(what: str) -> None:
    """The plain refusal of ``what`` with nitrogen on (:class:`NotImplementedError`)."""
    raise NotImplementedError(f"{what} is not supported with nitrogen='ceres' ({_WHY.get(what, '')})")


_WHY = {
    "float32": "the nitrogen day is validated in float64 only; use precision='float64'",
    "soil_evaporation": "the nitrogen day is validated on each experiment's own soil evaporation (MESEV)",
    "gradient": "the derivatives of the nitrogen day are not validated",
    "sensitivity": "the derivatives of the nitrogen day are not validated",
    "weather_sensitivity": "the derivatives of the nitrogen day are not validated",
}


def warning_text(key: str) -> str:
    """The message of :class:`NitrogenSoilWarning` for the treatment ``key`` (``EXP_tNN``)."""
    from agrijax.calib.workflow import CERES_N_ADMITTED

    m = MEASURED
    beyond = "; ".join(f"{k.replace('_t', ' t')} {v}" for k, v in m["beyond_2pct"].items())
    text = (
        f"{key}: nitrogen='ceres' keeps the soil's bulk density, water limits and KG2PPM at the soil "
        "file's values (DSSAT moves them with the soil organic matter, SOILDYN, not yet in Agri-JAX). "
        f"Measured on {m['treatments']} DSSAT maize example treatments against dscsm048 with nitrogen on: "
        f"{m['within_2pct']} yields within 2 %, {m['within_0p1pct']} within 0.1 %; beyond 2 %: {beyond}"
    )
    if key in m["beyond_2pct"]:
        text += f". {key} is one of them"
    elif key not in CERES_N_ADMITTED:
        text += f". {key} is not among the measured treatments"
    return text


def inputs(filex: Path, trno: int, data: Path, extend_days: int) -> Any:
    """The nitrogen run's inputs of treatment ``trno`` of ``filex`` from the public files under the
    DSSAT data root ``data`` (``example_data``, ``Data``): :func:`~agrijax.sites.ceres_n_free_run.
    ceres_n_free_run_inputs` without a DSSAT run, on the static soil, with ``extend_days`` real days
    after the season."""
    from agrijax.sites.ceres_n_free_run import ceres_n_free_run_inputs

    return ceres_n_free_run_inputs(
        filex, trno, None, None, engine=data, soilprop="static", extend_days=extend_days
    )


def daily(o: Mapping[str, Any], last: int) -> dict[str, np.ndarray]:
    """The :data:`DAILY_N` series of the outputs ``o`` (:meth:`~agrijax.sites.ceres_n_free_run.
    CeresNFreeRun.simulate`) on the first ``last`` days."""
    from agrijax.core.units import KG_HA_PER_G_M2

    col = lambda k: np.asarray(o[k], dtype=float).reshape(np.shape(o[k])[0], -1)[:last, 0]  # noqa: E731
    ni = o["solutes"]
    return {
        "nstd": 1.0 - col("nstres"),
        "nupc": col("wtnup") * KG_HA_PER_G_M2,
        "cnad": col("wtncan") * KG_HA_PER_G_M2,
        "gnad": col("wtnsd") * KG_HA_PER_G_M2,
        "niad": np.sum(np.asarray(ni.sno3) + np.asarray(ni.snh4), axis=-1)[:last],
        "nlcc": np.asarray(ni.cleach, dtype=float).reshape(-1)[:last],
    }


def summary(o: Mapping[str, Any], series: Mapping[str, np.ndarray], t_end: int) -> dict[str, float]:
    """The :data:`SUMMARY_N` values on the end of the crop ``t_end``: the daily series ``series``
    (:func:`daily`), and ``GNAM`` from the outputs ``o`` (``gnup``, :data:`_SUMMARY_OF`)."""
    gnup = np.asarray(o["gnup"], dtype=float).reshape(np.shape(o["gnup"])[0], -1)[:, 0]
    full = {**series, "gnup": gnup}
    return {k: float(full[s][t_end]) for k, s in _SUMMARY_OF.items()}


def reference_daily(out: Path, trno: int | None = None) -> Any:
    """The :data:`DAILY_N` series of a ``dscsm048`` run with nitrogen on (``PlantGro.OUT``,
    ``PlantN.OUT``, ``SoilNi.OUT``), by ``yrdoy`` (pandas)."""
    import pandas as pd

    from agrijax.io.dssat import read_out

    frames = []
    for name in ("PlantGro.OUT", "PlantN.OUT", "SoilNi.OUT"):
        cols = {k: c for k, (f, c) in DSSAT_DAILY_N.items() if f == name}
        df = read_out(out / name)
        if trno is not None and "TRNO" in df.columns:
            df = df[df["TRNO"] == trno]
        key = np.asarray(df["YEAR"], dtype=int) * 1000 + np.asarray(df["DOY"], dtype=int)
        vals = {k: np.asarray(df[c], dtype=float) for k, c in cols.items()}
        frames.append(pd.DataFrame({"yrdoy": key, **vals}))
    d = frames[0]
    for f in frames[1:]:
        d = d.merge(f, on="yrdoy", how="outer")
    return d


def reference_summary(row: Any) -> dict[str, float]:
    """The :data:`SUMMARY_N` values of a ``Summary.OUT`` row."""
    return {k: float(row[k]) for k in SUMMARY_N if k in row.index}

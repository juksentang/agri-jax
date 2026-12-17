"""Maize with nitrogen on from the facade: ``nitrogen="ceres"``.

The code this adds to the quick start of :mod:`agrijax.dssat` (public files only, no DSSAT run)::

    import agrijax as aj
    exp = aj.dssat.experiment("UFGA8201")
    season = exp.run(treatment=1, nitrogen="ceres")       # the maize day with the CERES soil nitrogen
    season.daily[["date", "gwad", "nstd", "nupc", "niad"]] # grain, nitrogen stress, uptake, soil N
    season.summary                                       # HWAM ... and NUCM, CNAM, GNAM, NIAM, NLCM
    ref = exp.reference(treatment=1, nitrogen="ceres")    # dscsm048 with NITRO = Y
    season.compare_summary(ref)                          # dates, yield and nitrogen against DSSAT
    batch = exp.run_batch(1, {"G2": [700.0, 800.0]}, years=[1982], nitrogen="ceres")  # yield, dates

**What runs.** ``nitrogen="ceres"`` runs the DSSAT-CSM v4.8.6.0 maize day with nitrogen on
(:func:`agrijax.models.day_dssat486_n.day_dssat486_n`, ``soil_n="computed"``): the CERES soil organic
matter (``SoilOrg``), the inorganic soil nitrogen (``SoilNi``: mineralisation, nitrification,
denitrification, urea hydrolysis, leaching), the soil temperature (``STEMP``) and the plant nitrogen of
CERES-Maize (uptake, the nitrogen stress factors, tissue and grain nitrogen) beside the water and
crop processes of the nitrogen-off day, and the soil properties moved every day with the soil
organic matter (the organic-matter block of ``SOILDYN``, ``Soil/SoilUtilities/SOILDYN.for:1193-1416``:
bulk density, layer thickness, water limits, ``KG2PPM``). The inputs come from DSSAT's public files only
(:func:`agrijax.sites.ceres_n_free_run.ceres_n_free_run_inputs` with ``out=None`` and
``soilprop="computed"``): the FileX (initial soil nitrogen, fertiliser and residue applications), the
``.SOL`` and DSSAT's standard data (``FERCH048.SDA``, ``RESCH048.SDA``). ``"off"`` (the default) is the
nitrogen-off day, unchanged. The spelling is :func:`agrijax.calibrate`'s ``nitrogen=``
(:data:`agrijax.calib.workflow.NITROGEN`).

**What is measured** (:data:`MEASURED`). Run through this facade against ``dscsm048`` with
``NITRO = Y`` on every built-in maize example treatment it admits with nitrogen on (45 of the 76 of
DSSAT v4.8.6's 12 maize files, :data:`MEASURED_RUNS`; the other 31 are refused, each with its
reason): all 45 yields within 0.1 % (largest 2.6e-4, SIAZ9601 t09) and the
emergence, silking and maturity dates equal. A season outside that set (another treatment, another
weather year or sowing date) warns once with a :class:`NitrogenSoilWarning` that says so and gives these
figures; a measured treatment's own season does not warn.

``soil="static"`` keeps the soil properties at the soil file's values instead, a labelled deviation kept
for comparisons (never in a validation figure): on 43 of the 45 (IUAF9902 t01 and IUAF9903 t01 were
admitted after this measurement and have not been run with it) two yields then differ from DSSAT's by
more than 2 %, FLSC8101 t02 (3.1 %) and SIAZ9501 t03 (6.5 %, maturity one day early); every such run
warns with these figures.

**Not supported with nitrogen on** (plain errors): float32 (the nitrogen day is validated in float64
only), the soil evaporation swap (validated on each experiment's own ``MESEV``), gradients
(:meth:`~agrijax.dssat.Experiment.gradient`, :meth:`~agrijax.dssat.Scenarios.sensitivity`, the weather
sensitivities: the nitrogen day's derivatives are not validated), a crop other than maize, and the
treatments that need a process the nitrogen day does not port (among DSSAT's maize examples: organic
residue applications, CENTURY organic matter ``MESOM = P``, automatic irrigation, environment
modifications, observed pest damage; also ``METMP`` other than ``D``; the builder's
:class:`NotImplementedError`). The crop's own reads of the soil limits (germination, the excess-water
factor, the nitrogen uptake's moisture factor, root growth:
:data:`~agrijax.iface.contract.dssat_day_n.N_CROP_STATIC_SOIL`) keep the soil file's values, a labelled
deviation: on the measured treatments its effect is inside the agreement above; outside them it is not
bounded. :func:`agrijax.calibrate` with ``nitrogen="ceres"`` runs on the
same computed soil (public files and ``dscsm048``'s reference runs; derivative-free methods).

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
    "MEASURED_FILES",
    "MEASURED_RUNS",
    "NITROGEN",
    "SOILS",
    "SUMMARY_N",
    "NitrogenSoilWarning",
    "check",
    "check_soil",
    "measured_file",
    "refuse",
]

#: the nitrogen of a run (``nitrogen=``): ``"off"`` the nitrogen-off maize day, ``"ceres"`` the day with
#: nitrogen on and the CERES soil nitrogen (the values of :data:`agrijax.calib.workflow.NITROGEN`)
NITROGEN = ("off", "ceres")
#: the daily nitrogen series of a season run with ``nitrogen="ceres"`` (column: meaning [unit]); the
#: same names in the :attr:`~agrijax.dssat.Reference.daily` of ``reference(..., nitrogen="ceres")``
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

#: the soil properties of a run with nitrogen on (``soil=``): ``"computed"`` (the default) the soil's bulk
#: density, layer thickness, water limits and ``KG2PPM`` moved every day with the soil organic matter as
#: DSSAT's ``SOILDYN`` moves them; ``"static"`` held at the soil file's values, a labelled deviation
#: (useful for A/B comparisons; never in a validation number). With nitrogen off both are the soil file's
#: values: DSSAT moves them only with the organic matter of the nitrogen day
SOILS = ("computed", "static")

#: the measurement of this facade (public files only) against ``dscsm048`` with ``NITRO = Y``, yield at
#: maturity, by soil (``tests/integration/test_facade_nitrogen.py``, slow tier, which checks these
#: numbers against the rows it measures): ``"computed"`` on every built-in maize example treatment the
#: facade admits with nitrogen on (:data:`MEASURED_RUNS`: 45 of the 76 of DSSAT v4.8.6's 12 maize files;
#: the 31 others are refused, each with its reason), ``"static"`` on 43 of them: IUAF9902 t01 and
#: IUAF9903 t01 were admitted after the static soil was measured (their pest switch ``ISWDIS = Y``,
#: without observed damage, was refused then) and the static soil has not been run on them
MEASURED: dict[str, dict[str, Any]] = {
    "computed": {
        "treatments": 45,
        "within_2pct": 45,
        "within_0p1pct": 45,
        "beyond_2pct": {},
    },
    "static": {
        "treatments": 43,
        "within_2pct": 41,
        "within_0p1pct": 34,
        "beyond_2pct": {"FLSC8101_t02": "3.1 %", "SIAZ9501_t03": "6.5 %, maturity one day early"},
    },
}
#: the treatments of the ``"computed"`` measurement (the seasons a run with nitrogen on is measured on)
MEASURED_RUNS: frozenset[str] = frozenset(
    [f"BRPI0202_t{t:02d}" for t in range(1, 9)]
    + [f"FLSC8101_t{t:02d}" for t in range(1, 3)]
    + [f"IBWA8301_t{t:02d}" for t in range(1, 7)]
    + [f"IUAF9901_t{t:02d}" for t in range(1, 5)]
    + ["IUAF9902_t01", "IUAF9903_t01"]
    + [f"SIAZ9501_t{t:02d}" for t in range(1, 9)]
    + [f"SIAZ9601_t{t:02d}" for t in range(1, 10)]
    + [f"UFGA8201_t{t:02d}" for t in range(1, 7)]
)


#: the content of the measured experiment files: the sha256 of each DSSAT v4.8.6 maize example FileX of
#: :data:`MEASURED_RUNS` with its line endings and trailing blanks normalised (as
#: :func:`agrijax.calib.calibrate` compares them); a copy whose content differs is not measured
MEASURED_FILES: dict[str, str] = {
    "BRPI0202": "0603fe4cd726d8d478e85d2091b216cf51aa1f6ead88f96c94dd78cb52b11797",
    "FLSC8101": "028c2e16514a418e94fb5fdec1007ef17966cdef60d27662bf972b22da28dad3",
    "IBWA8301": "d98b65bdd63a8064edffc4395b6343491a39c1078a1178a12decedf7301e194f",
    "IUAF9901": "c00e08c566eb2a0d4f511132cce52ecdc57e70a904a63067e1eeebcab122eb43",
    "IUAF9902": "dc5216fd4e5c10919747015fadfae25278c8d802d2ea7d203a6bfb9926253154",
    "IUAF9903": "775314ff23dfb411e9b7c5c40613a6e94827597e9263ebe63a9f313dcd5d6aa3",
    "SIAZ9501": "f454c963e39a5e3612cb71f0f724c4a69a9625519176c4f9e7292060d3c7d72a",
    "SIAZ9601": "d9a0091708d4475b516062551ccd18bddd31f7b9e503842c75712555aaaceff2",
    "UFGA8201": "db554e3681f2250d6f682608310954849d541ec7dadf49136f06bcfff3231596",
}


def measured_file(filex: Path) -> bool:
    """Whether ``filex`` is a measured experiment file by content (:data:`MEASURED_FILES`), whatever its
    directory and line endings."""
    import hashlib

    from agrijax.calib.workflow import _normalised

    want = MEASURED_FILES.get(Path(filex).stem.upper())
    return want is not None and hashlib.sha256(_normalised(Path(filex))).hexdigest() == want


class NitrogenSoilWarning(UserWarning):
    """A season with ``nitrogen="ceres"`` outside the measurement: on the static soil
    (``soil="static"``), on a treatment that is not among :data:`MEASURED_RUNS`, or a scenario on another
    weather year or sowing date; the measured spread against DSSAT is in the message."""


def check_soil(soil: str) -> str:
    """``soil`` checked against :data:`SOILS` (:class:`ValueError` otherwise)."""
    if soil not in SOILS:
        raise ValueError(f"soil={soil!r}: one of {SOILS}")
    return soil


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


def _spread(m: dict[str, Any]) -> str:
    beyond = "; ".join(f"{k.replace('_t', ' t')} {v}" for k, v in m["beyond_2pct"].items())
    return (
        f"measured on {m['treatments']} DSSAT maize example treatments against dscsm048 with nitrogen on: "
        f"{m['within_2pct']} yields within 2 %, {m['within_0p1pct']} within 0.1 %"
        + (f"; beyond 2 %: {beyond}" if beyond else "")
    )


def warning_text(
    key: str, soil: str = "computed", shifted: bool = False, own_file: bool = True
) -> str | None:
    """The message of :class:`NitrogenSoilWarning` for the treatment ``key`` (``EXP_tNN``) on the soil
    ``soil``, ``None`` for a measured treatment's own season on the computed soil; ``shifted``: scenarios
    of ``key`` on other weather years or sowing dates (only the treatment's own season is measured);
    ``own_file``: the experiment file is the measured one by content (:func:`measured_file`; a modified
    copy is not measured)."""
    m = MEASURED[check_soil(soil)]
    if not own_file and key in MEASURED_RUNS:
        name = key.split("_t")[0]
        return (
            f"{key}: the experiment file differs from the measured DSSAT example {name} (a modified copy), "
            f"so its seasons are not among the runs nitrogen='ceres' is measured on; {_spread(m)}"
        )
    if soil == "static":
        text = (
            f"{key}: soil='static' keeps the soil's bulk density, water limits and KG2PPM at the soil "
            "file's values, where DSSAT moves them with the soil organic matter (SOILDYN); " + _spread(m)
        )
        if shifted:
            return text + f". The scenarios of {key} on other weather years or sowing dates are not measured"
        if key in m["beyond_2pct"]:
            return text + f". {key} is one of them"
        if key not in MEASURED_RUNS:
            return text + f". {key} is not among the measured treatments"
        return text
    if shifted:
        return (
            f"{key}: the scenarios on other weather years or sowing dates are not among the runs "
            f"nitrogen='ceres' is measured on (only the treatment's own season is); {_spread(m)}"
        )
    if key not in MEASURED_RUNS:
        return f"{key}: not among the treatments nitrogen='ceres' is measured on; {_spread(m)}"
    return None


def inputs(filex: Path, trno: int, data: Path, extend_days: int, soil: str = "computed") -> Any:
    """The nitrogen run's inputs of treatment ``trno`` of ``filex`` from the public files under the
    DSSAT data root ``data`` (``example_data``, ``Data``): :func:`~agrijax.sites.ceres_n_free_run.
    ceres_n_free_run_inputs` without a DSSAT run, on the soil ``soil`` (:data:`SOILS`: ``SOILDYN``
    computed in the day, or the soil file's static soil), with ``extend_days`` real days after the
    season."""
    from agrijax.sites.ceres_n_free_run import ceres_n_free_run_inputs

    return ceres_n_free_run_inputs(
        filex, trno, None, None, engine=data, soilprop=check_soil(soil), extend_days=extend_days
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

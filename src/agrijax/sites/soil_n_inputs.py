"""Host-side: the soil-nitrogen inputs of a DSSAT-CSM v4.8.6.0 treatment, the records
:class:`~agrijax.iface.nitrogen.SoilNInitial` and :class:`~agrijax.iface.nitrogen.SoilNAdditions` of
the inorganic-nitrogen slot, built from the FileX, the soil file and the engine's standard data
(NumPy, no traced code: placement is not differentiated).

* :class:`SoilNInitial`: the initial ``NO3``/``NH4`` as ``SoilNi_init`` reads them and ``PH``, ``CEC``,
  ``ADCOEF``, ``OC`` of ``SOILDYN`` (:mod:`agrijax.io.dssat.native_n`; an ``OC`` below 1e-3 % is
  ``SOILDYN``'s texture estimate, S/SoilUtilities/SOILDYN.for:674-711).
* The run switch ``NSWITCH`` (FileX ``NSWIT``, the last character of the column read ``I1``,
  IPSIM.for:263-265, :1002; one at or below 0 is set to 1, :719-721): the values that change the
  soil-nitrogen chemistry (5, 6: SOILNI.for:662, :742; 7: the flood chemistry, FCHEM.for:291; 8:
  OXLAYER.for:352-354) are refused.
* :class:`SoilNAdditions`: the fertiliser placement of ``Fert_Place`` (Management/Fert_Place.for:42)
  day by day -- the mixing efficiency and the layer fractions of ``FertLayers`` (:671) and the
  additions of ``FertApply`` (:870) for the methods AP001-AP004, AP007, AP009 on a field without
  flood water, the materials' NO3 / NH4 / urea shares of ``FERCH048.SDA`` (:379-381), ``FERTDAY``
  (:433-435), ``FERTYPE`` (:366) and the season switch ``UNINCO`` (false at the season start, :266;
  true from the first application with a mixing efficiency below 0.98, :748-749) -- and the urea
  window and ``LFD10`` of ``SoilNi`` (Soil/Inorganic_N/SOILNI.for): an application with urea above
  1e-4 kg ha-1 in a layer sets ``IUON`` and ``IUOF``, the day of year 21 days later (``INCDAT``,
  ``YR_DOY``, :367-370; a later urea application moves it); the remaining urea turns into ammonium on
  the day whose day of year is ``IUOF`` (the year is not compared, :432-433) and ``IUON`` is cleared
  (:442); ``IUOF = 0`` and ``IUON`` false at the season start (:267-268); ``LFD10 = YRSIM`` at the
  season start (:309) and 10 days after each fertiliser day from that day on (``INCYD``, :390).

The layers are the season-start ones: ``Fert_Place`` reads the day's ``DLAYR``, which the organic
matter update of ``SOILDYN`` changes by a fraction of a millimetre (SOILDYN.for:1077-1100), so the
layer fractions of an incorporated application late in the season may differ by REAL*4 units.
Refused (``NotImplementedError``): what :func:`agrijax.io.dssat.native_management.unsupported_features`
lists with ``nitrogen="ceres"`` (automatic fertilisation, other methods, inhibitors, controlled
release, two applications on one day, applied residues, an initial surface residue left on the
surface ...). Reference: DSSAT-CSM v4.8.6.0 (BSD-3); file, line and routine are cited, the source is
not reproduced.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.core.coefficients import Coefficients, Provenance, coef
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial
from agrijax.io.dssat.filex import read_filex
from agrijax.io.dssat.native_management import treatment_levels, unsupported_features
from agrijax.io.dssat.native_n import (
    FertilizerApplication,
    FertilizerMaterial,
    fertilizer_applications,
    fertilizer_option,
    initial_mineral_n,
    read_fertilizer_materials,
    soil_n_properties,
    sol_n_columns,
    yrdoy_add,
)
from agrijax.io.dssat.native_soil import NL, NativeSoil
from agrijax.io.dssat.observed import y4k_date
from agrijax.io.dssat.sol import SoilProfile, read_sol_profile

__all__ = [
    "DSSAT_FERT_PLACE",
    "FertPlaceCoefficients",
    "FertPlacement",
    "default_fertilizer_file",
    "fert_layers",
    "fert_place",
    "idlayr",
    "soil_n_inputs",
    "urea_window",
]

REF = "dssat-4.8.6.0"
FERT_PLACE = "Management/Fert_Place.for"
SOILNI = "Soil/Inorganic_N/SOILNI.for"
_F = np.float32


def _p(file_line: str, routine: str, note: str = "") -> Provenance:
    return Provenance.at(REF, file_line, routine=routine, note=note)


class FertPlaceCoefficients(Coefficients):
    """The constants of the fertiliser placement, the urea window and the organic-carbon check (module
    docstring)."""

    mixing_surface: float = coef(
        0.0,
        "-",
        "mixing efficiency of a surface application (AP001, AP003; FME(1))",
        _p(f"{FERT_PLACE}:724", "FertLayers"),
        calibrate=False,
    )
    mixing_incorporated: float = coef(
        1.0,
        "-",
        "mixing efficiency of an incorporated or deep application (AP002, AP004, AP007, AP009; FME(10))",
        _p(f"{FERT_PLACE}:724", "FertLayers"),
        calibrate=False,
    )
    uninco_mixing: float = coef(
        0.98,
        "-",
        "an application mixed less than this leaves fertiliser unincorporated (UNINCO)",
        _p(f"{FERT_PLACE}:748", "FertLayers"),
        calibrate=False,
    )
    deep_layer_min: int = coef(
        2,
        "-",
        "the shallowest layer of a deep placement (a depth inside layer 1 is forced into layer 2)",
        _p(f"{FERT_PLACE}:797", "FertLayers"),
        static=True,
    )
    whole_layer: float = coef(
        1.0,
        "-",
        "the fraction of a surface or deep application in its one layer",
        _p(f"{FERT_PLACE}:759", "FertLayers"),
        calibrate=False,
    )
    applied_min: float = coef(
        1.0e-3,
        "kg ha-1",
        "an application with N, P and K at or below this is not applied (no FERTDAY)",
        _p(f"{FERT_PLACE}:433", "Fert_Place"),
        calibrate=False,
    )
    percent: float = coef(
        100.0,
        "%",
        "percent to fraction of the NO3 / NH4 / urea shares",
        _p(f"{FERT_PLACE}:379", "Fert_Place"),
        calibrate=False,
    )
    flood_min: float = coef(
        1.0e-4,
        "mm",
        "flood water below this sends the surface share to the oxidation layer and layer 1",
        _p(f"{FERT_PLACE}:911", "FertApply"),
        calibrate=False,
    )
    urea_min: float = coef(
        1.0e-4,
        "kg ha-1",
        "urea added to a layer above this opens the urea window (IUON)",
        _p(f"{SOILNI}:367", "SOILNI"),
        calibrate=False,
    )
    urea_window_days: int = coef(
        21,
        "d",
        "days from a urea application to the flush of the remaining urea (IUOF)",
        _p(f"{SOILNI}:369", "SOILNI"),
        static=True,
    )
    lfd10_days: int = coef(
        10,
        "d",
        "days after a fertiliser day of LFD10 (hourly oxidation-layer chemistry before it)",
        _p(f"{SOILNI}:390", "SOILNI"),
        static=True,
    )


DSSAT_FERT_PLACE = FertPlaceCoefficients()

#: ``NSWITCH`` values that change the soil-nitrogen chemistry (SOILNI.for:662, :742; FCHEM.for:291;
#: OXLAYER.for:352), none of them ported (10 of Flood_Chem.for:205 does not fit the ``I1`` field)
_NSWITCH_UNPORTED = (5, 6, 7, 8)

#: methods by placement (``FertLayers``, Mg/Fert_Place.for:742-743, 756-783)
_SURFACE = (1, 3)
_INCORPORATED = (2, 4)
_DEEP = (7, 9)


# ------------------------------------------------------------------------ FertLayers / FertApply
def idlayr(dlayr: np.ndarray, nlayr: int, fdepth: np.float32) -> int:
    """Host-side: ``IDLAYR`` (Mg/Fert_Place.for:954-976): the first layer (1-based) whose bottom is at
    or below ``fdepth``, the last layer when none is."""
    depth = _F(0.0)
    for k in range(nlayr):
        depth = _F(depth + dlayr[k])
        if fdepth <= depth:
            return k + 1
    return nlayr


def fert_layers(
    dlayr: np.ndarray,
    nlayr: int,
    ferdepth: np.float32,
    metfer: int,
    c: FertPlaceCoefficients = DSSAT_FERT_PLACE,
) -> tuple[np.float32, int, np.ndarray]:
    """Host-side: ``FertLayers`` (Mg/Fert_Place.for:671-858) for the methods of
    :data:`agrijax.io.dssat.native_n.PLACED_METHODS`: ``(FMIXEFF, KMAX, PROF)``, ``PROF`` the
    ``REAL*4`` fraction of the soil share in each of the ``NL`` layers."""
    prof = np.zeros(NL, dtype=_F)
    if metfer in _SURFACE:  # :742, :756-759
        prof[0] = _F(c.whole_layer)
        return _F(c.mixing_surface), 1, prof
    if metfer in _INCORPORATED:  # :743, :761-781
        kmax = idlayr(dlayr, nlayr, ferdepth)
        if kmax == 1:
            prof[0] = _F(c.whole_layer)
        else:
            cumdep = _F(dlayr[0])
            prof[0] = _F(dlayr[0] / ferdepth)
            for k in range(1, kmax):
                cumdep = _F(cumdep + dlayr[k])
                if ferdepth <= cumdep:
                    prof[k] = _F(_F(ferdepth - _F(cumdep - dlayr[k])) / ferdepth)
                else:
                    prof[k] = _F(dlayr[k] / ferdepth)
        # the reshaping of :816-834 needs FMIXEFF < 0.95, which these methods never have
        return _F(c.mixing_incorporated), kmax, prof
    if metfer in _DEEP:  # :743, :783-801
        kd = max(idlayr(dlayr, nlayr, ferdepth), int(c.deep_layer_min))
        prof[kd - 1] = _F(c.whole_layer)
        return _F(c.mixing_incorporated), kd, prof
    raise NotImplementedError(f"fertiliser method AP{metfer:03d} is not ported")


@dataclass(frozen=True)
class FertPlacement:
    """``Fert_Place``'s ``FERTDATA`` of every simulated day (``REAL*4``; layers padded to ``NL``)."""

    add_no3: np.ndarray
    add_nh4: np.ndarray
    add_urea: np.ndarray
    add_oxu: np.ndarray
    add_oxh4: np.ndarray
    add_oxn3: np.ndarray
    fert_day: np.ndarray
    fertype: np.ndarray
    uninco: np.ndarray


def fert_place(
    applications: Sequence[FertilizerApplication],
    days: Sequence[int],
    materials: Mapping[int, FertilizerMaterial],
    dlayr: np.ndarray,
    nlayr: int,
    *,
    flood: float = 0.0,
    c: FertPlaceCoefficients = DSSAT_FERT_PLACE,
) -> FertPlacement:
    """Host-side: ``Fert_Place`` RATE (Mg/Fert_Place.for:316-460, ``FertApply`` :870-925) on each of
    ``days`` for ``applications`` (one per day at most: :func:`fertilizer_applications`'s order), on
    the layer thicknesses ``dlayr`` [cm] of ``nlayr`` layers without flood water."""
    if abs(_F(flood)) >= _F(c.flood_min):
        raise NotImplementedError("fertiliser on flood water (FLOODN) is not ported")
    n = len(days)
    pos = {int(d): i for i, d in enumerate(days)}
    dl = np.zeros(NL, dtype=_F)
    dl[:nlayr] = np.asarray(dlayr, dtype=_F)[:nlayr]
    out = FertPlacement(
        add_no3=np.zeros((n, NL), dtype=_F),
        add_nh4=np.zeros((n, NL), dtype=_F),
        add_urea=np.zeros((n, NL), dtype=_F),
        add_oxu=np.zeros(n, dtype=_F),
        add_oxh4=np.zeros(n, dtype=_F),
        add_oxn3=np.zeros(n, dtype=_F),
        fert_day=np.zeros(n, dtype=bool),
        fertype=np.zeros(n, dtype=np.int32),
        uninco=np.zeros(n, dtype=bool),
    )
    by_day: dict[int, FertilizerApplication] = {}
    for a in applications:
        if a.yrdoy in by_day:
            raise NotImplementedError(f"two fertiliser applications on {a.yrdoy} (same-day placement)")
        by_day[a.yrdoy] = a
    uninco = False  # :266
    fertype = 0
    one = _F(1.0)
    hundred = _F(c.percent)
    for day, a in sorted(by_day.items()):
        if day not in pos:
            continue
        i = pos[day]
        m = materials[a.fertype]
        if m.nrl50 > 0 or m.uieff > 0 or m.nieff > 0:
            raise NotImplementedError(f"fertiliser FE{a.fertype:03d}: controlled release or inhibitor")
        fertype = a.fertype  # :366
        if m.has_n:  # :375-388
            fernit = a.anfer
            ferno3 = _F(_F(a.anfer * m.no3_pct) / hundred)
            fernh4 = _F(_F(a.anfer * m.nh4_pct) / hundred)
            ferurea = _F(_F(a.anfer * m.urea_pct) / hundred)
        else:
            fernit = ferno3 = fernh4 = ferurea = _F(0.0)
        ferphos = a.apfer if m.has_p else _F(0.0)
        ferpot = a.akfer if m.has_k else _F(0.0)
        out.fertype[i:] = fertype
        tiny = _F(c.applied_min)
        if not (fernit > tiny or ferphos > tiny or ferpot > tiny):
            continue
        out.fert_day[i] = True  # :435
        fmix, kmax, prof = fert_layers(dl, nlayr, a.ferdep, a.metfer, c)
        if fmix < _F(c.uninco_mixing):  # :748-749
            uninco = True
        rest = _F(one - fmix)
        flood_no3, flood_nh4, flood_urea = (_F(v * rest) for v in (ferno3, fernh4, ferurea))  # :896-898
        for k in range(kmax):  # :901-907
            out.add_no3[i, k] = _F(out.add_no3[i, k] + _F(_F(ferno3 * fmix) * prof[k]))
            out.add_nh4[i, k] = _F(out.add_nh4[i, k] + _F(_F(fernh4 * fmix) * prof[k]))
            out.add_urea[i, k] = _F(out.add_urea[i, k] + _F(_F(ferurea * fmix) * prof[k]))
        # no flood: the surface share goes to the oxidation layer and to layer 1 (:911-922)
        out.add_oxu[i] = _F(out.add_oxu[i] + flood_urea)
        out.add_oxh4[i] = _F(out.add_oxh4[i] + flood_nh4)
        out.add_oxn3[i] = _F(out.add_oxn3[i] + flood_no3)
        out.add_urea[i, 0] = _F(out.add_urea[i, 0] + flood_urea)
        out.add_nh4[i, 0] = _F(out.add_nh4[i, 0] + flood_nh4)
        out.add_no3[i, 0] = _F(out.add_no3[i, 0] + flood_no3)
        if uninco:
            out.uninco[i:] = True
    return out


def urea_window(
    days: Sequence[int],
    add_urea: np.ndarray,
    fert_day: np.ndarray,
    nlayr: int,
    c: FertPlaceCoefficients = DSSAT_FERT_PLACE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host-side: ``(IUON, flush, LFD10)`` of each of ``days`` as ``SoilNi`` RATE holds them (module
    docstring): ``IUON`` as the hydrolysis reads it (SOILNI.for:523), ``flush`` where the day of year
    equals ``IUOF`` (:433), ``LFD10`` as passed to OXLAYER (:421)."""
    n = len(days)
    iuon_out = np.zeros(n, dtype=bool)
    flush = np.zeros(n, dtype=bool)
    lfd10_out = np.zeros(n, dtype=np.int32)
    iuon, iuof = False, 0  # :267-268
    lfd10 = int(days[0])  # :309, YRSIM
    for i, day in enumerate(int(d) for d in days):
        if fert_day[i]:  # :361-391
            if np.any(np.asarray(add_urea[i, :nlayr]) > _F(c.urea_min)):
                iuon = True
                iuof = yrdoy_add(day, int(c.urea_window_days)) % 1000
            lfd10 = yrdoy_add(day, int(c.lfd10_days))
        if day % 1000 == iuof:  # :432-442
            flush[i] = True
            iuon = False
        iuon_out[i] = iuon
        lfd10_out[i] = lfd10
    return iuon_out, flush, lfd10_out


# ------------------------------------------------------------------------ the records
def default_fertilizer_file(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Host-side: ``FERCH048.SDA`` of the DSSAT ``Data`` directory ``data_dir`` (default: the engine of
    :func:`agrijax.port.run_fortran.dscsm_paths`), ``StandardData/`` first."""
    if data_dir is None:
        from agrijax.port.run_fortran import dscsm_paths

        _, data = dscsm_paths()
    else:
        data = Path(data_dir)
    for p in (data / "StandardData" / "FERCH048.SDA", data / "FERCH048.SDA"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"FERCH048.SDA not found under {data}")


def _pad(v: np.ndarray) -> np.ndarray:
    out = np.zeros(NL, dtype=_F)
    out[: v.shape[0]] = v
    return out


def _yrplt(x: Mapping[str, Any], trno: int, first: int) -> int | None:
    tr = treatment_levels(x, trno)
    mp = int(tr.get("MP", 0) or 0)
    pl = x.get("PLANTING DETAILS", {}).get(mp) if mp else None
    if not pl:
        return None
    d = y4k_date(int(pl["PDATE"]), first_weather=first)
    return d.year * 1000 + d.timetuple().tm_yday


def _nswitch(x: Mapping[str, Any], trt: int) -> int:
    """``NSWITCH`` of treatment ``trt``: the last character of the ``NSWIT`` of its simulation-control
    level read ``I1`` (IPSIM.for:263-265, :1002; a blank reads 0), 1 without a level (IPSIM.for:141)
    or at or below 0 (IPSIM.for:719-721)."""
    lev = int(treatment_levels(x, trt).get("SM", 0) or 0)
    sc = (x.get("SIMULATION CONTROLS") or {}).get(lev) if lev > 0 else None
    raw = str(((sc or {}).get("METHODS") or {}).get("NSWIT", "") or "").strip()
    v = int(raw[-1]) if raw and raw[-1].isdigit() else 0
    return v if v > 0 else 1


def soil_n_inputs(
    filex: str | os.PathLike[str],
    trt: int,
    sol: SoilProfile | str | os.PathLike[str],
    layers: NativeSoil,
    *,
    days: Sequence[int],
    fertilizer_file: str | os.PathLike[str] | None = None,
    dtype: Any = None,
) -> tuple[SoilNInitial, SoilNAdditions]:
    """Host-side: the soil-nitrogen records of treatment ``trt`` of ``filex`` (module docstring).

    ``sol`` is the treatment's soil profile (read with ``dssat_spans=True``) or the ``.SOL`` file
    holding it, ``layers`` its DSSAT layers (:func:`agrijax.io.dssat.native_soil.native_soil`),
    ``days`` the simulated days (``YYYYDDD``, the first the simulation start), ``fertilizer_file``
    ``FERCH048.SDA`` (default :func:`default_fertilizer_file`); the records hold the ``REAL*4``
    values in ``dtype`` (default the run's float), layers padded to ``NL``."""
    fx = Path(filex)
    x = read_filex(fx)
    materials = read_fertilizer_materials(
        Path(fertilizer_file) if fertilizer_file else default_fertilizer_file()
    )
    bad = unsupported_features(x, trt, nitrogen="ceres", fertilizer_materials=materials)
    if bad:
        raise NotImplementedError(f"{fx.stem} treatment {trt}: " + "; ".join(bad))
    nswitch = _nswitch(x, trt)
    if nswitch in _NSWITCH_UNPORTED:
        raise NotImplementedError(f"{fx.stem} treatment {trt}: NSWITCH = {nswitch} is not ported")
    if isinstance(sol, SoilProfile):
        profile = sol
    else:
        fl = x["FIELDS"][int(treatment_levels(x, trt)["FL"])]
        pid = str(fl["ID_SOIL"]).strip().upper()
        found = read_sol_profile(Path(sol), pid, dssat_spans=True)
        if found is None:
            raise KeyError(pid)
        profile = found
    props = soil_n_properties(sol_n_columns(profile), layers)
    no3, nh4 = initial_mineral_n(x, trt, layers)
    dt = dtype if dtype is not None else jnp.result_type(float)
    as_dt = lambda v: jnp.asarray(np.asarray(v, dtype=_F), dtype=dt)  # noqa: E731
    initial = SoilNInitial(
        no3_init=as_dt(_pad(no3)),
        nh4_init=as_dt(_pad(nh4)),
        ph=as_dt(_pad(props.ph)),
        cec=as_dt(_pad(props.cec)),
        adcoef=as_dt(_pad(props.adcoef)),
        oc=as_dt(_pad(props.oc)),
    )
    dd = [int(d) for d in days]
    yrplt = _yrplt(x, trt, dd[0]) if fertilizer_option(x, trt) == "D" else None
    apps = fertilizer_applications(x, trt, dd, materials, yrplt=yrplt)
    nl = layers.nl
    fp = fert_place(apps, dd, materials, np.asarray(layers.dlayr, dtype=_F), nl)
    iuon, flush, lfd10 = urea_window(dd, fp.add_urea, fp.fert_day, nl)
    additions = SoilNAdditions(
        add_no3=as_dt(fp.add_no3),
        add_nh4=as_dt(fp.add_nh4),
        add_urea=as_dt(fp.add_urea),
        add_oxu=as_dt(fp.add_oxu),
        add_oxh4=as_dt(fp.add_oxh4),
        add_oxn3=as_dt(fp.add_oxn3),
        fert_day=jnp.asarray(fp.fert_day),
        fertype=jnp.asarray(fp.fertype, dtype=jnp.int32),
        uninco=jnp.asarray(fp.uninco),
        iuon=jnp.asarray(iuon),
        urea_flush=jnp.asarray(flush),
        lfd10=jnp.asarray(lfd10, dtype=jnp.int32),
    )
    return initial, additions

"""Host-side: the organic-matter inputs of a DSSAT-CSM v4.8.6.0 treatment, the records
:class:`~agrijax.iface.nitrogen.SoilOmInitial` and :class:`~agrijax.iface.nitrogen.SoilOmAdditions` of
the organic-matter slot, built from the FileX, the soil file and the engine's standard data (NumPy, no
traced code: placement is not differentiated).

* :class:`SoilOmInitial`: the initial residue of the previous crop as ``SoilOrg_init`` reads it, the
  ``IPSOIL`` chemistry (``RESCH048.SDA``) of the previous crop (``PRCHO``, ``PRCEL``, ``PRLIG``, ``RCN``;
  Soil/CERES_OrganicMatter/SoilOrg_init.for:152-155) and of the simulated crop, which ``SoilOrg`` gives
  the senesced matter (SoilOrg.for:244-254), and ``OC``, ``TOTN``, ``BD``, ``DMOD`` of ``SOILDYN``
  (:mod:`agrijax.io.dssat.native_n`).
* :class:`SoilOmAdditions`: the applied residues of ``OM_Place`` (Management/OM_Place.for:64) day by
  day (:func:`om_place`): on an application day (``RESID = R``: the date; ``D``: the days after
  planting, day 0 the planting day; OM_Place.for:343-350, the loop leaving at the first record dated
  after today, :395-397) the applications of the day are summed into the incorporated share
  ``RESSOL = RESIDUE RIP / 100`` and the surface share ``RESIDUE (1 - RIP / 100)`` with their nitrogen
  (``RESN / 100 RESIDUE``, :369-376; no depth: ``RIP = 0``, :363); the surface share is ``ResWt(0)``,
  the incorporated one is spread evenly over the depth of the day's last application (:424-452);
  ``CumResWt`` and ``CumResE(N)`` accumulate (:458-460); ``RESDAT`` is the day (:357). ``SoilOrg``
  takes the day's ``IPSOIL`` chemistry of the residue type (``PRCHO``, ``PRCEL``, ``PRLIG``, a negative
  lignin fraction 0.10, SoilOrg.for:375-381).

The layers are the season-start ones: ``OM_Place`` reads the day's ``DLAYR``, which the organic matter
update of ``SOILDYN`` changes by a fraction of a millimetre (SOILDYN.for:1077-1100). Refused
(``NotImplementedError``): what :func:`agrijax.io.dssat.native_management.unsupported_features` lists
with ``nitrogen="ceres"`` (an initial or applied residue with a surface share, ...; a fully
incorporated application is admitted). A layer without organic carbon takes ``SOILDYN``'s texture
estimate (SOILDYN.for:674-711, :func:`agrijax.io.dssat.native_n.soil_n_properties`). Reference:
DSSAT-CSM v4.8.6.0 (BSD-3); file, line and routine are cited, the source is not reproduced.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from agrijax.core.coefficients import Coefficients, Provenance, coef
from agrijax.iface.nitrogen import SoilOmAdditions, SoilOmInitial
from agrijax.io.dssat.filex import read_filex
from agrijax.io.dssat.native_management import treatment_levels, unsupported_features
from agrijax.io.dssat.native_n import (
    ResidueApplication,
    ResidueRow,
    initial_residue,
    ipsoil,
    read_fertilizer_materials,
    read_residue_table,
    residue_applications,
    residue_option,
    soil_n_properties,
    sol_n_columns,
)
from agrijax.io.dssat.native_soil import NL, NativeSoil
from agrijax.io.dssat.sol import SoilProfile, read_sol_profile
from agrijax.sites.soil_n_inputs import default_fertilizer_file

__all__ = [
    "DSSAT_OM_PLACE",
    "OmPlaceCoefficients",
    "OmPlacement",
    "default_residue_file",
    "om_place",
    "residue_layers",
    "soil_om_inputs",
]

REF = "dssat-4.8.6.0"
OM_PLACE = "Management/OM_Place.for"
SOILORG = "Soil/CERES_OrganicMatter/SoilOrg.for"
_F = np.float32


def _p(file_line: str, routine: str, statement: str) -> Provenance:
    return Provenance.at(REF, file_line, routine=routine, statement=statement)


class OmPlaceCoefficients(Coefficients):
    """The constants of the residue placement and of the residue chemistry ``SoilOrg`` takes (module
    docstring)."""

    pct: float = coef(
        100.0,
        "%",
        "percent per fraction of the incorporated share and the nitrogen content",
        _p(f"{OM_PLACE}:369", "OM_Place", "RESSOL  = RESSOL + RESIDUE(I) * RIP(I) / 100."),
        calibrate=False,
    )
    rdep_none: float = coef(
        0.001,
        "cm",
        "an application without a depth below this stays on the surface (RIP = 0)",
        _p(f"{OM_PLACE}:363", "OM_Place", "IF (RESDEP(I) .LT. 0.001) RIP(I) = 0."),
        calibrate=False,
    )
    ressol_min: float = coef(
        0.001,
        "kg ha-1",
        "incorporated residue (and depth) above which it is spread over the layers",
        _p(f"{OM_PLACE}:424", "OM_Place", "IF (RESSOL .GT. 0.001 .AND. RESDEPTH .GT. 0.001) THEN"),
        calibrate=False,
    )
    prlig_default: float = coef(
        0.10,
        "-",
        "lignin fraction SoilOrg takes for a residue type without one",
        _p(f"{SOILORG}:381", "SoilOrg", "IF (PRLIG < 0) PRLIG = 0.10"),
        calibrate=False,
    )


DSSAT_OM_PLACE = OmPlaceCoefficients()


@dataclass(frozen=True)
class OmPlacement:
    """``OMAData`` after ``OM_Place``'s RATE call of each day (``REAL*4``, ``[T]`` / ``[T, NL + 1]``,
    surface layer 0 first): ``res_day`` (``YRDOY == RESDAT``), ``res_wt``, ``res_n``, ``restype``
    (the number of the day's residue type, 0 without one), the season totals and the ``IPSOIL``
    fractions of the day's residue type."""

    res_day: np.ndarray
    res_wt: np.ndarray
    res_n: np.ndarray
    restype: np.ndarray
    cum_res_wt: np.ndarray
    cum_res_n: np.ndarray
    res_frac: np.ndarray


def residue_layers(
    dlayr: np.ndarray,
    nlayr: int,
    ressol: np.float32,
    resdepth: np.float32,
    c: OmPlaceCoefficients = DSSAT_OM_PLACE,
) -> np.ndarray:
    """The fraction of an incorporated residue in each layer: even over ``resdepth`` (OM_Place.for:
    424-452: ``(RESDEPTH - top) / RESDEPTH`` in the layer holding the depth, ``DLAYR / RESDEPTH``
    above it, nothing below; ``NL`` entries); all zero without a residue or a depth."""
    fr = np.zeros(NL, dtype=_F)
    if not (ressol > _F(c.ressol_min) and resdepth > _F(c.ressol_min)):
        return fr
    depth = _F(0.0)
    for k in range(nlayr):  # host-side placement, as Fert_Place's FertLayers
        hold = depth
        depth = _F(depth + _F(dlayr[k]))
        fr[k] = _F(_F(resdepth - hold) / resdepth) if resdepth <= depth else _F(_F(dlayr[k]) / resdepth)
        if depth >= resdepth:
            break
    return fr


def om_place(
    apps: Sequence[ResidueApplication],
    iresi: str,
    days: Sequence[int],
    dlayr: np.ndarray,
    nlayr: int,
    table: Sequence[ResidueRow],
    *,
    yrplt: int | None = None,
    c: OmPlaceCoefficients = DSSAT_OM_PLACE,
) -> OmPlacement:
    """Host-side: ``OMAData`` of each simulated day (module docstring) for the applications ``apps`` of
    :func:`~agrijax.io.dssat.native_n.residue_applications`; ``dlayr`` the season-start layers."""
    from agrijax.io.dssat.native_n import _as_date

    n = len(days)
    res_day = np.zeros(n, dtype=bool)
    res_wt = np.zeros((n, NL + 1), dtype=_F)
    res_n = np.zeros((n, NL + 1), dtype=_F)
    restype = np.zeros(n, dtype=np.int32)
    cum_wt = np.zeros(n, dtype=_F)
    cum_n = np.zeros(n, dtype=_F)
    frac = np.zeros((n, 3), dtype=_F)
    cw, cn = _F(0.0), _F(0.0)
    pct = _F(c.pct)
    one = _F(1.0)
    if iresi == "D" and yrplt is None and apps:
        raise ValueError("RESID = D needs the planting day")
    for t, day in enumerate(int(d) for d in days):
        ressol = ressrf = ressoln = ressrfn = _F(0.0)
        resdepth = _F(0.0)
        rtype = ""
        today = False
        dap = max(0, (_as_date(day) - _as_date(yrplt)).days) if yrplt is not None else 0
        for a in apps:
            hit = (iresi == "R" and day == a.resday) or (
                iresi == "D" and ((a.resday != 0 and dap == a.resday) or (a.resday == 0 and day == yrplt))
            )
            if hit:
                today = True
                rip = _F(0.0) if a.resdep < _F(c.rdep_none) else a.rip
                share = _F(rip / pct)
                ressol = _F(ressol + _F(_F(a.residue * rip) / pct))
                ressrf = _F(ressrf + _F(a.residue * _F(one - share)))
                resnit = _F(_F(a.resn / pct) * a.residue)
                ressoln = _F(ressoln + _F(_F(resnit * rip) / pct))
                ressrfn = _F(ressrfn + _F(resnit * _F(one - share)))
                resdepth = a.resdep
                rtype = a.restype
            elif (iresi == "R" and a.resday > day) or (iresi == "D" and a.resday > dap):
                break
        res_wt[t, 0] = ressrf
        res_n[t, 0] = ressrfn
        fr = residue_layers(np.asarray(dlayr, _F), nlayr, ressol, resdepth, c)
        res_wt[t, 1:] = (ressol * fr[:NL]).astype(_F)
        res_n[t, 1:] = (ressoln * fr[:NL]).astype(_F)
        cw = _F(_F(cw + ressol) + ressrf)
        cn = _F(_F(cn + ressoln) + ressrfn)
        cum_wt[t], cum_n[t] = cw, cn
        if today:
            res_day[t] = True
            restype[t] = int(rtype[2:5])
            chem = ipsoil(table, restype=rtype)
            prlig = _F(c.prlig_default) if chem.prlig < 0 else chem.prlig
            frac[t] = (chem.prcho, chem.prcel, prlig)
    return OmPlacement(res_day, res_wt, res_n, restype, cum_wt, cum_n, frac)


def default_residue_file(data_dir: str | os.PathLike[str] | None = None) -> Path | None:
    """Host-side: ``RESCH048.SDA`` of the DSSAT ``Data`` directory ``data_dir`` (default: the engine of
    :func:`agrijax.port.run_fortran.dscsm_paths`), ``StandardData/`` first; ``None`` when there is none
    (``IPSOIL``'s built-in defaults are used then)."""
    if data_dir is None:
        from agrijax.port.run_fortran import dscsm_paths

        _, data = dscsm_paths()
    else:
        data = Path(data_dir)
    for p in (data / "StandardData" / "RESCH048.SDA", data / "RESCH048.SDA"):
        if p.is_file():
            return p
    return None


def _pad(v: np.ndarray) -> np.ndarray:
    out = np.zeros(NL, dtype=_F)
    out[: v.shape[0]] = v
    return out


def soil_om_inputs(
    filex: str | os.PathLike[str],
    trt: int,
    sol: SoilProfile | str | os.PathLike[str],
    layers: NativeSoil,
    *,
    days: Sequence[int],
    crop: str,
    residue_file: str | os.PathLike[str] | None = None,
    fertilizer_file: str | os.PathLike[str] | None = None,
    yrplt: int | None = None,
    dtype: Any = None,
) -> tuple[SoilOmInitial, SoilOmAdditions]:
    """Host-side: the organic-matter records of treatment ``trt`` of ``filex`` (module docstring).

    ``sol`` is the treatment's soil profile (read with ``dssat_spans=True``) or the ``.SOL`` file holding
    it, ``layers`` its DSSAT layers, ``days`` the simulated days (``YYYYDDD``, the first the simulation
    start), ``crop`` the simulated crop's code (``CONTROL % CROP``; required: no crop is assumed),
    ``residue_file`` ``RESCH048.SDA``
    (default :func:`default_residue_file`), ``fertilizer_file`` ``FERCH048.SDA`` for the refusals of the
    nitrogen inputs (default: the engine's), ``yrplt`` the planting day (needed for ``RESID = D``); the
    records hold the ``REAL*4`` values in ``dtype`` (default the run's float), layers padded to ``NL``."""
    fx = Path(filex)
    x = read_filex(fx)
    materials = read_fertilizer_materials(
        Path(fertilizer_file) if fertilizer_file else default_fertilizer_file()
    )
    bad = unsupported_features(x, trt, nitrogen="ceres", fertilizer_materials=materials)
    if bad:
        raise NotImplementedError(f"{fx.stem} treatment {trt}: " + "; ".join(bad))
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
    nl = layers.nl
    rf = residue_file if residue_file is not None else default_residue_file()
    table = read_residue_table(Path(rf) if rf is not None else None)
    ini = initial_residue(x, trt)
    prev = ipsoil(table, crop=ini.prev_crop)
    sen = ipsoil(table, crop=crop)
    dt = dtype if dtype is not None else jnp.result_type(float)
    as_dt = lambda v: jnp.asarray(np.asarray(v, dtype=_F), dtype=dt)  # noqa: E731
    initial = SoilOmInitial(
        icrt=as_dt(ini.icrt), icnod=as_dt(ini.icnod), icres=as_dt(ini.icres), icren=as_dt(ini.icren),
        icrip=as_dt(ini.icrip), icrid=as_dt(ini.icrid), init_frac=as_dt([prev.prcho, prev.prcel, prev.prlig]),
        init_rcn=as_dt(prev.rcn), sen_frac=as_dt([sen.prcho, sen.prcel, sen.prlig]), oc=as_dt(_pad(props.oc)),
        totn=as_dt(_pad(props.totn)), bd=as_dt(_pad(props.bd)), dmod=as_dt(props.dmod),
    )  # fmt: skip
    dd = [int(d) for d in days]
    iresi = residue_option(x, trt)
    apps = residue_applications(x, trt, table, first_day=dd[0])
    om = om_place(apps, iresi, dd, np.asarray(layers.dlayr, dtype=_F), nl, table, yrplt=yrplt)
    additions = SoilOmAdditions(
        res_day=jnp.asarray(om.res_day), res_wt=as_dt(om.res_wt), res_n=as_dt(om.res_n),
        res_frac=as_dt(om.res_frac), restype=jnp.asarray(om.restype, dtype=jnp.int32),
        cum_res_wt=as_dt(om.cum_res_wt), cum_res_n=as_dt(om.cum_res_n),
    )  # fmt: skip
    return initial, additions

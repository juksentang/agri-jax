"""The CERES-Maize crop module of the nitrogen day: the maize entries and the plant nitrogen entries in
DSSAT's order, bound to :class:`~.n_state.CeresMaizeNState`.

``MZ_CERES`` (``DYNAMIC = INTEGR``) runs ``MZ_PHENOL`` (MZ_CERES.for:638), ``MZ_GROSUB`` (:661) and
``MZ_ROOTGR`` (:740); inside ``MZ_GROSUB`` the nitrogen code sits before and after the growth. The
entries, in order (:data:`N_CROP_ENTRIES`; ``{slot}`` is the crop slot):

====  =======================================  ==============================  =====================
step  entry                                    process                         DSSAT (MZ_GROSUB.for)
====  =======================================  ==============================  =====================
5     ``crops.{slot}.phenology``               ``ceres_phenology``             MZ_PHENOL
5     ``crops.{slot}.stress``                  ``ceres_stress``                :1050-1112
6     ``crops.{slot}.n_conc``                  ``ceres_n_conc``                :924-1034
7     ``n_supply.{slot}.ceres_maize_nfacto``   the P10 producer (assembly's)   :1039-1048
8     ``crops.{slot}.growth``                  ``ceres_growth_nstress_replay`` growth
9     ``crops.{slot}.n_tissue``                ``ceres_n_tissue``              :1527-1583, 1712-1741
10    ``crops.{slot}.n_uptake``                ``ceres_n_uptake``              :1771 (MZ_NUPTAK)
11    ``crops.{slot}.n_floor``                 ``ceres_n_floor``               :1792
12    ``crops.{slot}.roots``                   ``ceres_roots_soil_n``          MZ_ROOTGR
13    ``crops.{slot}.publish``                 ``ceres_publish``               MZ_CERES outputs
====  =======================================  ==============================  =====================

The growth is the ``nstress_replay`` variant (the ``port_crop_n`` computation): it reads P10, which
the computed producer of step 7 writes from the morning's tissue nitrogen. The adapters of the day
(``n_remap_in``: P19 -> P20, ``publish_n_uptake``: P21 -> P22), the soil nitrogen and the day
assembly are not here; :func:`n_crop_entries` and :func:`n_crop_state` give the bound entries and
the initial global state of this module for an assembly or a test.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

from agrijax.core.ports import Binding, bind
from agrijax.core.process import Process
from agrijax.iface.crop import CropNIn
from agrijax.iface.nitrogen import CropNFactor, CropTissueN

from .growth import ceres_growth_nstress_replay, ceres_stress
from .model import ceres_publish
from .n_state import N_PORTS, CeresMaizeNParams, CeresMaizeNState
from .n_tissue import ceres_n_conc, ceres_n_floor, ceres_n_tissue
from .n_uptake import ceres_n_uptake
from .phenology import ceres_phenology
from .roots_n import ceres_roots_soil_n

__all__ = [
    "CROP_PORTS",
    "NFACTO_PORTS",
    "N_CROP_ENTRIES",
    "NEntry",
    "n_crop_entries",
    "n_crop_state",
]

#: the ports of the nitrogen crop state and their global paths (P1, P2, P9, P10 and the nitrogen ports)
CROP_PORTS: dict[str, str] = {
    "water_in": "iface.crop_water.{slot}",
    "root_out": "iface.root.{slot}",
    "snow_in": "iface.snow",
    "n_in": "iface.crop_n.{slot}",
    **N_PORTS,
}
#: the ports of the computed P10 producer
NFACTO_PORTS: dict[str, str] = {
    "tissue_n_in": "iface.crop_tissue_n.{slot}",
    "n_out": "iface.crop_n.{slot}",
    "nfac_out": "iface.crop_nfac.{slot}",
}


class NEntry(NamedTuple):
    """One entry of the module: its name (``{slot}`` the crop slot), process (``None``: the P10
    producer, given by the assembly) and own subtree."""

    name: str
    process: Process | None
    own: str


#: the entries in the order of the day (doc table of the module docstring)
N_CROP_ENTRIES: tuple[NEntry, ...] = (
    NEntry("crops.{slot}.phenology", ceres_phenology, "crops.{slot}"),
    NEntry("crops.{slot}.stress", ceres_stress, "crops.{slot}"),
    NEntry("crops.{slot}.n_conc", ceres_n_conc, "crops.{slot}"),
    NEntry("n_supply.{slot}.ceres_maize_nfacto", None, "n_supply.{slot}"),
    NEntry("crops.{slot}.growth", ceres_growth_nstress_replay, "crops.{slot}"),
    NEntry("crops.{slot}.n_tissue", ceres_n_tissue, "crops.{slot}"),
    NEntry("crops.{slot}.n_uptake", ceres_n_uptake, "crops.{slot}"),
    NEntry("crops.{slot}.n_floor", ceres_n_floor, "crops.{slot}"),
    NEntry("crops.{slot}.roots", ceres_roots_soil_n, "crops.{slot}"),
    NEntry("crops.{slot}.publish", ceres_publish, "crops.{slot}"),
)


def _fill(paths: dict[str, str], slot: str) -> dict[str, str]:
    return {k: v.format(slot=slot) for k, v in paths.items()}


def n_crop_entries(
    nfacto: Process,
    slot: str = "maize",
    *,
    params: str | None = None,
    forcing: str | None = None,
    nfacto_params: str | None = None,
) -> list[tuple[str, Process]]:
    """``[(entry name, bound process), ...]`` of :data:`N_CROP_ENTRIES` for crop slot ``slot``: the
    crop entries bound at ``crops.<slot>`` with :data:`CROP_PORTS`, the P10 producer ``nfacto`` at
    ``n_supply.<slot>`` with :data:`NFACTO_PORTS`. ``params`` / ``forcing`` select the crop's
    parameter and forcing subtrees, ``nfacto_params`` the producer's (``None``: the whole params,
    which a producer that falls back to its defaults on ``None`` should not be given)."""
    out: list[tuple[str, Process]] = []
    for e in N_CROP_ENTRIES:
        name = e.name.format(slot=slot)
        own = e.own.format(slot=slot)
        if e.process is None:
            proc = bind(nfacto, own=own, ports=_fill(NFACTO_PORTS, slot), params=nfacto_params, name=name)
        else:
            proc = bind(
                e.process, own=own, ports=_fill(CROP_PORTS, slot), params=params, forcing=forcing, name=name
            )
        out.append((name, proc))
    return out


def n_crop_state(
    params: CeresMaizeNParams,
    slot: str = "maize",
    n_crop: int = 1,
    dtype: Any = None,
    *,
    pest_damage: bool = False,
) -> dict[str, Any]:
    """``{global path: subtree}`` of the module's initial state for :func:`agrijax.core.ports.compose`:
    the crop at ``crops.<slot>`` (``CeresMaizeNState.initial(..., nitrogen=True)``) with each port's
    initial record at its path, and the P10 and PN6 records. The P10 producer's own subtree
    (``n_supply.<slot>``) is the caller's. ``pest_damage=True`` (a run DSSAT would apply pest damage
    to) is refused, as in :meth:`CeresMaizeNState.initial`."""
    s0 = CeresMaizeNState.initial(params, n_crop, dtype, nitrogen=True, pest_damage=pest_damage)
    crop = Binding(f"crops.{slot}", tuple(_fill(CROP_PORTS, slot).items())).entries(s0)
    dt = s0.growth.lai.dtype
    crop[f"iface.crop_n.{slot}"] = CropNIn.initial(n_crop, dt)
    crop[f"iface.crop_nfac.{slot}"] = CropNFactor.initial(n_crop, dt)
    crop[f"iface.crop_tissue_n.{slot}"] = CropTissueN.zeros(n_crop, dt)
    return crop

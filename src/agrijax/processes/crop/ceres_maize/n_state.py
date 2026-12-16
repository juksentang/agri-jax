"""The CERES-Maize crop state with plant nitrogen: :class:`CeresNState` (the tissue nitrogen leaf),
:class:`CeresMaizeNState` (the crop state with that leaf and the nitrogen ports) and
:class:`CeresMaizeNParams` (the crop parameters with the nitrogen coefficients).

``CeresMaizeNState`` is a subclass of :class:`~.state.CeresMaizeState`: every field of the
nitrogen-off crop, in the same order and with the same values from :meth:`CeresMaizeNState.initial`,
followed by the leaf ``n`` and six ports. It is bound only in the nitrogen day
(:mod:`~.n_model`); ``state.py`` is not changed and the nitrogen-off maize day never sees it. The
ports (the records of :mod:`agrijax.iface.crop` and :mod:`agrijax.iface.nitrogen`):

* ``soil_n_in`` (P20, :class:`~agrijax.iface.crop.CropSoilNIn`, ``iface.crop_soil_n.<slot>``): the
  soil mineral nitrogen on the crop layers [kg ha-1], read by ``n_uptake`` and ``roots``, which form
  the concentrations the CERES-Maize routines read (``MZ_NUPTAK.for:130-131``, ``MZ_ROOTS.for:153``)
  as the soil INTEGR does, ``NO3 = SNO3 KG2PPM`` (``SOILNI.for:926-927``, :func:`~.n_uptake.soil_n_ppm`);
* ``soil_n_conc_in`` (PN7, :class:`~agrijax.iface.nitrogen.SoilNConc`): ``NO3``, ``NH4`` [ppm] and
  ``KG2PPM`` after today's soil INTEGR; the crop reads only ``kg2ppm``;
* ``nfac_in`` (PN6, :class:`~agrijax.iface.nitrogen.CropNFactor`): ``NFAC`` and the ``NPOOL``
  intermediates of the computed P10 producer;
* ``n_uptake_out`` (P21, :class:`~agrijax.iface.crop.CropNUptake`): ``UNO3``, ``UNH4``;
* ``residue_out`` (P18, :class:`~agrijax.iface.crop.CropResidueOut`): the root senescence
  ``SENESCE`` of ``MZ_NUPTAK``;
* ``tissue_n_out`` (PN4, :class:`~agrijax.iface.nitrogen.CropTissueN`): the morning's tissue
  nitrogen for ``n_supply`` and the crop's later nitrogen entries.

The inherited ``n_in`` port (P10) carries ``NSTRES``, ``AGEFAC``, ``NDEF3``, ``NPOOL``.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); this code is translated from
its source code (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any, cast

import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.state import State, field
from agrijax.iface.crop import CropNIn, CropNUptake, CropResidueOut, CropSoilNIn
from agrijax.iface.nitrogen import CropNFactor, CropTissueN, SoilNConc

from .n_coefficients import DSSAT_N_COEFFICIENTS, CeresNCoefficients
from .state import CeresMaizeParams, CeresMaizeState

__all__ = ["N_PORTS", "CeresMaizeNParams", "CeresMaizeNState", "CeresNState"]

_C = ("n_crop",)

#: the nitrogen ports of :class:`CeresMaizeNState` and their global paths (``{slot}``: the crop slot)
N_PORTS: dict[str, str] = {
    "soil_n_in": "iface.crop_soil_n.{slot}",
    "soil_n_conc_in": "iface.soil_n_conc",
    "nfac_in": "iface.crop_nfac.{slot}",
    "n_uptake_out": "iface.n_uptake.{slot}",
    "residue_out": "iface.crop_residue.{slot}",
    "tissue_n_out": "iface.crop_tissue_n.{slot}",
}


class CeresNState(State):
    """Tissue nitrogen of each crop (``MZ_GROSUB`` / ``MZ_NUPTAK``), per plant, two pre-growth values
    the post-growth uptake reads, and the season's nitrogen uptake.

    ``pcarb`` and ``ptf`` are written by
    ``n_conc`` before growth and read by ``n_uptake`` after it: ``MZ_NUPTAK`` (MZ_GROSUB.for:1767-1771)
    reads ``PCARB`` of :1129 (computed from the pre-growth ``LAI``) and the ``PTF`` of the previous
    growing day (:1803-1807 run after the call), neither of which the growth state keeps. ``wtnup``
    is the output quantity ``WTNUP`` (0 at the seasonal initialisation, MZ_GROSUB.for:802; ``WTNUP =
    WTNUP + TRNU PLTPOP`` on the days the pass reaches the state update, :1897), per area: the only
    readout that is a running sum, so it is state (the others are :func:`~.n_tissue.n_readouts`).
    """

    stovn: Array = field(unit="g plant-1", description="stover nitrogen", fortran_name="STOVN", dims=_C)
    rootn: Array = field(unit="g plant-1", description="root nitrogen", fortran_name="ROOTN", dims=_C)
    grainn: Array = field(unit="g plant-1", description="grain nitrogen", fortran_name="GRAINN", dims=_C)
    tanc: Array = field(
        unit="g g-1", description="nitrogen concentration of the tops", fortran_name="TANC", dims=_C
    )
    ranc: Array = field(
        unit="g g-1", description="nitrogen concentration of the roots", fortran_name="RANC", dims=_C
    )
    vanc: Array = field(
        unit="g g-1",
        description="vegetative nitrogen concentration in grain fill",
        fortran_name="VANC",
        dims=_C,
    )
    vmnc: Array = field(
        unit="g g-1",
        description="minimum vegetative nitrogen concentration in grain fill",
        fortran_name="VMNC",
        dims=_C,
    )
    tcnp: Array = field(
        unit="g g-1", description="critical nitrogen concentration of the tops", fortran_name="TCNP", dims=_C
    )
    tmnc: Array = field(
        unit="g g-1", description="minimum nitrogen concentration of the tops", fortran_name="TMNC", dims=_C
    )
    pcarb: Array = field(
        unit="g plant-1 d-1",
        description="potential assimilation of the day (before stress), for the uptake demand",
        fortran_name="PCARB",
        dims=_C,
    )
    ptf: Array = field(
        unit="-",
        description="tops fraction of the plant weight at the end of the last growing day",
        fortran_name="PTF",
        dims=_C,
    )
    wtnup: Array = field(
        unit="g m-2",
        description="nitrogen taken up by the crop since the seasonal initialisation",
        fortran_name="WTNUP",
        dims=_C,
    )

    @classmethod
    def initial(cls, n_crop: int, dtype: Any = None, coef: CeresNCoefficients | None = None) -> CeresNState:
        """The values of ``MZ_GROSUB``'s seasonal initialisation (MZ_GROSUB.for SEASINIT): every amount
        and concentration 0 (``WTNUP`` too, :802), except ``TANC = TANCE`` and ``TMNC`` the species
        file's."""
        c = (DSSAT_N_COEFFICIENTS if coef is None else coef).species
        z = jnp.zeros((n_crop,), dtype=dtype if dtype is not None else jnp.result_type(float))
        return cls(
            stovn=z,
            rootn=z,
            grainn=z,
            tanc=z + c.tance,
            ranc=z,
            vanc=z,
            vmnc=z,
            tcnp=z,
            tmnc=z + c.tmnc,
            pcarb=z,
            ptf=z,
            wtnup=z,
        )


class CeresMaizeNParams(CeresMaizeParams):
    """:class:`~.state.CeresMaizeParams` with the plant nitrogen coefficients."""

    n_coefficients: CeresNCoefficients | None = field(
        description="the plant nitrogen coefficients (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    def in_season(self, season: Array | None) -> CeresMaizeNParams:
        """:meth:`CeresMaizeParams.in_season`, keeping the nitrogen coefficients."""
        return cast(CeresMaizeNParams, super().in_season(season))

    def n_coef(self) -> CeresNCoefficients:
        """The plant nitrogen coefficients in force: :attr:`n_coefficients`, or the DSSAT values."""
        return DSSAT_N_COEFFICIENTS if self.n_coefficients is None else self.n_coefficients

    @classmethod
    def of(
        cls, params: CeresMaizeParams, n_coefficients: CeresNCoefficients | None = None
    ) -> CeresMaizeNParams:
        """``params`` with the nitrogen coefficients (every field of ``params`` unchanged)."""
        return cls(**vars(params), n_coefficients=n_coefficients)


class CeresMaizeNState(CeresMaizeState):
    """:class:`~.state.CeresMaizeState` with the tissue nitrogen leaf ``n`` and the nitrogen ports.

    With nitrogen off (:meth:`initial` with ``nitrogen=False``) every inherited field is that of
    ``CeresMaizeState.initial`` and ``n`` and the new ports are ``None``: the faithful maize processes
    run on it unchanged (``tests/unit/test_ceres_maize_n_state.py``).
    """

    n: CeresNState | None = field(
        description="tissue nitrogen (None: nitrogen off; the faithful maize processes never read it)",
        default=None,
    )
    soil_n_in: CropSoilNIn = port(description="soil mineral nitrogen on the crop layers (P20)")
    soil_n_conc_in: SoilNConc = port(description="soil NO3 / NH4 concentrations and KG2PPM (PN7)")
    nfac_in: CropNFactor = port(description="NFAC and the NPOOL intermediates of the day (PN6)")
    n_uptake_out: CropNUptake = port(description="nitrate and ammonium uptake of the day (P21)")
    residue_out: CropResidueOut = port(description="root senescence of the day (P18)")
    tissue_n_out: CropTissueN = port(description="tissue nitrogen before growth (PN4)")

    @classmethod
    def initial(  # type: ignore[override]
        cls,
        params: CeresMaizeParams,
        n_crop: int = 1,
        dtype: Any = None,
        *,
        season: Any = None,
        events: bool = False,
        nitrogen: bool = False,
        pest_damage: bool = False,
    ) -> CeresMaizeNState:
        """``CeresMaizeState.initial`` (the same fields and values), with, for ``nitrogen=True``, the
        tissue nitrogen of the seasonal initialisation and every nitrogen port filled with its
        initial record (for a run without binding: in an assembly the ports live at their paths and
        are ``None`` here). Multi-season and event-driven runs are not supported with nitrogen on
        (the seasonal reset of the nitrogen leaf is not ported), nor runs with pest damage
        (``pest_damage=True``: DSSAT's ``ISWDIS = Y`` with pest observations in the T file,
        Plant/Generic-Pest/PEST.for:174-178; the damage terms of the tissue nitrogen,
        MZ_GROSUB.for:1712-1741, are not ported)."""
        base = super().initial(params, n_crop, dtype, season=season, events=events)
        assert isinstance(base, CeresMaizeNState)
        if not nitrogen:
            return base
        if params.seasons is not None or events:
            raise NotImplementedError("CeresMaizeNState: nitrogen on supports a single season without events")
        if pest_damage:
            raise NotImplementedError(
                "CeresMaizeNState: nitrogen on does not support pest damage (the pest-damage nitrogen terms "
                "of MZ_GROSUB.for:1712-1741 are not ported); run without the pest observations or ISWDIS = N"
            )
        dt = base.growth.lai.dtype
        n_layer = int(jnp.shape(params.soil.dlayr)[-1])
        coef = params.n_coef() if isinstance(params, CeresMaizeNParams) else None
        return base.replace(
            n=CeresNState.initial(n_crop, dt, coef),
            n_in=CropNIn.initial(n_crop, dt),
            soil_n_in=CropSoilNIn.zeros(n_layer, dt),
            soil_n_conc_in=SoilNConc.zeros(n_layer, dt),
            nfac_in=CropNFactor.initial(n_crop, dt),
            n_uptake_out=CropNUptake.zeros(n_crop, n_layer, dt),
            residue_out=CropResidueOut.zeros(n_crop, n_layer, dt),
            tissue_n_out=CropTissueN.zeros(n_crop, dt),
        )

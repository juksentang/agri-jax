"""The records, parameters and state of DSSAT-CSM v4.8.6.0 ``SOILDYN`` (the soil-dynamics slot).

Records (defined with the contract data in :mod:`agrijax.iface.soil_prop`, re-exported here):

* :class:`SoilProperties` (PS1, ``iface.soil_prop``): the soil properties of the day as ``SOILDYN``
  writes them into ``SOILPROP`` at SEASINIT (``S/SoilUtilities/SOILDYN.for:1002-1014``) and INTEGR
  (:1399-1409), the RUNINIT copy of the same fields (:847-908) being the input of the season;
* :class:`SomMass` (PS2, ``iface.som_mass``): ``SomLit`` [kg[OM] ha-1] of the layers, which the
  organic-matter block of RATE reads (:1075, :1105, :1133). The carbon ``SomLitC`` of the ``OC``
  statement (:1202) is read from PN5 ``iface.som_n_flux.somlitc``, not carried here.

:class:`SoilDynParams` holds the baseline of the season: the ``*_INIT`` values ``SOILDYN`` saves at
the end of RUNINIT (:924-936) and restores at SEASINIT (:974-984), which are the static soil of the
run; the ``COARSE`` mask of ``TEXTURECLASS`` (formed host-side by
:func:`agrijax.io.dssat.texture.texture_class`; it selects the equation of ``DUL``, :1144-1151);
and the static switch ``MEINF`` (the organic-matter block runs for ``MEINF`` in ``R``, ``S``, ``M``,
:1056).

:class:`SoilDynState` (namespace ``soil_dyn``) carries the ``SAVE``d locals the organic-matter block
reads back: the pending values ``BD_SOM``, ``DLAYR_SOM``, ``DUL_SOM``, ``LL_SOM`` between RATE and
INTEGR (``BD_SOM`` is also the bulk density of yesterday in :1105), and ``SomLit_init``,
``SOM_PCT_init``, ``BD_calc_init`` of the season's first RATE call (:1026-1049). ``DS_SOM`` is read
only by the tillage branch (:1166) and is not carried; tillage (``TillEvent`` :1163-1185, the
tilled branch of INTEGR :1215-1353) is not ported.

Padded layers (after the ``NLAYR`` real ones) have ``dlayr = 0`` in the baseline and hold 0 in every
layer field of the record.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for, Utilities/ModuleDefs.for (BSD-3, Copyright
1998-2026 DSSAT Foundation, University of Florida, International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.state import Params, State, field
from agrijax.iface.nitrogen import SomNFlux
from agrijax.iface.soil_prop import SoilProperties, SomMass

from .coefficients import SOILDYN_COEFFICIENTS, SoilDynCoefficients
from .kernels import first_call, kg2ppm_of, porosity

__all__ = [
    "SOM_METHODS",
    "SoilDynParams",
    "SoilDynState",
    "SoilProperties",
    "SomMass",
    "initial",
    "kg2ppm_of",  # re-exported from .kernels
    "porosity",  # re-exported from .kernels
]

_L = ("n_layer",)
_GRID = "dssat_layers"

#: the ``MEINF`` values for which the organic-matter block of ``SOILDYN`` RATE runs
#: (``IF (INDEX('RSM',MEINF) > 0)``, S/SoilUtilities/SOILDYN.for:1056)
SOM_METHODS = "RSM"


def _layers(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_L, grid=_GRID)


def _scalar(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=())


# -------------------------------------------------------------------------------- parameters
class SoilDynParams(Params):
    """The baseline of ``SOILDYN`` (the ``*_INIT`` values, :924-936, restored at SEASINIT :974-984:
    the static soil of the run, padded layers with ``dlayr_init = 0``), the ``COARSE`` mask of
    ``TEXTURECLASS``, the static switch ``MEINF`` and the coefficients (``None``:
    :data:`~.coefficients.SOILDYN_COEFFICIENTS`)."""

    dlayr_init: Array = _layers("cm", "layer thickness of the baseline", "DLAYR_INIT")
    ds_init: Array = _layers("cm", "depth of the layer bottom of the baseline", "DS_INIT")
    ll_init: Array = _layers("cm3 cm-3", "lower limit of the baseline", "LL_INIT")
    dul_init: Array = _layers("cm3 cm-3", "drained upper limit of the baseline", "DUL_INIT")
    sat_init: Array = _layers("cm3 cm-3", "saturated water content of the baseline", "SAT_INIT")
    swcn_init: Array = _layers("cm h-1", "saturated hydraulic conductivity of the baseline", "SWCN_INIT")
    bd_init: Array = _layers("g cm-3", "bulk density of the baseline", "BD_INIT")
    oc_init: Array = _layers("%", "organic carbon of the baseline", "OC_INIT")
    cn_init: Array = _scalar("-", "runoff curve number of the baseline", "CN_INIT")
    swcon: Array = _scalar("d-1", "whole-profile drainage coefficient", "SWCON")
    coarse: Array = _layers("-", "coarse texture of TEXTURECLASS (sand, loamy sand, sandy loam)", "COARSE")
    meinf: str = field(
        description="infiltration method MEINF; the organic-matter block runs for R, S, M (SOILDYN.for:1056)",
        static=True,
        default="R",
    )
    real4: bool = field(
        description=(
            "store the record of each INTEGR as REAL*4 values (the reference's REAL SOILPROP); "
            "the record only, the carried locals are not rounded; the identity in float32"
        ),
        static=True,
        default=False,
    )
    coefficients: SoilDynCoefficients | None = field(
        description="the numbers SOILDYN hard-codes (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    @classmethod
    def of_record(
        cls,
        record: SoilProperties,
        *,
        coarse: ArrayLike | None = None,
        meinf: str = "R",
        real4: bool = False,
        coefficients: SoilDynCoefficients | None = None,
    ) -> SoilDynParams:
        """The baseline whose ``*_INIT`` values are the season-start record ``record`` (the soil as
        ``SOILDYN`` holds it after RUNINIT, :924-936; ``KG2PPM`` and ``POROS`` are formed, not read),
        with the ``COARSE`` mask (``None``: no layer coarse), ``MEINF`` and the store switch."""
        bd = jnp.asarray(record.bd)
        return cls(
            dlayr_init=jnp.asarray(record.dlayr), ds_init=jnp.asarray(record.ds),
            ll_init=jnp.asarray(record.ll), dul_init=jnp.asarray(record.dul),
            sat_init=jnp.asarray(record.sat), swcn_init=jnp.asarray(record.swcn), bd_init=bd,
            oc_init=jnp.asarray(record.oc), cn_init=jnp.asarray(record.cn), swcon=jnp.asarray(record.swcon),
            coarse=jnp.zeros(bd.shape, bool) if coarse is None else jnp.asarray(coarse, bool),
            meinf=meinf, real4=real4, coefficients=coefficients,
        )  # fmt: skip

    @property
    def som_on(self) -> bool:
        """``INDEX('RSM', MEINF) > 0``: the organic-matter block of RATE runs."""
        return len(self.meinf) == 1 and self.meinf in SOM_METHODS

    def coef(self) -> SoilDynCoefficients:
        """The coefficients in force."""
        return SOILDYN_COEFFICIENTS if self.coefficients is None else self.coefficients


# ------------------------------------------------------------------------------------- state
class SoilDynState(State):
    """State of ``SOILDYN`` (namespace ``soil_dyn``): the ``SAVE``d locals of the organic-matter
    block, and three ports::

        soil_prop  SoilProperties  PS1 iface.soil_prop   written (INTEGR)
        som_mass   SomMass         PS2 iface.som_mass    read (RATE; the value of the day before)
        som_flux   SomNFlux        PN5 iface.som_n_flux  read (INTEGR: somlitc of the day before)
    """

    bd_som: Array = _layers(
        "g cm-3", "bulk density changed by the organic matter (pending, and yesterday's)", "BD_SOM"
    )
    dlayr_som: Array = _layers("cm", "layer thickness changed by the organic matter (pending)", "DLAYR_SOM")
    dul_som: Array = _layers(
        "cm3 cm-3", "drained upper limit changed by the organic matter (pending)", "DUL_SOM"
    )
    ll_som: Array = _layers("cm3 cm-3", "lower limit changed by the organic matter (pending)", "LL_SOM")
    somlit_init: Array = _layers(
        "kg ha-1", "SomLit of the season's first RATE call, kg[OM] ha-1", "SomLit_init"
    )
    som_pct_init: Array = _layers(
        "%", "organic matter of the layer at the season's first RATE call", "SOM_PCT_init"
    )
    bd_calc_init: Array = _layers(
        "g cm-3", "bulk density of the mixture rule at the season's first RATE call", "BD_calc_init"
    )
    bd: Array = _layers("g cm-3", "bulk density of the last INTEGR (SOILDYN's own SAVEd BD)", "BD")
    dlayr: Array = _layers("cm", "layer thickness of the last INTEGR (SOILDYN's own SAVEd DLAYR)", "DLAYR")
    sat: Array = _layers(
        "cm3 cm-3", "saturated water content of the last INTEGR (SOILDYN's own SAVEd SAT)", "SAT"
    )
    soil_prop: SoilProperties = port(description="the soil properties of the day (PS1), written")
    som_mass: SomMass = port(description="the organic matter of the layers (PS2): somlit read")
    som_flux: SomNFlux = port(description="the organic matter carbon of the layers (PN5): somlitc read")


# ------------------------------------------------------------------------------ season start
def initial(params: SoilDynParams, somlit0: ArrayLike, somlitc0: ArrayLike | None = None) -> SoilDynState:
    """The state after ``SOILDYN``'s SEASINIT (:974-1014): the record from the baseline with
    ``KG2PPM`` and ``POROS`` (:995-1000), the pending values at the baseline (:988-992), and
    ``SomLit_init = somlit0`` (``SomLit`` of the organic matter module's SEASINIT, the value the
    first RATE call saves, :1026-1028; nothing changes it in between). The ports ``som_mass`` and
    ``som_flux`` hold ``somlit0`` and ``somlitc0`` (``[n_layer + 1]``, the surface layer first;
    ``None``: 0) for a run without binding.
    ``SOM_PCT_init`` and ``BD_calc_init`` are those of the first RATE call (:1026-1049), formed here
    from ``somlit0`` and the baseline ``BD``, ``DLAYR`` (the record the first call reads); the
    routine's own ``BD``, ``DLAYR``, ``SAT`` are the baseline.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:924-946, 974-1014, 1026-1049 (BSD-3).
    """
    c = params.coef()
    bd = jnp.asarray(params.bd_init)
    dlayr = jnp.asarray(params.dlayr_init)
    dt = jnp.result_type(bd, dlayr)
    n = bd.shape[-1]
    active = dlayr > 0.0
    zero = jnp.zeros_like(bd)
    keep = lambda x: jnp.where(active, jnp.asarray(x, dt), zero)  # noqa: E731
    ll, dul, sat = keep(params.ll_init), keep(params.dul_init), keep(params.sat_init)
    record = SoilProperties(
        dlayr=keep(dlayr),
        ds=keep(params.ds_init),
        ll=ll,
        dul=dul,
        sat=sat,
        swcn=keep(params.swcn_init),
        bd=keep(bd),
        kg2ppm=jnp.asarray(kg2ppm_of(bd, dlayr, c), dt),
        oc=keep(params.oc_init),
        poros=jnp.asarray(porosity(bd, dul, sat, active, c), dt),
        cn=jnp.asarray(params.cn_init, dt),
        swcon=jnp.asarray(params.swcon, dt),
    )
    somlit = keep(somlit0)
    flux = SomNFlux.zeros(n, dt)
    if somlitc0 is not None:
        flux = flux.replace(somlitc=jnp.asarray(somlitc0, dt))
    first = first_call(somlit, record.bd, record.dlayr, active, c)
    return SoilDynState(
        bd_som=record.bd,
        dlayr_som=record.dlayr,
        dul_som=record.dul,
        ll_som=record.ll,
        somlit_init=somlit,
        som_pct_init=jnp.asarray(first.som_pct_init, dt),
        bd_calc_init=jnp.asarray(first.bd_calc_init, dt),
        bd=record.bd,
        dlayr=record.dlayr,
        sat=record.sat,
        soil_prop=record,
        som_mass=SomMass(somlit=somlit),
        som_flux=flux,
    )

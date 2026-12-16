"""State, parameters and daily inputs of the DSSAT-CSM v4.8.6.0 CERES soil organic matter ``SoilOrg``
(the CERES-Godwin litter and humus pools).

:class:`SoilOmState` is the module state at the reserved namespace ``soil_om``: per DSSAT layer the
litter pools ``FPOOL`` (carbohydrate, cellulose, lignin) [kg ha-1 dry matter] and the litter
nitrogen ``FON``, the humus carbon ``SSOMC`` and nitrogen ``SSOME`` [kg ha-1], the day's rates
``DLTFPOOL``, ``DLTFON``, ``DLTHUMC``, ``DLTHUME`` (formed by ``SoilOrg`` RATE and integrated by its
INTEGR), the surface litter (mulch) mass and nitrogen with the day's additions to it, the carried
``SAVE`` locals (:data:`SOILORG_CARRIED`), the profile totals and the season accumulators of the
organic nitrogen balance ``SoilNoPoBal``, and five ports:

=============  =====================  ============================  =================================
port           record                 path                          use
=============  =====================  ============================  =================================
sw             (array)                P7 soil_water.theta           read: SW at the start of the day
soil_temp      DssatSoilTemperature   PC3 iface.soil_temp_dssat     read: ST of yesterday's STEMP
soil_n_conc    SoilNConc              PN7 iface.soil_n_conc         read: yesterday's NO3, NH4, KG2PPM
residue        CropResidueOut         P18 iface.crop_residue.c      read: yesterday's SENESCE (lag 1)
som_flux       SomNFlux               PN5 iface.som_n_flux          written: MNR, IMM (RATE); SSOMC,
                                                                    LITC, SomLitC (INTEGR)
=============  =====================  ============================  =================================

The replayed nitrogen-on soil properties (``DUL``, ``LL``, ``SAT`` of the phase ``soil`` for RATE,
``DLAYR``, ``DS`` of the season start for SEASINIT) and the day's organic-matter application
(``SoilOmAdditions``, ``OM_Place``'s ``OMAData``) are the forcing :class:`SoilOmForcing`. The season's
inputs (initial residue, residue chemistry, ``OC``, ``TOTN``, ``BD``, ``DMOD``) are the record
``SoilOmInitial``; the initial ``NO3``/``NH4`` and ``PH`` the record ``SoilNInitial`` of
:class:`SoilOmParams`.

Layers are the DSSAT layers padded to a fixed ``n_layer`` (``NL = 20``,
``Utilities/ModuleDefs.for:49``): a padded layer has ``DLAYR = 0`` and holds nothing. Only nitrogen
is simulated (``N_ELEMS = 1``, no phosphorus); flooded fields (``FLOOD > 0``), tillage
(``TILLVALS % NTIL > 0``, ``SoilMix``), the CENTURY organic matter (``MESOM = P``), sequential runs and
a surface litter layer (mulch) other than an empty one are not ported (the inputs refuse them).

Source: DSSAT-CSM v4.8.6.0 Soil/CERES_OrganicMatter/SoilOrg.for, SoilOrg_init.for, NCHECK_organic.for;
Soil/SoilUtilities/SoilNoPoBal.for (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of Florida,
International Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.state import Forcing, Params, State, field
from agrijax.iface.crop import CropResidueOut
from agrijax.iface.nitrogen import SoilNConc, SoilNInitial, SoilOmAdditions, SoilOmInitial, SomNFlux
from agrijax.iface.surface import DssatSoilTemperature

from .coefficients import SOILORG_COEFFICIENTS, SoilOrgCoefficients

__all__ = [
    "SOILORG_CARRIED",
    "SoilOmForcing",
    "SoilOmParams",
    "SoilOmState",
]

_L = ("n_layer",)
_LP = ("n_layer", "3")
_LT = ("T", "n_layer")
_LAYERS = "dssat_layers"


def _layer(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_L, grid=_LAYERS)


def _pools(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_LP, grid=_LAYERS)


def _scalar(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=())


def _day_layer(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_LT, grid=_LAYERS)


#: every ``SAVE`` name of ``SoilOrg`` (``SoilOrg.for:76``, blanket ``SAVE``) that a call reads before
#: it writes it, with where it lives in :class:`SoilOmState` (``"field: <name>"``) or why it needs no
#: carried value on the ported path (N only, no flood, no tillage, CERES method)
SOILORG_CARRIED: dict[str, str] = {
    "FPOOL": "field: fpool",
    "FON": "field: fon",
    "SSOMC": "field: ssomc (layers 1..NL; SSOMC(0) is 0)",
    "SSOME": "field: ssome (nitrogen, layers 1..NL)",
    "DLTFPOOL": "field: dltfpool (RATE -> INTEGR)",
    "DLTFON": "field: dltfon (RATE -> INTEGR)",
    "DLTHUMC": "field: dlthumc (RATE -> INTEGR)",
    "DLTHUME": "field: dlthume (RATE -> INTEGR)",
    "DLTSRF": "field: dltsrf (RATE -> INTEGR)",
    "DLTSRFN": "field: dltsrfn (RATE -> INTEGR)",
    "SWEF": "field: swef (SEASINIT :261, from the SEASINIT DLAYR(1))",
    "CUMSENWT": "field: cumsenwt",
    "CUMSENN": "field: cumsenn",
    "SEN_PRCHO": "params: SoilOmInitial.sen_frac[0] (IPSOIL of the crop, SEASINIT :244-254)",
    "SEN_PRCEL": "params: SoilOmInitial.sen_frac[1]",
    "SEN_PRLIG": "params: SoilOmInitial.sen_frac[2]",
    "DMINR": "coefficient: dminr (IPSOIL's constant, SEASINIT :244)",
    "RDCHO": "coefficient: rdcho (RUNINIT :216; IPSOIL returns the same on a residue day)",
    "RDCEL": "coefficient: rdcel (RUNINIT :217)",
    "RDLIG": "coefficient: rdlig (RUNINIT :218)",
    "PRCHO": "forcing: SoilOmAdditions.res_frac on a residue day (IPSOIL :375-381), unused otherwise",
    "PRCEL": "forcing: SoilOmAdditions.res_frac on a residue day",
    "PRLIG": "forcing: SoilOmAdditions.res_frac on a residue day",
    "MULCH": "fields: mulchmass, mulchn (MULCHMASS, MULCHN); the mulch properties (MULCH_AM, "
    "MUL_EXTFAC, MUL_WATFAC, MULCHCOVER, MULCHTHICK) couple to the water and are not ported",
    "LITE": "recomputed in INTEGR (:784, :851) before its use",
    "TLITE": "field: tlite (recomputed in INTEGR :822)",
    "TSOME": "field: tsome (recomputed in INTEGR :826)",
    "ISWWAT": "never assigned (:200 is a comment): blank, so the RATE return of :316 is not taken",
    "ACCCO2": "carbon output (SOILCBAL), not ported",
    "NEWCO2": "carbon output (MethaneDynamics, N2O), recomputed each RATE; MethaneDynamics is a no-op "
    "without flood",
    "TILDATE": "tillage, not ported",
    "PREV_CROP": "harvest residue of sequential runs, not ported",
}


class SoilOmParams(Params):
    """The season's organic-matter inputs (``SoilOmInitial``), the initial mineral nitrogen and pH of
    the layers (``SoilNInitial``: ``no3_init``, ``nh4_init`` for the soil's organic nitrogen ``TotOrgN``
    and ``ph`` for the pH factor) and the coefficients."""

    initial: SoilOmInitial = field(description="initial residue, residue chemistry, soil carbon and nitrogen")
    n_initial: SoilNInitial = field(description="initial mineral nitrogen and pH of the layers")
    coefficients: SoilOrgCoefficients | None = field(
        description="the coefficients SoilOrg hard-codes (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    def coef(self) -> SoilOrgCoefficients:
        """The coefficients in force."""
        return SOILORG_COEFFICIENTS if self.coefficients is None else self.coefficients


class SoilOmForcing(Forcing):
    """The daily inputs of ``soil_om`` (time axis first), each at the phase its call reads it: the soil
    properties of the phase ``soil`` (after yesterday's ``SOILDYN`` INTEGR; ``DLAYR``, ``DS`` of the
    first row at the season initialisation) and the day's organic-matter application."""

    dlayr: Array = _day_layer("cm", "layer thickness (phase soil; 0 on a padded layer)", "DLAYR")
    ds: Array = _day_layer("cm", "depth of the bottom of each layer (phase soil)", "DS")
    ll: Array = _day_layer("cm3 cm-3", "lower limit of each layer (phase soil)", "LL")
    dul: Array = _day_layer("cm3 cm-3", "drained upper limit of each layer (phase soil)", "DUL")
    sat: Array = _day_layer("cm3 cm-3", "saturated water content of each layer (phase soil)", "SAT")
    additions: SoilOmAdditions = field(description="the day's organic-matter application (OMAData)")


class SoilOmState(State):
    """State of ``SoilOrg`` on the DSSAT layers (see the module docstring for the ports)."""

    fpool: Array = _pools("kg ha-1", "litter pools of each layer: carbohydrate, cellulose, lignin", "FPOOL")
    fon: Array = _layer("kg ha-1", "nitrogen of the litter of each layer", "FON")
    ssomc: Array = _layer("kg ha-1", "carbon of the humus of each layer", "SSOMC")
    ssome: Array = _layer("kg ha-1", "nitrogen of the humus of each layer", "SSOME")
    somlit: Array = _layer("kg ha-1", "organic matter (humus and litter) of each layer", "SomLit")
    dltfpool: Array = _pools("kg ha-1 d-1", "the day's change of FPOOL (RATE -> INTEGR)", "DLTFPOOL")
    dltfon: Array = _layer("kg ha-1 d-1", "the day's change of FON (RATE -> INTEGR)", "DLTFON")
    dlthumc: Array = _layer("kg ha-1 d-1", "the day's change of SSOMC (RATE -> INTEGR)", "DLTHUMC")
    dlthume: Array = _layer("kg ha-1 d-1", "the day's change of SSOME (RATE -> INTEGR)", "DLTHUME")
    dltsrf: Array = _scalar("kg ha-1 d-1", "the day's addition to the surface litter (mulch)", "DLTSRF")
    dltsrfn: Array = _scalar("kg ha-1 d-1", "nitrogen of the day's addition to the surface litter", "DLTSRFN")
    mulchmass: Array = _scalar("kg ha-1", "dry matter of the surface litter (mulch)", "MULCHMASS")
    mulchn: Array = _scalar("kg ha-1", "nitrogen of the surface litter (mulch)", "MULCHN")
    swef: Array = _scalar("-", "air-dry fraction of LL of the top layer (season constant)", "SWEF")
    # the day's totals (RATE), outputs
    tominfom: Array = _scalar("kg ha-1 d-1", "the day's nitrogen mineralised from the litter", "TOMINFOM")
    tominsom: Array = _scalar("kg ha-1 d-1", "the day's nitrogen mineralised from the humus", "TOMINSOM")
    tnimbsom: Array = _scalar("kg ha-1 d-1", "the day's nitrogen immobilised", "TNIMBSOM")
    # profile totals (INTEGR)
    tlitc: Array = _scalar("kg ha-1", "carbon of the litter of the profile", "TLITC")
    tlite: Array = _scalar("kg ha-1", "nitrogen of the litter of the profile", "TLITE")
    tsomc: Array = _scalar("kg ha-1", "carbon of the humus of the profile", "TSOMC")
    tsome: Array = _scalar("kg ha-1", "nitrogen of the humus of the profile", "TSOME")
    ncheck_gain: Array = _scalar("kg ha-1 d-1", "nitrogen added by NCHECK_organic's floors today", "")
    # season accumulators (SoilOrg, SoilNoPoBal)
    cumsenwt: Array = _scalar("kg ha-1", "dry matter of the senesced plant matter taken in", "CUMSENWT")
    cumsenn: Array = _scalar("kg ha-1", "nitrogen of the senesced plant matter taken in", "CUMSENN")
    cumminer: Array = _scalar("kg ha-1", "cumulative mineralisation (surface and layers)", "CUMMINER")
    cumimmob: Array = _scalar("kg ha-1", "cumulative immobilisation (surface and layers)", "CUMIMMOB")
    cumncheck: Array = _scalar("kg ha-1", "cumulative nitrogen added by NCHECK_organic's floors", "")
    tsomei: Array = _scalar("kg ha-1", "humus nitrogen of the profile at the season start", "TSOMEI")
    tlitei: Array = _scalar("kg ha-1", "litter nitrogen of the profile at the season start", "TLITEI")
    resleftei: Array = _scalar("kg ha-1", "surface litter nitrogen at the season start", "RESLEFTEI")
    # ports
    sw: Array = port(
        unit="cm3 cm-3",
        dims=_L,
        grid=_LAYERS,
        fortran_name="SW",
        description="P7: the soil's layer water content at the start of the day, read",
    )
    soil_temp: DssatSoilTemperature = port(description="PC3: ST of yesterday's STEMP, read")
    soil_n_conc: SoilNConc = port(description="PN7: yesterday's NO3, NH4, KG2PPM of SoilNi INTEGR, read")
    residue: CropResidueOut = port(description="P18: yesterday's senesced matter of each crop, read (lag 1)")
    som_flux: SomNFlux = port(description="PN5: MNR, IMM (RATE), SSOMC, LITC, SomLitC (INTEGR), written")

    @classmethod
    def zeros(cls, n_layer: int, n_crop: int = 1, dtype: Any = None) -> SoilOmState:
        """An empty soil with every port record filled (for tests and standalone runs)."""
        dt = jnp.dtype(dtype) if dtype is not None else jnp.zeros(()).dtype
        z = jnp.zeros((n_layer,), dt)
        p = jnp.zeros((n_layer, 3), dt)
        s = jnp.zeros((), dt)
        return cls(
            fpool=p, fon=z, ssomc=z, ssome=z, somlit=z, dltfpool=p, dltfon=z, dlthumc=z, dlthume=z,
            dltsrf=s, dltsrfn=s, mulchmass=s, mulchn=s, swef=s, tominfom=s, tominsom=s, tnimbsom=s,
            tlitc=s, tlite=s, tsomc=s, tsome=s, ncheck_gain=s, cumsenwt=s, cumsenn=s, cumminer=s,
            cumimmob=s, cumncheck=s, tsomei=s, tlitei=s, resleftei=s, sw=z,
            soil_temp=DssatSoilTemperature(st=z, srftemp=s), soil_n_conc=SoilNConc.zeros(n_layer, dt),
            residue=CropResidueOut.zeros(n_crop, n_layer, dt),
            som_flux=SomNFlux.zeros(n_layer, dt),
        )  # fmt: skip

"""Nitrogen records of the DSSAT-CSM nitrogen day: PN4 crop tissue nitrogen, PN5 soil organic matter
nitrogen flux and carbon, PN6 crop nitrogen factors, PN7 soil mineral nitrogen concentrations, PN8
plant-available mineral nitrogen at the soil nitrogen RATE.

These are the records the DSSAT-CSM v4.8.6.0 CERES soil and plant nitrogen exchange needs beyond the
post-M3 ports of :data:`agrijax.iface.contract.PORTS` (P18-P22, defined in :mod:`agrijax.iface.crop`
and :mod:`agrijax.iface.soil` and only imported here, never redefined). No process lives here; the
producers and consumers are the entries named below. Consumers import the records from this module
(``from agrijax.iface.nitrogen import CropTissueN``).

**PN4 and PN6 are internal to CERES-Maize.** Their producer and readers are all CERES-Maize's: the
crop's tissue nitrogen as ``MZ_GROSUB`` sees it before growth (PN4) and the ``MZ_NFACTO`` factors and
``NPOOL`` intermediates (PN6) pass between the crop's own blocks within one day. The soil side
neither writes nor reads them; another crop's nitrogen day does not carry them (it has its own
records, or none). They are records here, not module state, so that the CERES-Maize nitrogen factor
(:mod:`agrijax.processes.crop.ceres_maize.nfacto`) stays a swappable producer of P10, as the replay
is. The soil side's records are PN5, PN7, PN8 and P18-P22.

**Other crops.** The soil side (:mod:`agrijax.iface.contract.dssat_day_soil_n`) is shared; a crop's
day contributes its rows and its part of each shared port
(:class:`~agrijax.iface.contract.dssat_day_soil_n.CropPortPart`,
:func:`~agrijax.iface.contract.dssat_day_soil_n.soil_n_day_table`). The harvest residue ``HARVRES``
enters the CERES organic matter only at the next season's initialisation (``SoilOrg.for:262-265``,
``SoilOrg_init(..., HARVRES, PREV_CROP, ...)``), not within the season.

Port table of the nitrogen day: per port its id, record and path, the producer (``from``) and each
consumer with its phase (``to``; ``same day``: read after the producer on the same day; ``lag 1``:
read the next day, before the producer runs again)::

    PN4  CropTissueN  iface.crop_tissue_n.{slot}
         from crops.{slot}.n_conc
         to   n_supply.{slot}.ceres_maize_nfacto (same day)
         to   crops.{slot}.n_tissue (same day)
         to   crops.{slot}.n_uptake (same day)
         to   crops.{slot}.n_floor (same day)
    PN5  SomNFlux  iface.som_n_flux
         from soil_om.rate (mnr, imm); soil_om.integr (ssomc, litc, somlitc)
         to   solutes.rate (mnr, imm: same day; ssomc, litc, somlitc: lag 1)
    PN6  CropNFactor  iface.crop_nfac.{slot}
         from n_supply.{slot}.ceres_maize_nfacto
         to   crops.{slot}.n_tissue (same day)
    PN7  SoilNConc  iface.soil_n_conc
         from solutes.integr (replay: solutes.forcing_replay)
         to   crops.{slot}.n_uptake (kg2ppm: same day)
         to   crops.{slot}.roots (kg2ppm: same day)
         to   soil_om.rate (no3_ppm, nh4_ppm, kg2ppm: lag 1)
    P18  CropResidueOut  iface.crop_residue.{slot}
         from crops.{slot}.n_uptake
         to   soil_om.rate (lag 1)
    P19  SoilMineralN  iface.soil_n
         from solutes.integr (replay: solutes.forcing_replay)
         to   crops.{slot}.n_remap_in (same day)
    P20  CropSoilNIn  iface.crop_soil_n.{slot}
         from crops.{slot}.n_remap_in
         to   crops.{slot}.n_uptake (same day)
         to   crops.{slot}.roots (same day)
    P21  CropNUptake  iface.n_uptake.{slot}
         from crops.{slot}.n_uptake
         to   crops.{slot}.publish_n_uptake (same day)
    P22  NodeNUptake  iface.root_n_uptake.{slot}
         from crops.{slot}.publish_n_uptake
         to   solutes.rate (lag 1)

Phases and evidence (DSSAT-CSM v4.8.6.0; ``M/`` = ``Plant/CERES-Maize/``, ``S/`` = ``Soil/``): the day
runs the RATE calls of SOIL, SPAM and PLANT, then the INTEGR calls of SOIL, SPAM and PLANT
(``CSM_Main/LAND.for``), so the crop reads the soil nitrogen of the same day's soil INTEGR (P19, P20,
PN7). ``n_uptake`` and ``roots`` read the amounts ``SNO3``/``SNH4`` [kg ha-1] from P20 and only
``kg2ppm`` from PN7, and form the concentrations as the soil nitrogen INTEGR does (``NO3 = SNO3
KG2PPM``, ``S/Inorganic_N/SOILNI.for:926-927``). ``SoilOrg`` does not read P19: it reads the
concentrations of the previous day's soil nitrogen INTEGR and converts them back
(``S/CERES_OrganicMatter/SoilOrg.for:540-543``), so it lags on PN7. Inside the crop
(``M/MZ_CERES.for``) ``MZ_PHENOL`` (:638) runs before ``MZ_GROSUB`` (:661) and ``MZ_ROOTGR`` (:740)
after it. In ``MZ_GROSUB`` the emergence nitrogen (``M/MZ_GROSUB.for:991-996``), ``TCNP``/``TMNC``
(:1029-1034) and ``MZ_NFACTO`` (:1039-1048) come before growth, the grain nitrogen block
(:1527-1583) after the stage-5 grain growth, ``MZ_NUPTAK`` (:1771) after the pest damage
(:1710-1755), and ``RTWT`` (:1787), the ``STOVN`` floor (:1792) and ``STOVWT`` (:1802) last. So PN4
carries the **pre-growth** ``STOVWT`` and ``RTWT`` (yesterday's end, or the emergence values on the
emergence day) and today's ``TCNP``/``TMNC``; ``MZ_NUPTAK`` (``M/MZ_NUPTAK.for:244-270``) writes the
root senescence ``SENESCE`` that ``SoilOrg`` takes the next day (P18). ``SoilNi`` subtracts
yesterday's uptake (P22, ``S/Inorganic_N/SOILNI.for:351-352``); the hydrolysis
(``SOILNI.for:526-527``) and ``Denit_Ceres`` (``S/GHG/Denit_Ceres.for:127``) read the carbon of the
previous ``SoilOrg`` INTEGR (PN5 ``ssomc``, ``litc``). ``OC(1)`` comes from ``SomLitC`` through
``SOILDYN`` (``S/SoilUtilities/SOILDYN.for:1202``), which runs before ``SoilOrg`` INTEGR
(``S/SOIL.for:127``) and so uses the previous day's ``SomLitC``: the OXLAYER RATE call of day d
(``SOILNI.for:421``) sees the ``SomLitC`` of d-2, the INTEGR call (``SOILNI.for:903``) that of d-1.
``solutes.rate`` therefore reads PN5 ``somlitc`` with lag 1 and updates its carried ``OC(1)`` after
its OXLAYER RATE call.

Layer axes: the soil and crop layers are the DSSAT layers ``1..NL`` (``n_layer``, grid
``dssat_layers``); the organic-matter fluxes and pools also carry the surface layer ``0`` of
``SoilOrg`` in front (``n_layer+1``, grid :data:`SOM_GRID`).

Inputs of the soil nitrogen (not ports): :class:`SoilNInitial` (parameters per sample) and
:class:`SoilNAdditions` (forcing, one row per day), filled host-side from the FileX, the soil file and
the engine's standard data by :func:`agrijax.sites.soil_n_inputs.soil_n_inputs` and read by the
inorganic-nitrogen slot (``solutes``): the initial ``NO3``/``NH4`` and the season constants ``PH``,
``CEC``, ``ADCOEF`` of ``SoilNi_init`` and ``SOILDYN``, and per day the fertiliser additions of
``Fert_Place`` with the urea window and ``LFD10`` of ``SoilNi``. The organic-matter slot (``soil_om``)
reads :class:`SoilOmInitial` (parameters per sample: the initial residue of ``SoilOrg_init``, the
residue chemistry of ``RESCH048.SDA`` it and the crop's senescence use, the soil-file ``OC``, ``TOTN``,
``BD`` and ``DMOD``) and :class:`SoilOmAdditions` (forcing, one row per day: ``OM_Place``'s ``OMAData``
with the chemistry of the day's residue type), filled by
:func:`agrijax.sites.soil_om_inputs.soil_om_inputs`.

DSSAT-CSM is distributed under the BSD 3-clause licence (Copyright 1998-2026 DSSAT Foundation,
University of Florida, International Fertilizer Development Center); the variable meanings below
follow its source (notice retained in ``THIRD_PARTY_NOTICES.md``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.state import Forcing, Params, State, field

from .crop import CropNUptake, CropResidueOut, CropSoilNIn
from .soil import NodeNUptake, SoilMineralN

__all__ = [
    "N_PORT_ROWS",
    "REUSED_RECORDS",
    "SOM_GRID",
    "CropNFactor",
    "CropTissueN",
    "NPortRow",
    "SoilNAdditions",
    "SoilNConc",
    "SoilNInitial",
    "SoilNPlant",
    "SoilOmAdditions",
    "SoilOmInitial",
    "SomNFlux",
]

_C = ("n_crop",)
_L = ("n_layer",)
_L0 = ("n_layer+1",)
_T = ("T",)
_TL = ("T", "n_layer")
_TL0 = ("T", "n_layer+1")
#: the three pools of fresh organic matter (carbohydrate, cellulose, lignin)
_POOLS = ("3",)
_TPOOLS = ("T", "3")
_LAYERS = "dssat_layers"
#: grid of the organic-matter layer axis: the DSSAT layers with ``SoilOrg``'s surface layer 0 in front
SOM_GRID = "dssat_layers_l0"

#: the records of the post-M3 ports the nitrogen day reuses, by port id (the classes ``PORTS`` names)
REUSED_RECORDS: dict[str, type] = {
    "P18": CropResidueOut,
    "P19": SoilMineralN,
    "P20": CropSoilNIn,
    "P21": CropNUptake,
    "P22": NodeNUptake,
}


def _dtype(dtype: Any) -> Any:
    return dtype if dtype is not None else jnp.result_type(float)


# ------------------------------------------------------------------------------- PN4 crop tissue N
class CropTissueN(State):
    """The crop's tissue nitrogen as the day's nitrogen blocks see it (PN4,
    ``iface.crop_tissue_n.<slot>``), published by the crop entry ``n_conc`` after phenology and
    before growth, read the same day by the computed P10 producer ``n_supply.<slot>.ceres_maize_nfacto``
    and by the crop's ``n_tissue``, ``n_uptake`` and ``n_floor`` entries.

    ``tanc``, ``stovn``, ``rootn``, ``ranc`` are yesterday's end-of-day values (``MZ_NFACTO`` at
    MZ_GROSUB.for:1039 reads ``TANC`` before today's uptake), ``vmnc`` the same after the stage-4 reset
    ``VMNC = TMNC`` (:927); ``stovwt`` and ``rtwt`` are the **pre-growth** weights (``RTWT`` changes only
    at :1787, ``STOVWT`` only at :1802; on the emergence day the emergence values of :980-983, and
    the emergence nitrogen of :991-996 in ``tanc``, ``stovn``, ``rootn``, ``ranc``); ``tcnp``,
    ``tmnc`` and ``rmnc = 0.75 RCNP`` (:1538) are today's, from today's ``xstage`` (:1029-1034;
    ``TMNC`` is updated only while ``XSTAGE < 4``). ``grosub_stage`` is the ``ISTAGE`` of today's
    ``MZ_GROSUB`` INTEGR pass when it gets past the maturity-day return (MZ_GROSUB.for:1014-1016;
    ``MZ_CERES.for:661`` calls it in stages 1-6), and ``0`` on the days it does not run that far: the
    days ``MZ_NFACTO`` is not called (:1039), on which the nitrogen factors keep their values.
    """

    tanc: Array = field(
        unit="g g-1",
        description="nitrogen concentration of the tops (stover) before today's uptake",
        fortran_name="TANC",
        dims=_C,
    )
    tcnp: Array = field(
        unit="g g-1",
        description="critical nitrogen concentration of the tops, today's",
        fortran_name="TCNP",
        dims=_C,
    )
    tmnc: Array = field(
        unit="g g-1",
        description="minimum nitrogen concentration of the tops, today's (frozen from XSTAGE 4 on)",
        fortran_name="TMNC",
        dims=_C,
    )
    rmnc: Array = field(
        unit="g g-1",
        description="minimum nitrogen concentration of the roots (0.75 RCNP)",
        fortran_name="RMNC",
        dims=_C,
    )
    stovwt: Array = field(
        unit="g plant-1",
        description="stover (leaf + stem) weight before today's growth",
        fortran_name="STOVWT",
        dims=_C,
    )
    rtwt: Array = field(
        unit="g plant-1", description="root weight before today's growth", fortran_name="RTWT", dims=_C
    )
    stovn: Array = field(
        unit="g plant-1", description="stover nitrogen before today's blocks", fortran_name="STOVN", dims=_C
    )
    rootn: Array = field(
        unit="g plant-1", description="root nitrogen before today's blocks", fortran_name="ROOTN", dims=_C
    )
    ranc: Array = field(
        unit="g g-1",
        description="nitrogen concentration of the roots before today's blocks",
        fortran_name="RANC",
        dims=_C,
    )
    vmnc: Array = field(
        unit="g g-1",
        description="minimum vegetative nitrogen concentration in grain fill (TMNC at the start of stage 5)",
        fortran_name="VMNC",
        dims=_C,
    )
    xstage: Array = field(
        unit="-", description="non-integer growth stage of today", fortran_name="XSTAGE", dims=_C
    )
    grosub_stage: Array = field(
        unit="-",
        description="ISTAGE of today's MZ_GROSUB pass beyond the maturity-day return (0: no MZ_NFACTO call)",
        fortran_name="ISTAGE",
        dims=_C,
    )

    @classmethod
    def zeros(cls, n_crop: int, dtype: Any = None) -> CropTissueN:
        """No crop: every weight, amount and concentration 0, ``grosub_stage = 0`` (no call)."""
        z = jnp.zeros((n_crop,), dtype=_dtype(dtype))
        return cls(
            tanc=z,
            tcnp=z,
            tmnc=z,
            rmnc=z,
            stovwt=z,
            rtwt=z,
            stovn=z,
            rootn=z,
            ranc=z,
            vmnc=z,
            xstage=z,
            grosub_stage=jnp.zeros((n_crop,), dtype=jnp.int32),
        )


# ------------------------------------------------------------------------- PN5 SOM N flux, carbon
class SomNFlux(State):
    """What the organic-matter slot hands the inorganic-nitrogen slot (PN5, ``iface.som_n_flux``),
    by layer ``0..NL`` (the surface layer 0 of ``SoilOrg`` in front).

    ``mnr`` and ``imm`` are today's mineralisation and immobilisation (``SoilOrg`` RATE), read the
    same day by ``SoilNi`` RATE (S/Inorganic_N/SOILNI.for:557-563). ``ssomc``, ``litc`` and
    ``somlitc = ssomc + litc`` (S/CERES_OrganicMatter/SoilOrg.for:779) are the carbon pools after
    ``SoilOrg`` INTEGR, read the **next** day by ``solutes.rate``: the urea hydrolysis
    (SOILNI.for:526-527), the denitrification (S/GHG/Denit_Ceres.for:127) and, through ``SOILDYN``'s
    ``OC`` (S/SoilUtilities/SOILDYN.for:1202), the oxidation layer (``OC(1)`` of the OXLAYER RATE call
    from the ``SomLitC`` of d-2, of the INTEGR call from that of d-1)."""

    mnr: Array = field(
        unit="kg ha-1 d-1",
        description="nitrogen mineralised in each layer today",
        fortran_name="MNR",
        dims=_L0,
        grid=SOM_GRID,
    )
    imm: Array = field(
        unit="kg ha-1 d-1",
        description="nitrogen immobilised in each layer today",
        fortran_name="IMM",
        dims=_L0,
        grid=SOM_GRID,
    )
    ssomc: Array = field(
        unit="kg ha-1",
        description="carbon of the stable soil organic matter (humus) of each layer",
        fortran_name="SSOMC",
        dims=_L0,
        grid=SOM_GRID,
    )
    litc: Array = field(
        unit="kg ha-1",
        description="carbon of the litter (fresh organic matter) of each layer",
        fortran_name="LITC",
        dims=_L0,
        grid=SOM_GRID,
    )
    somlitc: Array = field(
        unit="kg ha-1",
        description="carbon of soil organic matter and litter of each layer (SSOMC + LITC)",
        fortran_name="SomLitC",
        dims=_L0,
        grid=SOM_GRID,
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SomNFlux:
        """No flux and no carbon (``n_layer + 1`` entries: the surface layer and ``n_layer`` layers)."""
        z = jnp.zeros((n_layer + 1,), dtype=_dtype(dtype))
        return cls(mnr=z, imm=z, ssomc=z, litc=z, somlitc=z)


# ---------------------------------------------------------------------------- PN6 crop N factors
class CropNFactor(State):
    """The nitrogen factor ``NFAC`` of ``MZ_NFACTO`` and the translocatable-nitrogen intermediates of
    the grain nitrogen block (PN6, ``iface.crop_nfac.<slot>``), written by the computed P10 producer
    ``n_supply.<slot>.ceres_maize_nfacto`` from the same day's PN4 and read the same day by the
    crop's ``n_tissue``, which never recomputes them.

    ``NFAC = 1 - (TCNP - TANC) / (TCNP - TMNC)`` clamped to ``[0.001, 1]`` (M/MZ_NFACTO.for:61, 80-81);
    ``XNF = 0.15 + 0.25 NFAC``, ``NPOOL1 = STOVWT (VANC - VMNC)``, ``NPOOL2 = RTWT (RANC - RMNC)``,
    ``TNLAB = XNF NPOOL1``, ``RNLAB = XNF NPOOL2`` (M/MZ_GROSUB.for:1544-1553, with ``RANC`` and
    ``VANC`` raised to their minima first, :1540-1547). DSSAT evaluates the intermediates only when
    the day's grain nitrogen sink ``NSINK`` is not 0 (:1537); the consumers apply that gate."""

    nfac: Array = field(
        unit="-",
        description="nitrogen factor of the vegetative tissue (1 = none)",
        fortran_name="NFAC",
        dims=_C,
    )
    xnf: Array = field(
        unit="-",
        description="fraction of the labile vegetative nitrogen available to the grain",
        fortran_name="XNF",
        dims=_C,
    )
    tnlab: Array = field(
        unit="g plant-1", description="labile nitrogen of the stover", fortran_name="TNLAB", dims=_C
    )
    rnlab: Array = field(
        unit="g plant-1", description="labile nitrogen of the roots", fortran_name="RNLAB", dims=_C
    )
    npool1: Array = field(
        unit="g plant-1",
        description="stover nitrogen above its minimum concentration",
        fortran_name="NPOOL1",
        dims=_C,
    )
    npool2: Array = field(
        unit="g plant-1",
        description="root nitrogen above its minimum concentration",
        fortran_name="NPOOL2",
        dims=_C,
    )

    @classmethod
    def initial(cls, n_crop: int, dtype: Any = None) -> CropNFactor:
        """The values of ``MZ_GROSUB``'s seasonal initialisation: ``NFAC = 1`` (M/MZ_NFACTO.for:50),
        ``XNF = TNLAB = RNLAB = NPOOL1 = NPOOL2 = 0`` (M/MZ_GROSUB.for SEASINIT)."""
        z = jnp.zeros((n_crop,), dtype=_dtype(dtype))
        return cls(nfac=jnp.ones_like(z), xnf=z, tnlab=z, rnlab=z, npool1=z, npool2=z)


# -------------------------------------------------------------------- PN7 soil N concentrations
class SoilNConc(State):
    """Mineral nitrogen concentrations of the DSSAT layers (PN7, ``iface.soil_n_conc``), as the soil
    nitrogen INTEGR forms them (``NO3 = SNO3 KG2PPM``, ``NH4 = SNH4 KG2PPM``,
    ``KG2PPM = 10 / (BD DLAYR)``, S/Inorganic_N/SOILNI.for:926-927). The crop's ``n_uptake`` and
    ``roots`` read only ``kg2ppm``, the same day, and form the concentrations from the P20 amounts
    (``MZ_NUPTAK`` turns them back into amounts, M/MZ_NUPTAK.for:130-131; ``MZ_ROOTGR``'s ``RNFAC``,
    M/MZ_ROOTS.for:153). ``SoilOrg`` reads all three fields the next day (``SNO3 = NO3 / KG2PPM``,
    S/CERES_OrganicMatter/SoilOrg.for:540-543). Carried as a record so the concentrations ``SoilOrg``
    reads are DSSAT's, not a recomputation."""

    no3_ppm: Array = field(
        unit="mg kg-1",
        description="nitrate nitrogen concentration of each layer",
        fortran_name="NO3",
        dims=_L,
        grid=_LAYERS,
    )
    nh4_ppm: Array = field(
        unit="mg kg-1",
        description="ammonium nitrogen concentration of each layer",
        fortran_name="NH4",
        dims=_L,
        grid=_LAYERS,
    )
    kg2ppm: Array = field(
        unit="mg kg-1 ha kg-1",
        description="conversion of an amount (kg ha-1) to a concentration (mg kg-1) in each layer",
        fortran_name="KG2PPM",
        dims=_L,
        grid=_LAYERS,
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SoilNConc:
        """No mineral nitrogen (and a zero conversion factor: a padded layer)."""
        z = jnp.zeros((n_layer,), dtype=_dtype(dtype))
        return cls(no3_ppm=z, nh4_ppm=z, kg2ppm=z)


# ------------------------------------------------------ PN8 plant-available N at the soil RATE
class SoilNPlant(State):
    """Plant-available mineral nitrogen of the DSSAT layers as the soil nitrogen RATE leaves it (PN8,
    ``iface.soil_n_plant``): ``NO3_plant = (SNO3 + DLTSNO3) KG2PPM`` and ``NH4_plant = (SNH4 + DLTSNH4)
    KG2PPM`` (``S/Inorganic_N/SOILNI.for:873-876``, after the day's uptake is subtracted, :351-352, and
    the day's changes are formed). ``LAND`` hands these to ``PLANT`` at RATE
    (``CSM_Main/LAND.for:342``); at INTEGR and SEASINIT ``SoilNi`` sets them to the concentrations
    ``NO3``, ``NH4`` (``SOILNI.for:998-999``), which are PN7's ``no3_ppm``, ``nh4_ppm``, so a crop
    reading them at INTEGR reads PN7. The record is valid only from its producer to the crop's RATE
    of the same day: it keeps the RATE value afterwards, which is not DSSAT's value after INTEGR.

    Written by ``solutes.plant_n`` (:mod:`agrijax.processes.solutes.plant_n`) right after
    ``solutes.rate``, only in a day whose crop reads it at RATE: the CERES-Maize day reads none and
    has no such entry. A crop whose nitrogen uptake runs at INTEGR reads PN7."""

    no3_plant_ppm: Array = field(
        unit="mg kg-1",
        description="nitrate nitrogen concentration available to the plant at the soil RATE",
        fortran_name="NO3_plant",
        dims=_L,
        grid=_LAYERS,
    )
    nh4_plant_ppm: Array = field(
        unit="mg kg-1",
        description="ammonium nitrogen concentration available to the plant at the soil RATE",
        fortran_name="NH4_plant",
        dims=_L,
        grid=_LAYERS,
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SoilNPlant:
        """No mineral nitrogen."""
        z = jnp.zeros((n_layer,), dtype=_dtype(dtype))
        return cls(no3_plant_ppm=z, nh4_plant_ppm=z)


# ----------------------------------------------------------------- inputs of the soil nitrogen
class SoilNInitial(Params):
    """The initial mineral nitrogen and the season-constant soil chemistry of the DSSAT layers, per
    sample (parameters, not a port).

    ``no3_init``/``nh4_init`` are the ``*INITIAL CONDITIONS`` ``SNO3``/``SNH4`` matched onto the
    DSSAT layers (``InputModule/IPSLIN.for:165-166``) as ``SoilNi_init`` reads them from
    ``DSSAT48.INP`` (``FORMAT (14X, 2 (1X, F5.1))``, S/Inorganic_N/SoilNi_init.for:97-98), before its
    floor and its conversion to kg ha-1 (:127-132). ``ph``, ``cec``, ``adcoef`` are the soil file's
    ``SLHW``, ``SCEC``, ``SADC`` (``InputModule/IPSOIL_Inp.for:406-415``) on the DSSAT layers with
    ``SOILDYN``'s defaults (``PH`` 7 outside ``(1, 10]``, ``CEC`` 15.5 if not positive, ``ADCOEF`` 0 if
    not positive; S/SoilUtilities/SOILDYN.for:523-524, 535-536, 559-560); ``SOILDYN``'s organic-matter
    update does not change them (:1399-1409), so they are constant over the season. ``oc`` is the
    soil file's ``SLOC`` on the DSSAT layers as ``SOILDYN`` SEASINIT holds it (``SOILPROP % OC``,
    S/SoilUtilities/SOILDYN.for:862), the organic carbon the oxidation layer reads at its SEASINIT
    (``OXLT``, S/Inorganic_N/OXLAYER.for:126) and, until ``SOILDYN``'s first INTEGR replaces it
    (SOILDYN.for:1202), at its first RATE call (:236); required, as the oxidation layer cannot start
    without it. Padded layers (beyond ``NLAYR``) are 0."""

    no3_init: Array = field(
        unit="mg kg-1",
        description="initial nitrate nitrogen concentration of each layer (as SoilNi_init reads it)",
        fortran_name="NO3",
        dims=_L,
        grid=_LAYERS,
    )
    nh4_init: Array = field(
        unit="mg kg-1",
        description="initial ammonium nitrogen concentration of each layer (as SoilNi_init reads it)",
        fortran_name="NH4",
        dims=_L,
        grid=_LAYERS,
    )
    ph: Array = field(
        unit="-", description="soil pH in water of each layer", fortran_name="PH", dims=_L, grid=_LAYERS
    )
    cec: Array = field(
        unit="-",
        description="cation exchange capacity of each layer, cmol kg-1 (no mol in the unit grammar)",
        fortran_name="CEC",
        dims=_L,
        grid=_LAYERS,
    )
    adcoef: Array = field(
        unit="cm3 g-1",
        description="anion adsorption coefficient of each layer (nitrate retardation)",
        fortran_name="ADCOEF",
        dims=_L,
        grid=_LAYERS,
    )
    oc: Array = field(
        unit="%",
        description="organic carbon of each layer at the season start (g[C] per 100 g soil)",
        fortran_name="OC",
        dims=_L,
        grid=_LAYERS,
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SoilNInitial:
        """No mineral nitrogen and zero chemistry (padded layers)."""
        z = jnp.zeros((n_layer,), dtype=_dtype(dtype))
        return cls(no3_init=z, nh4_init=z, ph=z, cec=z, adcoef=z, oc=z)


class SoilNAdditions(Forcing):
    """The day's fertiliser additions and the urea and oxidation-layer switches of the soil nitrogen,
    one row per simulated day (forcing, time axis first; not a port).

    The additions are ``Fert_Place``'s ``FERTDATA`` after its RATE call of the day (Mg/Fert_Place.for:
    ``ADDSNO3/ADDSNH4/ADDUREA`` by layer, ModuleDefs.for:287, added by ``SoilNi`` at
    S/Inorganic_N/SOILNI.for:363-366; ``ADDOXU/ADDOXH4/ADDOXN3`` of the surface oxidation layer,
    ModuleDefs.for:285; ``FERTYPE``, read by OXLAYER.for:111; ``UNINCO``, false at the season start and
    true from the first application with a mixing efficiency below 0.98, Fert_Place.for:266, 749).
    ``fert_day`` is ``FERTDAY == YRDOY`` (SOILNI.for:361), the day ``SoilNi`` adds the fertiliser,
    resets ``OXLAYR % DailyCalc`` (:389) and moves ``LFD10`` (:390). ``iuon`` is the urea flag as the
    hydrolysis reads it (:523): set by an application with urea in a layer (:367-370), cleared on the
    flush day; ``urea_flush`` is the day the remaining urea goes to ammonium (``DOY == IUOF``, :433;
    ``IUOF`` the day of year 21 days after the latest urea application, 0 before the first). ``lfd10``
    is ``LFD10`` as ``SoilNi`` passes it to OXLAYER (``YRSIM`` at the season start, :309; the
    fertiliser day + 10 days from each fertiliser day on, :390)."""

    add_no3: Array = field(
        unit="kg ha-1 d-1",
        description="nitrate nitrogen of today's fertiliser added to each layer",
        fortran_name="ADDSNO3",
        dims=_TL,
        grid=_LAYERS,
    )
    add_nh4: Array = field(
        unit="kg ha-1 d-1",
        description="ammonium nitrogen of today's fertiliser added to each layer",
        fortran_name="ADDSNH4",
        dims=_TL,
        grid=_LAYERS,
    )
    add_urea: Array = field(
        unit="kg ha-1 d-1",
        description="urea nitrogen of today's fertiliser added to each layer",
        fortran_name="ADDUREA",
        dims=_TL,
        grid=_LAYERS,
    )
    add_oxu: Array = field(
        unit="kg ha-1 d-1",
        description="urea nitrogen of today's fertiliser added to the surface oxidation layer",
        fortran_name="ADDOXU",
        dims=_T,
    )
    add_oxh4: Array = field(
        unit="kg ha-1 d-1",
        description="ammonium nitrogen of today's fertiliser added to the surface oxidation layer",
        fortran_name="ADDOXH4",
        dims=_T,
    )
    add_oxn3: Array = field(
        unit="kg ha-1 d-1",
        description="nitrate nitrogen of today's fertiliser added to the surface oxidation layer",
        fortran_name="ADDOXN3",
        dims=_T,
    )
    fert_day: Array = field(
        unit="-", description="fertiliser applied today (FERTDAY == YRDOY)", fortran_name="FERTDAY", dims=_T
    )
    fertype: Array = field(
        unit="-",
        description="fertiliser type number of the latest application (0 before the first)",
        fortran_name="FERTYPE",
        dims=_T,
    )
    uninco: Array = field(
        unit="-",
        description="a fertiliser of the season was not fully incorporated (the oxidation layer is active)",
        fortran_name="UNINCO",
        dims=_T,
    )
    iuon: Array = field(
        unit="-", description="urea present: today's hydrolysis runs", fortran_name="IUON", dims=_T
    )
    urea_flush: Array = field(
        unit="-",
        description="the remaining urea turns into ammonium today (day of year == IUOF)",
        fortran_name="IUOF",
        dims=_T,
    )
    lfd10: Array = field(
        unit="YYYYDDD",
        description="10 days after the latest fertiliser day (the simulation start before the first)",
        fortran_name="LFD10",
        dims=_T,
    )

    @classmethod
    def none(cls, n_days: int, n_layer: int, yrsim: int, dtype: Any = None) -> SoilNAdditions:
        """No fertiliser over ``n_days`` days from the simulation start ``yrsim`` (``YYYYDDD``): no
        additions, every switch off, ``FERTYPE = 0``, ``LFD10 = YRSIM`` (SOILNI.for:309)."""
        dt = _dtype(dtype)
        zl = jnp.zeros((n_days, n_layer), dtype=dt)
        z = jnp.zeros((n_days,), dtype=dt)
        no = jnp.zeros((n_days,), dtype=bool)
        return cls(
            add_no3=zl,
            add_nh4=zl,
            add_urea=zl,
            add_oxu=z,
            add_oxh4=z,
            add_oxn3=z,
            fert_day=no,
            fertype=jnp.zeros((n_days,), dtype=jnp.int32),
            uninco=no,
            iuon=no,
            urea_flush=no,
            lfd10=jnp.full((n_days,), yrsim, dtype=jnp.int32),
        )


# ------------------------------------------------------------- inputs of the soil organic matter
class SoilOmInitial(Params):
    """The season's inputs of the CERES soil organic matter (``SoilOrg``), per sample (parameters, not
    a port).

    The initial residue of the previous crop as ``SoilOrg_init`` reads it from ``DSSAT48.INP``
    (S/CERES_OrganicMatter/SoilOrg_init.for:136-146, after its limits :149-153): root residue ``icrt``,
    nodules ``icnod``, surface residue ``icres`` with its nitrogen content ``icren``, the incorporated
    percentage ``icrip`` and depth ``icrid``. ``init_frac`` (``PRCHO``, ``PRCEL``, ``PRLIG``) and
    ``init_rcn`` (``RCN``) are ``IPSOIL``'s chemistry of the previous crop's residue (:158-161,
    S/SoilUtilities/IPSOIL.for:290-319), ``sen_frac`` that of the current crop, which ``SoilOrg`` gives
    the senesced matter (``SEN_PRCHO``, ``SEN_PRCEL``, ``SEN_PRLIG``, S/CERES_OrganicMatter/SoilOrg.for:
    244-254). ``oc``, ``totn``, ``bd`` are ``SOILPROP``'s ``OC``, ``TOTN``, ``BD`` of the DSSAT layers at
    the season initialisation (S/SoilUtilities/SOILDYN.for:276-300, 742-755; ``TotOrgN`` is formed from
    ``totn`` and the initial ``NO3``/``NH4`` of :class:`SoilNInitial`), ``dmod`` the mineralisation factor
    ``DMOD`` (the soil file's ``SLNF``, :854). Padded layers (beyond ``NLAYR``) are 0."""

    icrt: Array = field(
        unit="kg ha-1", description="root residue of the previous crop", fortran_name="ICRT", dims=()
    )
    icnod: Array = field(
        unit="kg ha-1", description="nodules of the previous crop", fortran_name="ICNOD", dims=()
    )
    icres: Array = field(
        unit="kg ha-1", description="surface residue of the previous crop", fortran_name="ICRES", dims=()
    )
    icren: Array = field(
        unit="%", description="nitrogen content of the initial surface residue", fortran_name="ICREN", dims=()
    )
    icrip: Array = field(
        unit="%",
        description="share of the initial surface residue incorporated",
        fortran_name="ICRIP",
        dims=(),
    )
    icrid: Array = field(
        unit="cm", description="depth of the initial residue incorporation", fortran_name="ICRID", dims=()
    )
    init_frac: Array = field(
        unit="-",
        description="carbohydrate, cellulose and lignin fractions of the previous crop's residue",
        fortran_name="PRCHO",
        dims=_POOLS,
    )
    init_rcn: Array = field(
        unit="%",
        description="nitrogen content of the previous crop's root residue",
        fortran_name="RCN",
        dims=(),
    )
    sen_frac: Array = field(
        unit="-",
        description="carbohydrate, cellulose and lignin fractions of the crop's senesced matter",
        fortran_name="SEN_PRCHO",
        dims=_POOLS,
    )
    oc: Array = field(
        unit="%", description="organic carbon of each layer", fortran_name="OC", dims=_L, grid=_LAYERS
    )
    totn: Array = field(
        unit="%", description="total nitrogen of each layer", fortran_name="TOTN", dims=_L, grid=_LAYERS
    )
    bd: Array = field(
        unit="g cm-3",
        description="bulk density of each layer at the season initialisation",
        fortran_name="BD",
        dims=_L,
        grid=_LAYERS,
    )
    dmod: Array = field(
        unit="-",
        description="factor of the humus mineralisation rate of the soil",
        fortran_name="DMOD",
        dims=(),
    )

    @classmethod
    def zeros(cls, n_layer: int, dtype: Any = None) -> SoilOmInitial:
        """No residue, no soil carbon or nitrogen and zero fractions (padded layers)."""
        dt = _dtype(dtype)
        s = jnp.zeros((), dtype=dt)
        z = jnp.zeros((n_layer,), dtype=dt)
        f = jnp.zeros((3,), dtype=dt)
        return cls(
            icrt=s, icnod=s, icres=s, icren=s, icrip=s, icrid=s, init_frac=f, init_rcn=s, sen_frac=f,
            oc=z, totn=z, bd=z, dmod=s,
        )  # fmt: skip


class SoilOmAdditions(Forcing):
    """The day's organic-matter application of ``OM_Place`` (``OMAData`` after its RATE call of the
    day, Mg/OM_Place.for:317-464, ModuleDefs.for:306-316), one row per simulated day (forcing, time
    axis first; not a port).

    ``res_day`` is ``YRDOY == OMAData % ResDAT`` (S/CERES_OrganicMatter/SoilOrg.for:374), the day
    ``SoilOrg`` adds ``res_wt`` (``ResWt``: the surface layer 0 and the soil layers) and ``res_n``
    (``ResE(:, N)``) to its pools with the chemistry ``res_frac`` (``PRCHO``, ``PRCEL``, ``PRLIG`` of
    ``IPSOIL`` for the day's ``RESTYPE``, :375-378, as the host looks them up); ``restype`` is the number
    of the residue type (``RE<nnn>``, 0 without an application). ``cum_res_wt`` and ``cum_res_n`` are the
    season's applied dry matter and nitrogen (``CumResWt``, ``CumResE(N)``, OM_Place.for:444-446), read by
    the organic-nitrogen balance (S/SoilUtilities/SoilNoPoBal.for)."""

    res_day: Array = field(
        unit="-", description="organic matter applied today (YRDOY == ResDAT)", fortran_name="RESDAT", dims=_T
    )
    res_wt: Array = field(
        unit="kg ha-1 d-1",
        description="dry matter of today's application on the surface and in each layer",
        fortran_name="ResWt",
        dims=_TL0,
        grid=SOM_GRID,
    )
    res_n: Array = field(
        unit="kg ha-1 d-1",
        description="nitrogen of today's application on the surface and in each layer",
        fortran_name="ResE",
        dims=_TL0,
        grid=SOM_GRID,
    )
    res_frac: Array = field(
        unit="-",
        description="carbohydrate, cellulose and lignin fractions of today's residue type",
        fortran_name="PRCHO",
        dims=_TPOOLS,
    )
    restype: Array = field(
        unit="-",
        description="residue type number of today's application (0: none)",
        fortran_name="RESTYPE",
        dims=_T,
    )
    cum_res_wt: Array = field(
        unit="kg ha-1",
        description="dry matter applied in the season up to today",
        fortran_name="CumResWt",
        dims=_T,
    )
    cum_res_n: Array = field(
        unit="kg ha-1",
        description="nitrogen applied in the season up to today",
        fortran_name="CumResE",
        dims=_T,
    )

    @classmethod
    def none(cls, n_days: int, n_layer: int, dtype: Any = None) -> SoilOmAdditions:
        """No application over ``n_days`` days (``n_layer + 1`` entries per day: the surface and the
        layers); the fractions are 0."""
        dt = _dtype(dtype)
        zl = jnp.zeros((n_days, n_layer + 1), dtype=dt)
        z = jnp.zeros((n_days,), dtype=dt)
        return cls(
            res_day=jnp.zeros((n_days,), dtype=bool),
            res_wt=zl,
            res_n=zl,
            res_frac=jnp.zeros((n_days, 3), dtype=dt),
            restype=jnp.zeros((n_days,), dtype=jnp.int32),
            cum_res_wt=z,
            cum_res_n=z,
        )


# ------------------------------------------------------------------------------- the port table
class NPortRow(NamedTuple):
    """One row of the module docstring's port table."""

    id: str
    path: str
    record: type
    producer: str
    consumers: tuple[tuple[str, str], ...]  # (entry, phase)


#: the port table of the module docstring, as data (``tests/unit/test_n_records.py`` checks both agree)
N_PORT_ROWS: tuple[NPortRow, ...] = (
    NPortRow(
        "PN4",
        "iface.crop_tissue_n.{slot}",
        CropTissueN,
        "crops.{slot}.n_conc",
        (
            ("n_supply.{slot}.ceres_maize_nfacto", "same day"),
            ("crops.{slot}.n_tissue", "same day"),
            ("crops.{slot}.n_uptake", "same day"),
            ("crops.{slot}.n_floor", "same day"),
        ),
    ),
    NPortRow(
        "PN5",
        "iface.som_n_flux",
        SomNFlux,
        "soil_om.rate (mnr, imm); soil_om.integr (ssomc, litc, somlitc)",
        (("solutes.rate", "mnr, imm: same day; ssomc, litc, somlitc: lag 1"),),
    ),
    NPortRow(
        "PN6",
        "iface.crop_nfac.{slot}",
        CropNFactor,
        "n_supply.{slot}.ceres_maize_nfacto",
        (("crops.{slot}.n_tissue", "same day"),),
    ),
    NPortRow(
        "PN7",
        "iface.soil_n_conc",
        SoilNConc,
        "solutes.integr (replay: solutes.forcing_replay)",
        (
            ("crops.{slot}.n_uptake", "kg2ppm: same day"),
            ("crops.{slot}.roots", "kg2ppm: same day"),
            ("soil_om.rate", "no3_ppm, nh4_ppm, kg2ppm: lag 1"),
        ),
    ),
    NPortRow(
        "P18",
        "iface.crop_residue.{slot}",
        CropResidueOut,
        "crops.{slot}.n_uptake",
        (("soil_om.rate", "lag 1"),),
    ),
    NPortRow(
        "P19",
        "iface.soil_n",
        SoilMineralN,
        "solutes.integr (replay: solutes.forcing_replay)",
        (("crops.{slot}.n_remap_in", "same day"),),
    ),
    NPortRow(
        "P20",
        "iface.crop_soil_n.{slot}",
        CropSoilNIn,
        "crops.{slot}.n_remap_in",
        (("crops.{slot}.n_uptake", "same day"), ("crops.{slot}.roots", "same day")),
    ),
    NPortRow(
        "P21",
        "iface.n_uptake.{slot}",
        CropNUptake,
        "crops.{slot}.n_uptake",
        (("crops.{slot}.publish_n_uptake", "same day"),),
    ),
    NPortRow(
        "P22",
        "iface.root_n_uptake.{slot}",
        NodeNUptake,
        "crops.{slot}.publish_n_uptake",
        (("solutes.rate", "lag 1"),),
    ),
)

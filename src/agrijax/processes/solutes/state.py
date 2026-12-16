"""State, parameters and daily inputs of the DSSAT-CSM v4.8.6.0 inorganic soil nitrogen ``SoilNi``.

:class:`SolutesState` is the module state at the reserved namespace ``solutes``: the layer pools
``SNO3``, ``SNH4``, ``UREA`` [kg N ha-1], the day's rates ``DLTSNO3``, ``DLTSNH4``, ``DLTUREA``
(formed by ``SoilNi`` RATE and integrated by its INTEGR, ``S/Inorganic_N/SOILNI.for:903-915``), the
carried locals of ``SoilNi`` and of the routines it calls (:data:`SOILNI_CARRIED` and, for the
oxidation layer ``OXLAYER``/``EQUIL2``, :data:`OXLAYER_CARRIED` list every ``SAVE`` name that a call
reads before it writes it and where it lives here), the oxidation layer's record ``OXLAYR``, the
day's process totals and the season accumulators of ``SoilNiBal``, the carried ``KG2PPM``, and
eight ports:

=============  ====================  ===========================  ================================
port           record                path                         use
=============  ====================  ===========================  ================================
sw             (array)               P7 soil_water.theta          read by RATE: the start-of-day SW
soil_temp      DssatSoilTemperature  PC3 iface.soil_temp_dssat    read by RATE: ST of yesterday's
                                                                  STEMP (SOIL RATE before SPAM)
canopy         CanopyRecord          P6 iface.canopy.c            read by RATE: lai, yesterday's
                                                                  XHLAI (lag 1; one crop)
albedo         SoilAlbedo            PD2 iface.soil_albedo        read by RATE: msalb, the same day
som_flux       SomNFlux              PN5 iface.som_n_flux         read: mnr, imm (today), ssomc,
                                                                  litc (yesterday's SoilOrg INTEGR)
uptake         NodeNUptake           P22 iface.root_n_uptake.c    read: yesterday's UNO3, UNH4
                                                                  (lag 1)
soil_n         SoilMineralN          P19 iface.soil_n             written by INTEGR: SNO3, SNH4
soil_n_conc    SoilNConc             PN7 iface.soil_n_conc        written by INTEGR: NO3, NH4,
                                                                  KG2PPM
=============  ====================  ===========================  ================================

``KG2PPM`` is set by ``SOILDYN`` only at RUNINIT, SEASINIT and INTEGR (``S/SoilUtilities/
SOILDYN.for:742, 997, 1368``): the value ``SoilNi`` RATE reads is the one of yesterday's ``SOILDYN``
INTEGR (on the first day the SEASINIT one). ``solutes`` keeps it as its own carried state
(``kg2ppm``): ``soilni_init`` forms the SEASINIT value ``10 / (BD DLAYR)`` and ``soilni_integr``
stores the day's phase-``soil_integr`` value it also writes to PN7, read by the next RATE. The
weather, the replayed nitrogen-on soil properties (``BD``, ``DLAYR``, ``DUL``, ``LL``, ``SAT`` at the
phase ``soil``, ``KG2PPM`` at the phase ``soil_integr``), the water fluxes and the day's fertiliser
additions are the forcing :class:`SolutesForcing`, each at the phase its call reads it
(``S/Inorganic_N/SOILNI.for``: RATE ``:340-877``, INTEGR ``:888-929``); the additions are the record
``SoilNAdditions``. The season's soil-nitrogen inputs
(initial ``NO3``/``NH4``, the soil-file columns ``PH``, ``CEC``, ``ADCOEF`` and the season-start
``OC``) are the record ``SoilNInitial`` of :class:`SolutesParams`.

Layers are the DSSAT layers padded to a fixed ``n_layer`` (``NL = 20``,
``Utilities/ModuleDefs.for:49``): a padded layer has ``DLAYR = 0`` and ``KG2PPM = 0`` and holds no
nitrogen. Flooded fields (``NBUND > 0``, ``FLOOD > 0``), tillage (``TILLVALS % NTIL > 0``), tile
drainage (``TDLNO > 0``), slow-release fertiliser (``NActiveSR > 0``), the nitrification and urease
inhibitors (``NIData``, ``UIData``), the DayCent denitrification (``MEGHG`` 1 or 2) and the switches
``NSWITCH`` 5, 6 and 8 are not ported (none occurs on the acceptance set).

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for, SoilNi_init.for; Soil/GHG/Denit_Ceres.for,
nox_pulse.f90 (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of Florida, International
Fertilizer Development Center).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array

from agrijax.core.ports import port
from agrijax.core.state import Forcing, Params, State, field
from agrijax.iface.crop import CanopyRecord
from agrijax.iface.nitrogen import SoilNAdditions, SoilNConc, SoilNInitial, SomNFlux
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients

__all__ = [
    "OXLAYER_CARRIED",
    "SOILNI_CARRIED",
    "SolutesForcing",
    "SolutesParams",
    "SolutesState",
]

_L = ("n_layer",)
_LT = ("T", "n_layer")
_LAYERS = "dssat_layers"
_PPT = ("15",)
_PL = ("2",)
_PM = ("6",)
_PH = ("13",)


def _layer(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_L, grid=_LAYERS)


def _scalar(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=())


def _day_layer(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_LT, grid=_LAYERS)


def _day(unit: str, description: str, fortran_name: str = "") -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims="T")


#: every ``SAVE`` name of ``SoilNi`` (``SOILNI.for:80``) and of the routines it calls that a call
#: reads before it writes it (the read-before-write subsets of the reference's index), with where
#: it lives in :class:`SolutesState` (``"field: <name>"``) or why it needs no carried value. A name
#: read before written but rewritten before any use of the old value on the ported path is listed
#: with that reason; ``tests/unit/test_solutes_init.py`` pins the key set to the index.
SOILNI_CARRIED: dict[str, dict[str, str]] = {
    "SOILNI": {
        "ALGFIX": "flood: written by FLOOD_CHEM (NBUND > 0), read only by SoilNiBal; 0 without flood",
        "BD1": "field: bd1 (the SEASINIT BD(1) of FLOOD_CHEM, Flood_Chem.for:130; read only by OXLAYER)",
        "CIMMOBN": "field: cimmobn",
        "CLEACH": "field: cleach",
        "CMINERN": "field: cminern",
        "CN2ONITRIF": "field: cn2onitrif",
        "CNETMINRN": "output only: CMINERN - CIMMOBN (:961), read by OpSoilNi",
        "CNITRIFY": "field: cnitrify",
        "CNOFLUX": "field: cnoflux",
        "CNOX": "field: cnox (accumulated in Denit_Ceres, passed back)",
        "CNTILEDR": "field: cntiledr (no tile drain: stays 0)",
        "CNUPTAKE": "output only: WTNUP * 10 (:971)",
        "CUMFNRO": "flood: written by FLOOD_CHEM, 0 without flood",
        "CUMSUMFERT": "field: cumsumfert",
        "DD0": "recomputed each RATE by DayCent_diffusivity (:451) before its use; the SEASINIT "
        "read (:314) is the DayCent denitrification (MEGHG = 1), not ported",
        "DLTSNH4": "field: dltsnh4 (RATE -> INTEGR, :903-914)",
        "DLTSNO3": "field: dltsno3 (RATE -> INTEGR, :903-913)",
        "DLTUREA": "field: dlturea (RATE -> INTEGR, :903-915)",
        "IUOF": "forcing: SoilNAdditions urea_flush (DOY == IUOF, :433)",
        "IUON": "forcing: SoilNAdditions iuon (:523, :856)",
        "LFD10": "forcing: SoilNAdditions lfd10 (read by the oxidation layer, OXLAYER.for:173, 220)",
        "N2ONITRIF": "field: n2o_nitrif (the day's value, summed in INTEGR :944)",
        "N2O_DATA": "N2O output record (N2Oemit, OpN2O, not ported); its wfps is formed each RATE "
        "(:518) before Denit_Ceres reads it",
        "NITRIF": "field: nitrif (the day's value)",
        "NOFLUX": "field: noflux (the day's value)",
        "OXLAYR": "fields: the OxLayerType record (OXLAYER_CARRIED['OXLAYR'])",
        "PN2ONITRIF": "coefficient: pn2o_nitrif (a constant set at SEASINIT :260)",
        "SNH4": "field: snh4",
        "SNO3": "field: sno3",
        "SWEF": "field: swef (SEASINIT :292, from the SEASINIT DLAYR(1))",
        "TFNITY": "field: tfnity",
        "TIMMOBN": "recomputed in INTEGR (:948-952) before its use",
        "TMINERN": "recomputed in INTEGR (:948-951) before its use",
        "TNH4": "output only: recomputed in INTEGR (:936-941)",
        "TNH4NO3": "output only: recomputed in INTEGR (:956)",
        "TNITRIFY": "field: tnitrify (the day's value, accumulated in INTEGR :963)",
        "TNO3": "output only: recomputed in INTEGR (:937-942)",
        "TNOFLUXD": "field: tnofluxd (the day's value, accumulated in INTEGR :965)",
        "TNOM": "debug accumulator, never used (:567)",
        "TOTAML": "field: totaml (accumulated by OXLAYER RATE, OXLAYER.for:361)",
        "TOTFLOODN": "flood: written by FLOOD_CHEM, 0 without flood",
        "TUREA": "output only: recomputed in INTEGR (:938-943)",
        "UREA": "field: urea",
        "WTNUP": "field: wtnup",
        "XMIN": "0: the SAVEd value is 0 (static storage) and :677 writes 0.0 in every layer",
    },
    "DENIT_CERES": {
        "CN2": "field: cn2",
        "CN2ODENIT": "field: cn2odenit",
        "DENITRIF": "field: denitrif (the day's value)",
        "DLAG": "field: dlag",
        "N2FLUX": "field: n2_flux (the day's value)",
        "N2ODENIT": "field: n2o_denit (the day's value)",
        "NDAYS_WET": "field: ndays_wet",
        "TN2D": "output only: the day's sum of N2FLUX (:257)",
        "TN2ODENITD": "output only: the day's sum of N2ODENIT (:255)",
    },
    "NOX_PULSE": {
        "MPTR": "pointer of the ring buffers: the buffers are kept rotated, current entry first",
        "NPH": "pointer of the ring buffers: the buffers are kept rotated, current entry first",
        "NPL": "pointer of the ring buffers: the buffers are kept rotated, current entry first",
        "NPM": "pointer of the ring buffers: the buffers are kept rotated, current entry first",
        "NPPT": "pointer of the ring buffers: the buffers are kept rotated, current entry first",
        "PFLAG": "field: pflag",
        "PH": "field: pulse_h",
        "PL": "field: pulse_l",
        "PM": "field: pulse_m",
    },
}


#: the carried state of the oxidation layer (``OXLAYER``, blanket ``SAVE`` ``S/Inorganic_N/OXLAYER.for:24``,
#: and ``EQUIL2``, ``EQUIL2.for:22``): the ``SAVE`` names a call reads before it writes them (the
#: read-before-write subsets of the reference's index), the 12 fields of ``OxLayerType``
#: (``Utilities/ModuleDefs.for:268-275``) that ``SoilNi`` carries in ``OXLAYR`` (copied in
#: ``OXLAYER.for:96-106``, stored ``:458-465``), with where each lives or why it needs no carried
#: value; ``tests/unit/test_solutes_oxlayer.py`` pins the key sets.
OXLAYER_CARRIED: dict[str, dict[str, str]] = {
    "OXLAYER": {
        "ALGACT": "field: algact (SEASINIT 0.1, :142; the logistic update of :208 reads the old value)",
        "AMLOS1": "written on every hour (:350, :353, :356) before its read at :358 (a NaN OXH3P aside)",
        "FPI": "coefficient: ox_fpi (a constant set at SEASINIT :121)",
        "HES": "hour to hour in the scan: hours 7-9 keep hour 6's (:254-258); the first hour of every call "
        "(1 or 6) writes it",
        "OXH3C": "hour to hour in the scan (:330-332); the first hour of every call (1 or 6) writes it",
        "OXNI": "field: oxni (SEASINIT 0.05, :134; ELAG reads the previous call's, :207)",
        "OXPH": "field: oxph (SEASINIT PH(1), :139; kept where no urea is hydrolysed, :314-321)",
        "OXPH1": "hour to hour in the scan: hours 7-12 keep hour 6's (:306-313); the first hour of every "
        "call writes it",
        "STI": "written by one of the two branches of :194-198 before its read at :200 (a NaN ST aside)",
    },
    "OXLAYR": {
        "IBP": "field: ibp (set by AMTHERM, EQUIL2.for:375-377; nothing reads it without flood water)",
        "OXU": "field: oxu",
        "OXH4": "field: oxh4",
        "OXN3": "field: oxn3",
        "OXLT": "field: oxlt (SEASINIT, OXLAYER.for:126-128)",
        "OXMIN4": "field: oxmin4 (0: FLOOD_CHEM assigns it in its RATE branch only, Flood_Chem.for:218)",
        "OXMIN3": "field: oxmin3 (0: Flood_Chem.for:219)",
        "DLTOXU": "field: dltoxu (RATE -> INTEGR, OXLAYER.for:429, 440)",
        "DLTOXH4": "field: dltoxh4",
        "DLTOXN3": "field: dltoxn3",
        "ALGACT": "field: oxlayr_algact (FLOOD_CHEM's 0.1, Flood_Chem.for:127, 340; never read by OXLAYER)",
        "DAILYCALC": "field: daily_calc (stored :458; cleared by SoilNi on a fertiliser day, SOILNI.for:389; "
        "rewritten before any read on an UNINCO day, OXLAYER.for:173-177)",
    },
    "EQUIL2": {
        name: "flood water only (FLOOD > 0); without it written before its read (EQUIL2.for:54-260)"
        for name in (
            "AQDC", "DELX", "FIS", "FLOODC", "OXDIFF", "OXMIN", "OXSC", "OXSPP", "SMIN", "SOILC", "VOLFLD",
            "YOXSPEC", "YSMIN", "YSSPEC",
        )
    },
}  # fmt: skip


class SolutesParams(Params):
    """The season's soil-nitrogen inputs (the record ``SoilNInitial``: initial ``NO3``/``NH4`` and the
    season-constant ``PH``, ``CEC``, ``ADCOEF`` of the layers) and the coefficients."""

    initial: SoilNInitial = field(description="initial mineral nitrogen and soil chemistry of the layers")
    coefficients: SoilNiCoefficients | None = field(
        description="the coefficients SoilNi hard-codes (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    def coef(self) -> SoilNiCoefficients:
        """The coefficients in force."""
        return SOILNI_COEFFICIENTS if self.coefficients is None else self.coefficients


class SolutesForcing(Forcing):
    """The daily inputs of ``solutes.rate`` and ``solutes.integr`` (time axis first), each at the
    phase its call reads it.

    RATE (``SOILNI.for:340-877``): ``drn``/``upflow`` today's ``WATBAL`` RATE fluxes, the weather,
    the soil properties of the phase ``soil`` (after yesterday's ``SOILDYN`` INTEGR) and the day's
    fertiliser additions (``SoilNAdditions``); for the oxidation layer's RATE call (``:420-427``) also
    ``yrdoy``, yesterday's ``es``, today's ``srad``, ``tmax``, ``tmin``. INTEGR
    (``SOILNI.for:888-929``): ``kg2ppm_integr`` of the phase ``soil_integr`` (after today's ``SOILDYN``
    INTEGR); the oxidation layer's INTEGR call reads no forcing. SEASINIT (``soilni_init``): ``bd``
    and ``dlayr`` of the SEASINIT soil (the first row). The soil water, soil temperature, canopy and
    albedo are ports and ``KG2PPM`` of the phase ``soil`` is carried state (:class:`SolutesState`)."""

    drn: Array = _day_layer("cm d-1", "saturated drainage out of the bottom of each layer", "DRN")
    upflow: Array = _day_layer("cm d-1", "unsaturated flow out of each layer (+ up, - down)", "UPFLOW")
    rain: Array = _day("mm d-1", "the day's rain", "RAIN")
    snow: Array = _day("mm", "snow on the ground", "SNOW")
    bd: Array = _day_layer("g cm-3", "bulk density of each layer (phase soil)", "BD")
    dlayr: Array = _day_layer("cm", "layer thickness (phase soil; 0 on a padded layer)", "DLAYR")
    ll: Array = _day_layer("cm3 cm-3", "lower limit of each layer (phase soil)", "LL")
    dul: Array = _day_layer("cm3 cm-3", "drained upper limit of each layer (phase soil)", "DUL")
    sat: Array = _day_layer("cm3 cm-3", "saturated water content of each layer (phase soil)", "SAT")
    kg2ppm_integr: Array = _day_layer(
        "mg kg-1 ha kg-1", "kg ha-1 to mg kg-1 of each layer (phase soil_integr)", "KG2PPM"
    )
    yrdoy: Array = field(unit="YYYYDDD", description="the simulated day", fortran_name="YRDOY", dims="T")
    es: Array = _day("mm d-1", "the previous day's soil evaporation (read by the oxidation layer)", "ES")
    srad: Array = _day("MJ m-2 d-1", "the day's solar radiation", "SRAD")
    tmax: Array = _day("degC", "the day's maximum air temperature", "TMAX")
    tmin: Array = _day("degC", "the day's minimum air temperature", "TMIN")
    additions: SoilNAdditions = field(description="the day's fertiliser additions and urea switches")


class SolutesState(State):
    """State of ``SoilNi`` on the DSSAT layers (see the module docstring for the ports)."""

    sno3: Array = _layer("kg ha-1", "nitrate nitrogen of each layer", "SNO3")
    snh4: Array = _layer("kg ha-1", "ammonium nitrogen of each layer", "SNH4")
    urea: Array = _layer("kg ha-1", "urea nitrogen of each layer", "UREA")
    dltsno3: Array = _layer("kg ha-1 d-1", "the day's change of SNO3 (RATE, integrated by INTEGR)", "DLTSNO3")
    dltsnh4: Array = _layer("kg ha-1 d-1", "the day's change of SNH4 (RATE, integrated by INTEGR)", "DLTSNH4")
    dlturea: Array = _layer("kg ha-1 d-1", "the day's change of UREA (RATE, integrated by INTEGR)", "DLTUREA")
    tfnity: Array = _layer("-", "nitrification lag counter of each layer", "TFNITY")
    dlag: Array = _layer("d", "consecutive days of denitrifying conditions (integer)", "DLAG")
    ndays_wet: Array = _layer("d", "consecutive days with WFPS >= 0.8 (integer, at most 7)", "NDAYS_WET")
    swef: Array = _scalar("-", "air-dry fraction of LL of the top layer (season constant)", "SWEF")
    ppt: Array = field(
        unit="mm",
        description="rain of the last 15 days, today's slot first",
        fortran_name="CUMPPT",
        dims=_PPT,
    )
    pulse_l: Array = field(
        unit="-", description="low NO pulse multipliers, current day first", fortran_name="PL", dims=_PL
    )
    pulse_m: Array = field(
        unit="-", description="medium NO pulse multipliers, current day first", fortran_name="PM", dims=_PM
    )
    pulse_h: Array = field(
        unit="-", description="high NO pulse multipliers, current day first", fortran_name="PH", dims=_PH
    )
    pflag: Array = _scalar("d", "days left of the current NO pulse (integer)", "PFLAG")
    # the day's values (RATE), read by INTEGR and the ledger
    nitrif: Array = _layer("kg ha-1 d-1", "nitrification of each layer", "NITRIF")
    n2o_nitrif: Array = _layer("kg ha-1 d-1", "N2O from nitrification of each layer", "N2ONitrif")
    noflux: Array = _layer("kg ha-1 d-1", "NO from nitrification and denitrification of each layer", "NOflux")
    denitrif: Array = _layer("kg ha-1 d-1", "denitrification (N2 + N2O) of each layer", "DENITRIF")
    n2o_denit: Array = _layer("kg ha-1 d-1", "N2O from denitrification of each layer", "N2ODenit")
    n2_flux: Array = _layer("kg ha-1 d-1", "N2 from denitrification of each layer", "N2FLUX")
    tnitrify: Array = _scalar("kg ha-1 d-1", "the day's nitrification", "TNITRIFY")
    tnofluxd: Array = _scalar("kg ha-1 d-1", "the day's NO", "TNOfluxD")
    tleachd: Array = _scalar("kg ha-1 d-1", "the day's nitrate and urea leached below the profile", "TLeachD")
    nnom_residual: Array = _scalar(
        "kg ha-1 d-1", "immobilisation demand left unmet below the last layer (NNOM after :615)", "NNOM"
    )
    ncheck_gain: Array = _scalar("kg ha-1 d-1", "nitrogen added by NCHECK_inorg's zero floors", "")
    no3_plant: Array = _layer(
        "mg kg-1", "nitrate after the day's rates (pseudo-integration :874)", "NO3_plant"
    )
    nh4_plant: Array = _layer(
        "mg kg-1", "ammonium after the day's rates (pseudo-integration :875)", "NH4_plant"
    )
    # season accumulators (SoilNiBal)
    wtnup: Array = _scalar("g m-2", "cumulative plant uptake (g[N] m-2)", "WTNUP")
    cumsumfert: Array = _scalar("kg ha-1", "cumulative fertiliser N added to the soil", "CumSumFert")
    cminern: Array = _scalar("kg ha-1", "cumulative mineralisation", "CMINERN")
    cimmobn: Array = _scalar("kg ha-1", "cumulative immobilisation", "CIMMOBN")
    cnitrify: Array = _scalar("kg ha-1", "cumulative nitrification", "CNITRIFY")
    cn2onitrif: Array = _scalar("kg ha-1", "cumulative N2O from nitrification", "CN2Onitrif")
    cnoflux: Array = _scalar("kg ha-1", "cumulative NO", "CNOflux")
    cnox: Array = _scalar("kg ha-1", "cumulative denitrification", "CNOX")
    cn2odenit: Array = _scalar("kg ha-1", "cumulative N2O from denitrification", "CN2Odenit")
    cn2: Array = _scalar("kg ha-1", "cumulative N2 from denitrification", "CN2")
    cleach: Array = _scalar("kg ha-1", "cumulative leaching below the profile", "CLeach")
    cntiledr: Array = _scalar("kg ha-1", "cumulative loss to tile drains (no tile drain: 0)", "CNTILEDR")
    # the oxidation layer: OXLAYR (OxLayerType), OXLAYER's carried locals, BD1, OC(1)
    oxu: Array = _scalar("kg ha-1", "urea nitrogen of the oxidised surface layer (part of layer 1)", "OXU")
    oxh4: Array = _scalar("kg ha-1", "ammonium nitrogen of the oxidised surface layer", "OXH4")
    oxn3: Array = _scalar("kg ha-1", "nitrate nitrogen of the oxidised surface layer", "OXN3")
    dltoxu: Array = _scalar("kg ha-1 d-1", "the day's change of OXU (RATE, integrated by INTEGR)", "DLTOXU")
    dltoxh4: Array = _scalar("kg ha-1 d-1", "the day's change of OXH4", "DLTOXH4")
    dltoxn3: Array = _scalar("kg ha-1 d-1", "the day's change of OXN3", "DLTOXN3")
    oxlt: Array = _scalar("cm", "thickness of the oxidised surface layer (season constant)", "OXLT")
    oxmin3: Array = _scalar("kg ha-1", "least nitrate of the oxidised layer (0 without flood)", "OXMIN3")
    oxmin4: Array = _scalar("kg ha-1", "least ammonium of the oxidised layer (0 without flood)", "OXMIN4")
    ibp: Array = _scalar("-", "buffer power cap released (integer 0/1, read only with flood water)", "IBP")
    daily_calc: Array = _scalar("-", "the oxidation layer's daily calculation mode (boolean)", "DailyCalc")
    oxlayr_algact: Array = _scalar("-", "algal activity FLOOD_CHEM stores in OXLAYR (never read)", "ALGACT")
    algact: Array = _scalar("-", "algal activity of the oxidised layer", "ALGACT")
    oxni: Array = _scalar("-", "nitrogen index of the algal activity", "OXNI")
    oxph: Array = _scalar("-", "pH of the oxidised layer", "OXPH")
    totaml: Array = _scalar("kg ha-1", "cumulative ammonia volatilisation", "TOTAML")
    amloss: Array = _scalar("kg ha-1 d-1", "the day's ammonia volatilisation", "AMLOSS")
    ox_gain: Array = _scalar(
        "kg ha-1 d-1", "nitrogen added to layer 1 by the oxidation layer's zero floors (the day's)", ""
    )
    bd1: Array = _scalar("g cm-3", "bulk density of layer 1 at the season start", "BD1")
    oc1: Array = _scalar("%", "organic carbon of layer 1 as the next oxidation-layer RATE reads it", "OC(1)")
    kg2ppm: Array = _layer(
        "mg kg-1 ha kg-1",
        "kg ha-1 to mg kg-1 of each layer as the next RATE reads it (SOILDYN's last SEASINIT or INTEGR)",
        "KG2PPM",
    )
    # ports
    sw: Array = port(
        unit="cm3 cm-3",
        dims=_L,
        grid=_LAYERS,
        fortran_name="SW",
        description="P7: the soil's layer water content at the start of the day, read",
    )
    soil_temp: DssatSoilTemperature = port(description="PC3: ST of yesterday's STEMP, read")
    canopy: CanopyRecord = port(description="P6: lai, the crop's XHLAI of yesterday, read (lag 1; one crop)")
    albedo: SoilAlbedo = port(description="PD2: msalb of today's SOILDYN RATE, read (same day)")
    som_flux: SomNFlux = port(description="PN5: mnr, imm (today), ssomc, litc (yesterday), read")
    uptake: NodeNUptake = port(description="P22: yesterday's UNO3, UNH4 of each crop, read (lag 1)")
    soil_n: SoilMineralN = port(description="P19: SNO3, SNH4 after INTEGR, written")
    soil_n_conc: SoilNConc = port(description="PN7: NO3, NH4, KG2PPM after INTEGR, written")

    @classmethod
    def zeros(cls, n_layer: int, n_crop: int = 1, dtype: Any = None) -> SolutesState:
        """An empty soil with every port record filled (for tests and standalone runs)."""
        dt = jnp.dtype(dtype) if dtype is not None else jnp.zeros(()).dtype
        z = jnp.zeros((n_layer,), dt)
        s = jnp.zeros((), dt)
        iz = jnp.zeros((n_layer,), jnp.int32)
        return cls(
            sno3=z, snh4=z, urea=z, dltsno3=z, dltsnh4=z, dlturea=z, tfnity=z, dlag=iz, ndays_wet=iz,
            swef=s, ppt=jnp.zeros((15,), dt), pulse_l=jnp.ones((2,), dt), pulse_m=jnp.ones((6,), dt),
            pulse_h=jnp.ones((13,), dt), pflag=jnp.zeros((), jnp.int32), nitrif=z, n2o_nitrif=z,
            noflux=z, denitrif=z, n2o_denit=z, n2_flux=z, tnitrify=s, tnofluxd=s, tleachd=s,
            nnom_residual=s, ncheck_gain=s, no3_plant=z, nh4_plant=z, wtnup=s, cumsumfert=s,
            cminern=s, cimmobn=s, cnitrify=s, cn2onitrif=s, cnoflux=s, cnox=s, cn2odenit=s, cn2=s,
            cleach=s, cntiledr=s, oxu=s, oxh4=s, oxn3=s, dltoxu=s, dltoxh4=s, dltoxn3=s, oxlt=s, oxmin3=s,
            oxmin4=s, ibp=jnp.zeros((), jnp.int32), daily_calc=jnp.zeros((), bool), oxlayr_algact=s,
            algact=s, oxni=s, oxph=s, totaml=s, amloss=s, ox_gain=s, bd1=s, oc1=s, kg2ppm=z, sw=z,
            soil_temp=DssatSoilTemperature(st=z, srftemp=s), canopy=CanopyRecord.zeros(n_crop, dt),
            albedo=SoilAlbedo(msalb=s, swalb=s), som_flux=SomNFlux.zeros(n_layer, dt),
            uptake=NodeNUptake.zeros(n_crop, n_layer, dt), soil_n=SoilMineralN.zeros(n_layer, dt),
            soil_n_conc=SoilNConc.zeros(n_layer, dt),
        )  # fmt: skip

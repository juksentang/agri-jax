"""The soil half of the DSSAT-CSM v4.8.6.0 reference day with nitrogen on, shared by the nitrogen day
of every crop: the soil nitrogen rows (:data:`SOIL_N_ROWS`), their lags (:func:`soil_n_lags`), the
season initialisation (:func:`soil_n_seasinit`) and the ports as the soil side declares them
(:data:`SOIL_N_REPLAY_PORTS`, :func:`soil_n_computed_ports`, :func:`soil_n_overlays`). A crop's day
contract composes them with its own rows and adds its readers and writers to the shared ports
(:class:`CropPortPart`, :func:`compose_ports`), so a crop never edits another crop's rows.

Nothing here names a crop: the crop's entries are named by the slot (``crops.{slot}...``) and only
the two adapters of the crop interface (``crops.{slot}.n_remap_in``, ``crops.{slot}.publish_n_uptake``:
the crop layers are the soil layers in DSSAT-CSM) are listed as entries of the crop slot.

The rows, by the form of the day's soil nitrogen (:data:`SOIL_N_FORMS`):

* ``replay``: ``solutes.forcing_replay`` (N1) after the soil water's INTEGR, the soil nitrogen after
  the day's ``SoilNi`` INTEGR from the nitrogen-on reference run (a labelled replay);
* ``computed``: at their ``Soil/SOIL.for`` call sites (``SoilOrg`` :155, ``SoilNi`` :164, one call each
  in RATE and INTEGR) and ``STEMP`` first in SPAM RATE (``SPAM/SPAM.for:248-261``): ``soil_om.rate``
  (N9), ``solutes.rate`` (N10), ``soil_heat.stemp`` (N11) in RATE, ``soil_om.integr`` (N12),
  ``solutes.integr`` (N13) in INTEGR after ``soil_water.integrate``;
* both forms: the adapters ``crops.{slot}.n_remap_in`` (N2, P19 -> P20) before the crop's first
  nitrogen read and ``crops.{slot}.publish_n_uptake`` (N8, P21 -> P22) after its uptake.

**Who runs STEMP** (computed form; the argument ``stemp`` of every function that depends on it, no
default). A crop's day that has no soil temperature of its own takes the soil side's (``stemp=True``:
N11, its SEASINIT, its state ``soil_heat``, params ``soil_heat``, P16 as its forcing). A crop's day that
runs STEMP itself (its own row writing PC3, state, params and hourly weather) keeps it
(``stemp=False``): the soil modules then read that PC3, and the soil side adds no STEMP, no
``soil_heat`` state or params and no P16 reader. In both cases the soil modules read yesterday's ST:
SOIL RATE runs before SPAM RATE, in which STEMP is first (``LAND.for:311``, :325;
``SPAM.for:248-261``).

What a crop's day must add (its own rows and :class:`CropPortPart` of each shared port it reads or
writes): the producer of P21 (the uptake by layer) and of P18 (the senescence by layer), the readers of
P20 and PN7. The crop's own ports (its nitrogen factors, tissue nitrogen) and its rows stay in its
own contract. A crop whose uptake runs at INTEGR, after the soil's INTEGR, reads the concentrations
``no3_ppm``, ``nh4_ppm`` of PN7 (or the amounts of P20 with PN7's ``kg2ppm``).

**A crop's rows** (:func:`soil_n_day_table`): the crop's day without nitrogen, with the rows its
nitrogen version replaces and its own nitrogen rows inserted before named entries; the soil side puts
its rows at crop-neutral places: the soil modules' RATE rows right after ``soil_water.rate``
(:data:`SOIL_RATE_AFTER`: SOIL RATE follows the soil water's, ``LAND.for:311``), the soil nitrogen
replay or the soil modules' INTEGR rows right after ``soil_water.integrate``
(:data:`SOIL_INTEGR_AFTER`), and the two adapters around the crop's own block (``n_remap_in`` right
before the crop's first nitrogen reader, ``publish_n_uptake`` right after the entry the crop names).
The existing crop day's tables are what it gives for that crop's rows
(``tests/unit/test_soil_n_shared.py``).

**Optional: the plant-available nitrogen at RATE** (:data:`SOIL_N_PLANT_ROWS`, :data:`SOIL_N_PLANT_PORTS`).
``SoilNi`` RATE ends with ``NO3_plant = (SNO3 + DLTSNO3) KG2PPM`` (and ``NH4_plant``,
``SOILNI.for:873-876``), which ``LAND`` hands to ``PLANT`` at RATE (``LAND.for:342``). A crop whose
nitrogen uptake runs at RATE reads it: its day adds the row ``solutes.plant_n`` (N14) right after
``solutes.rate`` and the port PN8 with its readers (:class:`CropPortPart`). A crop that takes up at
INTEGR reads PN7 instead (``SOILNI.for:998-999``: ``NO3_plant = NO3`` at INTEGR). Computed form only;
no day carries it unless its crop reads it.

Source: DSSAT-CSM v4.8.6.0 CSM_Main/LAND.for (RATE 288-352, INTEGR 355-410), Soil/SOIL.for:127-167,
SPAM/SPAM.for:180-182, 248-261, Soil/Inorganic_N/SOILNI.for, Soil/CERES_OrganicMatter/SoilOrg.for,
SPAM/STEMP.for, BSD-3.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from ..nitrogen import SOM_GRID, SoilNConc, SoilNPlant, SomNFlux
from ..surface import DssatHourlyWeather, DssatSoilTemperature
from .dssat_day import RefDayEntry, RefLag
from .ports import PORTS
from .spec import AllowedLag, PortSpec, _f

__all__ = [
    "SOILPROP_FORMS",
    "SOIL_INTEGR_AFTER",
    "SOIL_N_FORMS",
    "SOIL_N_PLANT_PORTS",
    "SOIL_N_PLANT_ROWS",
    "SOIL_N_REPLAY_PORTS",
    "SOIL_N_ROWS",
    "SOIL_RATE_AFTER",
    "CropPortPart",
    "compose_ports",
    "soil_n_computed_ports",
    "soil_n_day_table",
    "soil_n_lags",
    "soil_n_overlays",
    "soil_n_seasinit",
    "with_crop",
]

#: the forms of the day's soil nitrogen: ``replay`` (a labelled replay of the reference run's soil
#: nitrogen) and ``computed`` (the soil organic matter, the inorganic soil nitrogen and the soil
#: temperature computed)
SOIL_N_FORMS: tuple[str, ...] = ("replay", "computed")
#: the forms of the day's soil properties ``SOILPROP``: ``series`` (the slot's daily series: a reference
#: run's tables, or the soil file's static soil tiled) and ``computed`` (``SOILDYN`` itself, driven by the
#: computed soil organic matter; the soil modules then read the record PS1)
SOILPROP_FORMS: tuple[str, ...] = ("series", "computed")

_LAND = "CSM_Main/LAND.for"
_SOIL = "Soil/SOIL.for"
_SNI = "Soil/Inorganic_N/SOILNI.for"
_SPAM = "SPAM/SPAM.for"
_SOM = "Soil/CERES_OrganicMatter/SoilOrg.for"
_OX = "Soil/Inorganic_N/OXLAYER.for"
_STF = "SPAM/STEMP.for"
_SD = "Soil/SoilUtilities/SOILDYN.for"
_SW0 = "SW before the day's SOIL INTEGR (LAND.for:311-352 before 359)"
_SOILPROP = (
    "the soil properties are the labelled nitrogen-on SOILPROP replay of the soil forcing (SOILDYN, "
    f"{_SD}:1340-1368)"
)
_NO_D1 = "no consumer in this form of the day: "

# ------------------------------------------------------------------------ rows
_REPLAY = RefDayEntry(
    "N1",
    "integr",
    "solutes.forcing_replay",
    "solutes/forcing_replay@none:replay",
    ("P19", "PN7"),
    "replay",
    "solutes",
    f"{_LAND}:359 (SOIL INTEGR) -> {_SOIL}:164 (SoilNi INTEGR, {_SNI}:888-929)",
    "the soil mineral nitrogen after the day's SoilNi INTEGR (SNO3, SNH4 kg ha-1; NO3, NH4 ppm and "
    "KG2PPM) from the nitrogen-on reference run, after WATBAL INTEGR; replaced by the soil nitrogen "
    "module's solutes.integr",
)
_REMAP = RefDayEntry(
    "N2",
    "integr",
    "crops.{slot}.n_remap_in",
    "crop_iface/n_remap_in@dssat-4.8.6.0:faithful",
    ("P20",),
    "adapter",
    "day_adapters",
    f"{_LAND}:386 (PLANT receives SNO3 and SNH4 of SOIL's NO3/NH4 on the soil layers)",
    "the crop layers are the soil layers: P20 = P19 (identity, mass conserving)",
)
_PUBLISH_N = RefDayEntry(
    "N8",
    "integr",
    "crops.{slot}.publish_n_uptake",
    "crop_iface/publish_n_uptake@dssat-4.8.6.0:faithful",
    ("P22",),
    "adapter",
    "day_adapters",
    f"{_LAND}:386 (PLANT outputs UNO3, UNH4 to SOIL), {_SNI}:351-352 (subtracted the next day)",
    "the uptake on the soil layers: P22 = P21 (identity, mass conserving)",
)
_OM_RATE = RefDayEntry(
    "N9",
    "rate",
    "soil_om.rate",
    "soil_om/soilorg_rate@dssat-4.8.6.0:faithful",
    ("PN5",),
    "registered",
    "soil_om",
    f"{_LAND}:311 (SOIL RATE) -> {_SOIL}:155 (SoilOrg RATE, {_SOM}:314-756)",
    "the day's litter and humus decomposition, MNR and IMM (PN5) from yesterday's senescence (P18), "
    "concentrations (PN7), the start-of-day SW (P7) and yesterday's ST (PC3); " + _SOILPROP,
)
_NI_RATE = RefDayEntry(
    "N10",
    "rate",
    "solutes.rate",
    "solutes/soilni_rate@dssat-4.8.6.0:faithful",
    (),
    "registered",
    "solutes",
    f"{_LAND}:311 (SOIL RATE) -> {_SOIL}:164 (SoilNi RATE, {_SNI}:340-877, {_OX}:148-431)",
    "the kernel on the day's forcing view (solutes_day_forcing: today's WATBAL fluxes and snow, "
    "yesterday's ES, the weather, the fertiliser additions) and its ports: the start-of-day SW (P7), "
    "yesterday's ST (PC3) and XHLAI (P6 lai), today's MSALB (PD2), yesterday's uptake (P22), today's "
    "MNR / IMM and yesterday's carbon pools (PN5); KG2PPM of yesterday's SOILDYN INTEGR from its own "
    "carried state (the SEASINIT value on the first day); " + _SOILPROP,
)
_STEMP = RefDayEntry(
    "N11",
    "rate",
    "soil_heat.stemp",
    "soil_heat/stemp@dssat-4.8.6.0:faithful",
    ("PC3",),
    "registered",
    "soil_heat",
    f"{_LAND}:325 (SPAM RATE) -> {_SPAM}:248-261 (STEMP, first in SPAM RATE, METMP = D)",
    "ST and SRFTEMP from today's weather (TAVG of HMET, P16), the start-of-day SW (P7, a lag) and the "
    "day's BD, DUL, LL, DLAYR (STEMP.for:213-220); " + _SOILPROP + "; own state soil_heat",
)
_OM_INTEGR = RefDayEntry(
    "N12",
    "integr",
    "soil_om.integr",
    "soil_om/soilorg_integr@dssat-4.8.6.0:faithful",
    ("PN5",),
    "registered",
    "soil_om",
    f"{_LAND}:359 (SOIL INTEGR) -> {_SOIL}:155 (SoilOrg INTEGR, {_SOM}:757-865)",
    "the pools plus the day's rates; SSOMC, LITC, SomLitC (PN5) for the next day's SoilNi RATE",
)
_NI_INTEGR = RefDayEntry(
    "N13",
    "integr",
    "solutes.integr",
    "solutes/soilni_integr@dssat-4.8.6.0:faithful",
    ("P19", "PN7"),
    "registered",
    "solutes",
    f"{_LAND}:359 (SOIL INTEGR) -> {_SOIL}:164 (SoilNi INTEGR, {_SNI}:888-971)",
    "SNO3, SNH4 (P19) and NO3, NH4, KG2PPM (PN7) after the day's rates, on the KG2PPM of today's "
    f"SOILDYN INTEGR ({_SD}:1368, the labelled replay; also kept as solutes' carried KG2PPM for the next "
    "RATE); the crop reads them the same day",
)

#: the soil side's rows by row id (a crop's day places them in its table in ``LAND.for`` order):
#: N1 the replay; N2, N8 the adapters of the crop interface; N9-N13 the computed soil modules
SOIL_N_ROWS: dict[str, RefDayEntry] = {
    r.row: r for r in (_REPLAY, _REMAP, _PUBLISH_N, _OM_RATE, _NI_RATE, _STEMP, _OM_INTEGR, _NI_INTEGR)
}

_PLANT_N = RefDayEntry(
    "N14",
    "rate",
    "solutes.plant_n",
    "solutes/plant_n@dssat-4.8.6.0:faithful",
    ("PN8",),
    "adapter",
    "solutes",
    f"{_SNI}:873-876 (NO3_plant, NH4_plant at the end of SoilNi RATE), {_LAND}:342 (to PLANT at RATE)",
    "right after solutes.rate (N10), before solutes.integr replaces KG2PPM: (SNO3 + DLTSNO3) KG2PPM and "
    "(SNH4 + DLTSNH4) KG2PPM of the solutes state RATE leaves; computed form, only in a day whose crop "
    "reads PN8 (unregistered process)",
)
#: the optional rows of the soil side: N14 ``solutes.plant_n``, in a day whose crop reads PN8
SOIL_N_PLANT_ROWS: dict[str, RefDayEntry] = {"N14": _PLANT_N}

_SEASINIT_SOIL: tuple[tuple[str, str, str], ...] = (
    ("soil_om", "SoilOrg SEASINIT", f"{_LAND}:239 (SOIL SEASINIT) -> {_SOIL}:155, {_SOM}:237-313"),
    ("solutes", "SoilNi SEASINIT", f"{_LAND}:239 (SOIL SEASINIT) -> {_SOIL}:164, {_SNI}:224-334"),
)
_SEASINIT_STEMP = (
    "soil_heat",
    "STEMP SEASINIT",
    f"{_LAND}:254 (SPAM SEASINIT) -> {_SPAM}:180-182, {_STF}:139-200",
)


def soil_n_seasinit(*, stemp: bool) -> tuple[tuple[str, str, str], ...]:
    """The season initialisation of the soil modules, in the reference's order (not entries of the
    day: they build the morning state): ``(module, routine, call site)``. SoilNi SEASINIT runs before
    STEMP's (SOIL SEASINIT before SPAM SEASINIT), so it reads ``ST = 0`` (``TFNITY`` from 0) in both
    cases. With ``stemp`` the soil side runs STEMP's SEASINIT last; without, the crop's day does."""
    return (*_SEASINIT_SOIL, *((_SEASINIT_STEMP,) if stemp else ()))


# ------------------------------------------------------------------------ lags of the computed form
_XHLAI = "PLANT's XHLAI of the previous INTEGR call (LAND.for:325-333 before 386)"
_SEN = f"SENESCE of the crop enters SoilOrg the next day: SOIL RATE ({_LAND}:311-352) runs before PLANT"
_CONC0 = (
    f"SoilOrg RATE ({_SOIL}:155) runs before the day's SoilNi INTEGR: yesterday's NO3, NH4, KG2PPM "
    f"({_SOM}:540-543)"
)
_ST0 = f"SOIL RATE runs before SPAM RATE's STEMP ({_SPAM}:252-261): yesterday's ST"
_C0 = (
    f"SoilOrg INTEGR runs after SoilNi RATE ({_SOIL}:155, 164, INTEGR pass): yesterday's SSOMC, LITC, SomLitC"
)
_UP0 = f"{_SNI}:351-352: SoilNi RATE subtracts the uptake of the previous day"
_ES0 = f"SPAM RATE runs after SOIL RATE: OXLAYER reads yesterday's ES ({_OX}:217, 258; {_SPAM}:364)"
_UPS = (
    "MESEV = S: WATBAL RATE calls no UP_FLOW (Soil/SoilWater/WATBAL.for:412-425), SoilNi RATE reads the "
    f"UPFLOW of yesterday's ESR_SoilEvap ({_SPAM}:351-355, SPAM/ESR_SoilEvap.for:175-179), from its ES_LYR"
)

_SOIL_LAGS: tuple[RefLag, ...] = (
    RefLag("soil_om.rate", "iface.crop_residue.{slot}", _SEN),
    RefLag("soil_om.rate", "iface.soil_n_conc", _CONC0),
    RefLag("soil_om.rate", "soil_water.theta", f"{_SOM} RATE reads SW: {_SW0}"),
    RefLag("soil_om.rate", "iface.soil_temp_dssat.st", _ST0),
    RefLag("solutes.rate", "soil_water.theta", f"{_SNI} RATE reads SW: {_SW0}"),
    RefLag("solutes.rate", "iface.soil_temp_dssat.st", f"{_SPAM}:252-261 after {_SOIL}:164: yesterday's ST"),
    RefLag("solutes.rate", "iface.som_n_flux.ssomc", _C0),
    RefLag("solutes.rate", "iface.som_n_flux.litc", _C0),
    RefLag("solutes.rate", "iface.som_n_flux.somlitc", _C0),
    RefLag("solutes.rate", "iface.root_n_uptake.{slot}", _UP0),
    RefLag("solutes.rate", "iface.canopy.{slot}.lai", f"{_OX}:185 reads XHLAI: {_XHLAI}"),
    RefLag("solutes.rate", "iface.evaporation.soil_evaporation", _ES0),
    RefLag("solutes.rate", "iface.evaporation.soil_evaporation_layers", _UPS),
)
_STEMP_LAG = RefLag("soil_heat.stemp", "soil_water.theta", f"{_SPAM}:261 STEMP reads SW: {_SW0}")


def soil_n_lags(*, stemp: bool) -> tuple[RefLag, ...]:
    """The lags of the soil modules in the computed form (``{slot}`` form): their reads before the
    writer. The soil modules read yesterday's ST (PC3) whoever runs STEMP: SOIL RATE runs before SPAM
    RATE, where STEMP is first (``LAND.for:311`` before :325, ``SPAM.for:248-261``). With ``stemp`` the
    soil side's STEMP adds its own lag (the start-of-day SW); without, the crop's day declares it."""
    return (*_SOIL_LAGS, *((_STEMP_LAG,) if stemp else ()))


# ------------------------------------------------------------------------ ports
def soil_n_overlays(ports: Mapping[str, PortSpec], *, stemp: bool) -> dict[str, PortSpec]:
    """The day's ports P6, P7, PD1, PD2, PD4, PD7 of ``ports`` (a DSSAT day's port table) with the
    soil modules of the computed form among their readers: the canopy's ``lai`` for ``OXLAYER``, the
    start-of-day ``SW``, the soil evaporation, today's ``MSALB``, the day's ``WATBAL`` RATE fluxes and
    PD7; with ``stemp`` the soil side's STEMP among the readers of P7 and PD2 too (without, the
    crop's day lists its own STEMP there)."""
    p6, p7, pd1, pd2, pd4, pd7 = (ports[k] for k in ("P6", "P7", "PD1", "PD2", "PD4", "PD7"))
    heat = ("soil_heat.stemp",) if stemp else ()
    heat_lag = (AllowedLag("soil_heat.stemp", "", f"{_SPAM}:261 STEMP reads SW: {_SW0}"),) if stemp else ()
    return {
        "P6": dataclasses.replace(
            p6,
            consumers=(*p6.consumers, "solutes.rate (lai)"),
            lags=(*p6.lags, AllowedLag("solutes.rate", "lai", f"{_OX}:185 reads XHLAI: {_XHLAI}")),
        ),
        # P7 with the soil modules among its start-of-day readers
        "P7": dataclasses.replace(
            p7,
            consumers=(*p7.consumers, *heat, "soil_om.rate", "solutes.rate"),
            lags=(
                *p7.lags,
                *heat_lag,
                AllowedLag("soil_om.rate", "", f"{_SOM} RATE reads SW: {_SW0}"),
                AllowedLag("solutes.rate", "", f"{_SNI} RATE reads SW: {_SW0}"),
            ),
        ),
        "PD1": dataclasses.replace(
            pd1,
            consumers=(*pd1.consumers, "solutes.rate (soil_evaporation, soil_evaporation_layers)"),
            time="mixed",
            lags=(
                *pd1.lags,
                AllowedLag("solutes.rate", "soil_evaporation", _ES0),
                AllowedLag("solutes.rate", "soil_evaporation_layers", _UPS),
            ),
        ),
        # MSALB of the day: ALBEDO_avg at SOILDYN RATE (SOILDYN.for:1053) before SoilNi RATE and STEMP
        "PD2": dataclasses.replace(pd2, consumers=(*pd2.consumers, *heat, "solutes.rate (msalb)")),
        # the day's WATBAL RATE fluxes DRN, UPFLOW (SOIL.for:127-167: WATBAL RATE before SoilNi RATE)
        "PD4": dataclasses.replace(
            pd4,
            fields=(
                *pd4.fields,
                ("drn", _f("cm d-1", "n_layer", grid="dssat_layers")),
                ("upflow", _f("cm d-1", "n_layer", grid="dssat_layers")),
            ),
            consumers=(*pd4.consumers, "solutes.rate (drn, upflow)"),
        ),
        "PD7": dataclasses.replace(pd7, consumers=(*pd7.consumers, "solutes.rate")),
    }


@dataclasses.dataclass(frozen=True)
class CropPortPart:
    """What one crop's day adds to a shared port of the soil side: its producers and consumers (entry
    texts in ``{slot}`` form, placed before the soil side's own) and, where the crop states the port's
    value outside its writes, the ``default`` text (``None``: the soil side's)."""

    producers: tuple[str, ...] = ()
    consumers: tuple[str, ...] = ()
    default: str | None = None


def with_crop(spec: PortSpec, part: CropPortPart) -> PortSpec:
    """The shared port ``spec`` with the crop's part: producers and consumers the crop's, then the soil
    side's; the crop's ``default`` where it gives one."""
    extra = {} if part.default is None else {"default": part.default}
    return dataclasses.replace(
        spec,
        producers=(*part.producers, *spec.producers),
        consumers=(*part.consumers, *spec.consumers),
        **extra,
    )


def compose_ports(shared: Mapping[str, PortSpec], parts: Mapping[str, CropPortPart]) -> dict[str, PortSpec]:
    """Every port of ``shared`` (in its order) with the crop's part of ``parts`` where it has one; a
    part for a port the soil side does not declare is refused."""
    unknown = sorted(set(parts) - set(shared))
    if unknown:
        raise KeyError(f"crop parts for ports the soil side does not declare: {unknown}")
    return {k: with_crop(v, parts[k]) if k in parts else v for k, v in shared.items()}


#: P18 in the replay form: no consumer (SoilOrg is not in it); the crop adds its producer
_P18 = dataclasses.replace(
    PORTS["P18"],
    producers=(),
    consumers=(),
    time="same_day",
    lags=(),
    default="CropResidueOut.zeros: no senescence (SENESCE reset every day, Plant/plant.for:352-357)",
    off=_NO_D1 + "soil_om.rate reads it the next day (lag 1; SENESCE of day d enters SoilOrg on d+1)",
)
#: P19 with the record's node dims and no grid (the nodes are the DSSAT layers, as P4 of the DSSAT day)
_P19 = dataclasses.replace(
    PORTS["P19"],
    fields=(("no3", _f("kg ha-1", "n_node")), ("nh4", _f("kg ha-1", "n_node"))),
    producers=("solutes.forcing_replay",),
    consumers=("crops.{slot}.n_remap_in",),
    default="SoilMineralN.zeros (the producer writes it every day before its reader)",
)
#: P20: written by the adapter; the crop adds its readers
_P20 = dataclasses.replace(
    PORTS["P20"],
    consumers=(),
    default="CropSoilNIn.zeros (the adapter writes it every day before its readers)",
)
#: P21: read by the adapter; the crop adds its producer
_P21 = dataclasses.replace(PORTS["P21"], producers=())
_P22 = dataclasses.replace(
    PORTS["P22"],
    fields=(("no3", _f("kg ha-1 d-1", "n_crop", "n_node")), ("nh4", _f("kg ha-1 d-1", "n_crop", "n_node"))),
    consumers=(),
    time="same_day",
    lags=(),
    off=_NO_D1 + f"solutes.rate subtracts it the next day (lag 1, {_SNI}:351-352)",
)
#: PN7 in the replay form: written by the replay; the crop adds its readers
_PN7 = PortSpec(
    id="PN7",
    path="iface.soil_n_conc",
    record=SoilNConc,
    fields=(
        ("no3_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
        ("nh4_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
        ("kg2ppm", _f("mg kg-1 ha kg-1", "n_layer", grid="dssat_layers")),
    ),
    producers=("solutes.forcing_replay",),
    consumers=(),
    time="same_day",
    default="SoilNConc.zeros (the producer writes it every day before its readers)",
)

#: the shared ports of the replay form, before the crop's parts: P18-P22 and PN7
SOIL_N_REPLAY_PORTS: dict[str, PortSpec] = {
    "P18": _P18,
    "P19": _P19,
    "P20": _P20,
    "P21": _P21,
    "P22": _P22,
    "PN7": _PN7,
}

#: P16 (``forcing.hourly``, :class:`~agrijax.iface.surface.DssatHourlyWeather`) with the computed
#: form's reader: STEMP's ``TAVG`` is HMET's 24-hour mean (Weather/HMET.for:107-118, ``TGROAV``)
_P16 = PortSpec(
    id="P16",
    path="forcing.hourly",
    record=DssatHourlyWeather,
    fields=(
        ("tairhr", _f("degC", "T", "hour")),
        ("tgro", _f("degC", "T", "hour")),
        ("radhr", _f("W m-2", "T", "hour")),
        ("parhr", _f("-", "T", "hour")),
        ("frdifp", _f("-", "T", "hour")),
        ("frdifr", _f("-", "T", "hour")),
        ("azzon", _f("deg", "T", "hour")),
        ("beta", _f("deg", "T", "hour")),
        ("tgroav", _f("degC", "T")),
        ("tgrody", _f("degC", "T")),
        ("par", _f("-", "T")),
    ),
    producers=("io (forcing.dssat_hourly inside the traced program, from the daily weather)",),
    consumers=("soil_heat.stemp (tgroav)",),
    time="forcing",
    default="-",
    kind="forcing",
)
#: PC3 (``iface.soil_temp_dssat``) with the computed form's readers, the soil modules the next day
#: (SOIL RATE before SPAM RATE)
_PC3 = PortSpec(
    id="PC3",
    path="iface.soil_temp_dssat",
    record=DssatSoilTemperature,
    fields=(("st", _f("degC", "n_layer", grid="dssat_layers")), ("srftemp", _f("degC"))),
    producers=("soil_heat.stemp",),
    consumers=("soil_om.rate (st)", "solutes.rate (st)"),
    time="lag1",
    default="the STEMP initialisation (stemp_initial: SOILT eight times on the start day)",
    lags=(AllowedLag("soil_om.rate", "st", _ST0), AllowedLag("solutes.rate", "st", _ST0)),
)
_P18s = dataclasses.replace(
    PORTS["P18"],
    producers=(),
    consumers=("soil_om.rate",),
    time="lag1",
    lags=(AllowedLag("soil_om.rate", "", _SEN),),
    default=_P18.default,
)
_P19s = dataclasses.replace(_P19, producers=("solutes.integr",), default="the SoilNi initialisation")
_P22s = dataclasses.replace(
    PORTS["P22"],
    fields=_P22.fields,
    consumers=("solutes.rate",),
    time="lag1",
    lags=(AllowedLag("solutes.rate", "", _UP0),),
)
#: the fields of PN5 and their units (:class:`~agrijax.iface.nitrogen.SomNFlux`, layers 0..NL)
_PN5_UNITS = (
    ("mnr", "kg ha-1 d-1"),
    ("imm", "kg ha-1 d-1"),
    ("ssomc", "kg ha-1"),
    ("litc", "kg ha-1"),
    ("somlitc", "kg ha-1"),
)
_PN7s = dataclasses.replace(
    _PN7,
    producers=("solutes.integr",),
    consumers=("soil_om.rate",),
    time="mixed",
    lags=(AllowedLag("soil_om.rate", "", _CONC0),),
    default="the SoilNi initialisation (NO3 = SNO3 KG2PPM on the SEASINIT KG2PPM)",
)
_PN5 = PortSpec(
    id="PN5",
    path="iface.som_n_flux",
    record=SomNFlux,
    fields=tuple((n, _f(u, "n_layer+1", grid=SOM_GRID)) for n, u in _PN5_UNITS),
    producers=("soil_om.rate (mnr, imm)", "soil_om.integr (ssomc, litc, somlitc)"),
    consumers=("solutes.rate", "solutes.integr (mnr, imm)"),
    time="mixed",
    default="the SoilOrg initialisation (MNR = IMM = 0, the carbon pools of SEASINIT)",
    lags=tuple(AllowedLag("solutes.rate", n, _C0) for n in ("ssomc", "litc", "somlitc")),
    writers=(("soil_om.rate", ("mnr", "imm")), ("soil_om.integr", ("ssomc", "litc", "somlitc"))),
)

#: PC3 when the crop's day runs STEMP: the soil modules' readers only, the producer is the crop's part
_PC3c = dataclasses.replace(
    _PC3, producers=(), default="the crop day's STEMP initialisation (its CropPortPart states it)"
)


def soil_n_computed_ports(*, stemp: bool) -> dict[str, PortSpec]:
    """The shared ports of the computed form, before the crop's parts: those of the replay form with
    the soil modules as producers and readers (P18, P19, P22, PN7), the organic matter's PN5 and the
    soil temperature PC3 the soil modules read the next day. With ``stemp`` the soil side runs STEMP:
    PC3's producer is ``soil_heat.stemp`` and the hourly weather P16 is its forcing (``TAVG``). Without,
    the crop's day runs STEMP and owns P16: PC3 here lists only the soil modules' readers, and the
    crop's :class:`CropPortPart` adds its STEMP as producer (:func:`compose_ports`)."""
    if stemp:
        return {
            **SOIL_N_REPLAY_PORTS, "P16": _P16, "P18": _P18s, "P19": _P19s, "P22": _P22s, "PN5": _PN5,
            "PN7": _PN7s, "PC3": _PC3,
        }  # fmt: skip
    return {
        **SOIL_N_REPLAY_PORTS, "P18": _P18s, "P19": _P19s, "P22": _P22s, "PN5": _PN5, "PN7": _PN7s,
        "PC3": _PC3c,
    }  # fmt: skip


_PN8 = PortSpec(
    id="PN8",
    path="iface.soil_n_plant",
    record=SoilNPlant,
    fields=(
        ("no3_plant_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
        ("nh4_plant_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
    ),
    producers=("solutes.plant_n",),
    consumers=(),
    time="same_day",
    default="the SoilNi initialisation (NO3_plant = NO3, NH4_plant = NH4 at SEASINIT, SOILNI.for:998-999)",
)
#: the optional port of the soil side: PN8, before the crop's part (its readers at RATE). **Valid only
#: from its producer to the crop's RATE of the same day**: DSSAT sets ``NO3_plant``, ``NH4_plant`` back
#: to ``NO3``, ``NH4`` at SoilNi INTEGR (``SOILNI.for:998-999``), so a reader at INTEGR or later, or on
#: a later day, must read PN7 instead; PN8 keeps the RATE value until the next RATE and is not that
#: INTEGR value.
SOIL_N_PLANT_PORTS: dict[str, PortSpec] = {"PN8": _PN8}


#: the entry after which the soil side's RATE rows go (``SOIL`` RATE follows the soil water's in the
#: reference's call order, ``CSM_Main/LAND.for:311``, ``Soil/SOIL.for:127-167``)
SOIL_RATE_AFTER = "soil_water.rate"
#: the entry after which the soil nitrogen replay or the soil modules' INTEGR rows go (``SoilOrg``,
#: ``SoilNi`` INTEGR after the soil water's INTEGR, ``Soil/SOIL.for:155``, :164)
SOIL_INTEGR_AFTER = "soil_water.integrate"


def _put(
    rows: list[RefDayEntry], entry: str, new: tuple[RefDayEntry, ...], *, after: bool
) -> list[RefDayEntry]:
    at = [i for i, e in enumerate(rows) if e.entry == entry]
    if len(at) != 1:
        raise ValueError(f"the day lists the entry {entry!r} {len(at)} times (one needed as a place)")
    i = at[0] + (1 if after else 0)
    return [*rows[:i], *new, *rows[i:]]


def soil_n_day_table(
    form: str,
    crop_day: tuple[RefDayEntry, ...],
    *,
    replace: Mapping[str, RefDayEntry],
    insert_before: Mapping[str, tuple[RefDayEntry, ...]],
    remap_before: str,
    publish_after: str,
    plant_n: bool,
    stemp: bool,
) -> tuple[RefDayEntry, ...]:
    """The nitrogen day's table of the soil nitrogen form ``form`` (:data:`SOIL_N_FORMS`) for a crop:
    ``crop_day`` (the crop's day without nitrogen, in the reference's order) with its rows of the ids
    in ``replace`` replaced by their nitrogen versions and the crop's nitrogen rows of
    ``insert_before`` put right before the entry each key names (``{slot}`` form); then the soil side's
    rows: ``crops.{slot}.n_remap_in`` (N2) right before ``remap_before`` (the crop's first nitrogen
    reader), ``crops.{slot}.publish_n_uptake`` (N8) right after ``publish_after``, and by the form the
    replay (N1) after :data:`SOIL_INTEGR_AFTER`, or the soil modules' RATE rows (N9, N10, with
    ``plant_n`` N14, then with ``stemp`` N11) after :data:`SOIL_RATE_AFTER` and their INTEGR rows (N12,
    N13) after :data:`SOIL_INTEGR_AFTER`. The rows are the objects of :data:`SOIL_N_ROWS` and
    :data:`SOIL_N_PLANT_ROWS`.

    ``stemp`` (computed form only): the soil side runs STEMP (N11, right after the soil modules' RATE:
    SOIL RATE, then STEMP first in SPAM RATE, ``LAND.for:311``, :325, ``SPAM.for:248-261``). Without it
    the crop's day must hold the one entry writing PC3, after :data:`SOIL_RATE_AFTER` in RATE (so the
    soil modules, placed right after :data:`SOIL_RATE_AFTER`, read yesterday's ST, as in the reference).

    Raises :class:`ValueError` on an unknown form, an entry not listed exactly once, ``plant_n`` or
    ``stemp`` with the replay, a crop table that already holds an entry the soil side adds, or (without
    ``stemp``) a crop table without its STEMP after the soil water's RATE."""
    if form not in SOIL_N_FORMS:
        raise ValueError(f"soil_n={form!r}: one of {SOIL_N_FORMS}")
    if form == "replay" and (plant_n or stemp):
        raise ValueError("plant_n and stemp need the computed soil nitrogen (the replay runs no soil module)")
    adds = [_REMAP, _PUBLISH_N]
    if form == "replay":
        adds.append(_REPLAY)
    else:
        adds += [_OM_RATE, _NI_RATE, _OM_INTEGR, _NI_INTEGR, *([_PLANT_N] if plant_n else [])]
        adds += [_STEMP] if stemp else []
    crop_rows = [replace.get(e.row, e) for e in crop_day] + [e for new in insert_before.values() for e in new]
    clash = sorted({e.entry for e in crop_rows} & {e.entry for e in adds})
    if clash:
        raise ValueError(f"the crop's table already holds entries the soil side adds: {clash}")
    if form == "computed" and not stemp:
        entries = [e.entry for e in crop_day]
        heat = [i for i, e in enumerate(crop_day) if "PC3" in e.ports_out]
        if len(heat) != 1 or SOIL_RATE_AFTER not in entries or heat[0] < entries.index(SOIL_RATE_AFTER):
            raise ValueError(
                "stemp=False: the crop's table must hold one entry writing PC3, after "
                f"{SOIL_RATE_AFTER!r} in RATE (found at {heat})"
            )
    rows = [replace.get(e.row, e) for e in crop_day]
    for entry, new in insert_before.items():
        rows = _put(rows, entry, tuple(new), after=False)
    rows = _put(rows, remap_before, (_REMAP,), after=False)
    rows = _put(rows, publish_after, (_PUBLISH_N,), after=True)
    if form == "replay":
        return tuple(_put(rows, SOIL_INTEGR_AFTER, (_REPLAY,), after=True))
    rate = (_OM_RATE, _NI_RATE, *((_PLANT_N,) if plant_n else ()), *((_STEMP,) if stemp else ()))
    rows = _put(rows, SOIL_RATE_AFTER, rate, after=True)
    return tuple(_put(rows, SOIL_INTEGR_AFTER, (_OM_INTEGR, _NI_INTEGR), after=True))

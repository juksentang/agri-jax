"""The DSSAT-CSM v4.8.6.0 reference day of the maize treatments with nitrogen on (CERES soil and plant
nitrogen): :data:`N_DAY_TABLE`, :data:`N_DAY_LAGS`, :data:`N_PORTS` and the declared extra writes
(:data:`N_PHASED_WRITES`, :data:`N_SHARED_STATE`), registered as the reference :data:`N_DAY_REF`
(``dssat-4.8.6.0+ceres_n``); :func:`n_day_problems` checks them.

A day of its own beside the maize one (:mod:`.dssat_day`, whose table, lags and ports stay as they
are). DSSAT's day (``CSM_Main/LAND.for``) runs the RATE calls of SOIL, SPAM and PLANT, then the
INTEGR calls of SOIL, SPAM and PLANT; inside SOIL INTEGR (``Soil/SOIL.for``) ``SOILDYN`` (:127),
``WATBAL``, ``SoilOrg`` (:155) and ``SoilNi`` (:164) run in that order, so the whole soil nitrogen
INTEGR is done before the crop's first nitrogen call of the day and the crop reads today's soil
nitrogen. Inside the crop (``Plant/CERES-Maize/MZ_CERES.for``) ``MZ_PHENOL`` (:638), ``MZ_GROSUB``
(:661) and ``MZ_ROOTGR`` (:740) run in that order, with the nitrogen blocks of ``MZ_GROSUB`` before
and after the growth (:mod:`agrijax.processes.crop.ceres_maize.n_model`). The rows:

* every row of :data:`~.dssat_day.DSSAT_DAY_TABLE` except the CERES-Maize growth and root rows (D13,
  D14), in their order, ROOTWU (D7n) on the day's ``SOILPROP`` (the soil forcing's ``SOILDYN``
  replay, as ``SPAM`` passes it, like the maize day's D7). The crop rows read the
  static soil where DSSAT reads the day's ``SOILPROP`` (a labelled deviation,
  :data:`N_CROP_STATIC_SOIL`: D11, D12, N6, D14n);
* ``solutes.forcing_replay`` (N1) after the soil water's INTEGR (``soil_water.integrate``): the soil
  nitrogen after the day's ``SoilNi`` INTEGR (P19 amounts, PN7 concentrations), a labelled replay of
  the nitrogen-on reference run until the soil nitrogen module (``solutes``) replaces it (the
  replayed-soil form of the day; there is no ``SoilOrg`` and no ``SoilNi`` RATE in it);
* the crop's nitrogen entries in ``MZ_GROSUB`` order around the reused phenology, stress and publish
  rows: the identity adapter ``n_remap_in`` (N2, P19 -> P20, the soil layers are the crop's), the
  morning tissue nitrogen ``n_conc`` (N3, PN4), the computed P10 producer
  ``n_supply.<slot>.ceres_maize_nfacto`` (N4, P10 and PN6), the growth with the nitrogen factors of
  P10 (D13n, the ``nstress_replay`` variant), the grain nitrogen ``n_tissue`` (N5), ``MZ_NUPTAK``
  (N6, P21 and the root senescence P18), the ``STOVN`` floor (N7), the roots with ``RNFAC`` (D14n,
  ``port_soil_n``), the reused publish row and the identity adapter ``publish_n_uptake`` (N8,
  P21 -> P22), then the reused canopy and ledger rows.

Ports: :data:`~.dssat_day.DSSAT_PORTS` over :data:`~.ports.PORTS` with P1 read by ``MZ_PHENOL`` and
``MZ_NUPTAK`` too (the day's ``SW``), P10 with its computed producer and its two readers (the growth
and the grain nitrogen block), P18-P22 on the paths and with the records of :data:`~.ports.PORTS`
(P19 and P22 with the record's dims ``n_node`` and no grid, as P4 of the DSSAT day: the nodes are
the DSSAT layers), and PN4, PN6, PN7 (:mod:`agrijax.iface.nitrogen`). P18 and P22 are written and
have no consumer in this form of the day: their consumers ``soil_om.rate`` and ``solutes.rate`` (the
next day, lag 1) are the soil modules' (:data:`N_COMPUTED_SOIL_CONSUMERS`). PN5 has no producer in it. No soil
temperature port.

The lags: the maize day's nine and ``crops.<slot>.n_uptake`` reading the root length density of the
previous day (``MZ_NUPTAK`` in ``MZ_GROSUB`` runs before ``MZ_ROOTGR``): a lag inside the crop's own
module, carried by its state (:data:`N_CARRIED_LAGS`).

**The second form: computed soil nitrogen** (:data:`N_DAY_SOIL_TABLE`, :data:`N_DAY_SOIL_LAGS`,
:data:`N_SOIL_PORTS`, :data:`N_SOIL_PHASED_WRITES`, registered as :data:`N_DAY_SOIL_REF`,
``dssat-4.8.6.0+ceres_n_soil``; a second table, so each keeps exact row, lag and port sets): the rows
above without the replay row N1, with the soil modules at their ``Soil/SOIL.for`` call sites (``SOILDYN``
:127, ``SoilOrg`` :155, ``SoilNi`` :164, one call each in RATE and INTEGR) and ``STEMP`` first in SPAM
RATE (``SPAM/SPAM.for:248-261``):

* RATE: ``soil_om.rate`` (N9, ``SoilOrg`` RATE, PN5 ``mnr``/``imm``) and ``solutes.rate`` (N10,
  ``SoilNi`` RATE with ``OXLAYER``) after ``soil_water.albedo`` and ``soil_water.rate``, then
  ``soil_heat.stemp`` (N11, PC3) before the PET row;
* INTEGR: ``soil_om.integr`` (N12, PN5 ``ssomc``/``litc``/``somlitc``) and ``solutes.integr`` (N13, P19
  and PN7) after ``soil_water.integrate`` (``SOILDYN`` INTEGR, before them, is the labelled ``SOILPROP``
  replay of the soil forcing).

The season initialisation (``SoilOrg`` and ``SoilNi`` SEASINIT in SOIL SEASINIT, ``LAND.for:239``,
then ``STEMP`` in SPAM SEASINIT, ``LAND.for:254``, ``SPAM.for:180-182``) builds the morning state
(:data:`N_SOIL_SEASINIT`); it is not an entry of the day. The lags of the second form add the soil
modules' reads of the previous day (:data:`N_SOIL_LAGS`): the crop's senescence (P18) and uptake
(P22), the concentrations (PN7), the start-of-day soil water (P7), yesterday's soil temperature (PC3),
the carbon pools of yesterday's ``SoilOrg`` INTEGR (PN5), the canopy (P6, ``XHLAI``) and the soil
evaporation (PD1: ``ES``; with ``MESEV = S`` the ``UPFLOW`` of ``ESR_SoilEvap``, from its layer
evaporation). The ports PC3 (the soil temperature) and P16 (the hourly weather) are this form's own.

Part of :mod:`agrijax.iface.contract`; import the names from here (the module registers its contracts
when imported).
"""

from __future__ import annotations

import dataclasses

from agrijax.core.day import Day, Lag, PhasedWrite, register_contract
from agrijax.core.ports import NAMESPACES, RESERVED_NAMESPACES

from ..nitrogen import N_PORT_ROWS, SOM_GRID, CropNFactor, CropTissueN, SoilNConc, SomNFlux
from ..surface import DssatHourlyWeather, DssatSoilTemperature
from . import PORTS, _declaration_problems, _field_phase_problems, _owners, record_problems
from .dssat_day import (
    DSSAT_DAY_LAGS,
    DSSAT_DAY_PHASES,
    DSSAT_DAY_TABLE,
    DSSAT_ENTRY_STATUS,
    DSSAT_PHASED_WRITES,
    DSSAT_PORTS,
    DSSAT_SHARED_STATE,
    RefDayEntry,
    RefLag,
)
from .spec import AllowedLag, PortSpec, _f

__all__ = [
    "N_CARRIED_LAGS",
    "N_COMPUTED_SOIL_CONSUMERS",
    "N_CROP_ROWS",
    "N_CROP_STATIC_SOIL",
    "N_DAY_LAGS",
    "N_DAY_REF",
    "N_DAY_SOIL_LAGS",
    "N_DAY_SOIL_REF",
    "N_DAY_SOIL_TABLE",
    "N_DAY_TABLE",
    "N_PHASED_WRITES",
    "N_PORTS",
    "N_SHARED_STATE",
    "N_SLOT",
    "N_SOIL_EXTRA_CONSUMERS",
    "N_SOIL_LAGS",
    "N_SOIL_PHASED_WRITES",
    "N_SOIL_PORTS",
    "N_SOIL_SEASINIT",
    "N_SOIL_SHARED_STATE",
    "REUSED_ROWS",
    "SOIL_N_FORMS",
    "n_aj013_problems",
    "n_allowed_lags",
    "n_day_entries",
    "n_day_problems",
    "n_phased_writes",
    "n_port_owners",
    "n_port_spec",
]

#: the reference name of :data:`N_DAY_TABLE` (a second table for ``dssat-4.8.6.0`` is refused)
N_DAY_REF: str = "dssat-4.8.6.0+ceres_n"
#: the default crop slot of the nitrogen day
N_SLOT: str = "maize"

_LAND = "CSM_Main/LAND.for"
_SOIL = "Soil/SOIL.for"
_MZ = "Plant/CERES-Maize/MZ_CERES.for"
_GS = "Plant/CERES-Maize/MZ_GROSUB.for"
_NU = "Plant/CERES-Maize/MZ_NUPTAK.for"
_SNI = "Soil/Inorganic_N/SOILNI.for"

#: the rows of :data:`~.dssat_day.DSSAT_DAY_TABLE` this day reuses unchanged (not D7: ROOTWU reads the
#: nitrogen-on day's SOILPROP, row D7n; not D13, D14: the growth and the roots are the nitrogen variants)
REUSED_ROWS: tuple[str, ...] = (
    "D1", "D2", "D3a", "D3", "D4", "D5a", "D5b", "D5", "D6", "D8", "D9", "D10", "D11", "D12", "D15",
    "D16", "D17",
)  # fmt: skip
_ROW = {e.row: e for e in DSSAT_DAY_TABLE}

_ROOTWU = dataclasses.replace(
    _ROW["D7"],
    row="D7n",
    key="water_supply/rootwu_day_soil@dssat-4.8.6.0:faithful",
    status="adapter",
    source=f"{_ROW['D7'].source}; SPAM/SPAM.for:106-111 (DLAYR, LL, SAT from SOILPROP)",
    note="ROOTWU on the day's SOILPROP (DLAYR, LL, SAT of the nitrogen-on SOILDYN replay of the soil "
    "forcing: SOILPROP LL is set at SOILDYN INTEGR, Soil/SoilUtilities/SOILDYN.for:1361, 1405, and SPAM "
    "RATE sees the previous INTEGR's value, as in the maize day's D7): with nitrogen "
    "on the organic matter moves LL by a few 1e-6, of the order of SW - LL in a layer held at its lower "
    "limit",
)
#: the crop's reads of the soil limits that DSSAT takes from the day's ``SOILPROP`` (MZ_CERES copies
#: DLAYR, LL, DUL, SAT from it on every call, Plant/CERES-Maize/MZ_CERES.for:249-255) and the
#: nitrogen day takes from the static soil: a labelled deviation of the crop rows ``(row, statement,
#: source)``. With nitrogen on SOILDYN moves them with the soil organic matter (the largest relative
#: change of a rooted layer over the season is measured per treatment: ``static_soil_deviation`` of
#: the crop-alone acceptance, tests/integration/ceres_n_crop_harness.py; at most 2.8e-3 on the 43
#: nitrogen-on maize treatments); the crop alone and the day meet their criteria with it on all 43
#: (tests/integration/test_ceres_n_replay_dssat.py, test_day_dssat486_n_replayed_soil.py)
N_CROP_STATIC_SOIL: tuple[tuple[str, str, str], ...] = (
    ("D11", "germination: SW(L0) <= LL(L0)", "Plant/CERES-Maize/MZ_PHENOL.for:557-559"),
    (
        "D12",
        "excess-water factor SATFAC: SAT - SW against PORMIN",
        "Plant/CERES-Maize/MZ_GROSUB.for:1085-1111",
    ),
    ("N6", "SMDFR = 1.5 - 6 ((SW - LL) / (SAT - LL) - 0.5)**2", "Plant/CERES-Maize/MZ_NUPTAK.for:176"),
    (
        "D14n",
        "SWDF from SW - LL and DUL - LL; SWEXF from SAT - SW",
        "Plant/CERES-Maize/MZ_ROOTS.for:85, 140-141, 173-174",
    ),
)
_STATIC = "the crop's soil limits are static, not the day's SOILPROP (N_CROP_STATIC_SOIL): "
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
_N_CONC = RefDayEntry(
    "N3",
    "integr",
    "crops.{slot}.n_conc",
    "crop/ceres_maize.n_conc@dssat-4.8.6.0:faithful",
    ("PN4",),
    "registered",
    "ceres_maize",
    f"{_GS}:924-927, 978-996, 1029-1034, 1124-1129, 1538 (emergence nitrogen, TCNP/TMNC, PCARB)",
    "the morning tissue nitrogen with today's TCNP/TMNC and the pre-growth STOVWT/RTWT",
)
_NFACTO = RefDayEntry(
    "N4",
    "integr",
    "n_supply.{slot}.ceres_maize_nfacto",
    "n_supply/ceres_maize_nfacto@dssat-4.8.6.0:faithful",
    ("P10", "PN6"),
    "registered",
    "ceres_maize",
    f"{_GS}:1039-1048 (MZ_NFACTO), 1538-1554 (NPOOL)",
    "NSTRES, AGEFAC, NDEF3, NPOOL (P10) and NFAC with the labile nitrogen (PN6) from today's PN4",
)
_GROWTH = dataclasses.replace(
    _ROW["D13"],
    row="D13n",
    key="crop/ceres_maize.growth@dssat-4.8.6.0:nstress_replay",
    note="nitrogen on (ISWNIT = Y): the growth with the day's nitrogen factors of P10 (port_crop_n)",
)
_N_TISSUE = RefDayEntry(
    "N5",
    "integr",
    "crops.{slot}.n_tissue",
    "crop/ceres_maize.n_tissue@dssat-4.8.6.0:faithful",
    (),
    "registered",
    "ceres_maize",
    f"{_GS}:1527-1583 (grain nitrogen), 1712-1741 (pest-damage nitrogen, a no-op without pests)",
)
_N_UPTAKE = RefDayEntry(
    "N6",
    "integr",
    "crops.{slot}.n_uptake",
    "crop/ceres_maize.n_uptake@dssat-4.8.6.0:faithful",
    ("P21", "P18"),
    "registered",
    "ceres_maize",
    f"{_GS}:1771 (MZ_NUPTAK), {_NU}:138-289",
    "uptake UNO3/UNH4 (P21) and the root senescence SENESCE (P18) from today's soil nitrogen (P20, "
    "PN7 kg2ppm), yesterday's RLV and the pre-growth weights of PN4; " + _STATIC + "SMDFR",
)
_N_FLOOR = RefDayEntry(
    "N7",
    "integr",
    "crops.{slot}.n_floor",
    "crop/ceres_maize.n_floor@dssat-4.8.6.0:faithful",
    (),
    "registered",
    "ceres_maize",
    f"{_GS}:1792 (STOVN = MAX(0, STOVN))",
)
_ROOTS = dataclasses.replace(
    _ROW["D14"],
    row="D14n",
    key="crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n",
    note="MZ_ROOTGR with RNFAC from today's NO3 + NH4 (P20 and PN7 kg2ppm; MZ_ROOTS.for:152-156); "
    + _STATIC
    + "SWDF, SWEXF",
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

#: the nitrogen day in LAND.for order (module docstring)
N_DAY_TABLE: tuple[RefDayEntry, ...] = (
    *(_ROW[r] for r in ("D1", "D2", "D3a", "D3", "D4", "D5a", "D5b", "D5", "D6")),
    _ROOTWU,
    *(_ROW[r] for r in ("D8", "D9")),
    _REPLAY,
    _ROW["D10"],
    _ROW["D11"],
    _ROW["D12"],
    _REMAP,
    _N_CONC,
    _NFACTO,
    _GROWTH,
    _N_TISSUE,
    _N_UPTAKE,
    _N_FLOOR,
    _ROOTS,
    _ROW["D15"],
    _PUBLISH_N,
    _ROW["D16"],
    _ROW["D17"],
)
#: the rows of the CERES-Maize module of the nitrogen day, in the order of
#: :data:`agrijax.processes.crop.ceres_maize.n_model.N_CROP_ENTRIES`
N_CROP_ROWS: tuple[str, ...] = ("D11", "D12", "N3", "N4", "D13n", "N5", "N6", "N7", "D14n", "D15")

_RLV0 = (
    f"{_MZ}:661 MZ_GROSUB calls MZ_NUPTAK ({_GS}:1771, RLV read at {_NU}:165-188) before {_MZ}:740 "
    "MZ_ROOTGR updates RLV: the uptake reads the previous day's RLV"
)
#: lags inside one module of the day (the reader and the writer are entries of the crop module, so
#: the lag is the module's carried state, not a lag between modules); checked on the reference's call
#: dumps (``tests/integration/test_n_carried.py``)
N_CARRIED_LAGS: tuple[RefLag, ...] = (RefLag("crops.{slot}.n_uptake", "crops.{slot}.roots.rlv", _RLV0),)
#: the lags of the nitrogen day: the maize day's and :data:`N_CARRIED_LAGS`
N_DAY_LAGS: tuple[RefLag, ...] = (*DSSAT_DAY_LAGS, *N_CARRIED_LAGS)

_D = DSSAT_PORTS
#: P1 with every reader of the day: MZ_PHENOL (SW of the seed layer at germination,
#: MZ_PHENOL.for:557-559, a reader the maize day's table does not list) and MZ_NUPTAK (the day's SW of
#: the rooted layers, MZ_NUPTAK.for:165-188)
_P1 = dataclasses.replace(
    _D["P1"],
    consumers=(*_D["P1"].consumers, "crops.{slot}.phenology (sw)", "crops.{slot}.n_uptake (sw)"),
)
_P10 = dataclasses.replace(
    PORTS["P10"],
    producers=("n_supply.{slot}.ceres_maize_nfacto",),
    consumers=("crops.{slot}.growth", "crops.{slot}.n_tissue"),
    default="CropNIn.initial: nstres = agefac = ndef3 = 1 (MZ_GROSUB SEASINIT), npool = 0; held on the days "
    "MZ_NFACTO is not called",
)
_NO_CONSUMER = "no consumer in this form of the day: "
#: P18: the root senescence of MZ_NUPTAK, read the next day by SoilOrg (the soil organic matter)
_P18 = dataclasses.replace(
    PORTS["P18"],
    producers=("crops.{slot}.n_uptake",),
    consumers=(),
    time="same_day",
    lags=(),
    default="CropResidueOut.zeros: no senescence (SENESCE reset every day, Plant/plant.for:352-357)",
    off=_NO_CONSUMER + "soil_om.rate reads it the next day (lag 1; SENESCE of day d enters SoilOrg on d+1)",
)
#: P19 with the record's node dims and no grid (the nodes are the DSSAT layers, as P4 of the DSSAT day)
_P19 = dataclasses.replace(
    PORTS["P19"],
    fields=(("no3", _f("kg ha-1", "n_node")), ("nh4", _f("kg ha-1", "n_node"))),
    producers=("solutes.forcing_replay",),
    consumers=("crops.{slot}.n_remap_in",),
    default="SoilMineralN.zeros (the producer writes it every day before its reader)",
)
_P20 = dataclasses.replace(
    PORTS["P20"],
    consumers=("crops.{slot}.n_uptake", "crops.{slot}.roots"),
    default="CropSoilNIn.zeros (the adapter writes it every day before its readers)",
)
_P21 = dataclasses.replace(
    PORTS["P21"],
    producers=("crops.{slot}.n_uptake",),
    default="CropNUptake.zeros: no uptake (0 outside the MZ_GROSUB calls, MZ_CERES.for:728)",
)
_P22 = dataclasses.replace(
    PORTS["P22"],
    fields=(("no3", _f("kg ha-1 d-1", "n_crop", "n_node")), ("nh4", _f("kg ha-1 d-1", "n_crop", "n_node"))),
    consumers=(),
    time="same_day",
    lags=(),
    off=_NO_CONSUMER + f"solutes.rate subtracts it the next day (lag 1, {_SNI}:351-352)",
)

_OWN: tuple[PortSpec, ...] = (
    PortSpec(
        id="PN4",
        path="iface.crop_tissue_n.{slot}",
        record=CropTissueN,
        fields=(
            ("tanc", _f("g g-1", "n_crop")),
            ("tcnp", _f("g g-1", "n_crop")),
            ("tmnc", _f("g g-1", "n_crop")),
            ("rmnc", _f("g g-1", "n_crop")),
            ("stovwt", _f("g plant-1", "n_crop")),
            ("rtwt", _f("g plant-1", "n_crop")),
            ("stovn", _f("g plant-1", "n_crop")),
            ("rootn", _f("g plant-1", "n_crop")),
            ("ranc", _f("g g-1", "n_crop")),
            ("vmnc", _f("g g-1", "n_crop")),
            ("xstage", _f("-", "n_crop")),
            ("grosub_stage", _f("-", "n_crop")),
        ),
        producers=("crops.{slot}.n_conc",),
        consumers=(
            "n_supply.{slot}.ceres_maize_nfacto",
            "crops.{slot}.n_tissue",
            "crops.{slot}.n_uptake",
            "crops.{slot}.n_floor",
        ),
        time="same_day",
        default="CropTissueN.zeros: no crop (grosub_stage 0: no MZ_NFACTO call)",
    ),
    PortSpec(
        id="PN6",
        path="iface.crop_nfac.{slot}",
        record=CropNFactor,
        fields=(
            ("nfac", _f("-", "n_crop")),
            ("xnf", _f("-", "n_crop")),
            ("tnlab", _f("g plant-1", "n_crop")),
            ("rnlab", _f("g plant-1", "n_crop")),
            ("npool1", _f("g plant-1", "n_crop")),
            ("npool2", _f("g plant-1", "n_crop")),
        ),
        producers=("n_supply.{slot}.ceres_maize_nfacto",),
        consumers=("crops.{slot}.n_tissue",),
        time="same_day",
        default="CropNFactor.initial: NFAC = 1 (MZ_NFACTO.for:50), the labile nitrogen 0",
    ),
    PortSpec(
        id="PN7",
        path="iface.soil_n_conc",
        record=SoilNConc,
        fields=(
            ("no3_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
            ("nh4_ppm", _f("mg kg-1", "n_layer", grid="dssat_layers")),
            ("kg2ppm", _f("mg kg-1 ha kg-1", "n_layer", grid="dssat_layers")),
        ),
        producers=("solutes.forcing_replay",),
        consumers=("crops.{slot}.n_uptake (kg2ppm)", "crops.{slot}.roots (kg2ppm)"),
        time="same_day",
        default="SoilNConc.zeros (the producer writes it every day before its readers)",
    ),
)

#: the ports of the nitrogen day: :data:`~.dssat_day.DSSAT_PORTS` (P1 with MZ_NUPTAK among its
#: readers), P10, P18-P22 and PN4, PN6, PN7 (module docstring)
N_PORTS: dict[str, PortSpec] = {
    **_D,
    "P1": _P1,
    "P10": _P10,
    "P18": _P18,
    "P19": _P19,
    "P20": _P20,
    "P21": _P21,
    "P22": _P22,
    **{p.id: p for p in _OWN},
}
#: the consumers of the nitrogen ports that are entries of the soil modules (``soil_om``, ``solutes``),
#: not of this form of the day: ``{port id: ((entry, phase), ...)}`` as in
#: :data:`agrijax.iface.nitrogen.N_PORT_ROWS`
N_COMPUTED_SOIL_CONSUMERS: dict[str, tuple[tuple[str, str], ...]] = {
    r.id: tuple(c for c in r.consumers if c[0].split(".", 1)[0] in ("soil_om", "solutes"))
    for r in N_PORT_ROWS
    if any(c[0].split(".", 1)[0] in ("soil_om", "solutes") for c in r.consumers)
}

#: the nitrogen day's declared extra writes: the maize day's (``{slot}`` form)
N_PHASED_WRITES: tuple[PhasedWrite, ...] = DSSAT_PHASED_WRITES
#: module state with a declared extra write: the maize day's
N_SHARED_STATE: dict[str, tuple[str, tuple[str, ...]]] = dict(DSSAT_SHARED_STATE)


# ------------------------------------------------------------------------ the second form: computed soil N
#: the reference name of :data:`N_DAY_SOIL_TABLE` (one registered name per table)
N_DAY_SOIL_REF: str = "dssat-4.8.6.0+ceres_n_soil"
#: the forms of the nitrogen day's soil nitrogen: ``replay`` (:data:`N_DAY_TABLE`) and ``computed``
#: (:data:`N_DAY_SOIL_TABLE`)
SOIL_N_FORMS: tuple[str, ...] = ("replay", "computed")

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

#: the nitrogen day with computed soil nitrogen in LAND.for / SOIL.for / SPAM.for order (module
#: docstring): :data:`N_DAY_TABLE` without the replay row N1, with the soil modules and STEMP
N_DAY_SOIL_TABLE: tuple[RefDayEntry, ...] = (
    *(_ROW[r] for r in ("D1", "D2", "D3a", "D3")),
    _OM_RATE,
    _NI_RATE,
    _STEMP,
    *(_ROW[r] for r in ("D4", "D5a", "D5b", "D5", "D6")),
    _ROOTWU,
    *(_ROW[r] for r in ("D8", "D9")),
    _OM_INTEGR,
    _NI_INTEGR,
    _ROW["D10"],
    _ROW["D11"],
    _ROW["D12"],
    _REMAP,
    _N_CONC,
    _NFACTO,
    _GROWTH,
    _N_TISSUE,
    _N_UPTAKE,
    _N_FLOOR,
    _ROOTS,
    _ROW["D15"],
    _PUBLISH_N,
    _ROW["D16"],
    _ROW["D17"],
)

#: the season initialisation of the soil modules, in the reference's order (not entries of the day:
#: they build the morning state, ``models.day_dssat486_n.n_initial_state``): ``(module, routine,
#: call site)``. SoilNi SEASINIT runs before STEMP's, so it reads ``ST = 0`` (``TFNITY`` from 0)
N_SOIL_SEASINIT: tuple[tuple[str, str, str], ...] = (
    ("soil_om", "SoilOrg SEASINIT", f"{_LAND}:239 (SOIL SEASINIT) -> {_SOIL}:155, {_SOM}:237-313"),
    ("solutes", "SoilNi SEASINIT", f"{_LAND}:239 (SOIL SEASINIT) -> {_SOIL}:164, {_SNI}:224-334"),
    ("soil_heat", "STEMP SEASINIT", f"{_LAND}:254 (SPAM SEASINIT) -> {_SPAM}:180-182, {_STF}:139-200"),
)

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

#: the lags of the soil modules in the second form (``{slot}`` form): their reads before the writer
N_SOIL_LAGS: tuple[RefLag, ...] = (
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
    RefLag("soil_heat.stemp", "soil_water.theta", f"{_SPAM}:261 STEMP reads SW: {_SW0}"),
)
#: the lags of the second form: those of :data:`N_DAY_LAGS` and :data:`N_SOIL_LAGS`
N_DAY_SOIL_LAGS: tuple[RefLag, ...] = (*N_DAY_LAGS, *N_SOIL_LAGS)

_PD1, _PD2, _PD4, _PD7, _P6, _P7 = (_D[k] for k in ("PD1", "PD2", "PD4", "PD7", "P6", "P7"))
_S2 = {
    "P6": dataclasses.replace(
        _P6,
        consumers=(*_P6.consumers, "solutes.rate (lai)"),
        lags=(*_P6.lags, AllowedLag("solutes.rate", "lai", f"{_OX}:185 reads XHLAI: {_XHLAI}")),
    ),
    # P7 with the soil modules among its start-of-day readers
    "P7": dataclasses.replace(
        _P7,
        consumers=(*_P7.consumers, "soil_heat.stemp", "soil_om.rate", "solutes.rate"),
        lags=(
            *_P7.lags,
            AllowedLag("soil_heat.stemp", "", f"{_SPAM}:261 STEMP reads SW: {_SW0}"),
            AllowedLag("soil_om.rate", "", f"{_SOM} RATE reads SW: {_SW0}"),
            AllowedLag("solutes.rate", "", f"{_SNI} RATE reads SW: {_SW0}"),
        ),
    ),
    "PD1": dataclasses.replace(
        _PD1,
        consumers=(*_PD1.consumers, "solutes.rate (soil_evaporation, soil_evaporation_layers)"),
        time="mixed",
        lags=(
            AllowedLag("solutes.rate", "soil_evaporation", _ES0),
            AllowedLag("solutes.rate", "soil_evaporation_layers", _UPS),
        ),
    ),
    # MSALB of the day: ALBEDO_avg at SOILDYN RATE (SOILDYN.for:1053) before SoilNi RATE and STEMP
    "PD2": dataclasses.replace(_PD2, consumers=(*_PD2.consumers, "soil_heat.stemp", "solutes.rate (msalb)")),
    # the day's WATBAL RATE fluxes DRN, UPFLOW (SOIL.for:127-167: WATBAL RATE before SoilNi RATE)
    "PD4": dataclasses.replace(
        _PD4,
        fields=(
            *_PD4.fields,
            ("drn", _f("cm d-1", "n_layer", grid="dssat_layers")),
            ("upflow", _f("cm d-1", "n_layer", grid="dssat_layers")),
        ),
        consumers=(*_PD4.consumers, "solutes.rate (drn, upflow)"),
    ),
    "PD7": dataclasses.replace(_PD7, consumers=(*_PD7.consumers, "solutes.rate")),
}
#: P16, the hourly weather (``forcing.hourly``, :class:`~agrijax.iface.surface.DssatHourlyWeather`), with
#: this day's reader: STEMP's ``TAVG`` is HMET's 24-hour mean (Weather/HMET.for:107-118, ``TGROAV``)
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
#: PC3, the soil temperature (``iface.soil_temp_dssat``), with this day's readers: the soil modules the
#: next day (SOIL RATE before SPAM RATE)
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
    producers=("crops.{slot}.n_uptake",),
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
_PN7 = next(p for p in _OWN if p.id == "PN7")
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
    consumers=(*_PN7.consumers, "soil_om.rate"),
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

#: the ports of the second form: :data:`N_PORTS` with the soil modules' readers and producers (P6, P7,
#: PD1, PD2, PD4, PD7, P18, P19, P22, PN7), the overlays P16 and PC3, and PN5
N_SOIL_PORTS: dict[str, PortSpec] = {
    **N_PORTS,
    **_S2,
    "P16": _P16,
    "P18": _P18s,
    "P19": _P19s,
    "P22": _P22s,
    "PN5": _PN5,
    "PN7": _PN7s,
    "PC3": _PC3,
}
#: readers of the nitrogen ports in the second form that :data:`agrijax.iface.nitrogen.N_PORT_ROWS` does
#: not list: ``{port id: ((entry, phase), ...)}``
N_SOIL_EXTRA_CONSUMERS: dict[str, tuple[tuple[str, str], ...]] = {
    "PN5": (("solutes.integr", f"mnr, imm: same day (the season totals, {_SNI}:946-959)"),),
}
#: the second form's declared extra writes: the maize day's (``{slot}`` form)
N_SOIL_PHASED_WRITES: tuple[PhasedWrite, ...] = DSSAT_PHASED_WRITES
#: module state with a declared extra write: the maize day's
N_SOIL_SHARED_STATE: dict[str, tuple[str, tuple[str, ...]]] = dict(DSSAT_SHARED_STATE)


@dataclasses.dataclass(frozen=True)
class _Form:
    """One form of the nitrogen day: its table, lags, ports, declared writes and the names they print."""

    ref: str
    table: tuple[RefDayEntry, ...]
    lags: tuple[RefLag, ...]
    ports: dict[str, PortSpec]
    phased: tuple[PhasedWrite, ...]
    shared: dict[str, tuple[str, tuple[str, ...]]]
    names: tuple[str, str, str]  # the table, its lags, its phased writes


_FORMS: dict[str, _Form] = {
    "replay": _Form(
        N_DAY_REF,
        N_DAY_TABLE,
        N_DAY_LAGS,
        N_PORTS,
        N_PHASED_WRITES,
        N_SHARED_STATE,
        ("N_DAY_TABLE", "N_DAY_LAGS", "N_PHASED_WRITES"),
    ),
    "computed": _Form(
        N_DAY_SOIL_REF,
        N_DAY_SOIL_TABLE,
        N_DAY_SOIL_LAGS,
        N_SOIL_PORTS,
        N_SOIL_PHASED_WRITES,
        N_SOIL_SHARED_STATE,
        ("N_DAY_SOIL_TABLE", "N_DAY_SOIL_LAGS", "N_SOIL_PHASED_WRITES"),
    ),
}


def _form(soil_n: str) -> _Form:
    if soil_n not in _FORMS:
        raise ValueError(f"soil_n={soil_n!r}: one of {SOIL_N_FORMS}")
    return _FORMS[soil_n]


# ------------------------------------------------------------------------ functions over the tables
def n_day_entries(slot: str = N_SLOT, *, soil_n: str = "computed") -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``((phase, entry names), ...)`` of the table of the form ``soil_n`` (:data:`N_DAY_TABLE` for
    ``replay``, :data:`N_DAY_SOIL_TABLE` for ``computed``) for crop slot ``slot``, in order."""
    table = _form(soil_n).table
    return tuple(
        (ph, tuple(e.name(slot) for e in table if e.phase == ph))
        for ph in DSSAT_DAY_PHASES
        if any(e.phase == ph for e in table)
    )


def n_allowed_lags(slot: str = N_SLOT, *, soil_n: str = "computed") -> tuple[Lag, ...]:
    """The :class:`~agrijax.core.day.Lag` table of the form ``soil_n`` for crop slot ``slot``: the lags
    between modules of :data:`N_DAY_LAGS` (with ``computed``: :data:`N_DAY_SOIL_LAGS`); a lag of
    :data:`N_CARRIED_LAGS` is the module's carried state, which the day's order check reads as such
    (:meth:`agrijax.core.day.Day.carried_reads`)."""
    return tuple(
        Lag(lag.reader.format(slot=slot), lag.path.format(slot=slot), evidence=lag.evidence)
        for lag in _form(soil_n).lags
        if lag not in N_CARRIED_LAGS
    )


def _n_specs(form: _Form) -> tuple[PortSpec, ...]:
    """The port table of a form: its ports over :data:`~.ports.PORTS` by id."""
    return tuple({**PORTS, **form.ports}.values())


def _n_rows(form: _Form) -> set[str]:
    return {e.entry for e in form.table}


def n_port_spec(port_id: str, *, soil_n: str = "computed") -> PortSpec:
    """The port ``port_id`` as the form ``soil_n`` of the nitrogen day uses it: :data:`N_PORTS` (with
    ``computed``: :data:`N_SOIL_PORTS`), else :data:`~.ports.PORTS`."""
    ports = _form(soil_n).ports
    if port_id in ports:
        return ports[port_id]
    return PORTS[port_id]


def n_port_owners(slot: str = N_SLOT, *, soil_n: str = "computed") -> tuple[tuple[str, str], ...]:
    """The port owners of the form ``soil_n`` (as :func:`agrijax.iface.contract.dssat_port_owners`):
    every state port of its table over :data:`~.ports.PORTS`, a field owned by the module of its
    writers that are rows of the form's table (else of all its writers)."""
    form = _form(soil_n)
    return _owners(_n_specs(form), slot, _n_rows(form))


def n_phased_writes(slot: str = N_SLOT, *, soil_n: str = "computed") -> tuple[PhasedWrite, ...]:
    """The declarations of :data:`N_PHASED_WRITES` (with ``computed``: :data:`N_SOIL_PHASED_WRITES`)
    for crop slot ``slot``."""
    return tuple(
        PhasedWrite(w.entry.format(slot=slot), w.path.format(slot=slot), w.when, w.meaning)
        for w in _form(soil_n).phased
    )


def n_aj013_problems(*, soil_n: str = "computed") -> list[str]:
    """AJ013 on the form ``soil_n`` of the nitrogen day (as
    :func:`agrijax.iface.contract.dssat_aj013_problems` on the maize day): one writer module per field
    of its port table (writers that are rows of the day), one producer and declared extra writes
    ordered in the day, and the declarations themselves."""
    form = _form(soil_n)
    out: list[str] = []
    rows = _n_rows(form)
    order = [e.entry for e in form.table]
    table = form.names[2]
    for spec in _n_specs(form):
        if spec.kind != "state" or spec.time == "cumulative":
            continue
        single: list[str] = []
        for fname, all_ws in spec.field_writers().items():
            ws = [e for e in all_ws if e in rows]
            mods = tuple(dict.fromkeys(Day.module_of(e) for e in ws))
            if len(mods) > 1:
                out.append(f"AJ013 N {spec.id} {fname}: written by {ws} of {len(mods)} modules {mods}")
            else:
                single.append(fname)
        out.extend(_field_phase_problems(f"N {spec.id}", spec, single, form.phased, (order,), table, rows))
    out.extend(_declaration_problems(rows, form.phased, _n_specs(form), form.shared, (order,), table))
    return out


def _row_problems(form: _Form, slot: str) -> list[str]:
    """The rows of a form: phases in day order, a known status, owner and call site, a replay row
    naming its replacement, known output ports, unique entries and rows; the reused rows are the maize
    day's objects, and the crop rows are in :data:`N_CROP_ROWS` order. The second form has no replay
    row and its nitrogen rows are those of the first (the same objects)."""
    out: list[str] = []
    ranks: list[int] = []
    tname = form.names[0]
    for e in form.table:
        if e.phase not in DSSAT_DAY_PHASES:
            out.append(f"{e.row} {e.entry}: unknown phase {e.phase!r}")
            continue
        ranks.append(DSSAT_DAY_PHASES.index(e.phase))
        if e.status not in DSSAT_ENTRY_STATUS:
            out.append(f"{e.row} {e.entry}: unknown status {e.status!r}")
        if not e.owner.strip() or not e.source.strip():
            out.append(f"{e.row} {e.entry}: a row names its owner and its reference call site")
        if e.status == "replay" and e.owner in ("", "day_adapters"):
            out.append(f"{e.row} {e.entry}: a replay row names the module whose process replaces it")
        for pid in e.ports_out:
            if pid not in PORTS and pid not in form.ports:
                out.append(f"{e.row} {e.entry}: unknown port {pid!r}")
    if ranks != sorted(ranks):
        out.append(f"{tname} is not in phase order")
    names = [e.name(slot) for e in form.table]
    rows = [e.row for e in form.table]
    for what, xs in (("entries", names), ("rows", rows)):
        dup = sorted({x for x in xs if xs.count(x) > 1})
        if dup:
            out.append(f"{tname}: {what} listed twice: {dup}")
    for r in REUSED_ROWS:
        if not any(e is _ROW[r] for e in form.table):
            out.append(f"{r}: a reused row of the maize day is missing or changed")
    crop = [e.row for e in form.table if e.row in N_CROP_ROWS]
    if crop != list(N_CROP_ROWS):
        out.append(f"the crop rows are in the order {crop}, not {list(N_CROP_ROWS)}")
    if form.table is N_DAY_SOIL_TABLE:
        if any(e.status == "replay" for e in form.table):
            out.append(f"{tname}: a replay row in the form with computed soil nitrogen")
        first = {e.row: e for e in N_DAY_TABLE}
        for e in form.table:
            if e.row in first and e is not first[e.row]:
                out.append(f"{e.row}: a row of N_DAY_TABLE is changed in {tname}")
    return out


def _lag_problems(form: _Form, slot: str) -> list[str]:
    """The lags of a form: readers that are entries of the day, paths inside the state namespaces,
    evidence; every lag a lag its ports allow (on the port's path or field) or a carried lag inside one
    module (:data:`N_CARRIED_LAGS`: the reader and the path of the same module), and every allowed
    lag of a port whose reader is an entry of the day a lag of the day."""
    out: list[str] = []
    names = {e.name(slot) for e in form.table}
    ns = set(NAMESPACES) | set(RESERVED_NAMESPACES)
    for lag in form.lags:
        if lag.reader.format(slot=slot) not in names:
            out.append(f"lag {lag.reader} <- {lag.path}: the reader is not an entry of the day")
        if lag.path.split(".", 1)[0] not in ns:
            out.append(f"lag {lag.reader} <- {lag.path}: path outside the state namespaces")
        if not lag.evidence.strip():
            out.append(f"lag {lag.reader} <- {lag.path}: no evidence")
    for lag in N_CARRIED_LAGS:
        if Day.module_of(lag.reader) != lag.path and not lag.path.startswith(Day.module_of(lag.reader) + "."):
            out.append(f"carried lag {lag.reader} <- {lag.path}: the path is not the reader's module state")
    carried = {(lag.reader, lag.path) for lag in N_CARRIED_LAGS}
    day = {(lag.reader, lag.path) for lag in form.lags} - carried
    allowed: set[tuple[str, str]] = set()
    for spec in _n_specs(form):
        for al in spec.lags:
            if al.reader.format(slot=slot) in names:
                allowed.add((al.reader, f"{spec.path}.{al.field}" if al.field else spec.path))
    if day != allowed:
        out.append(
            f"{form.names[1]} vs the ports' allowed lags: only in the day {sorted(day - allowed)}, "
            f"only on the ports {sorted(allowed - day)}"
        )
    return out


def _order_problems(form: _Form, slot: str) -> list[str]:
    """AJ015 on a form, field by field, for the ports the form changes or adds and the readers it adds
    (those of the reused maize rows are checked by the maize day's compiled order): a reader that runs
    before the field's first writer of another module reads yesterday's value and needs an allowed lag
    of its port; an allowed lag whose reader runs after the writer is a hidden lag."""
    out: list[str] = []
    pos = {e.entry: i for i, e in enumerate(form.table)}
    maize = {e.entry for e in form.table if any(e is d for d in DSSAT_DAY_TABLE)}
    for pid, spec in form.ports.items():
        if spec.kind != "state" or (pid in _D and spec is _D[pid]):
            continue
        writers = spec.field_writers()
        for fname in spec.field_names:
            ws = [pos[w] for w in writers.get(fname, ()) if w in pos]
            if not ws:
                continue
            first = min(ws)
            lagged = {al.reader for al in spec.lags if al.field in ("", fname)}
            for c in spec.field_consumers(fname):
                if c not in pos or c in maize or c in writers.get(fname, ()):
                    continue
                if pos[c] <= first and c not in lagged:
                    out.append(f"AJ015 N {pid}.{fname}: {c} reads before the writer without a lag")
                if pos[c] > first and c in lagged:
                    out.append(f"AJ015 N {pid}.{fname}: lag of {c}, which runs after the writer")
    return out


def _row_producers(text: str, soil_n: str) -> list[str]:
    """The producer entries of an :data:`~agrijax.iface.nitrogen.N_PORT_ROWS` row in the form
    ``soil_n``: the ``replay:`` producer where the row names one (``replay``), else the row's own (each
    ``;``-separated part's first word)."""
    if soil_n == "replay" and "replay: " in text:
        return [text.split("replay: ", 1)[1].split(")", 1)[0].split(" ", 1)[0]]
    text = text.split(" (replay: ", 1)[0]
    return [part.strip().split(" ", 1)[0] for part in text.split(";")]


def _port_row_problems(form: _Form, soil_n: str) -> list[str]:
    """The nitrogen ports against :data:`agrijax.iface.nitrogen.N_PORT_ROWS`: every row with a
    producer in the form is a port of the form with the row's path and record; its producers are the
    row's (the ``replay:`` producer of the first form where the row names one) and its consumers are the
    row's, without those of :data:`N_COMPUTED_SOIL_CONSUMERS` in the first form, with those of
    :data:`N_SOIL_EXTRA_CONSUMERS` in the second."""
    out: list[str] = []
    rows = _n_rows(form)
    for r in N_PORT_ROWS:
        producers = _row_producers(r.producer, soil_n)
        if not set(producers) <= rows:
            if r.id in form.ports:
                out.append(f"{r.id}: a port of the day without its producers {producers} in the day")
            continue
        spec = form.ports.get(r.id)
        if spec is None:
            out.append(f"{r.id}: its producers {producers} are entries of the day, not the port")
            continue
        if spec.path != r.path or spec.record is not r.record:
            out.append(f"{r.id}: path/record {spec.path}/{spec.record} differ from N_PORT_ROWS")
        if [p.split(" ", 1)[0] for p in spec.producers] != producers:
            out.append(f"{r.id}: producers {spec.producers}, N_PORT_ROWS {producers}")
        if soil_n == "replay":
            want = [c for c, _ in r.consumers if (c, _) not in N_COMPUTED_SOIL_CONSUMERS.get(r.id, ())]
        else:
            want = [c for c, _ in (*r.consumers, *N_SOIL_EXTRA_CONSUMERS.get(r.id, ()))]
        got = [c.split(" ", 1)[0] for c in spec.consumers]
        if sorted(got) != sorted(want) or len(set(got)) != len(got):
            out.append(f"{r.id}: consumers {got}, N_PORT_ROWS (this form of the day) {want}")
    return out


def n_day_problems(slot: str = N_SLOT, *, soil_n: str = "computed") -> list[str]:
    """Consistency of the form ``soil_n`` of the nitrogen day (``replay``: :data:`N_DAY_TABLE`,
    :data:`N_DAY_LAGS`, :data:`N_PORTS`; ``computed``: :data:`N_DAY_SOIL_TABLE`,
    :data:`N_DAY_SOIL_LAGS`, :data:`N_SOIL_PORTS`), as :func:`agrijax.iface.contract.dssat_day_problems`
    checks the maize day (rows, lags, every port's producers and consumers entries of the day, every
    producer listing the port among its row's outputs, the records matching their field specs, AJ013),
    plus: the reused rows are the maize day's, the crop rows in the crop module's order, the lags of the
    day those its ports allow (or carried in one module), AJ015 on the nitrogen ports, the nitrogen
    ports as :data:`~agrijax.iface.nitrogen.N_PORT_ROWS` names them, and the ports of
    :data:`~.ports.PORTS` that the day reuses on their path and with their record."""
    form = _form(soil_n)
    out = _row_problems(form, slot)
    out.extend(_lag_problems(form, slot))
    out.extend(_order_problems(form, slot))
    out.extend(_port_row_problems(form, soil_n))
    by_name = {e.name(slot): e for e in form.table}
    for pid, spec in form.ports.items():
        if pid in PORTS and (spec.path != PORTS[pid].path or spec.record is not PORTS[pid].record):
            if not (pid == "P16" and soil_n == "computed"):  # P16 of PORTS is RZWQM2's HourlyWeather
                out.append(f"{pid}: path or record differs from PORTS")
        for text in spec.producers if spec.kind == "state" else ():
            entry = text.split(" ", 1)[0].format(slot=slot)
            row = by_name.get(entry)
            if row is None:
                out.append(f"{pid}: producer {entry!r} is not an entry of the nitrogen day")
            elif pid not in row.ports_out:
                out.append(f"{pid}: producer {entry!r} does not list {pid} among its outputs")
        for c in spec.consumers:
            if c.split(" ", 1)[0].format(slot=slot) not in by_name:
                out.append(f"{pid}: consumer {c!r} is not an entry of the nitrogen day")
        for al in spec.lags:
            if al.reader.format(slot=slot) not in by_name:
                out.append(f"{pid}: lag reader {al.reader!r} is not an entry of the nitrogen day")
        if not spec.consumers and not spec.off.strip():
            out.append(f"{pid}: a port without a consumer in the day says who reads it (off=)")
        out.extend(record_problems(spec))
    out.extend(n_aj013_problems(soil_n=soil_n))
    return out


# the contract tables of the two forms of the nitrogen day, for Day(contract_slot=...)
register_contract(
    N_DAY_REF, lambda slot: (n_port_owners(slot, soil_n="replay"), n_phased_writes(slot, soil_n="replay"))
)
register_contract(
    N_DAY_SOIL_REF,
    lambda slot: (n_port_owners(slot, soil_n="computed"), n_phased_writes(slot, soil_n="computed")),
)

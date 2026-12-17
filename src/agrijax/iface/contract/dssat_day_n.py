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

**The third form: the soil properties computed** (:data:`N_DAY_SOILDYN_TABLE`,
:data:`N_DAY_SOILDYN_LAGS`, :data:`N_SOILDYN_PORTS`, registered as :data:`N_DAY_SOILDYN_REF`,
``dssat-4.8.6.0+ceres_n_soildyn``; ``soilprop="computed"`` of every function here, the series forms
``soilprop="series"`` unchanged): the second form with ``SOILDYN`` itself in place of the replay of the
soil forcing's ``SOILPROP``, at its call sites (``Soil/SOIL.for:127-167``): ``soil_dyn.som_rate`` (D3bc,
the organic-matter block's RATE half, first in SOIL RATE, on PS2 ``SomLit`` of yesterday's ``SoilOrg``
INTEGR) and ``soil_dyn.integr`` (D9ac, first in SOIL INTEGR: ``OC`` from yesterday's ``SomLitC`` (PN5) on
the record of before the update, the update of ``BD``, ``DLAYR``, ``LL``, ``DUL``, ``SAT``, ``SWCN``, then
``DS`` and ``KG2PPM`` on the updated layers, ``SOILDYN.for:1193-1416``), and the publisher of PS2
(N12m, ``soil_om.som_mass`` after ``soil_om.integr``). The readers of PS1 in RATE (the soil albedo, the
two soil modules, ``STEMP``, the soil evaporation, ``ROOTWU``, ``XTRACT``:
:data:`SOILDYN_PS1_READERS`) read yesterday's record (declared lags), the INTEGR readers
(``WATBAL``, ``solutes.integr``'s ``KG2PPM``) the day's. The crop rows keep the static soil
(:data:`N_CROP_STATIC_SOIL`).

**The soil half is shared** (:mod:`.dssat_day_soil_n`, which names no crop): the soil side's rows
(N1, N2, N8-N13), its lags, its season initialisation and its ports are that module's objects; this
module adds the CERES-Maize rows, P1, P10, PN4, PN6, the carried lag and CERES-Maize's producers and
readers of the shared ports (:data:`CERES_MAIZE_PORT_PARTS`, composed by
:func:`~.dssat_day_soil_n.compose_ports`). The tables are those of the day before the split, row by row
(``tests/unit/test_soil_n_shared.py``).

Part of :mod:`agrijax.iface.contract`; import the names from here (the module registers its contracts
when imported).
"""

from __future__ import annotations

import dataclasses

from agrijax.core.day import Day, Lag, PhasedWrite, register_contract
from agrijax.core.ports import NAMESPACES, RESERVED_NAMESPACES

from ..nitrogen import N_PORT_ROWS, CropNFactor, CropTissueN
from ..soil_prop import SomMass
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
from .dssat_day_soil_n import (
    SOIL_N_FORMS,
    SOIL_N_REPLAY_PORTS,
    SOIL_N_ROWS,
    SOILPROP_FORMS,
    CropPortPart,
    compose_ports,
    soil_n_computed_ports,
    soil_n_lags,
    soil_n_overlays,
    soil_n_seasinit,
)
from .spec import AllowedLag, PortSpec, _f

__all__ = [
    "CERES_MAIZE_PORT_PARTS",
    "N_CARRIED_LAGS",
    "N_COMPUTED_SOIL_CONSUMERS",
    "N_CROP_ROWS",
    "N_CROP_STATIC_SOIL",
    "N_DAY_LAGS",
    "N_DAY_REF",
    "N_DAY_SOILDYN_LAGS",
    "N_DAY_SOILDYN_REF",
    "N_DAY_SOILDYN_TABLE",
    "N_DAY_SOIL_LAGS",
    "N_DAY_SOIL_REF",
    "N_DAY_SOIL_TABLE",
    "N_DAY_TABLE",
    "N_PHASED_WRITES",
    "N_PORTS",
    "N_SHARED_STATE",
    "N_SLOT",
    "N_SOILDYN_EXTRA_CONSUMERS",
    "N_SOILDYN_PORTS",
    "N_SOIL_EXTRA_CONSUMERS",
    "N_SOIL_LAGS",
    "N_SOIL_PHASED_WRITES",
    "N_SOIL_PORTS",
    "N_SOIL_SEASINIT",
    "N_SOIL_SHARED_STATE",
    "REUSED_ROWS",
    "SOILDYN_PS1_READERS",
    "SOILDYN_ROWS",
    "SOILPROP_FORMS",
    "SOIL_N_FORMS",
    "form_key",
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

_SNI = "Soil/Inorganic_N/SOILNI.for"
_MZ = "Plant/CERES-Maize/MZ_CERES.for"
_GS = "Plant/CERES-Maize/MZ_GROSUB.for"
_NU = "Plant/CERES-Maize/MZ_NUPTAK.for"

#: the rows of :data:`~.dssat_day.DSSAT_DAY_TABLE` this day reuses unchanged (not D7: ROOTWU reads the
#: nitrogen-on day's SOILPROP, row D7n; not D13, D14: the growth and the roots are the nitrogen variants)
REUSED_ROWS: tuple[str, ...] = (
    "D1", "D2", "D3a", "D3b", "D3", "D4", "D5a", "D5b", "D5", "D6", "D8", "D9a", "D9", "D10", "D11",
    "D12", "D15", "D16", "D17",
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
#: the soil side's rows (:mod:`.dssat_day_soil_n`): the replay, the two adapters of the crop interface
#: and the computed soil modules
_REPLAY, _REMAP, _PUBLISH_N = (SOIL_N_ROWS[r] for r in ("N1", "N2", "N8"))
_OM_RATE, _NI_RATE, _STEMP = (SOIL_N_ROWS[r] for r in ("N9", "N10", "N11"))
_OM_INTEGR, _NI_INTEGR = (SOIL_N_ROWS[r] for r in ("N12", "N13"))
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
    "crop/ceres_maize.nfacto@dssat-4.8.6.0:faithful",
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

#: the nitrogen day in LAND.for order (module docstring)
N_DAY_TABLE: tuple[RefDayEntry, ...] = (
    *(_ROW[r] for r in ("D1", "D2", "D3a", "D3b", "D3", "D4", "D5a", "D5b", "D5", "D6")),
    _ROOTWU,
    *(_ROW[r] for r in ("D8", "D9a", "D9")),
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
)
#: CERES-Maize's producers and readers of the shared ports of the soil side
#: (:class:`~.dssat_day_soil_n.CropPortPart`): ``MZ_NUPTAK`` writes the uptake (P21) and the root
#: senescence (P18), the uptake and the roots read the soil nitrogen on the crop layers (P20) and
#: ``KG2PPM`` of PN7
CERES_MAIZE_PORT_PARTS: dict[str, CropPortPart] = {
    "P18": CropPortPart(producers=("crops.{slot}.n_uptake",)),
    "P20": CropPortPart(consumers=("crops.{slot}.n_uptake", "crops.{slot}.roots")),
    "P21": CropPortPart(
        producers=("crops.{slot}.n_uptake",),
        default="CropNUptake.zeros: no uptake (0 outside the MZ_GROSUB calls, MZ_CERES.for:728)",
    ),
    "PN7": CropPortPart(consumers=("crops.{slot}.n_uptake (kg2ppm)", "crops.{slot}.roots (kg2ppm)")),
}
_SR = compose_ports(SOIL_N_REPLAY_PORTS, CERES_MAIZE_PORT_PARTS)
_SC = compose_ports(soil_n_computed_ports(stemp=True), CERES_MAIZE_PORT_PARTS)  # the soil side's STEMP
_N4, _N6 = _OWN

#: the ports of the nitrogen day: :data:`~.dssat_day.DSSAT_PORTS` (P1 with MZ_NUPTAK among its
#: readers), P10, PN4, PN6 and the soil side's P18-P22, PN7 with CERES-Maize's parts (module docstring)
N_PORTS: dict[str, PortSpec] = {
    **_D,
    "P1": _P1,
    "P10": _P10,
    **{k: _SR[k] for k in ("P18", "P19", "P20", "P21", "P22")},
    "PN4": _N4,
    "PN6": _N6,
    "PN7": _SR["PN7"],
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

#: the nitrogen day with computed soil nitrogen in LAND.for / SOIL.for / SPAM.for order (module
#: docstring): :data:`N_DAY_TABLE` without the replay row N1, with the soil modules and STEMP
N_DAY_SOIL_TABLE: tuple[RefDayEntry, ...] = (
    *(_ROW[r] for r in ("D1", "D2", "D3a", "D3b", "D3")),
    _OM_RATE,
    _NI_RATE,
    _STEMP,
    *(_ROW[r] for r in ("D4", "D5a", "D5b", "D5", "D6")),
    _ROOTWU,
    *(_ROW[r] for r in ("D8", "D9a", "D9")),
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
#: they build the morning state, ``models.day_dssat486_n.n_initial_state``): the soil side's
#: (:func:`~.dssat_day_soil_n.soil_n_seasinit`, with its STEMP: the maize day has no STEMP of its own)
N_SOIL_SEASINIT: tuple[tuple[str, str, str], ...] = soil_n_seasinit(stemp=True)


#: the lags of the soil modules in the second form (``{slot}`` form): the soil side's
#: (:func:`~.dssat_day_soil_n.soil_n_lags`, with its STEMP)
N_SOIL_LAGS: tuple[RefLag, ...] = soil_n_lags(stemp=True)
#: the lags of the second form: those of :data:`N_DAY_LAGS` and :data:`N_SOIL_LAGS`
N_DAY_SOIL_LAGS: tuple[RefLag, ...] = (*N_DAY_LAGS, *N_SOIL_LAGS)


#: the ports of the second form: :data:`N_PORTS` with the soil modules' readers and producers (P6, P7,
#: PD1, PD2, PD4, PD7 by :func:`~.dssat_day_soil_n.soil_n_overlays`; P18, P19, P22, PN7), P16, PC3
#: and PN5 (the soil side's computed ports with CERES-Maize's parts)
N_SOIL_PORTS: dict[str, PortSpec] = {
    **N_PORTS,
    **soil_n_overlays(_D, stemp=True),
    **{k: _SC[k] for k in ("P16", "P18", "P19", "P22", "PN5", "PN7", "PC3")},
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


# ------------------------------------------------------------------ the third form: computed soil properties
#: the reference name of :data:`N_DAY_SOILDYN_TABLE`
N_DAY_SOILDYN_REF: str = "dssat-4.8.6.0+ceres_n_soildyn"

_SDF = "Soil/SoilUtilities/SOILDYN.for"
_SOM = "Soil/CERES_OrganicMatter/SoilOrg.for"
_SD_RATE = dataclasses.replace(
    _ROW["D3b"],
    row="D3bc",
    key="soil_dyn/som_rate@dssat-4.8.6.0:faithful",
    status="registered",
    note="the organic-matter block of SOILDYN RATE: the pending BD_SOM, DLAYR_SOM, DUL_SOM, LL_SOM from "
    "yesterday's SomLit (PS2) and the season's first-call values; the record is not written here "
    f"({_SDF}:1187)",
)
_SD_INTEGR = dataclasses.replace(
    _ROW["D9a"],
    row="D9ac",
    key="soil_dyn/integr@dssat-4.8.6.0:faithful",
    status="registered",
    note="SOILDYN INTEGR without tillage: OC from yesterday's SomLitC (PN5) on the routine's BD, DLAYR, then "
    f"BD, DLAYR, DUL, LL from the pending values, KG2PPM, DS, POROS and the protections ({_SDF}:1200-1411); "
    "writes PS1 once a day",
)
_SOM_MASS = RefDayEntry(
    "N12m",
    "integr",
    "soil_om.som_mass",
    "",
    ("PS2",),
    "adapter",
    "soil_om",
    f"{_SOM}:772 (SomLit after the day's SoilOrg INTEGR) -> Soil/SOIL.for:127 (the next day's SOILDYN RATE "
    f"reads it, {_SDF}:1075, 1105, 1133)",
    "publishes SomLit of soil_om (its own state after soil_om.integr) as the record PS2 (an unregistered "
    "adapter: SoilOrg passes SomLit to SOIL, which hands it to SOILDYN the next day)",
)
#: the rows of the maize day the third form replaces by the computed ``SOILDYN`` (``{maize row: row}``)
SOILDYN_ROWS: dict[str, RefDayEntry] = {"D3b": _SD_RATE, "D9a": _SD_INTEGR}

#: the nitrogen day with the soil properties computed (``SOILDYN``) and the soil nitrogen computed: the
#: rows of :data:`N_DAY_SOIL_TABLE` with D3b and D9a the two registered ``SOILDYN`` processes and the
#: publisher of PS2 after ``soil_om.integr``
N_DAY_SOILDYN_TABLE: tuple[RefDayEntry, ...] = tuple(
    r
    for e in N_DAY_SOIL_TABLE
    for r in ((SOILDYN_ROWS.get(e.row, e),) if e is not _OM_INTEGR else (e, _SOM_MASS))
)

_SP_EV = (
    "SOILPROP before the day's SOILDYN INTEGR (Soil/SOIL.for:126-130: SOILDYN first in every phase; "
    f"{_SDF}:1187 RATE puts back the record it read, :1399-1411 INTEGR writes it)"
)
#: the readers of PS1 in the third form that the maize day's table does not list, with their phase:
#: every RATE reader reads yesterday's record (a lag), every INTEGR reader after ``soil_dyn.integr``
#: today's. The crop's rows keep the static soil (:data:`N_CROP_STATIC_SOIL`).
SOILDYN_PS1_READERS: tuple[tuple[str, str, str], ...] = (
    ("soil_water.albedo", "dul", f"{_SDF}:1528-1530 ALBEDO_avg reads DUL(1) in SOILDYN RATE: {_SP_EV}"),
    ("soil_om.rate", "", f"{_SOM}:314-756 SoilOrg RATE reads SOILPROP (Soil/SOIL.for:155): {_SP_EV}"),
    ("solutes.rate", "", f"{_SNI} SoilNi RATE reads SOILPROP (Soil/SOIL.for:164): {_SP_EV}"),
    (
        "soil_heat.stemp",
        "",
        f"SPAM/STEMP.for:213-220 reads BD, DUL, LL, DLAYR (SPAM/SPAM.for:248-261): {_SP_EV}",
    ),
    (
        "spam.soil_evaporation",
        "",
        f"SPAM/SPAM.for:349-373 the soil evaporation reads DLAYR, DS, DUL, LL of SOILPROP: {_SP_EV}",
    ),
    (
        "water_supply.{slot}.rootwu",
        "",
        f"SPAM/SPAM.for:106-111, 281-283 ROOTWU reads DLAYR, LL, SAT: {_SP_EV}",
    ),
    ("spam.xtract", "", f"SPAM/SPAM.for:424-438 XTRACT reads DLAYR, LL: {_SP_EV}"),
)
_PS1c = dataclasses.replace(
    _D["PS1"],
    consumers=(
        *_D["PS1"].consumers,
        *(f"{r} ({f})" if f else r for r, f, _ in SOILDYN_PS1_READERS),
        "solutes.integr (kg2ppm)",
    ),
    lags=(*_D["PS1"].lags, *(AllowedLag(r, "", ev) for r, _, ev in SOILDYN_PS1_READERS)),
    default="the SEASINIT record of SOILDYN (soil_dyn.initial on the baseline: the soil file's static soil, "
    "KG2PPM and POROS formed)",
)
_PS2_EV = (
    f"SomLit after yesterday's SoilOrg INTEGR ({_SOM}:772; SOILDYN runs first in SOIL RATE, "
    f"Soil/SOIL.for:126-160, and reads it at {_SDF}:1075, 1105, 1133)"
)
_PS2 = PortSpec(
    id="PS2",
    path="iface.som_mass",
    record=SomMass,
    fields=(("somlit", _f("kg ha-1", "n_layer", grid="dssat_layers")),),
    producers=("soil_om.som_mass",),
    consumers=("soil_dyn.som_rate",),
    time="lag1",
    default="SomLit of the SoilOrg initialisation (the value SOILDYN's first RATE call saves as SomLit_init)",
    lags=(AllowedLag("soil_dyn.som_rate", "", _PS2_EV),),
)
_PN5_EV = (
    f"SomLitC after yesterday's SoilOrg INTEGR: SOILDYN INTEGR ({_SDF}:1202) runs before SoilOrg INTEGR "
    "(Soil/SOIL.for:127, 155)"
)
_PN5d = dataclasses.replace(
    N_SOIL_PORTS["PN5"],
    consumers=(*N_SOIL_PORTS["PN5"].consumers, "soil_dyn.integr (somlitc)"),
    lags=(*N_SOIL_PORTS["PN5"].lags, AllowedLag("soil_dyn.integr", "somlitc", _PN5_EV)),
)
#: the ports of the third form: :data:`N_SOIL_PORTS` with PS1's readers of the soil modules and of
#: SPAM, PS2 and PN5 read by ``soil_dyn.integr``
N_SOILDYN_PORTS: dict[str, PortSpec] = {**N_SOIL_PORTS, "PS1": _PS1c, "PS2": _PS2, "PN5": _PN5d}
#: the lags of the third form: those of :data:`N_DAY_SOIL_LAGS`, the RATE readers of PS1, the organic
#: matter of yesterday (PS2) and its carbon (PN5 ``somlitc``)
N_DAY_SOILDYN_LAGS: tuple[RefLag, ...] = (
    *N_DAY_SOIL_LAGS,
    *(RefLag(r, "iface.soil_prop", ev) for r, _, ev in SOILDYN_PS1_READERS),
    RefLag("soil_dyn.som_rate", "iface.som_mass", _PS2_EV),
    RefLag("soil_dyn.integr", "iface.som_n_flux.somlitc", _PN5_EV),
)
#: readers of the nitrogen ports in the third form that :data:`agrijax.iface.nitrogen.N_PORT_ROWS` does
#: not list
N_SOILDYN_EXTRA_CONSUMERS: dict[str, tuple[tuple[str, str], ...]] = {
    "PN5": (*N_SOIL_EXTRA_CONSUMERS["PN5"], ("soil_dyn.integr", f"somlitc: lag 1 ({_SDF}:1202)")),
}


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
    #: readers of the nitrogen ports that :data:`~agrijax.iface.nitrogen.N_PORT_ROWS` does not list
    extra: dict[str, tuple[tuple[str, str], ...]] = dataclasses.field(default_factory=dict)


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
        N_SOIL_EXTRA_CONSUMERS,
    ),
    "soildyn": _Form(
        N_DAY_SOILDYN_REF,
        N_DAY_SOILDYN_TABLE,
        N_DAY_SOILDYN_LAGS,
        N_SOILDYN_PORTS,
        N_SOIL_PHASED_WRITES,
        N_SOIL_SHARED_STATE,
        ("N_DAY_SOILDYN_TABLE", "N_DAY_SOILDYN_LAGS", "N_SOIL_PHASED_WRITES"),
        N_SOILDYN_EXTRA_CONSUMERS,
    ),
}


def form_key(soil_n: str, soilprop: str = "series") -> str:
    """The form of the nitrogen day for the soil nitrogen ``soil_n`` and the soil properties
    ``soilprop`` (:data:`SOILPROP_FORMS`): ``"replay"``, ``"computed"`` (both on the slot's series) or
    ``"soildyn"`` (computed soil nitrogen and ``SOILDYN``). ``SOILDYN`` with the replayed soil nitrogen
    is refused: its organic matter is the computed ``SoilOrg``'s."""
    if soil_n not in SOIL_N_FORMS:
        raise ValueError(f"soil_n={soil_n!r}: one of {SOIL_N_FORMS}")
    if soilprop not in SOILPROP_FORMS:
        raise ValueError(f"soilprop={soilprop!r}: one of {SOILPROP_FORMS}")
    if soilprop == "series":
        return soil_n
    if soil_n != "computed":
        raise ValueError(
            "soilprop='computed' needs soil_n='computed' (SOILDYN reads the computed SoilOrg's SomLit)"
        )
    return "soildyn"


def _form(soil_n: str, soilprop: str = "series") -> _Form:
    return _FORMS[form_key(soil_n, soilprop)]


# ------------------------------------------------------------------------ functions over the tables
def n_day_entries(
    slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series"
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``((phase, entry names), ...)`` of the table of the form ``soil_n`` (:data:`N_DAY_TABLE` for
    ``replay``, :data:`N_DAY_SOIL_TABLE` for ``computed``; with ``soilprop="computed"``
    :data:`N_DAY_SOILDYN_TABLE`) for crop slot ``slot``, in order."""
    table = _form(soil_n, soilprop).table
    return tuple(
        (ph, tuple(e.name(slot) for e in table if e.phase == ph))
        for ph in DSSAT_DAY_PHASES
        if any(e.phase == ph for e in table)
    )


def n_allowed_lags(
    slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series"
) -> tuple[Lag, ...]:
    """The :class:`~agrijax.core.day.Lag` table of the form ``soil_n`` for crop slot ``slot``: the lags
    between modules of :data:`N_DAY_LAGS` (with ``computed``: :data:`N_DAY_SOIL_LAGS`); a lag of
    :data:`N_CARRIED_LAGS` is the module's carried state, which the day's order check reads as such
    (:meth:`agrijax.core.day.Day.carried_reads`)."""
    return tuple(
        Lag(lag.reader.format(slot=slot), lag.path.format(slot=slot), evidence=lag.evidence)
        for lag in _form(soil_n, soilprop).lags
        if lag not in N_CARRIED_LAGS
    )


def _n_specs(form: _Form) -> tuple[PortSpec, ...]:
    """The port table of a form: its ports over :data:`~.ports.PORTS` by id."""
    return tuple({**PORTS, **form.ports}.values())


def _n_rows(form: _Form) -> set[str]:
    return {e.entry for e in form.table}


def n_port_spec(port_id: str, *, soil_n: str = "computed", soilprop: str = "series") -> PortSpec:
    """The port ``port_id`` as the form ``soil_n`` of the nitrogen day uses it: :data:`N_PORTS` (with
    ``computed``: :data:`N_SOIL_PORTS`), else :data:`~.ports.PORTS`."""
    ports = _form(soil_n, soilprop).ports
    if port_id in ports:
        return ports[port_id]
    return PORTS[port_id]


def n_port_owners(
    slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series"
) -> tuple[tuple[str, str], ...]:
    """The port owners of the form ``soil_n`` (as :func:`agrijax.iface.contract.dssat_port_owners`):
    every state port of its table over :data:`~.ports.PORTS`, a field owned by the module of its
    writers that are rows of the form's table (else of all its writers)."""
    form = _form(soil_n, soilprop)
    return _owners(_n_specs(form), slot, _n_rows(form))


def n_phased_writes(
    slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series"
) -> tuple[PhasedWrite, ...]:
    """The declarations of :data:`N_PHASED_WRITES` (with ``computed``: :data:`N_SOIL_PHASED_WRITES`)
    for crop slot ``slot``."""
    return tuple(
        PhasedWrite(w.entry.format(slot=slot), w.path.format(slot=slot), w.when, w.meaning)
        for w in _form(soil_n, soilprop).phased
    )


def n_aj013_problems(*, soil_n: str = "computed", soilprop: str = "series") -> list[str]:
    """AJ013 on the form ``soil_n`` of the nitrogen day (as
    :func:`agrijax.iface.contract.dssat_aj013_problems` on the maize day): one writer module per field
    of its port table (writers that are rows of the day), one producer and declared extra writes
    ordered in the day, and the declarations themselves."""
    form = _form(soil_n, soilprop)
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
    sd = form.table is N_DAY_SOILDYN_TABLE
    for r in REUSED_ROWS:
        want = SOILDYN_ROWS.get(r, _ROW[r]) if sd else _ROW[r]
        if not any(e is want for e in form.table):
            out.append(f"{r}: a reused row of the maize day is missing or changed")
    crop = [e.row for e in form.table if e.row in N_CROP_ROWS]
    if crop != list(N_CROP_ROWS):
        out.append(f"the crop rows are in the order {crop}, not {list(N_CROP_ROWS)}")
    if form.table is N_DAY_SOIL_TABLE or sd:
        if any(e.status == "replay" for e in form.table):
            out.append(f"{tname}: a replay row in the form with computed soil nitrogen")
        first = {e.row: e for e in N_DAY_TABLE}
        for e in form.table:
            if e.row in first and e is not first[e.row]:
                out.append(f"{e.row}: a row of N_DAY_TABLE is changed in {tname}")
    if sd:
        second = [e for e in N_DAY_SOIL_TABLE]
        mapped = [SOILDYN_ROWS.get(e.row, e) for e in second]
        if [e for e in form.table if e is not _SOM_MASS] != mapped:
            out.append(f"{tname}: not N_DAY_SOIL_TABLE with the two SOILDYN rows and the PS2 publisher")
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
            want = [c for c, _ in (*r.consumers, *form.extra.get(r.id, ()))]
        got = [c.split(" ", 1)[0] for c in spec.consumers]
        if sorted(got) != sorted(want) or len(set(got)) != len(got):
            out.append(f"{r.id}: consumers {got}, N_PORT_ROWS (this form of the day) {want}")
    return out


def n_day_problems(slot: str = N_SLOT, *, soil_n: str = "computed", soilprop: str = "series") -> list[str]:
    """Consistency of the form ``soil_n`` of the nitrogen day (``replay``: :data:`N_DAY_TABLE`,
    :data:`N_DAY_LAGS`, :data:`N_PORTS`; ``computed``: :data:`N_DAY_SOIL_TABLE`,
    :data:`N_DAY_SOIL_LAGS`, :data:`N_SOIL_PORTS`), as :func:`agrijax.iface.contract.dssat_day_problems`
    checks the maize day (rows, lags, every port's producers and consumers entries of the day, every
    producer listing the port among its row's outputs, the records matching their field specs, AJ013),
    plus: the reused rows are the maize day's, the crop rows in the crop module's order, the lags of the
    day those its ports allow (or carried in one module), AJ015 on the nitrogen ports, the nitrogen
    ports as :data:`~agrijax.iface.nitrogen.N_PORT_ROWS` names them, and the ports of
    :data:`~.ports.PORTS` that the day reuses on their path and with their record."""
    form = _form(soil_n, soilprop)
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
    out.extend(n_aj013_problems(soil_n=soil_n, soilprop=soilprop))
    return out


# the contract tables of the two forms of the nitrogen day, for Day(contract_slot=...)
register_contract(
    N_DAY_REF, lambda slot: (n_port_owners(slot, soil_n="replay"), n_phased_writes(slot, soil_n="replay"))
)
register_contract(
    N_DAY_SOIL_REF,
    lambda slot: (n_port_owners(slot, soil_n="computed"), n_phased_writes(slot, soil_n="computed")),
)
register_contract(
    N_DAY_SOILDYN_REF,
    lambda slot: (
        n_port_owners(slot, soil_n="computed", soilprop="computed"),
        n_phased_writes(slot, soil_n="computed", soilprop="computed"),
    ),
)

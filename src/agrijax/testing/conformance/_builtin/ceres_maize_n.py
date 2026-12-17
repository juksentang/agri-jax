"""Conformance cases of CERES-Maize plant nitrogen (``crop/ceres_maize.n_*``, the root variant
``port_soil_n``) and of the computed P10 producer ``crop/ceres_maize.nfacto``.

The inputs are a mid-season state of the crop module of the nitrogen day
(:mod:`agrijax.processes.crop.ceres_maize.n_model`), bound with its ports and driven by the synthetic
weather and soil water of the CERES-Maize cases (:mod:`.crop`) and by a replay of soil mineral
nitrogen (:mod:`agrijax.processes.solutes.replay`) with layer concentrations drawn from the seed,
whose amounts (P19) reach the crop's ``soil_n_in`` (P20) through the identity of equal grids
(:func:`p20_identity`, unregistered: the nitrogen day's own remap is not part of this module). From
the end of day ``d`` the day's entries are replayed up to the entry under test, which then runs for
three days. Variants pick ``d`` (:data:`.crop.DAY`): ``vegetative`` and ``grain_fill`` (stage 5:
the grain nitrogen block runs). The ``n_conc`` case is the case of the :class:`CeresMaizeNState`
binding: the crop state with the nitrogen leaf and the six nitrogen ports.

:func:`n_assembly` and :func:`n_season` are used by the unit tests of the nitrogen entries too.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from agrijax.core import Day, Phase, bind, compose, run
from agrijax.core.model import Model
from agrijax.core.ports import Binding
from agrijax.core.process import Process, process
from agrijax.core.state import get_path, set_path
from agrijax.iface.crop import CropSoilNIn
from agrijax.iface.soil import SoilMineralN
from agrijax.processes.crop.ceres_maize import ceres_snow_replay, ceres_water_replay
from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.n_model import CROP_PORTS, NFACTO_PORTS, n_crop_entries, n_crop_state
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams
from agrijax.processes.crop.ceres_maize.nfacto import (
    CeresNfactoParams,
    CeresNfactoState,
    ceres_maize_nfacto,
)
from agrijax.processes.crop.ceres_maize.nfacto_coefficients import DSSAT_NFACTO_COEFFICIENTS
from agrijax.processes.solutes.replay import SoilNReplayForcing, SoilNReplayState, soil_n_replay

from ..case import CALIBRATABLE, ConformanceCase, GradSpec
from . import crop as cb

SLOT = "maize"
N_DAYS = cb.N_DAYS
#: bulk density used to form KG2PPM = 10 / (BD DLAYR) of the synthetic soil [g cm-3]
BULK_DENSITY = 1.4
#: ranges of the replayed layer concentrations NO3, NH4 [ppm]
CONC_RANGES = {"no3": (0.5, 12.0), "nh4": (0.6, 4.0)}
SOIL_N_PORTS = {"soil_n_out": "iface.soil_n", "soil_n_conc_out": "iface.soil_n_conc"}
#: the crop-side entries of the nitrogen day, in order, after the water and snow replays
CROP_N_STEPS = (
    "crops.{slot}.phenology",
    "crops.{slot}.stress",
    "crops.{slot}.n_conc",
    "n_supply.{slot}.ceres_maize_nfacto",
    "crops.{slot}.growth",
    "crops.{slot}.n_tissue",
    "crops.{slot}.n_uptake",
    "crops.{slot}.n_floor",
    "crops.{slot}.roots",
    "crops.{slot}.publish",
)


def soil_n_forcing(rng: np.random.Generator, dtype: Any, n: int, scale: float = 1.0) -> SoilNReplayForcing:
    """A replayed soil mineral nitrogen series on the CERES case's layers: smooth daily
    concentrations from the generator (times ``scale``), amounts ``SNO3 = NO3 / KG2PPM``."""
    dlayr = np.asarray(cb.DLAYR)
    kg2ppm = np.tile(10.0 / (BULK_DENSITY * dlayr), (n, 1))
    days = np.arange(n)[:, None]
    lo, hi = CONC_RANGES["no3"]
    no3 = lo + (hi - lo) * (0.5 + 0.5 * np.sin(days / 23.0 + rng.uniform(0, 6, dlayr.size)))
    lo, hi = CONC_RANGES["nh4"]
    nh4 = lo + (hi - lo) * rng.uniform(0.0, 1.0, (1, dlayr.size)) * np.ones((n, 1))
    no3, nh4 = no3 * scale, nh4 * scale

    def a(x: Any) -> Any:
        return jnp.asarray(x, dtype)

    return SoilNReplayForcing(
        sno3=a(no3 / kg2ppm), snh4=a(nh4 / kg2ppm), no3_ppm=a(no3), nh4_ppm=a(nh4), kg2ppm=a(kg2ppm)
    )


def p20_identity(slot: str = SLOT) -> Process:
    """P20 = P19 (``iface.crop_soil_n.<slot>`` from ``iface.soil_n``): the soil nodes are the crop's
    DSSAT layers, so the mass-conserving map onto the crop layers is a copy. Unregistered."""

    def _copy(state: Any, params: Any, forcing_t: Any) -> Any:
        """Copy the soil mineral nitrogen of the nodes onto the crop layers.

        Source: framework entry (no reference equation).
        """
        sn = get_path(state, "iface.soil_n")
        return set_path(state, f"iface.crop_soil_n.{slot}", CropSoilNIn(no3=sn.no3, nh4=sn.nh4))

    return process(
        _copy,
        reads=("iface.soil_n",),
        writes=(f"iface.crop_soil_n.{slot}",),
        name=f"crops.{slot}.soil_n_identity",
        register=False,
        source="identity of equal grids (P19 -> P20)",
    )


def n_entries(slot: str = SLOT) -> dict[str, Any]:
    """``{entry name: bound process}`` of the crop module with its water, snow and soil nitrogen replays."""
    ports = {k: v.format(slot=slot) for k, v in CROP_PORTS.items()}
    out: dict[str, Any] = {
        "solutes.forcing_replay": bind(
            soil_n_replay, own="solutes", ports=SOIL_N_PORTS, forcing="soil_n", name="solutes.forcing_replay"
        ),
        f"crops.{slot}.soil_n_identity": p20_identity(slot),
        f"crops.{slot}.water_replay": bind(
            ceres_water_replay,
            own=f"crops.{slot}",
            ports=ports,
            params="crop",
            forcing="crop",
            name=f"crops.{slot}.water_replay",
        ),
        f"crops.{slot}.snow_replay": bind(
            ceres_snow_replay,
            own=f"crops.{slot}",
            ports=ports,
            params="crop",
            forcing="crop",
            name=f"crops.{slot}.snow_replay",
        ),
    }
    for name, proc in n_crop_entries(
        ceres_maize_nfacto, slot, params="crop", forcing="crop", nfacto_params="nfacto"
    ):
        out[name] = proc
    return out


def n_day(slot: str = SLOT) -> Day:
    """The day of the crop module on its own: soil nitrogen replay, water and snow replays, crop."""
    return Day(
        ref="none",
        phases=(
            Phase("soil", ("solutes.forcing_replay", f"crops.{slot}.soil_n_identity")),
            Phase("management", (f"crops.{slot}.water_replay", f"crops.{slot}.snow_replay")),
            Phase("plant", tuple(e.format(slot=slot) for e in CROP_N_STEPS)),
        ),
    )


def n_assembly(slot: str = SLOT) -> Model:
    """The compiled day; its outputs are the whole global state of each day."""
    return n_day(slot).compile(n_entries(slot), outputs=lambda s, p, f: s)


def n_global0(p: CeresMaizeNParams, slot: str = SLOT, n_crop: int = 1) -> dict[str, Any]:
    """The initial global state of :func:`n_assembly`."""
    dt = p.soil.dlayr.dtype
    n_layer = int(p.soil.dlayr.shape[-1])
    g = n_crop_state(p, slot, n_crop, dt)
    g[f"n_supply.{slot}"] = CeresNfactoState()
    g["solutes"] = SoilNReplayState()
    g["iface.soil_n"] = SoilMineralN.zeros(n_layer, dt)
    return compose(g)


def n_params(dtype: Any, yrplt: int) -> dict[str, Any]:
    """The global parameters: the CERES case's crop with array nitrogen coefficients, the producer's."""
    base = cb.params(dtype, yrplt)
    crop = CeresMaizeNParams.of(base, DSSAT_N_COEFFICIENTS.as_arrays(dtype))
    return {
        "crop": crop,
        "nfacto": CeresNfactoParams(coefficients=DSSAT_NFACTO_COEFFICIENTS.as_arrays(dtype)),
    }


_MODEL = n_assembly()
_RUN = jax.jit(lambda p, f, g: run(_MODEL, p, f, g))


@functools.lru_cache(maxsize=16)
def n_season(seed: int, dtype_name: str, scale: float = 1.0) -> tuple[Any, Any, Any]:
    """``(trajectory of the global state, forcing, params)`` of a synthetic nitrogen season; ``scale``
    multiplies the replayed soil nitrogen concentrations (a small one gives a nitrogen-stressed crop)."""
    dtype = jnp.dtype(dtype_name)
    f_crop = cb.weather(seed, dtype)
    n = int(f_crop.tmax.shape[0])
    forcing = {"crop": f_crop, "soil_n": soil_n_forcing(np.random.default_rng(seed + 1), dtype, n, scale)}
    p = n_params(dtype, int(np.asarray(f_crop.yrdoy)[2]))
    return _RUN(p, forcing, n_global0(p["crop"])), forcing, p


_PROCS = n_entries()
_ORDER = (
    "solutes.forcing_replay",
    f"crops.{SLOT}.soil_n_identity",
    "crops.maize.water_replay",
    "crops.maize.snow_replay",
    *(e.format(slot=SLOT) for e in CROP_N_STEPS),
)


@functools.lru_cache(maxsize=64)
def state_before(seed: int, dtype_name: str, d: int, before: str) -> tuple[Any, Any, Any]:
    """The global state of day ``d + 1`` just before entry ``before`` (from the end of day ``d`` of the
    season of ``seed``), the params and the forcing of days ``d + 1 .. d + N_DAYS``."""
    traj, f, p = n_season(seed, dtype_name)
    g = jax.tree_util.tree_map(lambda x: x[d], traj)
    ft = jax.tree_util.tree_map(lambda x: x[d + 1], f)
    for name in _ORDER:
        if name == before:
            break
        g = _PROCS[name](g, p, ft)
    days = jax.tree_util.tree_map(lambda x: x[d + 1 : d + 1 + N_DAYS], f)
    return g, p, days


def crop_view(g: Any) -> Any:
    """The crop's module state with its ports filled, from a global state."""
    return _view(g, f"crops.{SLOT}", {k: v.format(slot=SLOT) for k, v in CROP_PORTS.items()})


def _view(g: Any, own: str, ports: dict[str, str]) -> Any:
    """The module state at ``own`` with each bound port's record filled (the unbound form)."""
    return Binding(own, tuple(ports.items())).gather(g)


def crop_maker(entry: str) -> Any:
    """``make`` of the case of the crop entry ``entry`` (``crops.maize.<name>``)."""

    def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
        seed = int(rng.integers(0, 2**31 - 1))
        g, p, days = state_before(seed, jnp.dtype(dtype).name, cb.DAY[variant], entry)
        ports = {k: v.format(slot=SLOT) for k, v in CROP_PORTS.items()}
        return _view(g, f"crops.{SLOT}", ports), p["crop"], days["crop"]

    return make


def nfacto_maker() -> Any:
    def make(rng: np.random.Generator, dtype: Any, variant: str) -> tuple[Any, Any, Any]:
        seed = int(rng.integers(0, 2**31 - 1))
        g, p, days = state_before(
            seed, jnp.dtype(dtype).name, cb.DAY[variant], f"n_supply.{SLOT}.ceres_maize_nfacto"
        )
        ports = {k: v.format(slot=SLOT) for k, v in NFACTO_PORTS.items()}
        return _view(g, f"n_supply.{SLOT}", ports), p["nfacto"], days["crop"]

    return make


_NO_BALANCE = (
    "the plant nitrogen balance (uptake = change of tissue nitrogen + senesced root nitrogen) is "
    "checked day by day in tests/unit/test_ceres_maize_n_uptake.py and test_ceres_maize_n_tissue.py; "
    "a single entry moves nitrogen between pools of other entries' records"
)
_NO_CONTRACT = (
    "the nitrogen records PN4, PN6, PN7 are ports of the nitrogen day's own contract table, which "
    "is assembled with that day; the planned slot contract of the crop names only PORTS"
)
#: the units check needs every bound port in PORTS; PN4, PN6, PN7 are the nitrogen day's own ports
UNITS_EXEMPT = {
    "units": (
        "the nitrogen records PN4 (iface.crop_tissue_n), PN6 (iface.crop_nfac) and PN7 "
        "(iface.soil_n_conc) are ports of the nitrogen day's contract table, not of PORTS; "
        "tests/unit/test_ceres_maize_n_units.py runs the check and requires those three to be its "
        "only problems"
    )
}
_VARIANTS = ("vegetative", "grain_fill")
_GRAD = GradSpec(wrt=(CALIBRATABLE,))
_CROP_ENTRIES = {
    "n_conc": "crop/ceres_maize.n_conc@dssat-4.8.6.0:faithful",
    "n_tissue": "crop/ceres_maize.n_tissue@dssat-4.8.6.0:faithful",
    "n_uptake": "crop/ceres_maize.n_uptake@dssat-4.8.6.0:faithful",
    "n_floor": "crop/ceres_maize.n_floor@dssat-4.8.6.0:faithful",
    "roots": "crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n",
}


def cases() -> list[ConformanceCase]:
    out = [
        ConformanceCase(
            key=key,
            make=crop_maker(f"crops.{SLOT}.{name}"),
            variants=_VARIANTS,
            n_days=N_DAYS,
            ports=CROP_PORTS,
            slot_contract=None,
            no_slot_contract=_NO_CONTRACT,
            no_balance=_NO_BALANCE,
            grad=_GRAD,
            coefficient_sets=("coefficients", "n_coefficients"),
            transforms_exact=False,
            exempt_checks=UNITS_EXEMPT,
        )
        for name, key in _CROP_ENTRIES.items()
    ]
    out.append(
        ConformanceCase(
            key="crop/ceres_maize.nfacto@dssat-4.8.6.0:faithful",
            make=nfacto_maker(),
            own="n_supply.{slot}",  # the P10 producer fills the n_supply slot of the state
            variants=_VARIANTS,
            n_days=N_DAYS,
            ports=NFACTO_PORTS,
            slot_contract=None,
            no_slot_contract=_NO_CONTRACT,
            no_balance="the nitrogen factors are ratios of the tissue concentrations: no conserved quantity",
            grad=_GRAD,
            coefficient_sets=("coefficients",),
            forcing_fields=(),
            exempt_checks=UNITS_EXEMPT,
        )
    )
    return out


__all__ = [
    "CROP_N_STEPS",
    "cases",
    "crop_view",
    "n_assembly",
    "n_day",
    "n_entries",
    "n_global0",
    "n_params",
    "n_season",
    "p20_identity",
    "soil_n_forcing",
    "state_before",
]

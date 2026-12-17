"""The replay of the soil-dynamics slot: PS1 written once a day from the reference run's ``SOILPROP``.

``SOILDYN`` writes ``SOILPROP`` once a day, at INTEGR (``S/SoilUtilities/SOILDYN.for:1399-1411``;
RATE puts back the record it read, :1187), and is called first in every phase of ``SOIL``
(``S/SOIL.for:126-130``). In a replayed day the entry ``soil_dyn.integr`` (the first row of the
INTEGR phase, before ``WATBAL`` INTEGR) is :func:`soil_dyn_replay_entry`: it writes PS1
(``iface.soil_prop``) and the slot's own ``bd``, ``dlayr``, ``sat`` from the slot's daily series
:class:`SoilPropSeries` (forcing ``soil_dyn``), one row per day at the INTEGR-exit phase. A field the
series does not hold is formed as the reference forms it from the replayed ones: ``KG2PPM``
(:1368) and ``POROS`` (:1379-1380) by the kernels :func:`~.kernels.kg2ppm_of` and
:func:`~.kernels.porosity`. A RATE-phase reader of PS1 therefore sees the record of the day before
and an INTEGR-phase reader that of the day.

Two forms (the forcing decides, as a property of its tree): a day whose forcing carries the series
(every run a builder makes, the replayed and the static alike, the static one tiled) writes the row
of the day; a day whose forcing has no series (a day put together by hand: fixtures, the conformance
cases, the public swap example) hands the record of its morning state on unchanged, as the reference
rewrites an unchanged ``SOILPROP`` every day. The entry declares the same writes and no reads in
both forms, so a day's lag analysis does not depend on the form. :func:`soil_record` forms a record
from the replayed fields (the initial record of a run, the row of a day) and :func:`replay_state`
the slot's morning state around such a record.

These are plain functions, not registered processes: the registered producers of PS1 are
``soil_dyn/som_rate`` and ``soil_dyn/integr`` of :mod:`.process`, which a computed day binds instead.

Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:974-1014, 1187, 1368, 1379-1380, 1399-1411;
Soil/SOIL.for:126-130 (BSD-3, Copyright 1998-2026 DSSAT Foundation, University of Florida,
International Fertilizer Development Center).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.process import Deviation, Process, process
from agrijax.core.state import Forcing, field, set_path
from agrijax.iface.soil_prop import SoilProperties

from .coefficients import SOILDYN_COEFFICIENTS, SoilDynCoefficients
from .kernels import kg2ppm_of, porosity
from .state import SoilDynParams, SoilDynState, initial

__all__ = [
    "POROS_DEVIATION",
    "REPLAY_FORCING",
    "REPLAY_WRITES",
    "SoilPropSeries",
    "record_at",
    "replay_state",
    "soil_dyn_replay",
    "soil_dyn_replay_entry",
    "soil_record",
]

_TL = ("T", "n_layer")
_GRID = "dssat_layers"

#: the key of the slot's daily series in a day's forcing tree
REPLAY_FORCING = "soil_dyn"
#: what the replay entry writes (global paths): PS1 and the slot's own ``BD``, ``DLAYR``, ``SAT``
REPLAY_WRITES: tuple[str, ...] = ("iface.soil_prop", "soil_dyn.bd", "soil_dyn.dlayr", "soil_dyn.sat")
#: the one known difference of the replayed record: ``POROS`` is formed from the replayed ``SAT``, the
#: reference's ``SAT`` after the protection, while the reference forms it before (no table holds the
#: earlier ``SAT`` or ``POROS``; the computed slot, :func:`~.kernels.soil_update`, forms it
#: from the ``SAT`` before the protection as the reference does)
POROS_DEVIATION = Deviation(
    what=(
        "POROS of the replayed record: where 1 - BD / 2.65 < DUL it is the replayed SAT, the reference's SAT "
        "at the INTEGR exit, after the protection SAT = DUL + 0.01 where DUL > SAT (SOILDYN.for:1383-1389); "
        "the reference takes the SAT before that protection (POROS at :1379-1380 precedes it). They differ "
        "only on a layer and day where both hold: 1 - BD / 2.65 < DUL, and the protection raises SAT that "
        "day; then the replayed POROS is DUL + 0.01, the reference's the earlier SAT. Without tillage the "
        "raised SAT persists, so this is the day DUL first exceeds SAT; after a tillage SAT is re-formed "
        "from its initial value on rain days (:1324, :1336, :1350), but the native readers refuse tillage."
    ),
    why=(
        "the replay's tables (WATBAL's SOILPROP at RATE, INTEGR and SEASINIT) hold the SAT of the record, "
        "not the SAT before the protection, and no table holds POROS"
    ),
    evidence=(
        "DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1379-1380 (POROS), 1383-1389 (the protection), "
        "1399-1411 (the record); no reader of the replayed day reads POROS; "
        "tests/integration/test_soil_prop_record_dssat.py compares POROS with the reference's record where "
        "it is constant over the season"
    ),
)


def _layers(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=_TL, grid=_GRID)


def _scalar(unit: str, description: str, fortran_name: str) -> Any:
    return field(unit=unit, description=description, fortran_name=fortran_name, dims=("T",))


class SoilPropSeries(Forcing):
    """The slot's daily series: ``SOILPROP`` at the INTEGR exit of each day (time axis first), the
    replayed fields of PS1. ``kg2ppm`` is ``None`` where no table holds it (then formed from ``bd``
    and ``dlayr``); ``POROS`` is always formed."""

    dlayr: Array = _layers("cm", "layer thickness", "DLAYR")
    ds: Array = _layers("cm", "depth of the layer bottom", "DS")
    ll: Array = _layers("cm3 cm-3", "lower limit of plant-extractable water", "LL")
    dul: Array = _layers("cm3 cm-3", "drained upper limit", "DUL")
    sat: Array = _layers("cm3 cm-3", "saturated water content", "SAT")
    swcn: Array = _layers("cm h-1", "saturated hydraulic conductivity (<= 0: not given)", "SWCN")
    bd: Array = _layers("g cm-3", "bulk density", "BD")
    oc: Array = _layers("%", "organic carbon", "OC")
    cn: Array = _scalar("-", "runoff curve number", "CN")
    swcon: Array = _scalar("d-1", "whole-profile drainage coefficient", "SWCON")
    kg2ppm: Array | None = field(
        unit="mg kg-1 ha kg-1",
        description="conversion of an amount to a concentration (None: formed from BD and DLAYR)",
        fortran_name="KG2PPM",
        dims=_TL,
        grid=_GRID,
        default=None,
    )


def soil_record(
    *,
    dlayr: ArrayLike,
    ds: ArrayLike,
    ll: ArrayLike,
    dul: ArrayLike,
    sat: ArrayLike,
    swcn: ArrayLike,
    bd: ArrayLike,
    oc: ArrayLike,
    cn: ArrayLike,
    swcon: ArrayLike,
    kg2ppm: ArrayLike | None = None,
    c: SoilDynCoefficients = SOILDYN_COEFFICIENTS,
) -> SoilProperties:
    """The record PS1 from the replayed fields of one day (or from the baseline): the fields as
    given, ``KG2PPM = 10 / (BD DLAYR)`` where ``kg2ppm`` is ``None`` (:1368), ``POROS = 1 - BD /
    2.65``, ``SAT`` where that is below ``DUL`` (:1379-1380); padded layers (``dlayr = 0``) give 0
    in both. ``sat`` is the record's (after the reference's protection, :1383-1389), so ``POROS``
    differs from the reference's on the days that protection raises ``SAT``: :data:`POROS_DEVIATION`.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:995-1000, 1368, 1379-1380 (BSD-3).
    """
    dl = jnp.asarray(dlayr)
    b = jnp.asarray(bd)
    dt = jnp.result_type(dl, b)
    k = kg2ppm_of(b, dl, c) if kg2ppm is None else jnp.asarray(kg2ppm)
    return SoilProperties(
        dlayr=dl,
        ds=jnp.asarray(ds),
        ll=jnp.asarray(ll),
        dul=jnp.asarray(dul),
        sat=jnp.asarray(sat),
        swcn=jnp.asarray(swcn),
        bd=b,
        kg2ppm=jnp.asarray(k, dt),
        oc=jnp.asarray(oc),
        poros=jnp.asarray(porosity(b, dul, sat, dl > 0.0, c), dt),
        cn=jnp.asarray(cn),
        swcon=jnp.asarray(swcon),
    )


def _row(series: SoilPropSeries, c: SoilDynCoefficients) -> SoilProperties:
    """The record of one day's row of the series (the day's slice of every leaf).

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1399-1411 (the INTEGR exit), BSD-3.
    """
    return soil_record(
        dlayr=series.dlayr,
        ds=series.ds,
        ll=series.ll,
        dul=series.dul,
        sat=series.sat,
        swcn=series.swcn,
        bd=series.bd,
        oc=series.oc,
        cn=series.cn,
        swcon=series.swcon,
        kg2ppm=series.kg2ppm,
        c=c,
    )


def record_at(
    series: SoilPropSeries, t: int, c: SoilDynCoefficients = SOILDYN_COEFFICIENTS
) -> SoilProperties:
    """The record of day ``t`` of a whole series (host-side: the initial record of a builder-made
    run, tests)."""
    return _row(jax.tree.map(lambda x: x[t], series), c)


def replay_state(record: SoilProperties) -> SoilDynState:
    """The slot's morning state around the initial record ``record`` (the first row a replayed run
    starts with, or the baseline of a static one): the state of :func:`~.state.initial` on that
    baseline with no organic matter, whose record and own ``BD``, ``DLAYR``, ``SAT`` are ``record``
    itself, bit for bit.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:974-1014 (SEASINIT, BSD-3).
    """
    zero = jnp.zeros_like(jnp.asarray(record.bd))
    params = SoilDynParams(
        dlayr_init=record.dlayr,
        ds_init=record.ds,
        ll_init=record.ll,
        dul_init=record.dul,
        sat_init=record.sat,
        swcn_init=record.swcn,
        bd_init=record.bd,
        oc_init=record.oc,
        cn_init=record.cn,
        swcon=record.swcon,
        coarse=zero,
    )
    s = initial(params, zero)
    return s.replace(soil_prop=record, bd=record.bd, dlayr=record.dlayr, sat=record.sat)


def soil_dyn_replay(state: Any, params: Any, forcing_t: Any) -> Any:
    """``SOILDYN`` INTEGR of a replayed day on the global state: PS1 and the slot's own ``BD``,
    ``DLAYR``, ``SAT`` from the day's row of the series ``forcing_t["soil_dyn"]``; unchanged where
    the forcing holds no series (a day without one hands its record on). The coefficients of the
    two formed fields are ``params["soil_dyn"]``'s when the day's params hold a
    :class:`~.state.SoilDynParams` there, else the DSSAT-CSM v4.8.6.0 values.

    Source: DSSAT-CSM v4.8.6.0 Soil/SoilUtilities/SOILDYN.for:1368, 1379-1380, 1399-1411 (BSD-3).
    """
    series = forcing_t.get(REPLAY_FORCING) if isinstance(forcing_t, Mapping) else None
    if series is None:  # the forcing tree's structure (static): the record form hands the record on
        return state
    sp = params.get(REPLAY_FORCING) if isinstance(params, Mapping) else None
    c = sp.coef() if isinstance(sp, SoilDynParams) else SOILDYN_COEFFICIENTS
    rec = _row(series, c)
    state = set_path(state, "iface.soil_prop", rec)
    for name in ("bd", "dlayr", "sat"):  # static loop over the slot's three own fields
        state = set_path(state, f"soil_dyn.{name}", getattr(rec, name))
    return state


def soil_dyn_replay_entry(name: str = "soil_dyn.integr") -> Process:
    """The entry ``soil_dyn.integr`` of a replayed (or constant) day: :func:`soil_dyn_replay`,
    declaring the writes :data:`REPLAY_WRITES` and no reads in both forms (it reads the forcing
    only)."""
    return process(
        soil_dyn_replay,
        reads=(),
        writes=REPLAY_WRITES,
        name=name,
        register=False,
        source="SOILDYN INTEGR of a replayed or constant day: SOILPROP from the slot's daily series "
        "(a reference run's tables or the static soil; DSSAT-CSM v4.8.6.0 "
        "Soil/SoilUtilities/SOILDYN.for:1399-1411)",
    )

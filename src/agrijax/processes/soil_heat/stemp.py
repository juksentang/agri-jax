"""DSSAT-CSM v4.8.6.0 soil temperature ``STEMP`` / ``SOILT`` on the DSSAT soil layers.

``SPAM`` calls ``STEMP`` first in its RATE step (``SPAM/SPAM.for:252-265``, ``MEEVP /= Z``, the
default ``METMP``), so the crop's phenology reads **today's** layer temperatures, computed from
today's weather and the start-of-day soil water. Per day (``SPAM/STEMP.for:212-240``, ``SOILT``
``:302-363``):

* profile sums ``TBD = sum BD DLAYR``, ``TLL``, ``TSW`` (reset each day) and ``TDL`` (**not** reset in
  RATE: the ``SAVE``d sum of the season initialisation grows by ``sum DUL DLAYR`` every day);
* ``ABD = TBD / DS(NLAYR)``, ``FX = ABD / (ABD + 686 exp(-5.63 ABD))``, the maximum damping depth
  ``DP = 1000 + 2500 FX`` [mm], ``WW = 0.356 - 0.144 ABD``, ``B = ln(500 / DP)``;
* the extractable water ``PESW = max(0, TSW - TLL)`` with water simulated, else ``max(0, TDL -
  TLL)`` (``:229-234``: water off reads the ``DUL`` profile, here with the reference's growing
  ``TDL``);
* ``SOILT``: the 5-day buffer ``TMA`` of surface temperatures rolls (``ATOT`` its sum), the new
  ``TMA(1)`` is ``TAVG`` (``METMP = D``, the 4.8.6 default, ``InputModule/IPSIM.for:701``) or
  ``(1 - MSALB) (TAVG + (TMAX - TAVG) sqrt(0.03 SRAD)) + MSALB TMA(1)`` (``METMP = R``), kept to 4
  decimals; ``WC = max(0.01, PESW) / (WW CUMDPT) 10``, the damping depth ``DD = DP exp(B ((1 - WC) /
  (1 + WC))^2)``; with ``ALX = (DOY - HDAY) 0.0174``, ``TA = TAV + TAMP cos(ALX) / 2`` and ``DT = ATOT /
  5 - TA``, each layer at its midpoint depth ``ZD = -DSMID / DD``: ``ST = TAV + (TAMP / 2 cos(ALX + ZD)
  + DT) exp(ZD)`` (3 decimals), and ``SRFTEMP = TAV + TAMP / 2 cos(ALX) + DT``.

The season initialisation (:func:`stemp_initial`, ``:139-200``) sums the profile on the layer
depths ``DS`` (``DLI``), fixes ``HDAY`` (20 south, 200 north), the midpoints ``DSMID`` and the
profile depth ``CUMDPT`` (kept for the season), fills ``TMA`` with ``TAVG`` and calls ``SOILT``
eight times on the weather of the simulation start day (``DAS = 0``) and the day of year of the
first simulated day; the daily process runs from that day on (``DAS = 1``), as the reference does
(measured on the instrumented runs).

Every number is a field of :class:`~.coefficients.StempCoefficients`. Water off is the static switch
:attr:`SoilTempParams.water`; ``METMP`` the static :attr:`SoilTempParams.method` (``E``, the EPIC
routine ``STEMP_EPIC``, is not ported and refused).

State and ports (the soil-heat slot, own subtree ``soil_heat``): :class:`SoilTempState` holds
``TMA``, ``ATOT``, ``TDL`` and the season's ``DSMID``, ``CUMDPT`` (``SAVE``d at the initialisation:
the daily sums read the day's soil, the layer midpoints stay those of the initialisation); it reads the
start-of-day layer water (``soil_water.theta``) and the day's soil albedo record
(``iface.soil_albedo``, ``MSALB``, method ``R`` only) and writes
:class:`~agrijax.iface.surface.DssatSoilTemperature` (``ST``, ``SRFTEMP``; ``iface.soil_temp_dssat``).

Source: DSSAT-CSM v4.8.6.0 ``SPAM/STEMP.for``, ``SPAM/SPAM.for``, ``InputModule/IPSIM.for`` (BSD-3,
Copyright 1998-2026 DSSAT Foundation, University of Florida, International Fertilizer Development
Center).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.coefficients import numerical_guard
from agrijax.core.depth_scan import depth_scan
from agrijax.core.grad import round_st
from agrijax.core.ports import port
from agrijax.core.process import STE_CONVENTION, GradientConvention, process
from agrijax.core.state import Forcing, Params, State, field
from agrijax.iface.surface import DssatSoilTemperature, SoilAlbedo

from .coefficients import STEMP_COEFFICIENTS, StempCoefficients

__all__ = [
    "METHODS",
    "SoilProfileSums",
    "SoilTempDaySoil",
    "SoilTempParams",
    "SoilTempState",
    "SoilTempWeather",
    "soilt",
    "stemp_dssat486",
    "stemp_initial",
    "stemp_profile",
]

#: the ``METMP`` values this port supports: ``D`` (``TMA(1) = TAVG``, the default) and ``R``
METHODS: tuple[str, ...] = ("D", "R")

_L = ("n_layer",)
_TMA = ("5",)

#: keeps the square root of the surface-temperature term differentiable at SRAD = 0 (its derivative
#: is unbounded there); SRAD >= 0 and 0.03 SRAD is far above it on every day with any radiation
_SQRT_MIN = numerical_guard("stemp.sqrt_min", 1e-12, "floor of 0.03 SRAD under the square root (METMP = R)")
#: floor of the profile depth DS(NLAYR) and of WW CUMDPT (a profile has depth, WW > 0 for ABD < 2.47)
_DEPTH_MIN = numerical_guard("stemp.depth_min", 1e-6, "floor of the profile depth and of WW CUMDPT")


class SoilTempParams(Params):
    """Soil and site of ``STEMP``: the layers (``[n_layer]``, padded layers with ``dlayr = 0``), the
    weather file's ``TAV`` / ``TAMP``, the latitude, the static switches ``water`` (``ISWWAT``) and
    ``method`` (``METMP``) and the coefficients (``None``: :data:`STEMP_COEFFICIENTS`).

    The layers are the soil of the season initialisation and the **static** soil of the daily
    calls: the reference passes ``STEMP`` the soil of the day, which ``SOILDYN`` changes in most runs
    (``DS``, ``DLAYR``, ``BD``, ``LL``, ``DUL``); a day that carries its soil
    (:attr:`SoilTempWeather.soil`, :class:`SoilTempDaySoil`) is computed on it instead. The layer
    midpoints and the profile depth stay those of the season initialisation
    (:class:`SoilTempState`). ``tav`` / ``tamp`` are the values ``IPWTH`` passes on:
    a header value that is missing or ``<= 0`` is replaced by 20 / 5 degC
    (:func:`agrijax.forcing.dssat_hourly.tav_tamp_defaults`)."""

    ds: Array = field(unit="cm", description="depth of the bottom of each layer", fortran_name="DS", dims=_L)
    dlayr: Array = field(unit="cm", description="layer thickness", fortran_name="DLAYR", dims=_L)
    bd: Array = field(unit="g cm-3", description="bulk density", fortran_name="BD", dims=_L)
    ll: Array = field(unit="cm3 cm-3", description="lower limit", fortran_name="LL", dims=_L)
    dul: Array = field(unit="cm3 cm-3", description="drained upper limit", fortran_name="DUL", dims=_L)
    xlat: Array = field(
        unit="deg", description="latitude of the weather station", fortran_name="XLAT", dims=()
    )
    tav: Array = field(
        unit="degC",
        description="annual mean air temperature of the weather file (<= 0: 20 degC)",
        fortran_name="TAV",
        dims=(),
    )
    tamp: Array = field(
        unit="degC",
        description="annual range of the monthly mean air temperatures of the weather file (<= 0: 5 degC)",
        fortran_name="TAMP",
        dims=(),
    )
    water: bool = field(
        description="water balance simulated (ISWWAT = Y); False reads the DUL profile",
        static=True,
        default=True,
    )
    method: str = field(
        description="soil temperature method METMP: D (TMA(1) = TAVG) or R (the albedo equation)",
        static=True,
        default="D",
    )
    coefficients: StempCoefficients | None = field(
        description="the coefficients STEMP hard-codes (None: the DSSAT-CSM v4.8.6.0 values)", default=None
    )

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"METMP {self.method!r} is not ported (supported: {METHODS}; E is STEMP_EPIC)")

    def coef(self) -> StempCoefficients:
        """The coefficients in force."""
        return STEMP_COEFFICIENTS if self.coefficients is None else self.coefficients


class SoilTempDaySoil(Forcing):
    """The day's ``SOILPROP`` that ``STEMP`` RATE reads (time axis first): ``DS``, ``DLAYR``, ``BD``,
    ``LL``, ``DUL`` of the ``SOILDYN`` replay of a reference run (padded layers ``dlayr = 0``). The
    rule of ``models/day_dssat486.py`` ``_day_soil``: the forcing soil when the day carries one, else
    the static soil of :class:`SoilTempParams`."""

    ds: Array = field(
        unit="cm", description="depth of the bottom of each layer", fortran_name="DS", dims=("T", "n_layer")
    )
    dlayr: Array = field(
        unit="cm", description="layer thickness", fortran_name="DLAYR", dims=("T", "n_layer")
    )
    bd: Array = field(unit="g cm-3", description="bulk density", fortran_name="BD", dims=("T", "n_layer"))
    ll: Array = field(unit="cm3 cm-3", description="lower limit", fortran_name="LL", dims=("T", "n_layer"))
    dul: Array = field(
        unit="cm3 cm-3", description="drained upper limit", fortran_name="DUL", dims=("T", "n_layer")
    )


class SoilTempWeather(Forcing):
    """The day's weather ``STEMP`` reads (``SPAM`` passes the ``WEATHR`` record) and, optionally, the
    day's soil (:class:`SoilTempDaySoil`; ``None``: the static soil of the parameters)."""

    doy: Array = field(unit="d", dims="T", fortran_name="DOY", description="day of year")
    srad: Array = field(unit="MJ m-2 d-1", dims="T", fortran_name="SRAD", description="daily solar radiation")
    tmax: Array = field(
        unit="degC", dims="T", fortran_name="TMAX", description="daily maximum air temperature"
    )
    tavg: Array = field(
        unit="degC", dims="T", fortran_name="TAVG", description="hourly mean air temperature of HMET"
    )
    soil: SoilTempDaySoil | None = field(
        description="the day's SOILPROP (None: the static soil of SoilTempParams)", default=None
    )


class SoilTempState(State):
    """State of ``STEMP``: its ``SAVE``d buffer and sums, and three ports::

    sw         Array                 P7 soil_water.theta        read (start-of-day SW of the layers)
    albedo     SoilAlbedo            PD2 iface.soil_albedo      read (MSALB; METMP = R only)
    soil_temp  DssatSoilTemperature  iface.soil_temp_dssat      written (ST, SRFTEMP)
    """

    tma: Array = field(
        unit="degC",
        description="surface temperatures of the last 5 days, newest first",
        fortran_name="TMA",
        dims=_TMA,
    )
    atot: Array = field(unit="degC", description="sum of TMA", fortran_name="ATOT", dims=())
    tdl: Array = field(
        unit="cm",
        description="the SAVEd profile water at DUL: the initial sum plus sum DUL DLAYR of every day",
        fortran_name="TDL",
        dims=(),
    )
    dsmid: Array = field(
        unit="mm",
        description="depth of each layer's midpoint, SAVEd from the season initialisation",
        fortran_name="DSMID",
        dims=_L,
    )
    cumdpt: Array = field(
        unit="mm",
        description="profile depth, SAVEd from the season initialisation",
        fortran_name="CUMDPT",
        dims=(),
    )
    sw: Array = port(
        unit="cm3 cm-3",
        dims=_L,
        grid="dssat_layers",
        fortran_name="SW",
        description="the soil's layer water content at the start of the day",
    )
    albedo: SoilAlbedo = port(description="the day's soil albedo record (PD2): msalb read")
    soil_temp: DssatSoilTemperature = port(description="the layer soil temperatures (ST, SRFTEMP), written")


class SoilProfileSums(NamedTuple):
    """The soil terms of ``SOILT``'s damping depth (:func:`stemp_profile`)."""

    dp: Array  # mm, maximum damping depth
    ww: Array  # -, water-content scale
    b: Array  # -, ln(500 / DP)
    tll: Array  # cm, profile water at the lower limit


def stemp_profile(
    tbd: ArrayLike, tll: ArrayLike, depth: ArrayLike, c: StempCoefficients = STEMP_COEFFICIENTS
) -> SoilProfileSums:
    """``ABD``, ``FX``, ``DP``, ``WW``, ``B`` from the profile sums (``STEMP.for:222-226``; the same
    statements at 174-178): ``tbd = sum BD DLAYR`` [g cm-3 cm], ``depth = DS(NLAYR)`` [cm].

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:222-226 (BSD-3).
    """
    abd = jnp.asarray(tbd) / jnp.maximum(jnp.asarray(depth), _DEPTH_MIN)
    fx = abd / (abd + c.fx_bd_scale * jnp.exp(-c.fx_bd_rate * abd))
    dp = c.dp_base + c.dp_slope * fx
    ww = c.ww_base - c.ww_slope * abd
    b = jnp.log(c.dd_ref / dp)
    return SoilProfileSums(dp=dp, ww=ww, b=b, tll=jnp.asarray(tll))


def _layers(params: SoilTempParams) -> tuple[Array, Array, Array, Array]:
    """``DLI``, ``DSMID`` [mm], ``CUMDPT`` [mm] and ``DS(NLAYR)`` of the season initialisation
    (``STEMP.for:153-160``): the layer thicknesses from the depths ``DS``, 0 on padded layers.

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:153-160, 174 (BSD-3).
    """
    c = params.coef()
    ds = jnp.asarray(params.ds)
    real = jnp.asarray(params.dlayr) > 0.0
    top = jnp.zeros_like(ds[..., :1])
    dli = jnp.where(real, ds - jnp.concatenate([top, ds[..., :-1]], axis=-1), 0.0)
    mm = dli * c.mm_per_cm
    dsmid = (jnp.cumsum(mm, axis=-1) - mm) + dli * c.half_layer_mm_per_cm  # CUMDPT above + half the layer
    cumdpt = jnp.sum(mm, axis=-1)
    return dli, dsmid, cumdpt, jnp.max(jnp.where(real, ds, 0.0), axis=-1)


def _hday(params: SoilTempParams) -> Array:
    """``HDAY``: the day of the hottest soil, 20 south of the equator, else 200 (``STEMP.for:142-146``).

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:142-146 (BSD-3).
    """
    c = params.coef()
    return jnp.where(jnp.asarray(params.xlat) < 0.0, c.hday_south, c.hday_north)


def soilt(
    tma: ArrayLike,
    atot: ArrayLike,
    *,
    albedo: ArrayLike,
    doy: ArrayLike,
    hday: ArrayLike,
    pesw: ArrayLike,
    srad: ArrayLike,
    tav: ArrayLike,
    tamp: ArrayLike,
    tavg: ArrayLike,
    tmax: ArrayLike,
    profile: SoilProfileSums,
    cumdpt: ArrayLike,
    dsmid: ArrayLike,
    method: str = "D",
    c: StempCoefficients = STEMP_COEFFICIENTS,
) -> tuple[Array, Array, Array, Array]:
    """One ``SOILT`` call: ``(TMA, ATOT, ST, SRFTEMP)`` from the buffer ``tma`` [5] and its sum
    ``atot`` (``STEMP.for:302-363``). ``method`` is ``METMP`` (static).

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for SOILT, lines 302-363 (BSD-3).
    """
    tma = jnp.asarray(tma)
    tav, tamp, tavg = jnp.asarray(tav), jnp.asarray(tamp), jnp.asarray(tavg)
    alx = (jnp.asarray(doy) - hday) * c.alx_per_day
    atot = jnp.asarray(atot) - tma[..., -1]
    if method == "D":
        new = tavg
    else:
        rad = jnp.sqrt(jnp.maximum(jnp.asarray(srad) * c.srad_factor, _SQRT_MIN))
        new = (1.0 - albedo) * (tavg + (jnp.asarray(tmax) - tavg) * rad) + albedo * tma[..., 0]
    new = round_st(new, c.tma_decimals)
    tma = jnp.concatenate([new[..., None], tma[..., :-1]], axis=-1)
    atot = atot + new

    wc = jnp.maximum(c.wc_min, pesw) / jnp.maximum(profile.ww * cumdpt, _DEPTH_MIN) * c.wc_mm_per_cm
    q = (1.0 - wc) / (1.0 + wc)
    dd = jnp.exp(profile.b * q * q) * profile.dp
    ta = tav + tamp * jnp.cos(alx) / c.half_amplitude
    dt = atot / c.tma_count - ta
    zd = -jnp.asarray(dsmid) / dd[..., None]
    wave = (tamp / c.half_amplitude)[..., None] * jnp.cos(alx[..., None] + zd)
    st = tav[..., None] + (wave + dt[..., None]) * jnp.exp(zd)
    st = round_st(st, c.st_decimals)
    srftemp = tav + (tamp / c.half_amplitude * jnp.cos(alx) + dt)
    return tma, atot, st, srftemp


def _accumulate(start: ArrayLike, terms: ArrayLike) -> Array:
    """``start + terms(1) + terms(2) + ...`` added layer by layer in the reference's order (the last
    axis is the layers): ``TDL`` is the ``SAVE``d sum to which every call adds ``DUL(L) * DLAYR(L)``
    one layer at a time, so in float32 the sum of the day's terms added at once rounds differently
    from the reference once ``TDL`` is large (it grows all season).

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:151, 164 (SEASINIT ``TDL = 0.0``,
    ``TDL = TDL + DUL(L) * DLI(L)``), 217 (RATE ``TDL = TDL + DUL(L)* DLAYR(L)``) (BSD-3).
    """
    t = jnp.moveaxis(jnp.asarray(terms), -1, 0)
    c0 = jnp.broadcast_to(jnp.asarray(start, t.dtype), t.shape[1:])
    total, _ = depth_scan(lambda c, x: (c + x, None), c0, t)
    return total


def _pesw(water: bool, tsw: Array, tdl: Array, tll: Array) -> Array:
    """``PESW``: ``max(0, TSW - TLL)`` with water simulated, else ``max(0, TDL - TLL)``
    (``STEMP.for:167-172``, ``229-234``); ``water`` is static.

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:167-172, 229-234 (BSD-3).
    """
    return jnp.maximum(0.0, (tsw if water else tdl) - tll)


def stemp_initial(
    params: SoilTempParams,
    sw: ArrayLike,
    msalb: ArrayLike,
    forcing_0: Any,
) -> tuple[SoilTempState, DssatSoilTemperature]:
    """``STEMP`` SEASINIT (``STEMP.for:139-200``) on the initial layer water ``sw``, the season's
    first ``MSALB`` and the day ``forcing_0`` (a :class:`SoilTempWeather` day) as the reference's
    SEASINIT sees it: ``SRAD``, ``TMAX`` and ``TAVG`` of the simulation start day (``TAVG`` from ``HMET``
    with the next day's day length, :mod:`agrijax.forcing.dssat_hourly`) and the day of year of the
    first simulated day (``CONTROL % YRDOY`` at SEASINIT; the daily process starts on that day):
    the own state (ports empty) and the initial record. ``TMA = NINT(TAVG 1e4) / 1e4`` five times,
    ``ATOT = 5 TMA(1)``, ``ST = TAVG``, then eight ``SOILT`` calls. The reference skips this in
    sequential and forecast runs after the first (``RNMODE`` Q or F, ``STEMP.for:110``) and keeps the
    previous season's ``TMA``, ``ATOT``, ``TDL``; this function always initialises.

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:139-200 (BSD-3).
    """
    c = params.coef()
    dli, dsmid, cumdpt, depth = _layers(params)
    sw = jnp.asarray(sw)
    tbd = jnp.sum(params.bd * dli, axis=-1)
    tll = jnp.sum(params.ll * dli, axis=-1)
    tsw = jnp.sum(sw * dli, axis=-1)
    tdl = _accumulate(0.0, params.dul * dli)
    profile = stemp_profile(tbd, tll, depth, c)
    pesw = _pesw(params.water, tsw, tdl, tll)
    tavg = jnp.asarray(forcing_0.tavg)
    t0 = round_st(tavg, c.tma_decimals)
    tma = jnp.broadcast_to(t0[..., None], (*t0.shape, c.tma_days))
    atot = t0 * c.tma_count
    st = jnp.broadcast_to(tavg[..., None], (*tavg.shape, dli.shape[-1]))
    srftemp = jnp.zeros_like(tavg)
    hday = _hday(params)
    for _ in range(c.init_iterations):
        tma, atot, st, srftemp = soilt(
            tma, atot, albedo=msalb, doy=forcing_0.doy, hday=hday, pesw=pesw, srad=forcing_0.srad,
            tav=params.tav, tamp=params.tamp, tavg=tavg, tmax=forcing_0.tmax, profile=profile,
            cumdpt=cumdpt, dsmid=dsmid, method=params.method, c=c,
        )  # fmt: skip
    st = jnp.where(jnp.asarray(params.dlayr) > 0.0, st, 0.0)
    own = SoilTempState(tma=tma, atot=atot, tdl=tdl, dsmid=dsmid, cumdpt=cumdpt)
    return own, DssatSoilTemperature(st=st, srftemp=srftemp)


@process(
    reads=("tma", "atot", "tdl", "dsmid", "cumdpt", "sw", "albedo.msalb"),
    writes=("tma", "atot", "tdl", "soil_temp"),
    source="DSSAT-CSM v4.8.6.0 SPAM/STEMP.for STEMP, SOILT (BSD-3)",
    fortran_name="STEMP",
    key="soil_heat/stemp@dssat-4.8.6.0:faithful",
    provenance="translated_bsd3",
    grid="dssat_layers",
    ref_build=(
        "dscsm048 v4.8.6.0 (gfortran, instrumented build that dumps the STEMP entry and exit values; "
        "its printed outputs equal those of the plain build)"
    ),
    sources=(
        ("profile sums, damping depth terms, extractable water", "SPAM/STEMP.for:212-234 (RATE)"),
        ("5-day buffer, damping depth, layer and surface temperatures", "SPAM/STEMP.for:302-363 (SOILT)"),
        ("water off: the DUL profile's TDL (not reset in RATE)", "SPAM/STEMP.for:167-172, 212-234"),
        ("METMP D (default, TMA(1) = TAVG) or R", "SPAM/STEMP.for:310-316; InputModule/IPSIM.for:701"),
        ("called first in SPAM RATE, before ROOTWU and the plant", "SPAM/SPAM.for:252-265"),
    ),
    gradient_conventions=(
        GradientConvention(
            "agrijax.processes.soil_heat.stemp.soilt",
            "round_st",
            "TMA(1) = NINT(TMA(1)*10000.)/10000., ST(L) = NINT(ST(L)*1000.)/1000. (STEMP.for:320, 357); "
            + STE_CONVENTION,
            "the reference keeps 4 and 3 decimals so release and debug builds agree; a perturbation below "
            "the quantum leaves them unchanged, so the exact derivative of ST is 0 everywhere",
            "tests/unit/test_stemp.py::test_unrounded_gradients_equal_central_differences",
        ),
        GradientConvention(
            "agrijax.processes.soil_heat.stemp.stemp_initial",
            "round_st",
            "TMA(I) = NINT(TAVG*10000.)/10000. (STEMP.for:186); " + STE_CONVENTION,
            "the initial buffer keeps 4 decimals of the start day's TAVG",
            "tests/unit/test_stemp.py::test_gradients_finite",
        ),
    ),
    deviates=(
        (
            "DSSAT single precision (REAL*4) is not reproduced",
            "the kernel runs in the precision of its inputs",
            "tests/integration/test_stemp_dssat.py tolerances",
        ),
        (
            "METMP = E (STEMP_EPIC) is not ported",
            "SoilTempParams refuses it; the examples run the default D",
            "SoilTempParams.method",
        ),
        (
            "HDAY is recomputed every day from the latitude (the reference keeps its season "
            "initialisation's value)",
            "the latitude of a run does not change",
            "stemp.py _hday",
        ),
        (
            "without a soil forcing the daily soil (DS, DLAYR, BD, LL, DUL) is the static soil of "
            "SoilTempParams; the reference reads the day's SOILPROP, which SOILDYN changes",
            "the nitrogen day passes the day's soil (SoilTempWeather.soil: the SOILPROP computed in the "
            "day, or a replay); a run without it keeps the static soil",
            "SoilTempWeather",
        ),
        (
            "sequential and forecast runs (RNMODE Q or F, RUN > 1) are not supported: the reference "
            "skips the season initialisation there and carries TMA, ATOT and TDL from the previous "
            "season (STEMP.for:110)",
            "stemp_initial always initialises; a caller chaining seasons carries the state itself",
            "stemp_initial",
        ),
    ),
)
def stemp_dssat486(state: SoilTempState, params: SoilTempParams, forcing_t: Any) -> SoilTempState:
    """``STEMP`` RATE: the day's layer and surface temperatures from the start-of-day layer water,
    the soil albedo (``METMP = R``), the day's ``SRAD``, ``TMAX``, ``TAVG`` and the day's soil (the
    forcing soil when present, else the static soil of the parameters; forcing fields read: doy,
    srad, tmax, tavg, soil); ``TMA``, ``ATOT`` and ``TDL`` carried.

    Source: DSSAT-CSM v4.8.6.0 SPAM/STEMP.for:210-240 and SOILT 302-363 (BSD-3).
    """
    c = params.coef()
    soil = params if forcing_t.soil is None else forcing_t.soil
    dsmid, cumdpt = state.dsmid, state.cumdpt
    dlayr = jnp.asarray(soil.dlayr)
    depth = jnp.max(jnp.where(dlayr > 0.0, jnp.asarray(soil.ds), 0.0), axis=-1)  # DS(NLAYR)
    tbd = jnp.sum(soil.bd * dlayr, axis=-1)
    tdl = _accumulate(state.tdl, soil.dul * dlayr)
    tll = jnp.sum(soil.ll * dlayr, axis=-1)
    tsw = jnp.sum(state.sw * dlayr, axis=-1)
    profile = stemp_profile(tbd, tll, depth, c)
    pesw = _pesw(params.water, tsw, tdl, tll)
    tma, atot, st, srftemp = soilt(
        state.tma, state.atot, albedo=state.albedo.msalb, doy=forcing_t.doy, hday=_hday(params),
        pesw=pesw, srad=forcing_t.srad, tav=params.tav, tamp=params.tamp, tavg=forcing_t.tavg,
        tmax=forcing_t.tmax, profile=profile, cumdpt=cumdpt, dsmid=dsmid, method=params.method, c=c,
    )  # fmt: skip
    rec = state.soil_temp
    st = jnp.where(dlayr > 0.0, st, 0.0).astype(rec.st.dtype)
    out = DssatSoilTemperature(st=st, srftemp=srftemp.astype(rec.srftemp.dtype))
    return eqx.tree_at(
        lambda s: (s.tma, s.atot, s.tdl, s.soil_temp),
        state,
        (tma.astype(state.tma.dtype), atot.astype(state.atot.dtype), tdl.astype(state.tdl.dtype), out),
    )

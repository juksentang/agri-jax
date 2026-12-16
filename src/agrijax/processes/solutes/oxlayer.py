"""The oxidation layer ``OXLAYER`` of ``SoilNi`` (DSSAT-CSM v4.8.6.0), without flood water.

``OXLAYER`` (``S/Inorganic_N/OXLAYER.for:13``) keeps a thin oxidised surface layer of thickness
``OXLT`` inside the top soil layer with its own urea, ammonium and nitrate (``OXU``, ``OXH4``,
``OXN3``, kg[N] ha-1, a part of the top layer's pools) and computes, hour by hour, the urea
hydrolysis, the ammonia volatilisation and the nitrification at the surface. ``SoilNi`` calls it
at SEASINIT (``S/Inorganic_N/SOILNI.for:302``), in RATE on every upland day (``:420-427``) and in
INTEGR (``:903-908``):

* **SEASINIT** (``OXLAYER.for:119-142``), after the SEASINIT branch of ``FLOOD_CHEM``
  (``S/FloodN/Flood_Chem.for:109-160``, called unconditionally, ``SOILNI.for:294-299``): ``BD1 =
  BD(1)`` (``Flood_Chem.for:130``), ``OXLAYR % ALGACT = 0.1`` (``:127``) and the stores of
  ``:340-350`` with ``OXMIN3 = OXMIN4 = 0`` (assigned in its RATE branch only, ``:218-219``); then
  ``OXLT = max(0.001, 0.5 - 0.1 OC(1))``, ``OXU``, ``OXN3``, ``OXH4`` the top layer's amounts on
  ``OXLT`` (``OXFAC = 1 / (BD1 OXLT 0.1)``), ``OXNI = 0.05``, ``TOTAML = 0``, ``DailyCalc``,
  ``OXPH = PH(1)``, ``ALGACT = 0.1``. ``FLOOD_CHEM``'s own ``OXLT`` (``:131``) is replaced by
  OXLAYER's (``OXLAYER.for:128``) before any read.
* **RATE** (``:148-431``): the day's pools ``TMP* = pool(1) + DLT*(1)`` and ``TMPOX* = OX* + DLTOX* +
  ADDOX*`` (``:150-166``); it returns at once while no fertiliser of the season was left on the
  surface (``IF (.NOT. UNINCO) RETURN``, ``:170``; ``UNINCO`` is the season switch of
  ``Mg/Fert_Place.for:749``), without its stores (``:458-465``). Else: the algal activity
  ``ALGACT`` from the light, temperature, water and nitrogen indices (``:183-213``), the calculation
  mode (``DailyCalc``: hour 6 alone from 10 days after the last fertiliser day while ``ALGACT <
  0.2``, else the hours 1..12, ``:173-177, 220-232``), and per hour (``:240-422``) the surface soil
  temperature and evaporation, the urea hydrolysis and its pH effect, the ammonia fraction, Henry's
  constant and the hourly NH3 loss ``AMLOS1``, the nitrification ``HOXRNT`` and the exchange of the
  three species with the rest of the layer (``EQUIL2``, :mod:`.equil2`); then the day's rates of the
  top layer and of the oxidised layer (``:425-431``).
* **INTEGR** (``:437-456``): ``OX* += DLTOX*``, ``DLTOX* = 0``.

The hour loop ``DO I = IST, IHR`` has a trip count of 1 or 12 decided by traced values; it is a
fixed 12-step :func:`jax.lax.scan` whose step ``I`` runs where ``IST <= I <= IHR`` and leaves the
carry unchanged otherwise. The mode switch is the gradient convention of the module: the hourly
indicator (``ALGACT >= 0.2``, or ``YRDOY < LFD10``) is :func:`~agrijax.core.grad.event_ste` of
``ALGACT - 0.2`` on the day's step of ``ALGACT``, and each masked hour and ``IHDAY`` are
:func:`~agrijax.core.grad.select_ste` on it: the values are those of ``jnp.where`` in every mode,
and in the ``ste`` mode the derivative carries the jump of an upward crossing of 0.2 (0 in the
``exact`` mode, and for a crossing downwards or through ``LFD10``).

Carried state (blanket ``SAVE``, ``:24``): the read-before-write ``SAVE`` names of the reference's
index and the 12 fields of ``OxLayerType`` (``Utilities/ModuleDefs.for:268-275``) that ``SoilNi``
carries in ``OXLAYR``, with ``BD1`` (:data:`~agrijax.processes.solutes.state.OXLAYER_CARRIED`).
The run switch ``NSWITCH = 8`` (no ammonia loss, ``:352-354``) is not ported. The ``I = 13`` branch
of ``STEMP`` (``:249-251``) is never reached (``IHR`` is at most 12).

Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/OXLAYER.for:13-468, Soil/FloodN/Flood_Chem.for:109-160,
340-350; Soil/Inorganic_N/SOILNI.for:294-307, 389, 420-427, 903-908 (BSD-3).
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.coefficients import numerical_guard
from agrijax.core.grad import _divide, current_gradient_mode, event_ste, safe_div, select_ste

from .coefficients import SOILNI_COEFFICIENTS, SoilNiCoefficients
from .equil2 import AMMONIUM, NITRATE, UREA, equil2

__all__ = [
    "OXLAYER_LOOP_LOCALS",
    "OXLAYER_RATE_LOCALS",
    "OxCarry",
    "OxRate",
    "oxfac",
    "oxlayer_integr",
    "oxlayer_rate",
    "oxlayer_seasinit",
]


#: largest exponent of 10 in the ammonia fraction OXH4C / (1 + 10^(pKa - pH)) (about 2 in a soil):
#: keeps the power and its derivative finite
_PKA_EXPO_MAX = numerical_guard("solutes.oxlayer.pka_expo_max", 30.0, "cap of pKa - pH under the power of 10")


class OxCarry(NamedTuple):
    """The oxidation layer's carried state: ``OXLAYR`` (``OxLayerType``), OXLAYER's carried locals
    ``ALGACT``, ``OXNI``, ``OXPH``, and ``SoilNi``'s ``TOTAML`` and ``BD1``."""

    oxu: Array  # kg ha-1, OXLAYR % OXU
    oxh4: Array
    oxn3: Array
    dltoxu: Array  # kg ha-1 d-1
    dltoxh4: Array
    dltoxn3: Array
    oxlt: Array  # cm
    oxmin3: Array  # kg ha-1
    oxmin4: Array
    ibp: Array  # int
    daily_calc: Array  # bool
    oxlayr_algact: Array  # OXLAYR % ALGACT (FLOOD_CHEM's, never read by OXLAYER)
    algact: Array  # OXLAYER's ALGACT
    oxni: Array
    oxph: Array
    totaml: Array  # kg ha-1, cumulative NH3 loss
    bd1: Array  # g cm-3


def oxfac(bd1: ArrayLike, oxlt: ArrayLike, c: SoilNiCoefficients = SOILNI_COEFFICIENTS) -> Array:
    """``OXFAC = 1 / (BD1 OXLT 0.1)``: kg[N] ha-1 in the oxidised layer to mg kg-1.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/OXLAYER.for:129, 150 (BSD-3).
    """
    return safe_div(1.0, jnp.asarray(bd1) * oxlt * c.ox_conv)


def oxlayer_seasinit(
    *,
    bd1: ArrayLike,
    oc1: ArrayLike,
    ph1: ArrayLike,
    urea1: ArrayLike,
    sno31: ArrayLike,
    snh41: ArrayLike,
    kg2ppm1: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
) -> OxCarry:
    """``FLOOD_CHEM`` and ``OXLAYER`` SEASINIT on the initialised top layer (``SoilNi``'s order,
    ``SOILNI.for:294-307``; a first season: ``FLOOD_CHEM`` stores 0 into the other ``OXLAYR`` fields).

    Source: DSSAT-CSM v4.8.6.0 Soil/FloodN/Flood_Chem.for:109-131, 340-350;
    Soil/Inorganic_N/OXLAYER.for:119-142, 458-465 (BSD-3).
    """
    bd1 = jnp.asarray(bd1)
    dt = bd1.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    z = jnp.zeros((), dt)
    oxlt = jnp.maximum(c.ox_oxlt_min, c.ox_oxlt_base - c.ox_oxlt_oc * a(oc1))
    fac = oxfac(bd1, oxlt, c)
    return OxCarry(
        oxu=safe_div(a(urea1) * a(kg2ppm1), fac), oxh4=safe_div(a(snh41) * a(kg2ppm1), fac),
        oxn3=safe_div(a(sno31) * a(kg2ppm1), fac), dltoxu=z, dltoxh4=z, dltoxn3=z, oxlt=oxlt, oxmin3=z,
        oxmin4=z, ibp=jnp.zeros((), jnp.int32), daily_calc=jnp.ones((), bool),
        oxlayr_algact=a(c.flood_algact0), algact=a(c.ox_algact0), oxni=a(c.ox_oxni0), oxph=a(ph1),
        totaml=z, bd1=bd1,
    )  # fmt: skip


#: the saved locals of the hour loop (``:240-421``), carried from hour to hour in the scan
OXLAYER_LOOP_LOCALS: tuple[str, ...] = (
    "K", "HTMFAC", "STEMP", "HES", "OXNI", "PHSHIFT", "TEMPFU", "OXUHYDR", "OXPH1", "OXUHYDC",
    "OXUHYDM", "PHOXUHY", "OXPH", "TK", "OXH4C", "OXMINC", "OXH3C", "OXH3", "WIND", "ALOGHK", "HK",
    "OXH3M", "OXH3P", "AMLOS1", "GLOS1", "AMLOSS", "TOTAML", "OXN", "OXNC", "TFACTOR", "PHFACT",
    "RNTRFI", "HOXRNT", "OXRNTRF", "TMPOXU", "TMPOXH4", "TMPOXN3", "TMPUREA", "TMPNH4", "TMPNO3", "IBP",
)  # fmt: skip
#: every saved local of the RATE branch that :func:`oxlayer_rate` returns (its value at exit)
OXLAYER_RATE_LOCALS: tuple[str, ...] = (
    *OXLAYER_LOOP_LOCALS, "OXFAC", "OXN3C", "SURAD", "OXALI", "STI", "SWI", "ELAG", "ALGACT", "AMPES",
    "DAILYCALC", "IHDAY", "IST", "IHR", "AK", "I", "XL", "XL2", "MF", "SWF", "UALGCT", "WFP", "WF2",
    "DLTOXU", "DLTOXH4", "DLTOXN3",
)  # fmt: skip
_INT_LOCALS = frozenset({"K", "IBP", "IHDAY", "IST", "IHR", "I"})


class OxRate(NamedTuple):
    """``OXLAYER`` RATE: the carried state after the call, the top layer's rates ``DLTUREA(1)``,
    ``DLTSNO3(1)``, ``DLTSNH4(1)``, the light index ``ALI``, the day's NH3 loss ``AMLOSS`` (kg[N]
    ha-1), the nitrogen the zero floors added to the top layer (kg[N] ha-1) and the saved locals at
    exit (:data:`OXLAYER_RATE_LOCALS`)."""

    carry: OxCarry
    dlturea1: Array
    dltsno31: Array
    dltsnh41: Array
    ali: Array
    amloss: Array
    gain: Array
    locals: dict[str, Array]


def _fertype_low_ph(fertype: Array, c: SoilNiCoefficients) -> Array:
    """``CASE (0:3,8,11:50)`` (``:270``): the fertiliser types whose pH shift is 0.6 where the
    oxidised layer holds no more ammonium than nitrate."""
    return (
        ((fertype >= 0) & (fertype <= c.ox_fertype_a_max))
        | (fertype == c.ox_fertype_b)
        | ((fertype >= c.ox_fertype_c_min) & (fertype <= c.ox_fertype_c_max))
    )


#: the values of the day the hour loop reads (:func:`_hour_loop`)
_HOUR_INPUTS: tuple[str, ...] = (
    "tmin", "tmax", "ampes", "es", "oxn3c", "algact", "low_ph", "ph1", "ak", "ualgct", "swf", "mf", "fac",
    "oxali", "oxmin4", "oxmin3", "wf2", "oxlt", "bd1", "dlayr1", "surcec", "sw1", "ihday", "hourly",
)  # fmt: skip


@functools.partial(jax.jit, static_argnames=("n_hours", "mode"))
def _hour_loop(
    k: dict[str, Array], x0: dict[str, Array], c: SoilNiCoefficients, *, n_hours: int, mode: str
) -> dict[str, Array]:
    """The hours ``DO I = IST, IHR`` (``OXLAYER.for:240-422``) as the fixed ``n_hours``-step scan from
    the saved locals ``x0``, on the day's values ``k`` (:data:`_HOUR_INPUTS`); a function of its
    arguments only (one compiled program for every call; the gradient ``mode`` is static)."""
    tmin, tmax, ampes, es, oxn3c, algact, low_ph, ph1, ak, ualgct, swf, mf, fac = (
        k[n] for n in _HOUR_INPUTS[:13]
    )
    oxali, oxmin4, oxmin3, wf2, oxlt, bd1, dlayr1, surcec, sw1, ihday, hourly = (
        k[n] for n in _HOUR_INPUTS[13:]
    )
    dt = tmin.dtype

    def exchange(isi: int, ibp: Array, oxspec: Array, sspec: Array) -> tuple[Array, Array, Array]:
        e = equil2(
            bd1=bd1, surcec=surcec, dlayr1=dlayr1, ihday=ihday, isi=isi, oxlt=oxlt,
            oxmin3=oxmin3, oxmin4=oxmin4, sw1=sw1, ibp=ibp, oxspec=oxspec, sspec=sspec, c=c,
        )  # fmt: skip
        return e.oxspec, e.sspec, e.ibp

    def hour(x: dict[str, Array], i: Array) -> tuple[dict[str, Array], None]:
        fi = i.astype(dt)
        morning = i <= c.ox_hour_fold
        # :241-258 the hour's surface temperature and evaporation
        k = jnp.where(morning, c.ox_hour_mirror - i, i - c.ox_hour_fold).astype(jnp.int32)
        kf = k.astype(dt)
        htmfac = c.ox_htm_a0 + c.ox_htm_a1 * kf - c.ox_htm_a2 * kf**2 + c.ox_htm_a3 * kf**3
        stemp = tmin + htmfac * (tmax + c.ox_stemp_tmax_off - tmin)
        hes = jnp.where(
            morning | (i > c.ox_hes_last),
            ampes * jnp.sin(_divide(c.ox_hes_pi * fi, c.ox_hes_period)) + c.ox_hes_base,
            x["HES"],
        )
        hes = jnp.maximum(_divide(es, c.ox_hours_per_day), jnp.abs(hes))
        # :261-276 the nitrogen index and the pH shift
        oxh4c = x["OXH4C"]
        noon = i == c.ox_hour_fold
        oxni = jnp.where(noon, _divide(oxh4c + oxn3c, c.ox_oxni_scale) + c.ox_oxni_base, x["OXNI"])
        oxni = jnp.minimum(oxni, 1.0)
        phshift = c.ox_phshift_base + c.ox_phshift_algact * algact
        phshift = jnp.where(low_ph & (oxh4c <= oxn3c), c.ox_phshift_low, phshift)
        # :278-321 the urea hydrolysis and the pH
        tempfu = jnp.maximum(jnp.minimum(c.ox_tempfu_slope * stemp - c.ox_tempfu_base, 1.0), 0.0)
        tmpoxu, tmpoxh4, tmpurea, tmpnh4 = x["TMPOXU"], x["TMPOXH4"], x["TMPUREA"], x["TMPNH4"]
        oxuhydr = jnp.maximum(ak, ualgct) * jnp.minimum(swf, tempfu) * tmpoxu
        oxuhydr = jnp.minimum(tmpurea, oxuhydr)
        tmpoxu = tmpoxu - oxuhydr
        tmpoxh4 = tmpoxh4 + oxuhydr
        tmpurea = tmpurea - oxuhydr
        tmpnh4 = tmpnh4 + oxuhydr
        wave = jnp.sin(_divide(c.ox_ph_pi * fi, c.ox_ph_period))
        oxph1 = jnp.where(morning, ph1 + phshift * wave, x["OXPH1"])
        oxph1 = jnp.where((mf > c.ox_mf_wet) & (oxph1 < c.ox_ph_wet), c.ox_ph_wet, oxph1)
        hydro = oxuhydr > c.ox_uhydr_min
        oxuhydc = jnp.where(hydro, oxuhydr * fac, x["OXUHYDC"])
        oxuhydm = jnp.where(hydro, _divide(oxuhydc * c.ox_g_per_mg, c.ox_n_molar), x["OXUHYDM"])
        log_m = jnp.log10(jnp.where(hydro & (oxuhydm > 0.0), oxuhydm, 1.0))
        phoxuhy = jnp.where(hydro, jnp.minimum(c.ox_phuhy_max, -log_m), x["PHOXUHY"])
        shift = _divide(oxali * (c.ox_phuhy_ref - phoxuhy), c.ox_phuhy_scale)
        oxph = jnp.where(hydro, oxph1 + shift, x["OXPH"])
        oxph = jnp.maximum(jnp.minimum(oxph, c.ox_ph_max), ph1)
        # :323-364 the ammonia and its loss
        tk = stemp + c.ox_kelvin
        oxh4c = tmpoxh4 * fac
        oxminc = oxmin4 * fac
        expo = jnp.minimum(c.ox_pka_base + safe_div(c.ox_pka_temp, tk) - oxph, _PKA_EXPO_MAX)
        nh3 = safe_div(oxh4c, 1.0 + jnp.power(c.ox_pow_base, expo))
        oxh3c = jnp.where(morning | (x["OXH3C"] >= oxh4c), nh3, x["OXH3C"])
        oxh3c = jnp.where((oxh3c <= c.ox_nh3c_min) & (oxh3c > 0.0), 0.0, oxh3c)
        oxh3 = safe_div(oxh3c, fac)
        over = oxh3 > (tmpoxh4 - oxmin4)
        oxh3 = jnp.where(over, tmpoxh4 - oxmin4, oxh3)
        oxh3c = jnp.where(over, oxh3 * fac, oxh3c)
        wind = c.ox_wind_hes * hes
        aloghk = (
            c.ox_hk_a - safe_div(c.ox_hk_b, tk) - c.ox_hk_c * jnp.log(jnp.where(tk > 0.0, tk, 1.0))
            + c.ox_hk_d * tk
        )  # fmt: skip
        hk = jnp.exp(aloghk)
        oxh3m = _divide(oxh3c * c.ox_g_per_mg, c.ox_n_molar)
        oxh3p = safe_div(c.ox_nh3p_scale * oxh3m, hk)
        amlos1 = jnp.where(
            oxh3p > 0.0, c.ox_aml_p * oxh3p + c.ox_aml_w * wind + c.ox_aml_pw * oxh3p**2 * wind, 0.0
        )
        glos1 = amlos1
        amlos1 = jnp.minimum(amlos1, tmpoxh4 - oxmin4)
        amloss = x["AMLOSS"] + amlos1
        totaml = x["TOTAML"] + amlos1
        tmpoxh4 = tmpoxh4 - amlos1
        oxh4c = tmpoxh4 * fac
        tmpnh4 = tmpnh4 - amlos1
        # :366-405 the nitrification
        tmpoxn3, tmpno3 = x["TMPOXN3"], x["TMPNO3"]
        oxn = tmpoxh4 + tmpoxu + tmpoxn3
        oxnc = oxn * fac
        tfactor = jnp.exp(-safe_div(c.ox_nit_activation, tk) + c.ox_nit_log_rate)
        phfact = jnp.maximum(jnp.minimum(c.ox_phfact_slope * oxph - c.ox_phfact_base, 1.0), 0.0)
        rntrfi = jnp.minimum(_divide(tfactor * wf2 * phfact, c.ox_rntrfi_div), c.ox_rntrfi_max)
        hoxrnt = safe_div(rntrfi * tmpoxh4 * oxlt, dlayr1)
        tmpoxh4 = jnp.where(oxmin4 > tmpoxh4, oxmin4, tmpoxh4)
        hoxrnt = jnp.where(tmpoxh4 - hoxrnt <= oxmin4, tmpoxh4 - oxmin4, hoxrnt)
        hoxrnt = jnp.where((hoxrnt > -c.ox_hoxrnt_tiny) & (hoxrnt < c.ox_hoxrnt_tiny), 0.0, hoxrnt)
        hoxrnt = jnp.minimum(hoxrnt, tmpoxh4)
        tmpnh4 = tmpnh4 - hoxrnt
        tmpno3 = tmpno3 + hoxrnt
        tmpoxh4 = tmpoxh4 - hoxrnt
        tmpoxn3 = tmpoxn3 + hoxrnt
        oxrntrf = x["OXRNTRF"] + hoxrnt
        # :407-421 the exchange with the rest of the layer
        tmpoxu, tmpurea, ibp = exchange(UREA, x["IBP"], tmpoxu, tmpurea)
        tmpoxn3, tmpno3, ibp = exchange(NITRATE, ibp, tmpoxn3, tmpno3)
        tmpoxh4, tmpnh4, ibp = exchange(AMMONIUM, ibp, tmpoxh4, tmpnh4)
        new = dict(
            K=k, HTMFAC=htmfac, STEMP=stemp, HES=hes, OXNI=oxni, PHSHIFT=phshift, TEMPFU=tempfu,
            OXUHYDR=oxuhydr, OXPH1=oxph1, OXUHYDC=oxuhydc, OXUHYDM=oxuhydm, PHOXUHY=phoxuhy, OXPH=oxph,
            TK=tk, OXH4C=oxh4c, OXMINC=oxminc, OXH3C=oxh3c, OXH3=oxh3, WIND=wind, ALOGHK=aloghk, HK=hk,
            OXH3M=oxh3m, OXH3P=oxh3p, AMLOS1=amlos1, GLOS1=glos1, AMLOSS=amloss, TOTAML=totaml, OXN=oxn,
            OXNC=oxnc, TFACTOR=tfactor, PHFACT=phfact, RNTRFI=rntrfi, HOXRNT=hoxrnt, OXRNTRF=oxrntrf,
            TMPOXU=tmpoxu, TMPOXH4=tmpoxh4, TMPOXN3=tmpoxn3, TMPUREA=tmpurea, TMPNH4=tmpnh4, TMPNO3=tmpno3,
            IBP=ibp,
        )  # fmt: skip
        # the hour runs where IST <= I <= IHR: hour 6 always, the others in the hourly mode
        run = jnp.where(i == c.ox_daily_hour, 1.0, hourly)

        def step(key: str, v: Array) -> Array:
            old = x[key]
            if key in _INT_LOCALS:
                return jnp.where(run != 0.0, jnp.asarray(v, old.dtype), old)
            return select_ste(run, v, old, mode=mode)

        return {key: step(key, v) for key, v in new.items()}, None

    xs, _ = jax.lax.scan(hour, x0, jnp.arange(1, n_hours + 1, dtype=jnp.int32))
    return xs


def oxlayer_rate(
    carry: OxCarry,
    *,
    uninco: ArrayLike,
    yrdoy: ArrayLike,
    lfd10: ArrayLike,
    urea1: ArrayLike,
    sno31: ArrayLike,
    snh41: ArrayLike,
    dlturea1: ArrayLike,
    dltsno31: ArrayLike,
    dltsnh41: ArrayLike,
    add_oxu: ArrayLike,
    add_oxh4: ArrayLike,
    add_oxn3: ArrayLike,
    fertype: ArrayLike,
    sw1: ArrayLike,
    sat1: ArrayLike,
    dul1: ArrayLike,
    ll1: ArrayLike,
    dlayr1: ArrayLike,
    ph1: ArrayLike,
    oc1: ArrayLike,
    surcec: ArrayLike,
    st1: ArrayLike,
    es: ArrayLike,
    srad: ArrayLike,
    tmax: ArrayLike,
    tmin: ArrayLike,
    xhlai: ArrayLike,
    msalb: ArrayLike,
    c: SoilNiCoefficients = SOILNI_COEFFICIENTS,
    frame: Mapping[str, ArrayLike] | None = None,
) -> OxRate:
    """``OXLAYER`` RATE on the top layer after ``SoilNi``'s fertiliser additions (``urea1``,
    ``sno31``, ``snh41`` the pools after yesterday's uptake, ``dlt*1`` the rates so far). ``frame``
    holds the saved locals at entry (a dump replay; default 0): the locals a call does not write
    keep them.

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/OXLAYER.for:148-431, 458-465 (BSD-3).
    """
    dt = carry.oxu.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    z = jnp.zeros((), dt)
    sw1, sat1, dul1, ll1, dlayr1, ph1 = a(sw1), a(sat1), a(dul1), a(ll1), a(dlayr1), a(ph1)
    es, xhlai, st1, tmin, tmax = a(es), a(xhlai), a(st1), a(tmin), a(tmax)
    urea1, sno31, snh41 = a(urea1), a(sno31), a(snh41)
    dlturea1, dltsno31, dltsnh41 = a(dlturea1), a(dltsno31), a(dltsnh41)
    uninco = jnp.asarray(uninco, bool)
    yrdoy, lfd10 = jnp.asarray(yrdoy), jnp.asarray(lfd10)

    def entry(name: str) -> Array:
        int_ = name in _INT_LOCALS
        if frame is not None and name in frame:
            return jnp.asarray(frame[name], jnp.int32 if int_ else dt)
        return jnp.zeros((), jnp.int32) if int_ else z

    # :150-166 the day's pools (written before the UNINCO return)
    fac = oxfac(carry.bd1, carry.oxlt, c)
    tmpurea = urea1 + dlturea1
    tmpno3 = sno31 + dltsno31
    tmpnh4 = snh41 + dltsnh41
    tmpoxu = carry.oxu + carry.dltoxu + a(add_oxu)
    tmpoxn3 = carry.oxn3 + carry.dltoxn3 + a(add_oxn3)
    tmpoxh4 = carry.oxh4 + carry.dltoxh4 + a(add_oxh4)
    oxh4c = tmpoxh4 * fac
    oxn3c = tmpoxn3 * fac
    before = dict(OXFAC=fac, TMPUREA=tmpurea, TMPNO3=tmpno3, TMPNH4=tmpnh4, TMPOXU=tmpoxu, TMPOXN3=tmpoxn3,
                  TMPOXH4=tmpoxh4, OXH4C=oxh4c, OXN3C=oxn3c)  # fmt: skip
    # :179-181 the oxidised layer holds no more than the top layer
    tmpoxu = jnp.minimum(tmpoxu, tmpurea)
    tmpoxh4 = jnp.minimum(tmpoxh4, tmpnh4)
    tmpoxn3 = jnp.minimum(tmpoxn3, tmpno3)
    # :183-213 the algal activity
    surad = a(srad) * (1.0 - a(msalb)) * jnp.exp(-c.ox_lai_ext * xhlai)
    oxali = 1.0 - jnp.exp(-_divide(surad, c.ox_surad_scale))
    ali = jnp.where(sw1 == sat1, 1.0 - jnp.exp(-_divide(surad, c.ox_surad_scale)), 1.0)
    sti = jnp.where(
        st1 < c.ox_sti_break,
        (st1 - c.ox_sti_base) * c.ox_sti_slope,
        1.0 - (st1 - c.ox_sti_break) * c.ox_sti_decline,
    )
    sti = jnp.minimum(sti, 1.0)
    swi = jnp.where(sw1 < dul1, safe_div(sat1 - dul1, sat1 - sw1, 1.0), 1.0)
    elag = jnp.minimum(jnp.minimum(jnp.minimum(jnp.minimum(carry.oxni, c.ox_fpi), ali), sti), swi)
    algact = elag * (c.ox_algact_growth - carry.algact) * carry.algact
    algact = jnp.where(xhlai > c.ox_lai_shade, jnp.minimum(algact, ali), algact)
    algact = jnp.maximum(jnp.minimum(algact, c.ox_algact_max), c.ox_algact_min)
    # :173-177, 217-232 the hourly evaporation peak and the mode
    ampes = c.ox_ampes * es
    daily = (yrdoy >= lfd10) & ~((algact >= c.ox_algact_hourly) | (yrdoy < lfd10))
    n_hours = c.ox_hours
    # the hourly indicator (1 - DailyCalc) with the jump of ALGACT crossing 0.2 as its surrogate
    hourly = jnp.where(yrdoy < lfd10, 1.0, event_ste(algact - c.ox_algact_hourly, algact - carry.algact))
    ihday = select_ste(hourly, jnp.asarray(n_hours, dt), 1.0)
    ist = jnp.where(daily, c.ox_daily_hour, 1).astype(jnp.int32)
    ihr = jnp.where(daily, c.ox_daily_hour, n_hours).astype(jnp.int32)
    # :236-238 the potential hydrolysis; the terms that do not change with the hour
    ak = jnp.minimum(jnp.maximum(c.ox_ak_base + c.ox_ak_oc * a(oc1), c.ox_ak_min), c.ox_ak_max)
    low_ph = _fertype_low_ph(jnp.asarray(fertype), c)
    xl = dul1 - ll1 * c.ox_ll_frac
    xl2 = sw1 - ll1 * c.ox_ll_frac
    mf = jnp.maximum(safe_div(xl2, xl), 0.0)
    swf = jnp.where(sw1 >= dul1, 1.0, mf + c.ox_swf_base)
    swf = jnp.maximum(jnp.minimum(swf, 1.0), 0.0)
    ualgct = c.ox_ualgct * algact
    wfp = safe_div(sw1, sat1)
    wf2 = jnp.where(
        sw1 > dul1,
        -c.ox_wf2_wet_slope * wfp + c.ox_wf2_wet_base,
        jnp.where(wfp > c.ox_wf2_dry_break, 1.0, c.ox_wf2_dry_slope * wfp - c.ox_wf2_dry_base),
    )
    wf2 = jnp.minimum(1.0, jnp.maximum(wf2, 0.0))
    surcec = a(surcec)
    oxmin4 = carry.oxmin4

    x0 = {name: entry(name) for name in OXLAYER_LOOP_LOCALS}
    x0.update(
        OXNI=carry.oxni, OXPH=carry.oxph, OXH4C=oxh4c, AMLOSS=z, TOTAML=carry.totaml, OXRNTRF=z,
        TMPOXU=tmpoxu, TMPOXH4=tmpoxh4, TMPOXN3=tmpoxn3, TMPUREA=tmpurea, TMPNH4=tmpnh4, TMPNO3=tmpno3,
        IBP=jnp.asarray(carry.ibp, jnp.int32),
    )  # fmt: skip
    day = dict(
        tmin=tmin, tmax=tmax, ampes=ampes, es=es, oxn3c=oxn3c, algact=algact, low_ph=low_ph, ph1=ph1, ak=ak,
        ualgct=ualgct, swf=swf, mf=mf, fac=fac, oxali=oxali, oxmin4=oxmin4, oxmin3=carry.oxmin3, wf2=wf2,
        oxlt=carry.oxlt, bd1=carry.bd1, dlayr1=dlayr1, surcec=surcec, sw1=sw1, ihday=ihday, hourly=hourly,
    )  # fmt: skip
    xs = _hour_loop(day, x0, c, n_hours=n_hours, mode=current_gradient_mode())
    # :425-431 the day's rates
    out_urea = jnp.maximum(0.0, xs["TMPUREA"]) - urea1
    out_no3 = jnp.maximum(0.0, xs["TMPNO3"]) - sno31
    out_nh4 = jnp.maximum(0.0, xs["TMPNH4"]) - snh41
    dltoxu = jnp.maximum(0.0, xs["TMPOXU"]) - carry.oxu
    dltoxh4 = jnp.maximum(0.0, xs["TMPOXH4"]) - carry.oxh4
    dltoxn3 = jnp.maximum(0.0, xs["TMPOXN3"]) - carry.oxn3
    gain = (out_urea + out_no3 + out_nh4) - (dlturea1 + dltsno31 + dltsnh41) + xs["AMLOSS"]
    ran = dict(
        before, **xs, SURAD=surad, OXALI=oxali, STI=sti, SWI=swi, ELAG=elag, ALGACT=algact, AMPES=ampes,
        DAILYCALC=daily.astype(dt), IHDAY=ihday.astype(jnp.int32), IST=ist, IHR=ihr, AK=ak, I=ihr + 1, XL=xl,
        XL2=xl2, MF=mf, SWF=swf, UALGCT=ualgct, WFP=wfp, WF2=wf2, DLTOXU=dltoxu, DLTOXH4=dltoxh4,
        DLTOXN3=dltoxn3,
    )  # fmt: skip
    # a local the call does not write keeps its entry value; those of :150-166 their values there
    old = {name: before.get(name, entry(name)) for name in OXLAYER_RATE_LOCALS}
    loc = {name: jnp.where(uninco, jnp.asarray(ran[name], old[name].dtype), old[name]) for name in old}
    keep = lambda new, old: jnp.where(uninco, new, old)  # noqa: E731
    new_carry = carry._replace(
        dltoxu=keep(dltoxu, carry.dltoxu), dltoxh4=keep(dltoxh4, carry.dltoxh4),
        dltoxn3=keep(dltoxn3, carry.dltoxn3), ibp=keep(xs["IBP"], carry.ibp),
        daily_calc=keep(daily, carry.daily_calc), algact=keep(algact, carry.algact),
        oxni=keep(xs["OXNI"], carry.oxni), oxph=keep(xs["OXPH"], carry.oxph),
        totaml=keep(xs["TOTAML"], carry.totaml),
    )  # fmt: skip
    return OxRate(
        carry=new_carry, dlturea1=keep(out_urea, dlturea1), dltsno31=keep(out_no3, dltsno31),
        dltsnh41=keep(out_nh4, dltsnh41), ali=keep(ali, entry("ALI")), amloss=keep(xs["AMLOSS"], z),
        gain=keep(gain, z), locals=loc,
    )  # fmt: skip


def oxlayer_integr(carry: OxCarry) -> OxCarry:
    """``OXLAYER`` INTEGR: ``OX* += DLTOX*``, ``DLTOX* = 0`` (it reads nothing else).

    Source: DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/OXLAYER.for:437-465 (BSD-3).
    """
    z = jnp.zeros_like(carry.dltoxu)
    return carry._replace(
        oxu=carry.oxu + carry.dltoxu, oxh4=carry.oxh4 + carry.dltoxh4, oxn3=carry.oxn3 + carry.dltoxn3,
        dltoxu=z, dltoxh4=z, dltoxn3=z,
    )  # fmt: skip

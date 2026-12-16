"""The hourly weather of DSSAT-CSM v4.8.6.0 ``HMET`` (P16 ``forcing.hourly`` of a DSSAT day).

``WEATHR`` (``Weather/weathr.for:404-449``) calls ``SOLAR`` and then ``HMET``
(``Weather/HMET.for:39-130``) every day; ``HMET`` builds, for the 24 whole hours ``HS = 1 .. 24``:

* the sun position ``AZZON``, ``BETA`` (``HANG``, 198-229; ``BETA`` raised to 1 deg when positive);
* the air temperature ``TAIRHR`` (``HTEMP``, 261-304, Parton and Logan 1981: a sine from the minimum
  at sunrise + ``C`` to the maximum at noon + ``A`` + ``C``, then an exponential decay from the
  sunset temperature) and the growth temperature ``TGRO = TAIRHR``; their means ``TGROAV`` (24 hours)
  and ``TGRODY`` (the hours ``SNUP <= H <= SNDN``);
* the relative humidity ``RHUMHR = min(100 VPSAT(TDEW) / VPSAT(TAIRHR), 100)``;
* the wind ``WINDHR`` (``HWIND``, 582-609): a night value ``0.3 WMAX`` and a daytime sine;
* the global radiation ``RADHR`` (``HRAD``, 341-365: ``SINB (1 + 0.4 SINB) SRAD / ISINB``), its
  diffuse fractions ``FRDIFR``/``FRDIFP`` (``FRACD``, 391-468: a logistic in the hourly
  transmission ``RADHR / (S0N SINB)``, corrected for the sky's cloudiness ``CLOUDS`` of ``SOLAR``)
  and the PAR flux ``PARHR`` (``HPAR``, 516-555: ``RADHR PAR / SRAD``, or a factor of ``SRAD`` when
  the weather has no PAR); after the hours ``PAR = 2 SRAD`` where ``PAR <= 0`` (125-127).

The split (as :func:`agrijax.forcing.dssat_weather.hourly_mean_temperature_weights` does for
``TAVG``):

* :func:`hourly_geometry` (host side, NumPy float32, the reference's operation order) computes
  everything that does not depend on the weather values: ``DAYLEN``, ``HANG``, the ``SOLAR`` sums
  (``ISINB``, ``S0N``, the clear-sky radiation), the ``HTEMP`` shape factors (the daytime sine and
  the night decay of each hour), the radiation shape of ``HRAD``, the ``FRACD`` geometry, the
  ``HWIND`` sine and the hour masks;
* :func:`dssat_hourly_weather` (JAX, pure, vectorised over days and hours) combines them with the
  daily ``TMAX``, ``TMIN``, ``SRAD``, ``PAR``, ``TDEW`` and ``WINDSP`` into a
  :class:`~agrijax.iface.surface.DssatHourlyWeather`, inside the traced program, so gradients of
  anything downstream reach the daily weather through the hourly drivers. The sums over the hours
  are taken hour by hour, as the reference does.

``TDEW`` follows ``weathr.for:422-436``: the file's ``TDEW``; else, with a relative humidity
``RHUM > 0.01``, ``CALC_TDEW(TMIN, RHUM)`` (``HMET.for:700-748``); else ``TMIN``
(:func:`dew_point_source`). ``WINDSP`` is the wind run at 2 m that ``SPAM`` reads
(:func:`~agrijax.forcing.dssat_weather.wind_at_2m`); ``HMET`` scales it by
``(REFHT / WINDHT)^0.2`` (line 71).

The season initialisation (``WEATHR`` SEASINIT) runs ``HMET`` on the simulation start day's weather
with the day length, declination, sunrise and sunset of the first simulated day (measured on the
instrumented reference runs): pass that day's :class:`~agrijax.forcing.dssat_weather.SunTimes` as
``sun`` to :func:`hourly_geometry` for the start day.

Every number is a field of :class:`HourlyCoefficients` (``HMET.for`` / ``SOLAR.for`` line and
statement) or of :class:`~agrijax.forcing.dssat_weather.DailyWeatherCoefficients` (``DAYLEN`` and
``HTEMP``). Translated from the DSSAT-CSM v4.8.6.0 source (BSD-3), cited by file, line and routine;
Parton, W.J. and Logan, J.A. (1981), Agric. Meteorol. 23, 205-216.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from jaxtyping import Array

from agrijax.core.coefficients import Coefficients, Provenance, coef, numerical_guard
from agrijax.core.grad import _divide, safe_div
from agrijax.core.state import Forcing, field
from agrijax.iface.surface import DssatHourlyWeather

from .dssat_weather import DSSAT486_WEATHER, DailyWeatherCoefficients, SunTimes, daylength486

__all__ = [
    "DEW_FROM_RHUM",
    "DEW_FROM_TDEW",
    "DEW_FROM_TMIN",
    "DSSAT486_HOURLY",
    "HourlyCoefficients",
    "HourlyGeometry",
    "dew_point_source",
    "dssat_hourly_weather",
    "hourly_geometry",
    "tav_tamp_defaults",
]

REF = "dssat-4.8.6.0"
HMET_FOR = "Weather/HMET.for"
SOLAR_FOR = "Weather/SOLAR.for"
IPWTH_FOR = "Weather/IPWTH_alt.for"
_CONST = "constant of the reference arithmetic, not calibrated"
_F = np.float32

#: :func:`dew_point_source` codes: the file's ``TDEW``, ``CALC_TDEW(TMIN, RHUM)``, ``TMIN``
DEW_FROM_TDEW, DEW_FROM_RHUM, DEW_FROM_TMIN = 0, 1, 2


def _p(file_line: str, routine: str, statement: str, **kw: Any) -> Provenance:
    return Provenance.at(REF, file_line, routine=routine, statement=statement, **kw)


class HourlyCoefficients(Coefficients):
    """The numbers of ``HMET``, ``HANG``, ``HRAD``, ``FRACD``, ``HPAR``, ``HWIND``, ``VPSAT``,
    ``CALC_TDEW`` and ``SOLAR`` (``DAYLEN`` and ``HTEMP`` are in
    :class:`~agrijax.forcing.dssat_weather.DailyWeatherCoefficients`)."""

    # ---- HANG
    pi: float = coef(
        3.14159,
        "-",
        "value of pi of HANG, HRAD, FRACD, HWIND and SOLAR",
        _p(f"{HMET_FOR}:206", "HANG", "PARAMETER (PI=3.14159, RAD=PI/180.)", note=_CONST),
        calibrate=False,
    )
    deg_per_half_turn: float = coef(
        180.0,
        "deg",
        "degrees in pi radians (RAD = PI/180)",
        _p(f"{HMET_FOR}:206", "HANG", "PARAMETER (PI=3.14159, RAD=PI/180.)", note=_CONST),
        calibrate=False,
    )
    noon: float = coef(
        12.0,
        "h",
        "solar noon of the hour angle, and the hours of half a turn",
        _p(f"{HMET_FOR}:213", "HANG", "HANGL = (HS-12.0)*PI/12.0", note=_CONST),
        calibrate=False,
    )
    beta_positive: float = coef(
        1.0e-4,
        "deg",
        "solar elevation above which it is raised to beta_min",
        _p(f"{HMET_FOR}:224", "HANG", "IF (BETA .GT. 1.E-4) THEN"),
        calibrate=False,
    )
    beta_min: float = coef(
        1.0,
        "deg",
        "least solar elevation of an hour with the sun above the horizon",
        _p(f"{HMET_FOR}:225", "HANG", "BETA = MAX(BETA, 1.0)"),
    )
    # ---- HMET: humidity, means, PAR
    percent: float = coef(
        100.0,
        "%",
        "relative humidity of saturation (RH = 100 VPSAT(TDEW) / VPSAT(T)), also its cap",
        _p(f"{HMET_FOR}:88", "HMET", "RH = VPSAT(TDEW) / VPSAT(TAIRHR(H)) * 100.0", note=_CONST),
        calibrate=False,
    )
    par_per_srad: float = coef(
        2.0,
        "-",
        "daily PAR in mol MJ-1 of daily radiation where the weather has no PAR (the unit grammar has no mol)",
        _p(f"{HMET_FOR}:126", "HMET", "PAR = 2.0 * SRAD"),
    )
    # ---- HRAD
    rad_sinb: float = coef(
        0.4,
        "-",
        "weight of SINB in the hourly radiation shape SINB (1 + 0.4 SINB)",
        _p(f"{HMET_FOR}:358", "HRAD", "RADHR = SINB * (1.0+0.4*SINB) * SRAD*1.0E6 / ISINB"),
    )
    j_per_mj: float = coef(
        1.0e6,
        "J MJ-1",
        "joules per megajoule",
        _p(f"{HMET_FOR}:358", "HRAD", "RADHR = SINB * (1.0+0.4*SINB) * SRAD*1.0E6 / ISINB", note=_CONST),
        calibrate=False,
    )
    # ---- FRACD
    amtrh_max: float = coef(
        5.0,
        "-",
        "hourly transmission at and above which the diffuse fraction is frdfh_base",
        _p(f"{HMET_FOR}:435", "FRACD", "IF(AMTRH .LT. 5.0) THEN", note="overflow guard of the reference"),
        calibrate=False,
    )
    frdfh_base: float = coef(
        0.156,
        "-",
        "diffuse fraction at a clear sky (lower asymptote of the logistic)",
        _p(f"{HMET_FOR}:436", "FRACD", "FRDFH = 0.156 + (0.86/(1.0+EXP(11.1*(AMTRH - 0.53))))"),
    )
    frdfh_amplitude: float = coef(
        0.86,
        "-",
        "amplitude of the logistic diffuse fraction",
        _p(f"{HMET_FOR}:436", "FRACD", "FRDFH = 0.156 + (0.86/(1.0+EXP(11.1*(AMTRH - 0.53))))"),
    )
    frdfh_slope: float = coef(
        11.1,
        "-",
        "slope of the logistic diffuse fraction in the hourly transmission",
        _p(f"{HMET_FOR}:436", "FRACD", "FRDFH = 0.156 + (0.86/(1.0+EXP(11.1*(AMTRH - 0.53))))"),
    )
    frdfh_mid: float = coef(
        0.53,
        "-",
        "hourly transmission at the midpoint of the logistic diffuse fraction",
        _p(f"{HMET_FOR}:436", "FRACD", "FRDFH = 0.156 + (0.86/(1.0+EXP(11.1*(AMTRH - 0.53))))"),
    )
    right_angle: float = coef(
        90.0,
        "deg",
        "zenith angle = 90 - BETA",
        _p(f"{HMET_FOR}:408", "FRACD", "COS90B = COS(RAD*(90.0-BETA))", note=_CONST),
        calibrate=False,
    )
    par_diffuse_cloud: float = coef(
        0.3,
        "-",
        "increase of the PAR diffuse fraction over the global one per unit clear sky",
        _p(f"{HMET_FOR}:458", "FRACD", "FRDIFP = (1.0+0.3*(1.0-CLOUDS)) * FRDIFR"),
    )
    # ---- HPAR
    par_min: float = coef(
        1.0e-4,
        "-",
        "daily PAR in mol m-2 d-1 above which the weather's PAR is used (the unit grammar has no mol)",
        _p(f"{HMET_FOR}:538", "HPAR", "IF (PAR .GT. 1.E-4) THEN"),
        calibrate=False,
    )
    parfac_base: float = coef(
        0.43,
        "-",
        "PAR energy fraction of the global radiation at high radiation",
        _p(f"{HMET_FOR}:545", "HPAR", "PARFAC = (0.43 + 0.12*EXP(-SRAD/2.8)) * PARQC"),
    )
    parfac_amplitude: float = coef(
        0.12,
        "-",
        "increase of the PAR fraction at low radiation",
        _p(f"{HMET_FOR}:545", "HPAR", "PARFAC = (0.43 + 0.12*EXP(-SRAD/2.8)) * PARQC"),
    )
    parfac_srad_scale: float = coef(
        2.8,
        "MJ m-2 d-1",
        "daily radiation scale of the PAR fraction's decrease",
        _p(f"{HMET_FOR}:545", "HPAR", "PARFAC = (0.43 + 0.12*EXP(-SRAD/2.8)) * PARQC"),
    )
    parqc: float = coef(
        4.6,
        "-",
        "photon content of PAR energy (PARQC) in umol J-1 (the unit grammar has no mol)",
        _p(f"{HMET_FOR}:523", "HPAR", "PARAMETER (PARQC=4.6)"),
    )
    # ---- HWIND and the wind of HMET
    wind_km_d_per_m_s: float = coef(
        86.4,
        "(km d-1) (m s-1)-1",
        "km d-1 of wind run per m s-1",
        _p(f"{HMET_FOR}:71", "HMET", "WINDAV = WINDSP / 86.4 * (REFHT/WINDHT)**0.2", note=_CONST),
        calibrate=False,
    )
    wind_ref_exponent: float = coef(
        0.2,
        "-",
        "exponent of the wind profile from WINDHT to the reference height REFHT",
        _p(f"{HMET_FOR}:71", "HMET", "WINDAV = WINDSP / 86.4 * (REFHT/WINDHT)**0.2"),
    )
    wind_night: float = coef(
        0.3,
        "-",
        "night wind as a fraction of the daily maximum (WNIGHT)",
        _p(f"{HMET_FOR}:595", "HWIND", "WNIGHT = 0.3"),
    )
    wind_day_hours: float = coef(
        48.0,
        "h",
        "twice the hours of a day: the daytime sine averages half its maximum over DAYL",
        _p(f"{HMET_FOR}:596", "HWIND", "WMAX = WINDAV / (WNIGHT+(1.0-WNIGHT)*DAYL/48.0)", note=_CONST),
        calibrate=False,
    )
    wind_turn: float = coef(
        2.0,
        "-",
        "multiple of pi of the daytime wind sine",
        _p(f"{HMET_FOR}:600", "HWIND", "T = 2.0*PI*(HS-SNUP)/(SNDN-SNUP) + 1.5*PI", note=_CONST),
        calibrate=False,
    )
    wind_phase: float = coef(
        1.5,
        "-",
        "phase (multiple of pi) of the daytime wind sine: its minimum at sunrise",
        _p(f"{HMET_FOR}:600", "HWIND", "T = 2.0*PI*(HS-SNUP)/(SNDN-SNUP) + 1.5*PI", note=_CONST),
        calibrate=False,
    )
    wind_half: float = coef(
        2.0,
        "-",
        "the daytime wind rises by half the sine's range (1 + SIN(T)) / 2",
        _p(
            f"{HMET_FOR}:601",
            "HWIND",
            "WINDHR = WMAX*WNIGHT + (1.0-WNIGHT) * WMAX/2.0 * (1.0+SIN(T))",
            note=_CONST,
        ),
        calibrate=False,
    )
    # ---- VPSAT
    vpsat_a: float = coef(
        610.78,
        "Pa",
        "saturation vapour pressure at 0 degC",
        _p(f"{HMET_FOR}:643", "VPSAT", "VPSAT = 610.78 * EXP(17.269*T/(T+237.30))"),
    )
    vpsat_b: float = coef(
        17.269,
        "-",
        "numerator coefficient of the saturation vapour pressure exponent",
        _p(f"{HMET_FOR}:643", "VPSAT", "VPSAT = 610.78 * EXP(17.269*T/(T+237.30))"),
    )
    vpsat_c: float = coef(
        237.30,
        "degC",
        "temperature offset of the saturation vapour pressure exponent",
        _p(f"{HMET_FOR}:643", "VPSAT", "VPSAT = 610.78 * EXP(17.269*T/(T+237.30))"),
    )
    # ---- CALC_TDEW
    tdew_a: float = coef(
        0.61078,
        "kPa",
        "saturation vapour pressure at 0 degC of CALC_TDEW",
        _p(f"{HMET_FOR}:720", "CALC_TDEW", "a = 0.61078"),
    )
    tdew_b: float = coef(
        17.269,
        "-",
        "numerator coefficient of CALC_TDEW",
        _p(f"{HMET_FOR}:725", "CALC_TDEW", "b = 17.269"),
    )
    tdew_c: float = coef(
        237.3,
        "degC",
        "temperature offset of CALC_TDEW",
        _p(f"{HMET_FOR}:730", "CALC_TDEW", "c = 237.3"),
    )
    tdew_percent: float = coef(
        100.0,
        "%",
        "percent of the relative humidity of CALC_TDEW",
        _p(f"{HMET_FOR}:733", "CALC_TDEW", "ea = RHUM/100. * es", note=_CONST),
        calibrate=False,
    )
    rhum_min: float = coef(
        0.01,
        "%",
        "relative humidity above which a missing TDEW is computed from it (else TDEW = TMIN)",
        _p("Weather/weathr.for:429", "WEATHR", "IF (RHUM .GT. 0.01) THEN"),
        calibrate=False,
    )
    tdew_missing: float = coef(
        -90.0,
        "degC",
        "TDEW at or below which the weather has none",
        _p("Weather/weathr.for:423", "WEATHR", "IF (TDEW <= -90.)  THEN"),
        calibrate=False,
    )
    # ---- SOLAR
    seconds_per_hour: float = coef(
        3600.0,
        "s h-1",
        "seconds per hour of the daily sums of SINB",
        _p(
            f"{SOLAR_FOR}:44",
            "SOLAR",
            "DSINB = 3600.0 * (DAYL*SSIN + 24.0/PI*CCOS*SQRT(1.0-SOC**2))",
            note=_CONST,
        ),
        calibrate=False,
    )
    day_hours: float = coef(
        24.0,
        "h",
        "hours of a day in the daily sums of SINB",
        _p(
            f"{SOLAR_FOR}:44",
            "SOLAR",
            "DSINB = 3600.0 * (DAYL*SSIN + 24.0/PI*CCOS*SQRT(1.0-SOC**2))",
            note=_CONST,
        ),
        calibrate=False,
    )
    solar_constant: float = coef(
        1368.0,
        "W m-2",
        "solar constant (S0N = SC)",
        _p(f"{SOLAR_FOR}:31", "SOLAR", "PARAMETER (AMTRCS=0.77, PI = 3.14159, RAD = PI/180.0, SC=1368.0)"),
    )
    clear_transmission: float = coef(
        0.77,
        "-",
        "atmospheric transmission of a clear sky (AMTRCS)",
        _p(f"{SOLAR_FOR}:31", "SOLAR", "PARAMETER (AMTRCS=0.77, PI = 3.14159, RAD = PI/180.0, SC=1368.0)"),
    )
    mj_per_j: float = coef(
        1.0e-6,
        "MJ J-1",
        "megajoules per joule",
        _p(f"{SOLAR_FOR}:61", "SOLAR", "SCLEAR = AMTRCS * S0D * 1.E-6", note=_CONST),
        calibrate=False,
    )
    isinb_sinb: float = coef(
        0.4,
        "-",
        "weight of SINB in the daily integral ISINB of SINB (1 + 0.4 SINB)",
        _p(f"{SOLAR_FOR}:72", "SOLAR", "ISINB = 3600.0 * (DAYL*(SSIN+0.4*(SSIN**2+0.5*CCOS**2)) +"),
    )
    isinb_ccos: float = coef(
        0.5,
        "-",
        "mean of cos^2 of the hour angle over a day, in ISINB",
        _p(
            f"{SOLAR_FOR}:72",
            "SOLAR",
            "ISINB = 3600.0 * (DAYL*(SSIN+0.4*(SSIN**2+0.5*CCOS**2)) +",
            note=_CONST,
        ),
        calibrate=False,
    )
    isinb_cross: float = coef(
        1.5,
        "-",
        "factor of the cross term 2 SSIN CCOS cos(h) of SINB^2 integrated over the day, in ISINB",
        _p(f"{SOLAR_FOR}:73", "SOLAR", "24.0/PI*CCOS*(1.0+1.5*0.4*SSIN)*SQRT(1.0-SOC**2))", note=_CONST),
        calibrate=False,
    )
    # ---- IPWTH defaults
    refht_default: float = coef(
        1.5,
        "m",
        "reference height of the hourly wind where the weather file gives none",
        _p(f"{IPWTH_FOR}:449", "IPWTH", "IF (REFHT <= 0.) REFHT = 1.5"),
        calibrate=False,
    )
    windht_default: float = coef(
        2.0,
        "m",
        "wind measurement height where the weather file gives none",
        _p(f"{IPWTH_FOR}:450", "IPWTH", "IF (WINDHT <= 0.) WINDHT = 2.0"),
        calibrate=False,
    )
    tav_default: float = coef(
        20.0,
        "degC",
        "annual mean air temperature TAV where the weather file gives none or a value <= 0",
        _p(f"{IPWTH_FOR}:462", "IPWTH", "TAV = 20.0", note="applied by IPWTH for TAV .LE. 0.0 (:460)"),
    )
    tamp_default: float = coef(
        5.0,
        "degC",
        "annual temperature amplitude TAMP where the weather file gives none or a value <= 0",
        _p(f"{IPWTH_FOR}:475", "IPWTH", "TAMP = 5.0", note="applied by IPWTH for TAMP .LE. 0.0 (:473)"),
    )


#: the DSSAT-CSM v4.8.6.0 values of :class:`HourlyCoefficients`
DSSAT486_HOURLY = HourlyCoefficients()

_DH = ("T", "hour")

#: floors that keep the traced arithmetic finite where the reference's own branches never go
_TDEN_MIN = numerical_guard(
    "dssat_hourly.tden_min", 1.0e-6, "floor of T + 237.3 in VPSAT / CALC_TDEW (T > -237 degC for any weather)"
)
_RATIO_MIN = numerical_guard(
    "dssat_hourly.ratio_min",
    1.0e-30,
    "floor of the CALC_TDEW logarithm's argument (used only for RHUM > 0.01)",
)


class HourlyGeometry(Forcing):
    """The weather-independent part of ``HMET`` for each day and hour (:func:`hourly_geometry`):
    float32 values in the reference's arithmetic. Masks are 0/1."""

    dayl: np.ndarray = field(unit="h", dims=("T",), fortran_name="DAYL", description="day length")
    snup: np.ndarray = field(unit="h", dims=("T",), fortran_name="SNUP", description="time of sunrise")
    sndn: np.ndarray = field(unit="h", dims=("T",), fortran_name="SNDN", description="time of sunset")
    azzon: np.ndarray = field(unit="deg", dims=_DH, fortran_name="AZZON", description="solar azimuth (HANG)")
    beta: np.ndarray = field(unit="deg", dims=_DH, fortran_name="BETA", description="solar elevation (HANG)")
    sun: np.ndarray = field(
        unit="-",
        dims=_DH,
        description="1 for an hour strictly between sunrise and sunset (HRAD/FRACD/HPAR/HWIND)",
    )
    warm: np.ndarray = field(
        unit="-",
        dims=_DH,
        description="1 for an hour on the daytime temperature sine (HTEMP: SNUP + C <= HS <= SNDN)",
    )
    daytime: np.ndarray = field(unit="-", dims=_DH, description="1 for an hour of TDAY (SNUP <= H <= SNDN)")
    nday: np.ndarray = field(unit="-", dims=("T",), fortran_name="NDAY", description="hours of TDAY")
    sin_day: np.ndarray = field(
        unit="-", dims=_DH, description="daytime temperature shape SIN(T) of the hour (HTEMP)"
    )
    sin_sunset: np.ndarray = field(
        unit="-", dims=("T",), description="temperature shape SIN(T) at sunset (HTEMP)"
    )
    night_decay: np.ndarray = field(
        unit="-", dims=_DH, description="night decay EXP(-B T / HDECAY) of the hour (HTEMP)"
    )
    exp_b: np.ndarray = field(unit="-", dims=(), description="EXP(-B) of HTEMP")
    rad_shape: np.ndarray = field(unit="-", dims=_DH, description="SINB (1 + 0.4 SINB) of the hour (HRAD)")
    isinb: np.ndarray = field(
        unit="s", dims=("T",), fortran_name="ISINB", description="daily integral of SINB (1 + 0.4 SINB)"
    )
    s0: np.ndarray = field(
        unit="W m-2", dims=_DH, description="extraterrestrial radiation on the horizontal S0N SINB (FRACD)"
    )
    cos90b_sq: np.ndarray = field(unit="-", dims=_DH, description="COS(90 - BETA)**2 (FRACD)")
    cosb_cube: np.ndarray = field(unit="-", dims=_DH, description="COS(BETA)**3 (FRACD)")
    sclear: np.ndarray = field(
        unit="MJ m-2 d-1", dims=("T",), fortran_name="SCLEAR", description="clear-sky daily radiation"
    )
    wind_den: np.ndarray = field(
        unit="-",
        dims=("T",),
        description="WNIGHT + (1 - WNIGHT) DAYL / 48: daily mean wind over WMAX (HWIND)",
    )
    sin_wind: np.ndarray = field(
        unit="-", dims=_DH, description="daytime wind shape SIN(T) of the hour (HWIND)"
    )
    wind_ratio: np.ndarray = field(unit="-", dims=(), description="(REFHT / WINDHT)**0.2 of the site")


def _rn(fn: Any, x: Any) -> np.ndarray:
    """A float32 transcendental rounded to nearest: evaluated in float64, rounded once."""
    return np.asarray(fn(np.asarray(x, dtype=np.float64))).astype(_F)


def hourly_geometry(
    doy: Any,
    xlat: Any,
    refht: float | None = None,
    windht: float | None = None,
    c: HourlyCoefficients = DSSAT486_HOURLY,
    w: DailyWeatherCoefficients = DSSAT486_WEATHER,
    *,
    sun: SunTimes | None = None,
) -> HourlyGeometry:
    """Host-side: the weather-independent part of ``HMET`` for days of year ``doy`` at latitude
    ``xlat`` [deg] (the weather file's ``LAT``), with the file's wind heights ``refht`` and
    ``windht`` [m] (``None`` or <= 0: the ``IPWTH`` defaults 1.5 and 2.0): ``DAYLEN``
    (:func:`~agrijax.forcing.dssat_weather.daylength486`), ``HANG``, the ``SOLAR`` sums and the
    hourly shapes of ``HTEMP``, ``HRAD``, ``FRACD`` and ``HWIND``, in float32 in the reference's
    operation order (transcendentals in float64, rounded once). ``sun`` replaces ``DAYLEN``'s day
    length, declination, sunrise and sunset (a weather modification of the day length, ``WTHMOD``)."""
    f = _F
    sunt = daylength486(doy, xlat, w) if sun is None else sun
    dayl, dec, snup, sndn = sunt.dayl, sunt.dec, sunt.snup, sunt.sndn
    n = dayl.shape[0]
    lat = np.asarray(xlat, dtype=np.float64).astype(f)
    pi = f(c.pi)
    rad = f(pi / f(c.deg_per_half_turn))
    ts = int(w.hours)
    tincr = f(f(w.day_hours) / f(ts))
    hs = (np.arange(1, ts + 1, dtype=f) * tincr).astype(f)[None, :]  # HS = REAL(H) * TINCR
    col = lambda x: np.asarray(x, dtype=f)[:, None]  # noqa: E731

    # HANG (HMET.for 211-226)
    sin_dec, cos_dec = _rn(np.sin, rad * dec), _rn(np.cos, rad * dec)
    ssin = (sin_dec * _rn(np.sin, rad * lat)).astype(f)
    ccos = (cos_dec * _rn(np.cos, rad * lat)).astype(f)
    noon = f(c.noon)
    hangl = ((hs - noon) * pi / noon).astype(f)
    betas = np.clip(col(ssin) + col(ccos) * _rn(np.cos, hangl), f(-1.0), f(1.0)).astype(f)
    beta_r = _rn(np.arcsin, betas)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinas = (col(cos_dec) * _rn(np.sin, hangl) / _rn(np.cos, beta_r)).astype(f)
    sinas = np.clip(sinas, f(-1.0), f(1.0)).astype(f)
    azzon = (_rn(np.arcsin, sinas) / rad).astype(f)
    beta = (beta_r / rad).astype(f)
    beta = np.where(beta > f(c.beta_positive), np.maximum(beta, f(c.beta_min)), beta).astype(f)

    # SOLAR (SOLAR.for 38-73)
    soc = np.clip(ssin / ccos, f(-1.0), f(1.0)).astype(f)
    sq = _rn(np.sqrt, f(1.0) - soc * soc)
    s0n = f(c.solar_constant)
    hr = f(c.seconds_per_hour)
    k24 = f(f(c.day_hours) / pi)
    dsinb = (hr * (dayl * ssin + k24 * ccos * sq)).astype(f)
    s0d = (s0n * dsinb).astype(f)
    sclear = (f(c.clear_transmission) * s0d * f(c.mj_per_j)).astype(f)
    a4 = f(c.isinb_sinb)
    isinb = (
        hr
        * (
            dayl * (ssin + a4 * (ssin * ssin + f(c.isinb_ccos) * (ccos * ccos)))
            + k24 * ccos * (f(1.0) + f(c.isinb_cross) * a4 * ssin) * sq
        )
    ).astype(f)

    # HRAD / FRACD (HMET.for 352-358, 403-408): the sun is up strictly between SNUP and SNDN
    up = ((hs > col(snup)) & (hs < col(sndn))).astype(f)
    sinb = _rn(np.sin, rad * beta)
    cosb = _rn(np.cos, rad * beta)
    cos90b = _rn(np.cos, rad * (f(c.right_angle) - beta))
    rad_shape = (sinb * (f(1.0) + f(c.rad_sinb) * sinb)).astype(f)
    s0 = (s0n * sinb).astype(f)
    cos90b_sq = (cos90b * cos90b).astype(f)
    cosb_cube = (cosb * cosb * cosb).astype(f)

    # HTEMP (HMET.for 276-301; as forcing/dssat_weather.hourly_mean_temperature)
    a, b, cc = f(w.tmax_lag), f(w.night_decay), f(w.tmin_lag)
    half_pi = f(f(w.quarter_turn) * pi)
    tmn = (snup + cc).astype(f)
    tmx = (tmn + dayl / f(w.halves) + a).astype(f)
    sin_sunset = _rn(np.sin, (half_pi * (sndn - tmn) / (tmx - tmn)).astype(f))
    exp_b = _rn(np.exp, -b)
    hdecay = (f(w.day_hours) + cc - dayl).astype(f)
    warm = ((hs >= col(snup + cc)) & (hs <= col(sndn))).astype(f)
    sin_day = _rn(np.sin, (half_pi * (hs - col(tmn)) / col(tmx - tmn)).astype(f))
    tnight = np.where(
        hs < col(snup + cc), (f(w.day_hours) + hs - col(sndn)).astype(f), (hs - col(sndn)).astype(f)
    )
    night_decay = _rn(np.exp, (-b * tnight / col(hdecay)).astype(f))

    # TDAY hours (HMET.for 109): H .GE. SNUP .AND. H .LE. SNDN, with H the integer hour
    daytime = ((hs >= col(snup)) & (hs <= col(sndn))).astype(f)

    # HWIND (HMET.for 71, 595-601)
    wh = f(windht) if windht is not None and windht > 0 else f(c.windht_default)
    rh = f(refht) if refht is not None and refht > 0 else f(c.refht_default)
    wind_ratio = _rn(lambda x: np.power(x, np.float64(f(c.wind_ref_exponent))), rh / wh)
    wn = f(c.wind_night)
    wind_den = (wn + (f(1.0) - wn) * dayl / f(c.wind_day_hours)).astype(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        targ = (f(c.wind_turn) * pi * (hs - col(snup)) / col(sndn - snup) + f(c.wind_phase) * pi).astype(f)
    sin_wind = np.where(up > 0, _rn(np.sin, np.where(up > 0, targ, f(0.0))), f(0.0)).astype(f)

    shape = (n, ts)
    full = lambda x: np.broadcast_to(np.asarray(x, dtype=f), shape).copy()  # noqa: E731
    return HourlyGeometry(
        dayl=dayl,
        snup=snup,
        sndn=sndn,
        azzon=full(azzon),
        beta=full(beta),
        sun=full(up),
        warm=full(warm),
        daytime=full(daytime),
        nday=daytime.sum(axis=1).astype(f),
        sin_day=full(sin_day),
        sin_sunset=sin_sunset,
        night_decay=full(night_decay),
        exp_b=np.asarray(exp_b, dtype=f),
        rad_shape=full(rad_shape),
        isinb=isinb,
        s0=full(s0),
        cos90b_sq=full(cos90b_sq),
        cosb_cube=full(cosb_cube),
        sclear=sclear,
        wind_den=wind_den,
        sin_wind=full(sin_wind),
        wind_ratio=np.asarray(wind_ratio, dtype=f),
    )


def tav_tamp_defaults(
    tav: float | None, tamp: float | None, c: HourlyCoefficients = DSSAT486_HOURLY
) -> tuple[float, float]:
    """Host-side: the ``TAV`` and ``TAMP`` [degC] of a weather file header as ``IPWTH`` passes them to
    ``STEMP`` (``IPWTH_alt.for:460-475``): a missing value or one ``<= 0`` becomes
    :attr:`HourlyCoefficients.tav_default` / :attr:`~HourlyCoefficients.tamp_default` (20 and 5 degC).
    The values go to :class:`~agrijax.processes.soil_heat.SoilTempParams` ``tav`` / ``tamp``."""

    def pick(v: float | None, default: float) -> float:
        return float(v) if v is not None and float(v) > 0.0 else float(default)

    return pick(tav, c.tav_default), pick(tamp, c.tamp_default)


def dew_point_source(tdew: Any, rhum: Any = None, c: HourlyCoefficients = DSSAT486_HOURLY) -> np.ndarray:
    """Host-side: where ``HMET``'s ``TDEW`` comes from on each day (``weathr.for:422-436``):
    :data:`DEW_FROM_TDEW` for a file ``TDEW`` above -90 degC, else :data:`DEW_FROM_RHUM` for a
    relative humidity above 0.01 %, else :data:`DEW_FROM_TMIN` (``NaN`` = missing)."""
    td = np.asarray(tdew, dtype=np.float64)
    rh = np.full(td.shape, np.nan) if rhum is None else np.asarray(rhum, dtype=np.float64)
    has_td = np.isfinite(td) & (td > c.tdew_missing)
    has_rh = np.isfinite(rh) & (rh > c.rhum_min)
    return np.where(has_td, DEW_FROM_TDEW, np.where(has_rh, DEW_FROM_RHUM, DEW_FROM_TMIN)).astype(np.int32)


def _vpsat(t: Array, c: HourlyCoefficients) -> Array:
    """``VPSAT`` [Pa] (``HMET.for:643``); the denominator is kept away from 0 (``T > -237`` degC
    for any weather, so the guard never acts)."""
    return c.vpsat_a * jnp.exp(c.vpsat_b * t / jnp.maximum(t + c.vpsat_c, _TDEN_MIN))


def _calc_tdew(tmin: Array, rhum: Array, c: HourlyCoefficients) -> Array:
    """``CALC_TDEW(TMIN, RHUM)`` [degC] (``HMET.for:732-735``); the logarithm's argument is kept
    positive (used only for ``RHUM > 0.01``)."""
    es = c.tdew_a * jnp.exp(c.tdew_b * tmin / jnp.maximum(tmin + c.tdew_c, _TDEN_MIN))
    ea = rhum / c.tdew_percent * es
    lg = jnp.log(jnp.maximum(ea / c.tdew_a, _RATIO_MIN))
    return (c.tdew_c * lg) / (c.tdew_b - lg)


def dssat_hourly_weather(
    geom: HourlyGeometry,
    tmax: ArrayLike,
    tmin: ArrayLike,
    srad: ArrayLike,
    par: ArrayLike,
    tdew: ArrayLike,
    windsp: ArrayLike,
    *,
    rhum: ArrayLike | None = None,
    dew_source: ArrayLike | None = None,
    c: HourlyCoefficients = DSSAT486_HOURLY,
) -> DssatHourlyWeather:
    """``HMET`` on the daily weather ``[n_day]`` (pure JAX, vectorised over days and hours; the
    dtype of ``tmax``): ``tmax``, ``tmin`` [degC], ``srad`` [MJ m-2 d-1], ``par`` [mol m-2 d-1;
    <= 0 or NaN: none], ``tdew`` [degC], ``windsp`` (the 2 m wind run of ``SPAM``) [km d-1], with
    ``geom`` from :func:`hourly_geometry` for the same days. ``dew_source`` (from
    :func:`dew_point_source`; default: every day the given ``tdew``) picks ``TDEW``, ``CALC_TDEW(
    TMIN, rhum)`` or ``TMIN`` per day. The hourly sums are taken hour by hour in the reference's
    order. Every ``where`` has two finite branches.

    Source: DSSAT-CSM v4.8.6.0 Weather/HMET.for HMET (lines 39-130), HTEMP, HRAD, FRACD, HPAR,
    HWIND, VPSAT, CALC_TDEW; Weather/SOLAR.for SOLAR (CLOUDS, line 66); Weather/weathr.for:422-436
    (TDEW), BSD-3.
    """
    tmax = jnp.asarray(tmax)
    dt = tmax.dtype
    a = lambda x: jnp.asarray(x, dt)  # noqa: E731
    tmin, srad, windsp = a(tmin), a(srad), a(windsp)
    par = jnp.nan_to_num(a(par), nan=-1.0)
    g = {k: a(getattr(geom, k)) for k in geom.__dataclass_fields__}
    col = lambda x: x[..., None]  # noqa: E731

    # TDEW (weathr.for:422-436)
    td_file = jnp.nan_to_num(a(tdew), nan=0.0)
    if dew_source is None:
        td = td_file
    else:
        src = jnp.asarray(dew_source)
        rh_day = (
            jnp.nan_to_num(a(rhum), nan=c.tdew_percent)
            if rhum is not None
            else jnp.full_like(tmin, c.tdew_percent)
        )
        td = jnp.where(
            src == DEW_FROM_TDEW,
            td_file,
            jnp.where(src == DEW_FROM_RHUM, _calc_tdew(tmin, rh_day, c), tmin),
        )

    # HTEMP (HMET.for 276-301)
    tsndn = tmin + (tmax - tmin) * g["sin_sunset"]
    tmini = _divide(tmin - tsndn * g["exp_b"], 1.0 - g["exp_b"])  # pyright: ignore[reportArgumentType]
    t_day = col(tmin) + col(tmax - tmin) * g["sin_day"]
    t_night = col(tmini) + col(tsndn - tmini) * g["night_decay"]
    tairhr = jnp.where(g["warm"] > 0, t_day, t_night)

    # humidity (HMET.for 88-89)
    rh = _vpsat(col(td), c) / _vpsat(tairhr, c) * c.percent
    rhumhr = jnp.minimum(rh, c.percent)

    # SOLAR CLOUDS (SOLAR.for 65-69)
    sclear = g["sclear"]
    clouds = jnp.where(sclear > 0.0, jnp.clip(1.0 - safe_div(srad, sclear), 0.0, 1.0), 0.0)

    # HRAD (HMET.for 352-362)
    sun = g["sun"] > 0
    radhr = jnp.where(sun, safe_div(g["rad_shape"] * col(srad) * c.j_per_mj, col(g["isinb"])), 0.0)

    # FRACD (HMET.for 403-465)
    amtrh = safe_div(radhr, g["s0"])
    logistic = c.frdfh_base + c.frdfh_amplitude / (
        1.0 + jnp.exp(c.frdfh_slope * (jnp.minimum(amtrh, c.amtrh_max) - c.frdfh_mid))
    )
    frdfh = jnp.where(amtrh < c.amtrh_max, jnp.minimum(logistic, 1.0), c.frdfh_base)
    corr = col(1.0 - clouds) * g["cos90b_sq"] * g["cosb_cube"]
    sdf = radhr * frdfh / (1.0 + corr)
    frdifr = jnp.where(radhr > 0.0, safe_div(sdf, radhr), 0.0)
    frdifp = col(1.0 + c.par_diffuse_cloud * (1.0 - clouds)) * frdifr
    frdifr = jnp.where(sun, jnp.clip(frdifr, 0.0, 1.0), 1.0)
    frdifp = jnp.where(sun, jnp.clip(frdifp, 0.0, 1.0), 1.0)

    # HPAR (HMET.for 526-552)
    parfac = (c.parfac_base + c.parfac_amplitude * jnp.exp(-srad / c.parfac_srad_scale)) * c.parqc
    par_hr = jnp.where(col(par) > c.par_min, safe_div(radhr * col(par), col(srad)), radhr * col(parfac))
    parhr = jnp.where(sun, par_hr, 0.0)

    # HWIND (HMET.for 71, 595-606)
    windav = windsp / c.wind_km_d_per_m_s * g["wind_ratio"]
    wmax = safe_div(windav, g["wind_den"])
    w_night = col(wmax * c.wind_night)
    w_day = w_night + col((1.0 - c.wind_night) * wmax / c.wind_half) * (1.0 + g["sin_wind"])
    windhr = jnp.where(sun, w_day, w_night)

    # means, hour by hour (HMET.for 107-120)
    ts = tairhr.shape[-1]
    tsum = tairhr[..., 0]
    dsum = jnp.where(g["daytime"][..., 0] > 0, tairhr[..., 0], 0.0)
    for h in range(1, ts):
        tsum = tsum + tairhr[..., h]
        dsum = dsum + jnp.where(g["daytime"][..., h] > 0, tairhr[..., h], 0.0)
    tgroav = _divide(tsum, float(ts))  # a true division, as REAL(TS) in the reference
    tgrody = safe_div(dsum, g["nday"])

    # PAR after the hours (HMET.for 125-127)
    par_out = jnp.where(par <= 0.0, c.par_per_srad * srad, par)
    return DssatHourlyWeather(
        tairhr=tairhr,
        tgro=tairhr,
        radhr=radhr,
        parhr=parhr,
        frdifp=frdifp,
        frdifr=frdifr,
        azzon=g["azzon"],
        beta=g["beta"],
        rhumhr=rhumhr,
        windhr=windhr,
        tgroav=tgroav,
        tgrody=tgrody,
        par=par_out,
    )

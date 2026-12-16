"""The soil-heat slot of a DSSAT day: soil temperature on the DSSAT layers.

* :mod:`.stemp` - DSSAT-CSM ``STEMP`` / ``SOILT`` (``soil_heat/stemp@dssat-4.8.6.0:faithful``, day
  entry ``soil_heat.stemp``, own state at ``soil_heat``; reads the start-of-day layer water and the
  soil albedo record, writes :class:`~agrijax.iface.surface.DssatSoilTemperature` at
  ``iface.soil_temp_dssat``), run first in ``SPAM`` RATE so the crop reads today's temperatures.
* :mod:`.coefficients` - its labelled coefficients.

The RZWQM2 soil-heat slot contract (``HEATFX`` on the soil nodes, P14) is a different module; this
package does not implement it. The slot imports only :mod:`agrijax.core` and the port records
:mod:`agrijax.iface` (lint AJ008).
"""

from .coefficients import STEMP_COEFFICIENTS, StempCoefficients
from .stemp import (
    METHODS,
    SoilProfileSums,
    SoilTempParams,
    SoilTempState,
    SoilTempWeather,
    soilt,
    stemp_dssat486,
    stemp_initial,
    stemp_profile,
)

__all__ = [
    "METHODS",
    "STEMP_COEFFICIENTS",
    "SoilProfileSums",
    "SoilTempParams",
    "SoilTempState",
    "SoilTempWeather",
    "StempCoefficients",
    "soilt",
    "stemp_dssat486",
    "stemp_initial",
    "stemp_profile",
]

"""The processes of the soil-heat slot of a DSSAT day (``processes/soil_heat``)."""

from __future__ import annotations

#: every module of the package that defines processes
PROCESS_MODULES = ("agrijax.processes.soil_heat.stemp",)

EXPECTED = {
    "soil_heat/stemp@dssat-4.8.6.0:faithful": ("stemp_dssat486", "translated_bsd3", "dssat_layers"),
}

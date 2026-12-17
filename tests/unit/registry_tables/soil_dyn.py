"""The processes of the soil-property dynamics of a DSSAT day (``processes/soil_dyn``, ``SOILDYN``)."""

from __future__ import annotations

#: every module of the package that defines processes
PROCESS_MODULES = ("agrijax.processes.soil_dyn.process",)

EXPECTED = {
    "soil_dyn/som_rate@dssat-4.8.6.0:faithful": ("soildyn_som_rate", "translated_bsd3", "dssat_layers"),
    "soil_dyn/integr@dssat-4.8.6.0:faithful": ("soildyn_integr", "translated_bsd3", "dssat_layers"),
}

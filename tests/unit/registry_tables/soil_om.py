"""The processes of the CERES soil organic matter of a DSSAT day (``processes/soil_om``, ``SoilOrg``)."""

from __future__ import annotations

#: every module of the package that defines processes
PROCESS_MODULES = (
    "agrijax.processes.soil_om.init",
    "agrijax.processes.soil_om.model",
    "agrijax.processes.soil_om.integrate",
)

EXPECTED = {
    "soil_om/soilorg_init@dssat-4.8.6.0:faithful": ("soilorg_init", "translated_bsd3", "dssat_layers"),
    "soil_om/soilorg_rate@dssat-4.8.6.0:faithful": ("soilorg_rate", "translated_bsd3", "dssat_layers"),
    "soil_om/soilorg_integr@dssat-4.8.6.0:faithful": ("soilorg_integr", "translated_bsd3", "dssat_layers"),
}

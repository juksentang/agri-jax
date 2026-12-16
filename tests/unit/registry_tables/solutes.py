"""The processes of the inorganic soil nitrogen of a DSSAT day (``processes/solutes``, ``SoilNi``)."""

from __future__ import annotations

#: every module of the package that defines processes
PROCESS_MODULES = (
    "agrijax.processes.solutes.init",
    "agrijax.processes.solutes.model",
    "agrijax.processes.solutes.integrate",
)

EXPECTED = {
    "solutes/soilni_init@dssat-4.8.6.0:faithful": ("soilni_init", "translated_bsd3", "dssat_layers"),
    "solutes/soilni_rate@dssat-4.8.6.0:faithful": ("soilni_rate", "translated_bsd3", "dssat_layers"),
    "solutes/soilni_integr@dssat-4.8.6.0:faithful": ("soilni_integr", "translated_bsd3", "dssat_layers"),
}

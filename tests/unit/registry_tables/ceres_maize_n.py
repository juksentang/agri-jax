"""Registry table of the CERES-Maize plant nitrogen processes and the computed P10 producer."""

from __future__ import annotations

PROCESS_MODULES: tuple[str, ...] = (
    "agrijax.processes.crop.ceres_maize.n_tissue",
    "agrijax.processes.crop.ceres_maize.n_uptake",
    "agrijax.processes.crop.ceres_maize.roots_n",
    "agrijax.processes.n_supply.ceres_maize_nfacto",
)

EXPECTED: dict[str, tuple[str, str, str]] = {
    "crop/ceres_maize.n_conc@dssat-4.8.6.0:faithful": ("ceres_n_conc", "translated_bsd3", "point"),
    "crop/ceres_maize.n_tissue@dssat-4.8.6.0:faithful": ("ceres_n_tissue", "translated_bsd3", "point"),
    "crop/ceres_maize.n_floor@dssat-4.8.6.0:faithful": ("ceres_n_floor", "translated_bsd3", "point"),
    "crop/ceres_maize.n_uptake@dssat-4.8.6.0:faithful": ("ceres_n_uptake", "translated_bsd3", "dssat_layers"),
    "crop/ceres_maize.roots@dssat-4.8.6.0:port_soil_n": (
        "ceres_roots_soil_n",
        "translated_bsd3",
        "dssat_layers",
    ),
    "n_supply/ceres_maize_nfacto@dssat-4.8.6.0:faithful": ("ceres_maize_nfacto", "translated_bsd3", "point"),
}

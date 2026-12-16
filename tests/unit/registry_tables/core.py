"""The first processes of the package (the tables formerly in ``tests/unit/test_process_registry.py``):
the modules that define them and their keys."""

from __future__ import annotations

#: every module of the package that defines processes
PROCESS_MODULES = (
    "agrijax.processes.soil_water.richards",
    "agrijax.processes.water_supply.rootwu",
    "agrijax.processes.pet.daily",
    "agrijax.processes.pet.eop",
    "agrijax.processes.pet.spam_dssat",
    "agrijax.processes.soil_water.bucket_evap.process",
    "agrijax.processes.soil_water.bucket_evap.xtract",
    "agrijax.processes.soil_water.bucket_evap.albedo",
    "agrijax.processes.crop.ceres_maize.phenology",
    "agrijax.processes.crop.ceres_maize.growth",
    "agrijax.processes.crop.ceres_maize.roots",
    "agrijax.processes.crop.ceres_maize.model",
    "agrijax.processes.crop.ceres_maize.season",
    "agrijax.processes.crop.ceres_maize.smoothed",
    "agrijax.processes.n_supply.replay",
    "agrijax.models.tobacco_demo",
)

EXPECTED = {
    "soil_water/richards@rzwqm2-4.6:faithful": (
        "richards_redistribution",
        "reference_only_conventions",
        "rzwqm2_nodes",
    ),
    "water_supply/rootwu@dssat-4.8.6.0:faithful": ("rootwu_supply", "translated_bsd3", "dssat_layers"),
    "soil_water/tipping_bucket.rate@dssat-4.8.6.0:faithful": (
        "bucket_rate",
        "translated_bsd3",
        "dssat_layers",
    ),
    "soil_water/tipping_bucket.integrate@dssat-4.8.6.0:faithful": (
        "bucket_integrate",
        "translated_bsd3",
        "dssat_layers",
    ),
    "water_supply/forcing_replay@none:replay": ("ceres_water_replay", "equations_only", "dssat_layers"),
    "pet/asce_reference@asce-ewri-2005:faithful": ("pet_asce_reference", "equations_only", "point"),
    "crop_iface/eop_from_pet@rzwqm2-4.6:faithful": ("eop_from_pet", "reference_only_conventions", "point"),
    "pet/priestley_taylor@dssat-4.8.6.0:faithful": ("pet_priestley_taylor", "translated_bsd3", "point"),
    # DSSAT SPAM partition and soil / mulch evaporation
    "pet/spam_pse@dssat-4.8.6.0:faithful": ("spam_potential_soil_evaporation", "translated_bsd3", "point"),
    "pet/spam_trans@dssat-4.8.6.0:faithful": ("spam_potential_transpiration", "translated_bsd3", "point"),
    "soil_water/mulch_evap@dssat-4.8.6.0:faithful": ("soil_evaporation_mulch", "translated_bsd3", "point"),
    "soil_water/soilev@dssat-4.8.6.0:faithful": (
        "soil_evaporation_soilev",
        "translated_bsd3",
        "dssat_layers",
    ),
    "soil_water/esr_soilevap@dssat-4.8.6.0:faithful": (
        "soil_evaporation_esr",
        "translated_bsd3",
        "dssat_layers",
    ),
    # DSSAT day free run: XTRACT, the SOILDYN soil albedo, PETPT on the daily albedo
    "soil_water/xtract@dssat-4.8.6.0:faithful": ("spam_xtract", "translated_bsd3", "dssat_layers"),
    "soil_water/soil_albedo@dssat-4.8.6.0:faithful": ("soil_albedo_rate", "translated_bsd3", "point"),
    "pet/priestley_taylor@dssat-4.8.6.0:port_soil_albedo": (
        "spam_priestley_taylor",
        "translated_bsd3",
        "point",
    ),
    "crop/ceres_maize.phenology@dssat-4.8.6.0:faithful": (
        "ceres_phenology",
        "translated_bsd3",
        "dssat_layers",
    ),
    "crop/ceres_maize.stress@dssat-4.8.6.0:faithful": ("ceres_stress", "translated_bsd3", "dssat_layers"),
    "crop/ceres_maize.growth@dssat-4.8.6.0:faithful": ("ceres_growth", "translated_bsd3", "point"),
    "crop/ceres_maize.growth@dssat-4.8.6.0:nstress_replay": (
        "ceres_growth_nstress_replay",
        "translated_bsd3",
        "point",
    ),
    # the non-faithful smoothed phenology and its blended growth (gradient experiments)
    "crop/ceres_maize.phenology@dssat-4.8.6.0:alt_smoothed": (
        "ceres_phenology_smoothed",
        "translated_bsd3",
        "dssat_layers",
    ),
    "crop/ceres_maize.growth@dssat-4.8.6.0:alt_smoothed": (
        "ceres_growth_smoothed",
        "translated_bsd3",
        "point",
    ),
    "n_supply/forcing_replay@none:replay": ("crop_n_replay", "equations_only", "point"),
    "crop/ceres_maize.roots@dssat-4.8.6.0:faithful": ("ceres_roots", "translated_bsd3", "dssat_layers"),
    "crop/ceres_maize.publish@dssat-4.8.6.0:faithful": ("ceres_publish", "translated_bsd3", "dssat_layers"),
    "crop/ceres_maize.season_init@dssat-4.8.6.0:faithful": (
        "ceres_season_init",
        "translated_bsd3",
        "dssat_layers",
    ),
    "crop/tobacco_demo.calendar@none:demo": ("crop_calendar", "equations_only", "point"),
    "crop/tobacco_demo.leaves@none:demo": ("leaf_appearance_growth", "equations_only", "point"),
    "crop/tobacco_demo.management@none:demo": ("management", "equations_only", "point"),
}

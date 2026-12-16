"""Registry table of the soil mineral nitrogen replay (ports P19 and PN7)."""

from __future__ import annotations

PROCESS_MODULES: tuple[str, ...] = ("agrijax.processes.solutes.replay",)

EXPECTED: dict[str, tuple[str, str, str]] = {
    "solutes/forcing_replay@none:replay": ("soil_n_replay", "equations_only", "dssat_layers"),
}

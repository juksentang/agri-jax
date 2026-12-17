"""Registry table of the nitrogen day's processes: none registered (its two adapters,
``crop_iface/n_remap_in`` and ``crop_iface/publish_n_uptake`` of the shared soil side, and its ROOTWU on
the day's soil are unregistered assembly adapters, as the maize day's)."""

from __future__ import annotations

PROCESS_MODULES: tuple[str, ...] = (
    "agrijax.models.day_dssat486_n_adapters",
    "agrijax.models.day_dssat486_soil_n_adapters",
)

EXPECTED: dict[str, tuple[str, str, str]] = {}

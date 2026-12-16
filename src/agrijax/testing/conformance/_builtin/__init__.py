"""Conformance cases of the processes in this repository (synthetic inputs, no data).

One module per slot; each exposes ``cases() -> list[ConformanceCase]``. They live here, not in
``processes/<slot>/_conformance.py``, for two reasons: the source lint checks every function under
``processes/`` as a numerical kernel, so the literals of synthetic inputs would be AJ007 findings
there; and keeping them out of ``processes/`` keeps test inputs out of the slot packages and lets
the slot packages change without touching them. Discovery (:mod:`..discover`)
reads this list and the ``agrijax.conformance`` entry points through the same path.

A module may also define ``EXEMPT`` (registry key -> reason) for keys of its package that have no
case yet; :data:`..discover.EXEMPT` merges them. So a package that adds processes adds its own case
module (and its exemptions) and edits no shared list. A helper module of a provider that has no
cases of its own starts with an underscore.
"""

from __future__ import annotations

import pkgutil

#: the first case modules, in the order of the day (plant phase last); later ones are appended below
_ORDERED: tuple[str, ...] = (
    "agrijax.testing.conformance._builtin.pet",
    "agrijax.testing.conformance._builtin.soil_water",
    "agrijax.testing.conformance._builtin.soil_water_bucket",
    "agrijax.testing.conformance._builtin.water_supply",
    "agrijax.testing.conformance._builtin.n_supply",
    "agrijax.testing.conformance._builtin.crop",
    "agrijax.testing.conformance._builtin.grids",
    "agrijax.testing.conformance._builtin.dssat_evap",
    "agrijax.testing.conformance._builtin.day_dssat486",
    "agrijax.testing.conformance._builtin.dssat_day_free",
)

#: modules of this package that are not providers (no ``cases()``): helpers of a provider
_HELPERS: frozenset[str] = frozenset({"grid_remap"})


def _appended() -> tuple[str, ...]:
    """Every other module of this package, in name order: a package adding processes adds its own case
    module here and edits no list. Found without importing them (importing a provider registers its
    processes)."""
    known = {m.rsplit(".", 1)[1] for m in _ORDERED} | _HELPERS
    names = sorted(i.name for i in pkgutil.iter_modules(__path__) if i.name not in known)
    return tuple(f"{__name__}.{n}" for n in names if not n.startswith("_"))


#: the case modules of this repository: the ordered ones, then every other module in name order
MODULES: tuple[str, ...] = _ORDERED + _appended()

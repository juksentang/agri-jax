"""The extension point of the built-in conformance cases: the ordered case modules keep their cases and
their order, every other case module of ``_builtin`` is appended by name, and the exemptions of the
case modules merge into :data:`EXEMPT` (a key exempted twice is an error). No JAX run."""

from __future__ import annotations

import importlib
import pkgutil
import sys
import types

import pytest

from agrijax.testing.conformance import EXEMPT, builtin_cases

builtin = importlib.import_module("agrijax.testing.conformance._builtin")
discover_mod = importlib.import_module("agrijax.testing.conformance.discover")

_PKG = "agrijax.testing.conformance._builtin"

#: the case modules and their cases before the extension point, in order
ORDERED_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "pet",
        (
            "pet/asce_reference@asce-ewri-2005:faithful",
            "pet/priestley_taylor@dssat-4.8.6.0:faithful",
            "crop_iface/eop_from_pet@rzwqm2-4.6:faithful",
        ),
    ),
    ("soil_water", ("soil_water/richards@rzwqm2-4.6:faithful",)),
    (
        "soil_water_bucket",
        (
            "soil_water/tipping_bucket.rate@dssat-4.8.6.0:faithful",
            "soil_water/tipping_bucket.integrate@dssat-4.8.6.0:faithful",
        ),
    ),
    ("water_supply", ("water_supply/rootwu@dssat-4.8.6.0:faithful",)),
    ("n_supply", ("n_supply/forcing_replay@none:replay",)),
    (
        "crop",
        (
            "crop/ceres_maize.phenology@dssat-4.8.6.0:faithful",
            "crop/ceres_maize.stress@dssat-4.8.6.0:faithful",
            "crop/ceres_maize.growth@dssat-4.8.6.0:faithful",
            "crop/ceres_maize.roots@dssat-4.8.6.0:faithful",
            "crop/ceres_maize.publish@dssat-4.8.6.0:faithful",
            "crop/ceres_maize.growth@dssat-4.8.6.0:nstress_replay",
            "crop/ceres_maize.phenology@dssat-4.8.6.0:alt_smoothed",
            "crop/ceres_maize.growth@dssat-4.8.6.0:alt_smoothed",
            "crop/ceres_maize.season_init@dssat-4.8.6.0:faithful",
            "water_supply/forcing_replay@none:replay",
        ),
    ),
    ("grids", ("crop_iface/remap_in@none:kit_fixture",)),
    (
        "dssat_evap",
        (
            "pet/spam_pse@dssat-4.8.6.0:faithful",
            "pet/spam_trans@dssat-4.8.6.0:faithful",
            "soil_water/mulch_evap@dssat-4.8.6.0:faithful",
            "soil_water/soilev@dssat-4.8.6.0:faithful",
            "soil_water/esr_soilevap@dssat-4.8.6.0:faithful",
        ),
    ),
    ("day_dssat486", ("crop_iface/layers_in@dssat-4.8.6.0:faithful",)),
    (
        "dssat_day_free",
        (
            "soil_water/xtract@dssat-4.8.6.0:faithful",
            "soil_water/soil_albedo@dssat-4.8.6.0:faithful",
            "pet/priestley_taylor@dssat-4.8.6.0:port_soil_albedo",
            "crop_iface/canopy_from_ceres@dssat-4.8.6.0:faithful",
        ),
    ),
)

#: the exemptions before the extension point
OWN_EXEMPT = (
    "crop/tobacco_demo.calendar@none:demo",
    "crop/tobacco_demo.leaves@none:demo",
    "crop/tobacco_demo.management@none:demo",
)


def test_the_ordered_modules_keep_their_cases_and_order() -> None:
    ordered = tuple(f"{_PKG}.{m}" for m, _ in ORDERED_CASES)
    assert builtin.MODULES[: len(ordered)] == ordered
    keys = [c.key for c in builtin_cases()]
    first = [k for _, ks in ORDERED_CASES for k in ks]
    assert keys[: len(first)] == first


def test_every_other_module_is_appended_in_name_order() -> None:
    n = len(ORDERED_CASES)
    tail = builtin.MODULES[n:]
    assert list(tail) == sorted(tail)
    on_disk = {
        f"{_PKG}.{i.name}" for i in pkgutil.iter_modules(builtin.__path__) if not i.name.startswith("_")
    }
    assert set(builtin.MODULES) | {f"{_PKG}.{h}" for h in builtin._HELPERS} == on_disk
    for m in builtin.MODULES:  # every listed module is a provider
        mod = importlib.import_module(m)
        assert hasattr(mod, "cases") or hasattr(mod, "CASES"), m


def test_a_new_module_is_appended_by_name_and_helpers_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    real = list(pkgutil.iter_modules(builtin.__path__))
    extra = [pkgutil.ModuleInfo(real[0].module_finder, n, False) for n in ("zz_new", "aa_new", "_aux")]
    monkeypatch.setattr(pkgutil, "iter_modules", lambda path=None, prefix="": [*real, *extra])
    tail = builtin._appended()
    assert tail[0] == f"{_PKG}.aa_new" and tail[-1] == f"{_PKG}.zz_new"
    assert list(tail) == sorted(tail)
    assert f"{_PKG}._aux" not in tail and f"{_PKG}.grid_remap" not in tail
    assert not set(tail) & set(builtin._ORDERED)


def test_exempt_keeps_todays_keys() -> None:
    assert set(OWN_EXEMPT) <= set(EXEMPT)
    assert all(EXEMPT[k] == discover_mod._DEMO for k in OWN_EXEMPT)


def test_module_exemptions_merge_and_a_duplicate_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    good = types.ModuleType(f"{_PKG}._test_good")
    good.EXEMPT = {"test_slot/waiting@none:demo": "waits for its case"}  # type: ignore[attr-defined]
    dup = types.ModuleType(f"{_PKG}._test_dup")
    dup.EXEMPT = {OWN_EXEMPT[0]: "exempted again"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, good.__name__, good)
    monkeypatch.setitem(sys.modules, dup.__name__, dup)

    monkeypatch.setattr(discover_mod, "MODULES", (*builtin.MODULES, good.__name__))
    merged = discover_mod._Exempt()
    assert merged["test_slot/waiting@none:demo"] == "waits for its case"
    assert set(OWN_EXEMPT) <= set(merged) and len(merged) == len(EXEMPT) + 1

    monkeypatch.setattr(discover_mod, "MODULES", (*builtin.MODULES, good.__name__, dup.__name__))
    with pytest.raises(ValueError, match="exempted twice"):
        len(discover_mod._Exempt())
    with pytest.raises(ValueError, match="exempted twice"):
        discover_mod.merge_exempt([("a", {"k": "x"}), ("b", {"k": "y"})])

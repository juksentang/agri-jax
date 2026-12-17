"""The DSSAT-CSM v4.8.6.0 nitrogen day (:mod:`agrijax.models.day_dssat486_n`), data-free.

* the contract of the day (:mod:`agrijax.iface.contract.dssat_day_n`) is consistent
  (``n_day_problems() == []``), its lags are the maize day's nine and the carried root length of
  ``MZ_NUPTAK``, its entries are in ``LAND.for`` / ``MZ_CERES.for`` order, the ports it shares with
  ``PORTS`` keep their path and record, its own ports are new, it agrees with ``N_PORT_ROWS`` row by
  row, and the readers of every nitrogen port in the assembled day are its declared consumers, both
  ways; the maize day's table and lags are unchanged;
* the two adapters are identities (bit for bit, equal layer sums) and unregistered, as is the ROOTWU
  entry on the day's soil (row D7n names it), the crop's static-soil reads are labelled and the
  registry's slot mismatches (AJ018) are unchanged;
* with nitrogen off the day is the maize day; a second crop is refused;
* a synthetic season compiles with the exact lag check, the carried root length is a carried read
  of the crop module, removing a lag fails the check, and three days run under ``AGRI_JAX_CHECK=1``;
* the day's module imports no input reader (``agrijax.io``, ``agrijax.sites``);
* the eleven functions that take ``soil_n`` share one default, the computed form, and every call of
  them in the repository names the form.
"""

from __future__ import annotations

import ast
import dataclasses
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import agrijax.iface.contract.dssat_day_n as dssat_day_n
import agrijax.models.day_dssat486_n as nday
from agrijax.core import run
from agrijax.core.day import Day, DayLagError
from agrijax.core.process import CHECK_ENV, lookup, registry
from agrijax.iface.contract import DSSAT_DAY_LAGS, DSSAT_DAY_TABLE, DSSAT_PORTS, PORTS, dssat_day_problems
from agrijax.iface.contract.dssat_day_n import (
    N_CARRIED_LAGS,
    N_COMPUTED_SOIL_CONSUMERS,
    N_CROP_ROWS,
    N_CROP_STATIC_SOIL,
    N_DAY_LAGS,
    N_DAY_REF,
    N_DAY_TABLE,
    N_PORTS,
    REUSED_ROWS,
    n_allowed_lags,
    n_day_problems,
)
from agrijax.iface.crop import CropNUptake, CropSoilNIn
from agrijax.iface.nitrogen import N_PORT_ROWS
from agrijax.iface.soil import NodeNUptake, SoilMineralN
from agrijax.models.day_dssat486 import DssatSite, day_dssat486, day_processes, site_soil_record
from agrijax.models.day_dssat486_n import (
    day_dssat486_n,
    n_day_outputs,
    n_day_params,
    n_day_processes,
    n_initial_state,
)
from agrijax.models.day_dssat486_n_adapters import (
    N_REMAP_IN_KEY,
    PUBLISH_N_UPTAKE_KEY,
    ROOTWU_DAY_SOIL_KEY,
    NRemapInState,
    PublishNUptakeState,
    n_remap_in,
    publish_n_uptake,
    rootwu_day_soil,
)
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNState
from agrijax.processes.pet.spam_dssat import SpamWeather
from agrijax.processes.soil_water.bucket import BucketForcing, BucketState, MulchForcing
from agrijax.processes.soil_water.bucket_evap import SoilEvapState
from agrijax.processes.water_supply import RootwuState
from agrijax.testing.conformance._builtin import crop as crop_case
from agrijax.testing.conformance._builtin.ceres_maize_n import soil_n_forcing

SLOT = "maize"
#: the maize day's ten lags (tests/unit/test_day_dssat486.py)
MAIZE_LAGS = 10
#: the integration phase of the day, in LAND.for / MZ_CERES.for / MZ_GROSUB.for order
INTEGR = (
    "soil_dyn.integr",
    "soil_water.integrate",
    "solutes.forcing_replay",
    "crops.maize.layers_in",
    "crops.maize.phenology",
    "crops.maize.stress",
    "crops.maize.n_remap_in",
    "crops.maize.n_conc",
    "n_supply.maize.ceres_maize_nfacto",
    "crops.maize.growth",
    "crops.maize.n_tissue",
    "crops.maize.n_uptake",
    "crops.maize.n_floor",
    "crops.maize.roots",
    "crops.maize.publish",
    "crops.maize.publish_n_uptake",
    "crops.maize.canopy",
)
#: the ports this day declares or changes (the others are the maize day's objects)
N_OWN = ("P1", "P10", "P18", "P19", "P20", "P21", "P22", "PN4", "PN6", "PN7")


def _compiled(check: bool = True):
    day = day_dssat486_n(SLOT, soil_n="replay")
    return day, day.compile(
        n_day_processes(SLOT, soil_n="replay"),
        outputs=n_day_outputs(SLOT, soil_n="replay"),
        check=check,
        exact_lags=check,
    )


def _overlap(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


# ------------------------------------------------------------------ the contract
def test_contract_is_consistent() -> None:
    assert n_day_problems(soil_n="replay") == []
    assert dssat_day_problems() == []
    assert N_DAY_REF == "dssat-4.8.6.0+ceres_n"


def test_the_exact_lag_set() -> None:
    assert len(DSSAT_DAY_LAGS) == MAIZE_LAGS
    assert N_DAY_LAGS[:MAIZE_LAGS] == DSSAT_DAY_LAGS
    assert {(lag.reader, lag.path) for lag in N_DAY_LAGS[MAIZE_LAGS:]} == {
        ("crops.{slot}.n_uptake", "crops.{slot}.roots.rlv")
    }
    assert N_CARRIED_LAGS == N_DAY_LAGS[MAIZE_LAGS:]
    # the day's Lag table: the lags between modules (the carried one is the crop module's state)
    assert {lag.pair for lag in n_allowed_lags(SLOT, soil_n="replay")} == {
        (lag.reader.format(slot=SLOT), lag.path.format(slot=SLOT)) for lag in DSSAT_DAY_LAGS
    }
    assert all(lag.evidence.strip() for lag in N_DAY_LAGS)


def test_entry_order_follows_land_and_mz_ceres() -> None:
    day, model = _compiled()
    assert day.entries == tuple(e.name(SLOT) for e in N_DAY_TABLE) == model.names
    integr = next(p for p in day.phases if p.name == "integr").entries
    assert integr == INTEGR
    # every other phase is the maize day's
    maize = day_dssat486(SLOT)
    for ph in day.phases:
        if ph.name != "integr":
            assert ph.entries == maize.phases[[p.name for p in maize.phases].index(ph.name)].entries
    assert [e.row for e in N_DAY_TABLE if e.row in N_CROP_ROWS] == list(N_CROP_ROWS)
    assert all(any(e is d for d in DSSAT_DAY_TABLE) for e in N_DAY_TABLE if e.row in REUSED_ROWS)


def test_the_maize_table_is_unchanged() -> None:
    maize = day_dssat486(SLOT)
    assert len(maize.lags) == MAIZE_LAGS
    assert maize.entries == tuple(e.name(SLOT) for e in DSSAT_DAY_TABLE)
    assert not any(e.row.startswith("N") or e.row.endswith("n") for e in DSSAT_DAY_TABLE)


def test_ports_shared_with_ports_keep_path_and_record() -> None:
    for pid, spec in N_PORTS.items():
        if pid in PORTS:
            assert spec.path == PORTS[pid].path and spec.record is PORTS[pid].record, pid
    own = {pid: spec for pid, spec in N_PORTS.items() if pid not in PORTS and pid not in DSSAT_PORTS}
    assert set(own) == {"PN4", "PN6", "PN7"}
    used = {s.path for s in (*PORTS.values(), *DSSAT_PORTS.values())}
    assert not {s.path for s in own.values()} & used
    # P19 and P22 carry the record's node dims and no grid (as P4 of the DSSAT day)
    for pid in ("P19", "P22"):
        assert all(f.grid is None and f.dims[-1] == "n_node" for _, f in N_PORTS[pid].fields), pid


def test_ports_agree_with_n_port_rows_row_by_row() -> None:
    for r in N_PORT_ROWS:
        if r.id == "PN5":
            assert "PN5" not in N_PORTS  # no producer in this form of the day
            continue
        spec = N_PORTS[r.id]
        assert (spec.path, spec.record) == (r.path, r.record), r.id
        producer = r.producer.split("replay: ", 1)[1].rstrip(")") if "replay: " in r.producer else r.producer
        assert [p.split(" ", 1)[0] for p in spec.producers] == [producer], r.id
        d2 = {c for c, _ in N_COMPUTED_SOIL_CONSUMERS.get(r.id, ())}
        assert [c.split(" ", 1)[0] for c in spec.consumers] == [c for c, _ in r.consumers if c not in d2], (
            r.id
        )
        # a port whose consumers are all computed-soil entries says who reads it
        if not spec.consumers:
            assert d2 and spec.off.strip(), r.id
    assert set(N_COMPUTED_SOIL_CONSUMERS) == {"PN5", "PN7", "P18", "P22"}


def _readers(model: Any, path: str, fields: tuple[str, ...]) -> set[str]:
    """Entries that read a field of the port at ``path`` that they do not write themselves."""
    targets = [f"{path}.{n}" for n in fields] or [path]
    return {
        p.name
        for p in model.processes
        for f in targets
        if any(_overlap(r, f) for r in p.reads) and not any(_overlap(w, f) for w in p.writes)
    }


def test_reads_are_the_declared_consumers_both_ways() -> None:
    """For every port the nitrogen day declares or changes: the entries of the assembled day that read
    the port (a field of it they do not write) are its declared consumers, and every declared consumer
    reads it."""
    _, model = _compiled(check=False)
    names = set(model.names)
    for pid in N_OWN:
        spec = N_PORTS[pid]
        path = spec.path.format(slot=SLOT)
        declared = {c.split(" ", 1)[0].format(slot=SLOT) for c in spec.consumers}
        assert declared <= names, pid
        assert _readers(model, path, spec.field_names) == declared, pid
        # and each declared consumer's own declaration names the field(s) it reads
        for c in spec.consumers:
            entry, _, fld = c.partition(" ")
            if fld:
                f = fld.strip("()")
                proc = model.processes[model.names.index(entry.format(slot=SLOT))]
                assert any(_overlap(r, f"{path}.{f}") for r in proc.reads), (pid, c)


# ------------------------------------------------------------------ adapters
def _profile(seed: int, dtype: Any = jnp.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 40.0, (9,))
    x[-2:] = 0.0  # padded layers
    return np.asarray(x, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_adapters_are_bit_identical_copies(dtype) -> None:
    no3, nh4 = jnp.asarray(_profile(1, dtype)), jnp.asarray(_profile(2, dtype))
    s = NRemapInState(soil_n=SoilMineralN(no3=no3, nh4=nh4), soil_n_out=CropSoilNIn.zeros(9, dtype))
    out = n_remap_in(s, None, None).soil_n_out
    assert np.asarray(out.no3).tobytes() == np.asarray(no3).tobytes()
    assert np.asarray(out.nh4).tobytes() == np.asarray(nh4).tobytes()
    assert float(jnp.sum(out.no3)) == float(jnp.sum(no3))
    up = CropNUptake(no3=no3[None], nh4=nh4[None])
    t = PublishNUptakeState(n_uptake=up, root_n_out=NodeNUptake.zeros(1, 9, dtype))
    o = publish_n_uptake(t, None, None).root_n_out
    assert np.asarray(o.no3).tobytes() == np.asarray(up.no3).tobytes()
    assert np.asarray(o.nh4).tobytes() == np.asarray(up.nh4).tobytes()


def test_adapters_are_unregistered() -> None:
    for key in (N_REMAP_IN_KEY, PUBLISH_N_UPTAKE_KEY, ROOTWU_DAY_SOIL_KEY):
        assert key not in registry
        with pytest.raises((KeyError, ValueError)):
            lookup(key)
    assert not [
        p
        for p in registry.values()
        if getattr(p.fn, "__module__", "").startswith("agrijax.models.day_dssat486")
    ]


# ------------------------------------------------------------------ nitrogen off, one crop
def test_nitrogen_off_is_the_maize_day() -> None:
    assert day_dssat486_n(SLOT, nitrogen=False) == day_dssat486(SLOT)
    off = n_day_processes(SLOT, nitrogen=False, soil_n="replay")
    maize = day_processes(SLOT)
    assert list(off) == list(maize)
    key = lambda p: (p.name, p.reads, p.writes, p.source)  # noqa: E731
    assert all(key(off[k]) == key(maize[k]) for k in maize)


N_DAYS = 90
YRPLT = crop_case.START + 5


def _site() -> DssatSite:
    dl = np.asarray(crop_case.DLAYR)
    return DssatSite(
        dlayr=dl,
        ds=np.cumsum(dl),
        ll=np.asarray(crop_case.LL),
        dul=np.asarray(crop_case.DUL),
        sat=np.asarray(crop_case.SAT),
        swcn=np.zeros(dl.size),
        cn=72.0,
        swcon=0.5,
        salb=0.13,
        u=6.0,
    )


def _inputs(n_crop: int = 1, dtype: Any = jnp.float64, scale: float = 1.0):
    """The crop conformance season on a free soil with a replayed soil mineral nitrogen (``scale``
    times the concentrations of :func:`soil_n_forcing`)."""
    p = crop_case.params(dtype, YRPLT)
    f = crop_case.weather(7, dtype, N_DAYS)
    params = n_day_params(_site(), p, ksevap=0.6854839, ktrans=0.6854839)
    rng = np.random.default_rng(3)
    rain = np.where(rng.uniform(size=N_DAYS) < 0.25, rng.uniform(2.0, 30.0, N_DAYS), 0.0)

    def a(x):
        return jnp.asarray(np.asarray(x, dtype=float), dtype)

    z = a(np.zeros(N_DAYS))
    bf = BucketForcing(
        rain=a(rain), tmax=f.tmax, irrigation=z, mulch=MulchForcing(mass=z, cover=z, new_mass=z, watfac=z)
    )
    tavg = (np.asarray(f.tmax) + np.asarray(f.tmin)) / 2.0
    weather = SpamWeather(
        tavg=a(tavg), wind_run=a(np.full(N_DAYS, 150.0)), co2=f.co2, srad=f.srad, tmax=f.tmax, tmin=f.tmin
    )
    nan = lambda x: jnp.full_like(x, jnp.nan)  # noqa: E731
    forcing = {
        "crop": f.replace(sw=nan(f.sw), eop=nan(f.eop), trwup=nan(f.trwup)),
        "soil": bf,
        "spam": {"weather": weather, "mulch_am": z, "mulch_extfac": z},
        "soil_n": soil_n_forcing(np.random.default_rng(4), dtype, N_DAYS, scale),
    }
    soil = params["soil"].soil
    sw0 = soil.ll + 0.7 * (soil.dul - soil.ll)
    state = n_initial_state(
        bucket=BucketState.initial(sw0, soil_prop=site_soil_record(_site()), dtype=dtype),
        soil_evap=SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, params["evap"].u),
        crop=CeresMaizeNState.initial(params["crop"], n_crop, nitrogen=True),
        rootwu=RootwuState.initial(n_crop, int(sw0.shape[-1]), dtype),
        salb=params["albedo"].salb,
        storage0=jnp.sum(sw0 * soil.dlayr),
        soil_n="replay",
    )
    return params, forcing, state


def test_a_second_crop_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="one crop"):
        _inputs(n_crop=2)


def test_a_crop_without_nitrogen_is_refused() -> None:
    params, _, _ = _inputs()
    soil = params["soil"].soil
    sw0 = soil.ll + 0.7 * (soil.dul - soil.ll)
    with pytest.raises(ValueError, match="nitrogen=True"):
        n_initial_state(
            bucket=BucketState.initial(sw0),
            soil_evap=SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, params["evap"].u),
            crop=CeresMaizeNState.initial(params["crop"], 1),
            rootwu=RootwuState.initial(1, int(sw0.shape[-1])),
            salb=params["albedo"].salb,
            storage0=0.0,
            soil_n="replay",
        )


# ------------------------------------------------------------------ the assembled day
def test_lag_check_uses_every_allowed_lag_and_the_carried_root_length() -> None:
    day, model = _compiled()
    report = day.check(model, exact_lags=True)
    assert report.unused_pairs == ()
    assert ("crops.maize.n_uptake", "crops.maize.roots.rlv") in set(day.carried_reads(model))


@pytest.mark.parametrize("pair", sorted({lag.pair for lag in n_allowed_lags(SLOT, soil_n="replay")}))
def test_removing_a_lag_fails_the_check(pair) -> None:
    day, model = _compiled()
    lags = tuple(lag for lag in day.lags if lag.pair != pair)
    with pytest.raises(DayLagError):
        dataclasses.replace(day, lags=lags).check(model)


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the season is checked in float64")
@pytest.mark.allow_skip(reason="float64 season, skipped in the float32 tier")
def test_synthetic_season_runs_and_the_crop_takes_up_nitrogen() -> None:
    params, forcing, state = _inputs()
    _, model = _compiled()
    final, out = jax.jit(lambda p, f, s: run(model, p, f, s, return_final=True))(params, forcing, state)
    for k in ("lai", "cwad", "wtnup", "nstres", "pcnveg", "uno3", "sno3", "soil_sw"):
        assert np.all(np.isfinite(np.asarray(out[k]))), k
    assert float(np.max(np.asarray(out["lai"]))) > 0.5
    # the season's uptake is the running sum of the daily uptakes (kg ha-1 = 10 g m-2)
    daily = np.asarray(out["uno3"]).sum(-1) + np.asarray(out["unh4"]).sum(-1)
    np.testing.assert_allclose(np.asarray(out["wtnup"])[-1, 0] * 10.0, daily.sum(), rtol=1e-10)
    # P20 is P19 every day; P22 is P21 at the end of the day
    np.testing.assert_array_equal(np.asarray(out["crop_sno3"]), np.asarray(out["sno3"]))
    p22 = final["iface"]["root_n_uptake"][SLOT]
    np.testing.assert_array_equal(np.asarray(p22.no3), np.asarray(out["uno3"])[-1])
    # a starved soil stresses the crop: NSTRES below 1 on some day, less biomass
    sp, sf, ss = _inputs(scale=0.05)
    _, low = jax.jit(lambda p, f, s: run(model, p, f, s, return_final=True))(sp, sf, ss)
    assert float(np.min(np.asarray(low["nstres"]))) < 1.0
    assert float(np.asarray(low["cwad"])[-1, 0]) < float(np.asarray(out["cwad"])[-1, 0])


def test_three_days_under_the_write_check(monkeypatch) -> None:
    params, forcing, state = _inputs()
    _, model = _compiled()
    monkeypatch.setenv(CHECK_ENV, "1")
    g = state
    for t in range(3):
        ft = jax.tree_util.tree_map(lambda x, t=t: x[t], forcing)
        for proc in model.processes:
            g = proc(g, params, ft)
    assert np.all(np.isfinite(np.asarray(g["iface"]["soil_n"].no3)))


def _rootwu_once(day_soil: Any) -> tuple[Any, Any]:
    """One ROOTWU call of the maize day and of the nitrogen day on the season's first state, with
    the soil forcing's day soil ``day_soil`` (``None``: no ``SOILDYN`` replay)."""
    params, forcing, state = _inputs()
    ft = jax.tree_util.tree_map(lambda x: x[40], forcing)
    ft["soil"] = ft["soil"].replace(soil=day_soil)
    key = f"water_supply.{SLOT}.rootwu"
    # a rooted crop: the root record of the conformance crop with roots in every layer
    root = state["iface"]["root"][SLOT]
    root = root.replace(
        rlv=jnp.full_like(root.rlv, 0.5),
        xhlai=jnp.ones_like(root.xhlai),
        rwumx=jnp.full_like(root.rwumx, 0.03),
    )
    water = state["iface"]["crop_water"][SLOT]
    water = water.replace(sw=jnp.broadcast_to(state["soil_water"].theta, water.sw.shape))
    state = {**state, "iface": {**state["iface"], "root": {SLOT: root}, "crop_water": {SLOT: water}}}
    maize, nitro = day_processes(SLOT)[key], n_day_processes(SLOT, soil_n="replay")[key]
    path = f"iface.crop_water.{SLOT}"
    from agrijax.core.state import get_path

    return get_path(maize(state, params, ft), path).trwup, get_path(nitro(state, params, ft), path).trwup


def test_rootwu_reads_the_days_soil_with_nitrogen_on() -> None:
    """The nitrogen day's ROOTWU is the maize day's bit for bit, without a day soil and with one; with
    one both read its LL."""
    a, b = _rootwu_once(None)
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    params, _, _ = _inputs()
    soil = params["soil"].soil
    raised = soil.replace(ll=soil.ll + 0.01)
    a2, b2 = _rootwu_once(raised)
    assert np.asarray(a2).tobytes() == np.asarray(b2).tobytes()
    assert float(np.sum(b2)) < float(np.sum(a))
    same = soil.replace()
    _, b3 = _rootwu_once(same)
    assert np.asarray(b3).tobytes() == np.asarray(a).tobytes()


def test_rootwu_row_and_the_crops_static_soil_are_labelled() -> None:
    """D7n names the process of the day's ROOTWU entry; every row of the crop's static-soil
    deviation is a crop row of the day with its statement and call site."""
    row = next(e for e in N_DAY_TABLE if e.row == "D7n")
    assert row.key == rootwu_day_soil.key == ROOTWU_DAY_SOIL_KEY
    assert row.status == "adapter"
    assert (
        n_day_processes(SLOT, soil_n="replay")[row.name(SLOT)].reads
        == day_processes(SLOT)[row.name(SLOT)].reads
    )
    rows = {e.row for e in N_DAY_TABLE}
    assert {r for r, _, _ in N_CROP_STATIC_SOIL} <= rows & set(N_CROP_ROWS)
    assert all(st.strip() and src.startswith("Plant/CERES-Maize/") for _, st, src in N_CROP_STATIC_SOIL)


def test_the_nitrogen_day_leaves_the_slot_mismatches_unchanged() -> None:
    """AJ018 with the nitrogen day's modules imported: the registry's slot mismatches are still
    ``KNOWN_SLOT_MISMATCHES`` of ``test_iface_post_m3.py`` (the day registers no process)."""
    import importlib.util

    from agrijax.iface.contract import registry_slot_problems

    spec = importlib.util.spec_from_file_location(
        "_post_m3", Path(__file__).with_name("test_iface_post_m3.py")
    )
    assert spec is not None and spec.loader is not None
    post_m3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post_m3)
    entries = post_m3._registry_entries()
    assert not [k for k, mod in entries if mod.startswith("agrijax.models.day_dssat486_n")]
    found = {p.split(" ", 2)[1].rstrip(":") for p in registry_slot_problems(entries)}
    assert found == set(post_m3.KNOWN_SLOT_MISMATCHES)


# ------------------------------------------------------------------ module boundary
def test_the_day_module_reads_no_input_files() -> None:
    tree = ast.parse(Path(nday.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    bad = sorted(m for m in mods if m.startswith(("agrijax.io", "agrijax.sites")))
    assert not bad, bad


# ------------------------------------------------------------------ the opt-in nitrogen space
def test_the_nitrogen_space_is_opt_in_and_on_the_crop_parameters() -> None:
    from agrijax.calib import ceres_n
    from agrijax.core.state import get_path
    from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS

    space = ceres_n.n_space()
    p = ceres_n.n_params(crop_case.params(jnp.float64, YRPLT), jnp.float64)
    sp = DSSAT_N_COEFFICIENTS.species
    for spec in space.specs:
        value = float(getattr(sp, spec.path.rsplit(".", 1)[1]))
        assert spec.lower < value < spec.upper, spec.label
        leaf = get_path(p, spec.path)
        assert float(leaf) == float(jnp.asarray(value, leaf.dtype))  # float32 when x64 is off
    theta = jnp.asarray([s.upper for s in space.specs])
    moved = space.apply(p, theta)
    tance = moved.n_coefficients.species.tance
    assert float(tance) == float(jnp.asarray(space.specs[1].upper, tance.dtype))
    assert set(ceres_n.N_DERIVATIVE_FREE) <= set(ceres_n.N_SPECS)
    # the default CERES space does not name it (the calibration workflow may: its nitrogen option)
    import agrijax.calib.ceres as ceres

    assert "ceres_n" not in Path(str(ceres.__file__)).read_text(encoding="utf-8")
    assert not set(ceres_n.N_SPECS) & set(ceres.CERES_SPECS)


# ================================================================== the second form: computed soil N
from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry  # noqa: E402
from agrijax.iface.contract.dssat_day_n import (  # noqa: E402
    N_DAY_SOIL_LAGS,
    N_DAY_SOIL_REF,
    N_DAY_SOIL_TABLE,
    N_SOIL_EXTRA_CONSUMERS,
    N_SOIL_LAGS,
    N_SOIL_PORTS,
    N_SOIL_SEASINIT,
)
from agrijax.iface.nitrogen import SoilNAdditions, SoilNInitial, SoilOmAdditions, SoilOmInitial  # noqa: E402
from agrijax.models.day_dssat486_n_adapters import (  # noqa: E402
    SOLUTES_FORCING_SOURCES,
    NSoilForcing,
    NSoilSeasinit,
    solutes_day_forcing,
    solutes_forcing_reads,
    stemp_seasinit_weather,
    stemp_tav_tamp,
)
from agrijax.processes.soil_dyn import SoilDynParams, soil_record  # noqa: E402
from agrijax.processes.soil_heat.stemp import SoilTempParams, SoilTempWeather  # noqa: E402
from agrijax.processes.soil_om.state import SoilOmParams  # noqa: E402
from agrijax.processes.solutes.integrate import INTEGR_FORCING  # noqa: E402
from agrijax.processes.solutes.model import RATE_FORCING  # noqa: E402
from agrijax.processes.solutes.state import SolutesForcing, SolutesParams  # noqa: E402

#: the RATE and INTEGR phases of the second form (LAND.for, SOIL.for:127-167, SPAM.for:248-261)
RATE_SOIL = (
    "soil_water.albedo",
    "soil_dyn.som_rate",
    "soil_water.rate",
    "soil_om.rate",
    "solutes.rate",
    "soil_heat.stemp",
    "pet.priestley_taylor",
    "spam.pse",
    "spam.mulch_evap",
    "spam.soil_evaporation",
    "spam.transpiration",
    "water_supply.maize.rootwu",
    "spam.xtract",
)
INTEGR_SOIL = ("soil_dyn.integr", "soil_water.integrate", "soil_om.integr", "solutes.integr", *INTEGR[3:])
#: the lag table of the second form beyond the first's, row by row (reader, path)
SOIL_LAGS = (
    ("soil_om.rate", "iface.crop_residue.{slot}"),
    ("soil_om.rate", "iface.soil_n_conc"),
    ("soil_om.rate", "soil_water.theta"),
    ("soil_om.rate", "iface.soil_temp_dssat.st"),
    ("solutes.rate", "soil_water.theta"),
    ("solutes.rate", "iface.soil_temp_dssat.st"),
    ("solutes.rate", "iface.som_n_flux.ssomc"),
    ("solutes.rate", "iface.som_n_flux.litc"),
    ("solutes.rate", "iface.som_n_flux.somlitc"),
    ("solutes.rate", "iface.root_n_uptake.{slot}"),
    ("solutes.rate", "iface.canopy.{slot}.lai"),
    ("solutes.rate", "iface.evaporation.soil_evaporation"),
    ("solutes.rate", "iface.evaporation.soil_evaporation_layers"),
    ("soil_heat.stemp", "soil_water.theta"),
)
#: same-day reads of the second form (asserted not to be lags): (reader, path)
SAME_DAY = (
    ("solutes.rate", "iface.soil_albedo.msalb"),
    ("soil_heat.stemp", "iface.soil_albedo.msalb"),
    ("solutes.rate", "iface.som_n_flux.mnr"),
    ("solutes.rate", "iface.som_n_flux.imm"),
    ("solutes.rate", "soil_water.flux.drn"),
    ("solutes.rate", "soil_water.flux.upflow"),
    ("solutes.rate", "soil_water.snow"),
    ("solutes.integr", "iface.som_n_flux.mnr"),
)
#: the ports of the second form that differ from the first's: (path, producers, consumers, lag readers)
SOIL_PORT_ROWS = {
    "P6": ("iface.canopy.{slot}", ("crops.{slot}.canopy",), (
        "pet.priestley_taylor", "spam.pse", "spam.transpiration", "spam.xtract", "solutes.rate (lai)"),
        ("pet.priestley_taylor", "spam.pse", "spam.transpiration", "spam.xtract", "solutes.rate")),
    "P7": ("soil_water.theta", ("soil_water.integrate",), (
        "crops.{slot}.layers_in", "soil_water.albedo", "spam.soil_evaporation", "spam.xtract", "soil_heat.stemp",
        "soil_om.rate", "solutes.rate"),
        ("spam.soil_evaporation", "spam.xtract", "soil_heat.stemp", "soil_om.rate", "solutes.rate")),
    "PD1": ("iface.evaporation", DSSAT_PORTS["PD1"].producers, (
        "spam.transpiration", "spam.xtract", "soil_water.integrate", "ledger.close",
        "solutes.rate (soil_evaporation, soil_evaporation_layers)"), ("solutes.rate", "solutes.rate")),
    "PD2": ("iface.soil_albedo", ("soil_water.albedo",), (
        "pet.priestley_taylor", "soil_heat.stemp", "solutes.rate (msalb)"), ()),
    "PD4": ("soil_water.flux", ("soil_water.rate",), (
        "spam.soil_evaporation", "spam.xtract", "ledger.close", "solutes.rate (drn, upflow)"), ()),
    "PD7": ("soil_water.snow", ("soil_water.rate",), ("crops.{slot}.layers_in", "ledger.close", "solutes.rate"),
            ()),
    "P16": ("forcing.hourly", DSSAT_PORTS.get("P16", N_SOIL_PORTS["P16"]).producers, (
        "soil_heat.stemp (tgroav)",), ()),
    "P18": ("iface.crop_residue.{slot}", ("crops.{slot}.n_uptake",), ("soil_om.rate",), ("soil_om.rate",)),
    "P19": ("iface.soil_n", ("solutes.integr",), ("crops.{slot}.n_remap_in",), ()),
    "P22": ("iface.root_n_uptake.{slot}", ("crops.{slot}.publish_n_uptake",), ("solutes.rate",),
            ("solutes.rate",)),
    "PN5": ("iface.som_n_flux", ("soil_om.rate (mnr, imm)", "soil_om.integr (ssomc, litc, somlitc)"),
            ("solutes.rate", "solutes.integr (mnr, imm)"), ("solutes.rate",) * 3),
    "PN7": ("iface.soil_n_conc", ("solutes.integr",), (
        "crops.{slot}.n_uptake (kg2ppm)", "crops.{slot}.roots (kg2ppm)", "soil_om.rate"), ("soil_om.rate",)),
    "PC3": ("iface.soil_temp_dssat", ("soil_heat.stemp",), ("soil_om.rate (st)", "solutes.rate (st)"),
            ("soil_om.rate", "solutes.rate")),
}  # fmt: skip
#: the ports read or written by the soil modules, checked against the assembled day's reads
SOIL_OWN = ("P6", "P7", "PD1", "PD2", "PD4", "PD7", "P18", "P19", "P22", "PN5", "PN7", "PC3")


def _compiled_soil(check: bool = True):
    day = day_dssat486_n(SLOT, soil_n="computed")
    return day, day.compile(
        n_day_processes(SLOT, soil_n="computed"),
        outputs=n_day_outputs(SLOT, soil_n="computed"),
        check=check,
        exact_lags=check,
    )


def test_both_forms_are_consistent_and_registered() -> None:
    assert n_day_problems(soil_n="replay") == []
    assert n_day_problems(soil_n="computed") == []
    assert N_DAY_SOIL_REF == "dssat-4.8.6.0+ceres_n_soil"
    assert day_dssat486_n(SLOT, soil_n="computed").ref == N_DAY_SOIL_REF
    assert day_dssat486_n(SLOT, soil_n="replay").ref == N_DAY_REF
    with pytest.raises(ValueError, match="soil_n"):
        day_dssat486_n(SLOT, soil_n="maybe")
    # nitrogen off is the maize day for either form
    assert day_dssat486_n(SLOT, nitrogen=False, soil_n="computed") == day_dssat486(SLOT)


def test_the_first_form_is_unchanged() -> None:
    """The replay form keeps its committed table, lags and ports (the second form is a table of its own)."""
    assert [e.row for e in N_DAY_TABLE] == [
        "D1", "D2", "D3a", "D3b", "D3", "D4", "D5a", "D5b", "D5", "D6", "D7n", "D8", "D9a", "D9", "N1", "D10",
        "D11", "D12", "N2", "N3", "N4", "D13n", "N5", "N6", "N7", "D14n", "D15", "N8", "D16", "D17",
    ]  # fmt: skip
    assert N_DAY_LAGS == (*DSSAT_DAY_LAGS, *N_CARRIED_LAGS)
    assert set(N_PORTS) == {*DSSAT_PORTS, *N_OWN}
    day = day_dssat486_n(SLOT, soil_n="replay")
    assert next(p for p in day.phases if p.name == "integr").entries == INTEGR


def test_the_second_forms_entry_order() -> None:
    day, model = _compiled_soil()
    assert day.entries == tuple(e.name(SLOT) for e in N_DAY_SOIL_TABLE) == model.names
    ph = {p.name: p.entries for p in day.phases}
    assert ph["rate"] == RATE_SOIL
    assert ph["integr"] == INTEGR_SOIL
    first = day_dssat486_n(SLOT, soil_n="replay")
    for name in ("weather", "management", "ledger"):
        assert ph[name] == next(p for p in first.phases if p.name == name).entries
    assert "solutes.forcing_replay" not in day.entries
    rows = {e.row: e for e in N_DAY_TABLE}
    assert all(e is rows[e.row] for e in N_DAY_SOIL_TABLE if e.row in rows)
    assert [m for m, _, _ in N_SOIL_SEASINIT] == ["soil_om", "solutes", "soil_heat"]


def test_the_second_forms_lag_table_row_by_row() -> None:
    assert N_DAY_SOIL_LAGS[: len(N_DAY_LAGS)] == N_DAY_LAGS
    assert tuple((lag.reader, lag.path) for lag in N_SOIL_LAGS) == SOIL_LAGS
    assert all(lag.evidence.strip() for lag in N_SOIL_LAGS)
    assert {lag.pair for lag in n_allowed_lags(SLOT, soil_n="computed")} == {
        (r.format(slot=SLOT), p.format(slot=SLOT))
        for r, p in (*((lag.reader, lag.path) for lag in DSSAT_DAY_LAGS), *SOIL_LAGS)
    }
    day, model = _compiled_soil()
    report = day.check(model, exact_lags=True)
    assert report.unused_pairs == ()
    lagged = set(day.lagged_reads(model))
    for pair in SAME_DAY:
        reader = model.processes[model.names.index(pair[0])]
        assert any(_overlap(r, pair[1]) for r in reader.reads), pair
        assert not {(r, p) for r, p in lagged if r == pair[0] and _overlap(p, pair[1])}, pair
    carried = set(day.carried_reads(model))
    assert ("crops.maize.n_uptake", "crops.maize.roots.rlv") in carried
    rate = model.processes[model.names.index("solutes.rate")]
    # solutes' own KG2PPM (stored by solutes.init / solutes.integr): carried state, not a lag
    assert "solutes.kg2ppm" in rate.reads
    assert ("solutes.rate", "solutes.kg2ppm") in carried
    assert not [p for r, p in lagged if r == "solutes.rate" and _overlap(p, "solutes.kg2ppm")]
    assert "solutes.kg2ppm" not in {lag.path for lag in N_DAY_SOIL_LAGS}
    assert "kg2ppm" not in SOLUTES_FORCING_SOURCES


@pytest.mark.parametrize("pair", [(r.format(slot=SLOT), p.format(slot=SLOT)) for r, p in SOIL_LAGS])
def test_removing_a_soil_lag_fails_the_check(pair) -> None:
    day, model = _compiled_soil()
    lags = tuple(lag for lag in day.lags if lag.pair != pair)
    with pytest.raises(DayLagError):
        dataclasses.replace(day, lags=lags).check(model)


def test_the_second_forms_ports_row_by_row() -> None:
    changed = {pid for pid, spec in N_SOIL_PORTS.items() if N_PORTS.get(pid) is not spec}
    assert changed == set(SOIL_PORT_ROWS)
    for pid, (path, producers, consumers, lag_readers) in SOIL_PORT_ROWS.items():
        spec = N_SOIL_PORTS[pid]
        assert (spec.path, spec.producers, spec.consumers) == (path, producers, consumers), pid
        assert tuple(al.reader for al in spec.lags) == lag_readers, pid
    # the nitrogen ports against N_PORT_ROWS, with the extra reader of PN5
    for r in N_PORT_ROWS:
        spec = N_SOIL_PORTS[r.id]
        assert (spec.path, spec.record) == (r.path, r.record), r.id
        extra = [c for c, _ in N_SOIL_EXTRA_CONSUMERS.get(r.id, ())]
        assert sorted(c.split(" ", 1)[0] for c in spec.consumers) == sorted(
            [c for c, _ in r.consumers] + extra
        )
    assert set(N_SOIL_EXTRA_CONSUMERS) == {"PN5"}


def test_the_second_forms_reads_are_the_declared_consumers_both_ways() -> None:
    _, model = _compiled_soil(check=False)
    names = set(model.names)
    for pid in SOIL_OWN:
        spec = N_SOIL_PORTS[pid]
        path = spec.path.format(slot=SLOT)
        declared = {c.split(" ", 1)[0].format(slot=SLOT) for c in spec.consumers}
        assert declared <= names, pid
        # the producer's own module reads its state as carried state, not as a consumer of the port
        own = {Day.module_of(w.split(" ", 1)[0].format(slot=SLOT)) for w in spec.producers}
        readers = {
            r for r in _readers(model, path, spec.field_names) if Day.module_of(r) not in own or r in declared
        }
        assert readers == declared, pid
        for c in spec.consumers:
            entry, _, fld = c.partition(" ")
            for f in fld.strip("()").split(", ") if fld else ():
                proc = model.processes[model.names.index(entry.format(slot=SLOT))]
                assert any(_overlap(r, f"{path}.{f}") for r in proc.reads), (pid, c, f)


def test_the_wrappers_read_the_kernel_and_the_forcing_view() -> None:
    procs = n_day_processes(SLOT, soil_n="computed")
    from agrijax.core.ports import bind
    from agrijax.processes.solutes.integrate import soilni_integr
    from agrijax.processes.solutes.model import soilni_rate

    ports = {k: v.format(slot=SLOT) for k, v in nday.SOLUTES_PORTS.items()}
    for entry, kernel, view in (
        ("solutes.rate", soilni_rate, solutes_forcing_reads(SLOT)),
        ("solutes.integr", soilni_integr, ()),
    ):
        bound = bind(kernel, own="solutes", ports=ports, params="solutes", forcing="solutes")
        assert set(procs[entry].reads) == set(bound.reads) | set(view), entry
        assert procs[entry].writes == bound.writes, entry
    # the view gives every forcing field the kernels read, RATE from the state where the day has it
    built = set(SOLUTES_FORCING_SOURCES)
    assert {f.split(".", 1)[0] for f in RATE_FORCING} | set(INTEGR_FORCING) <= built
    assert set(SolutesForcing.__dataclass_fields__) == built
    state_fields = {k for k, (src, _) in SOLUTES_FORCING_SOURCES.items() if src.startswith("state: ")}
    assert state_fields == {"drn", "upflow", "snow", "es"}
    assert solutes_forcing_reads(SLOT) == (
        "soil_water.flux.drn", "soil_water.flux.upflow", "iface.evaporation.soil_evaporation_layers",
        "soil_water.snow", "iface.evaporation.soil_evaporation",
    )  # fmt: skip
    # the start-of-day SW (P7), yesterday's ST (PC3) and XHLAI (P6 lai), today's MSALB (PD2) are read
    # by the kernel through its ports, KG2PPM from its own state; none of them is in the view
    assert {"sw", "st", "xhlai", "msalb", "kg2ppm"}.isdisjoint(SolutesForcing.__dataclass_fields__)
    assert {
        "soil_water.theta", "iface.soil_temp_dssat.st", f"iface.canopy.{SLOT}.lai", "iface.soil_albedo.msalb",
        "solutes.kg2ppm",
    } <= set(procs["solutes.rate"].reads)  # fmt: skip
    assert not set(solutes_forcing_reads(SLOT)) & {
        "soil_water.theta",
        "iface.soil_temp_dssat.st",
        f"iface.canopy.{SLOT}.lai",
        "iface.soil_albedo.msalb",
    }


# ------------------------------------------------------------------ synthetic inputs of the second form
N_SOIL_DAYS = 3
_BD = np.linspace(1.3, 1.55, len(crop_case.DLAYR))
#: the synthetic profile's organic carbon [%] (the ``SoilOmInitial`` of :func:`soil_inputs`)
_OC = np.linspace(1.1, 0.2, len(crop_case.DLAYR))


def soil_inputs(
    n_days: int = N_SOIL_DAYS,
    *,
    fert: str = "split_urea",
    residue: bool = False,
    seed: int = 7,
    dtype: Any = jnp.float64,
    soilprop: str = "series",
    meinf: str = "R",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``(params, forcing, state)`` of a synthetic season of the second form: the crop conformance
    season on a free soil, its SOILPROP replay the static soil, the soil nitrogen of a sandy profile,
    the fertiliser ``fert`` (``none``; ``split_urea``: urea on days 5 and 40, incorporated) and an
    incorporated residue on day 10 (``residue``). ``soilprop="computed"``: the day with ``SOILDYN``
    computed (params ``soil_dyn`` on the static soil with the profile's ``BD`` and ``OC``, ``MEINF``
    ``meinf``, no layer coarse; the season-start record with that ``BD`` and ``OC``)."""
    a = lambda x: jnp.asarray(np.asarray(x, dtype=float), dtype)  # noqa: E731
    dl = np.asarray(crop_case.DLAYR)
    nl, ds = dl.size, np.cumsum(dl)
    site = _site()
    lin = lambda lo, hi: a(np.linspace(lo, hi, nl))  # noqa: E731
    ini = SoilNInitial(
        no3_init=lin(6.0, 1.0), nh4_init=lin(1.5, 0.3), ph=lin(6.2, 7.0), cec=lin(12.0, 8.0),
        adcoef=lin(0.0, 0.2), oc=lin(1.1, 0.2),
    )  # fmt: skip
    om = SoilOmInitial(
        icrt=a(400.0), icnod=a(0.0), icres=a(1500.0), icren=a(0.8), icrip=a(100.0), icrid=a(15.0),
        init_frac=a([0.2, 0.7, 0.1]), init_rcn=a(0.8), sen_frac=a([0.2, 0.7, 0.1]), oc=lin(1.1, 0.2),
        totn=lin(0.11, 0.03), bd=a(_BD), dmod=a(0.8),
    )  # fmt: skip
    tav, tamp = stemp_tav_tamp(None, None)
    heat = SoilTempParams(
        ds=a(ds), dlayr=a(dl), bd=a(_BD), ll=a(site.ll), dul=a(site.dul), xlat=a(crop_case.LATITUDE),
        tav=a(tav), tamp=a(tamp),
    )  # fmt: skip
    p = crop_case.params(dtype, YRPLT)
    params = n_day_params(
        site, p, ksevap=0.6854839, ktrans=0.6854839, solutes=SolutesParams(initial=ini),
        soil_om=SoilOmParams(initial=om, n_initial=ini), soil_heat=heat,
    )  # fmt: skip
    f = crop_case.weather(seed, dtype, n_days)
    rng = np.random.default_rng(seed + 3)
    rain = np.where(rng.uniform(size=n_days) < 0.25, rng.uniform(2.0, 30.0, n_days), 0.0)
    rain[1] = 25.0
    z = a(np.zeros(n_days))
    soil = params["soil"].soil
    day_soil = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x), (n_days, *jnp.shape(x))), soil)
    bf = BucketForcing(
        rain=a(rain), tmax=f.tmax, irrigation=z, mulch=MulchForcing(mass=z, cover=z, new_mass=z, watfac=z),
        soil=day_soil,
    )  # fmt: skip
    tavg = (np.asarray(f.tmax) + np.asarray(f.tmin)) / 2.0
    weather = SpamWeather(
        tavg=a(tavg), wind_run=a(np.full(n_days, 150.0)), co2=f.co2, srad=f.srad, tmax=f.tmax, tmin=f.tmin
    )
    yrdoy = np.asarray(f.yrdoy)
    doy = yrdoy % 1000
    geom = hourly_geometry(doy, crop_case.LATITUDE)
    hourly = dssat_hourly_weather(
        geom, f.tmax, f.tmin, f.srad, a(np.full(n_days, -1.0)), f.tmin, a(np.full(n_days, 150.0))
    )
    kg = 10.0 / (_BD * dl)
    adds = SoilNAdditions.none(n_days, nl, int(yrdoy[0]), dtype)
    if fert == "split_urea":
        fd = np.isin(np.arange(n_days), (1, 40))
        top = (np.arange(nl) < 2)[None]
        adds = adds.replace(
            fert_day=jnp.asarray(fd), add_urea=a(np.where(fd[:, None] & top, 30.0, 0.0)),
            add_no3=a(np.where(fd[:, None] & top, 5.0, 0.0)), iuon=jnp.asarray(np.arange(n_days) >= 1),
            fertype=jnp.full((n_days,), 5, jnp.int32),
        )  # fmt: skip
    om_adds = SoilOmAdditions.none(n_days, nl, dtype)
    if residue:
        rd = np.arange(n_days) == min(10, n_days - 1)
        res_wt = np.zeros((n_days, nl + 1))
        res_wt[rd, 1:3] = (800.0, 1200.0)
        om_adds = om_adds.replace(
            res_day=jnp.asarray(rd), res_wt=a(res_wt), res_n=a(0.012 * res_wt),
            res_frac=a(np.where(rd[:, None], [0.3, 0.6, 0.1], 0.0)), restype=jnp.asarray(np.where(rd, 1, 0), jnp.int32),
            cum_res_wt=a(np.cumsum(res_wt.sum(axis=1))), cum_res_n=a(np.cumsum(0.012 * res_wt.sum(axis=1))),
        )  # fmt: skip
    tile = lambda x: a(np.tile(x, (n_days, 1)))  # noqa: E731
    nsoil = NSoilForcing(
        yrdoy=jnp.asarray(yrdoy, jnp.int32), doy=a(doy), bd=tile(_BD), kg2ppm_integr=tile(kg),
        additions=adds, om_additions=om_adds,
    )  # fmt: skip
    nan = lambda x: jnp.full_like(x, jnp.nan)  # noqa: E731
    forcing = {
        "crop": f.replace(sw=nan(f.sw), eop=nan(f.eop), trwup=nan(f.trwup)),
        "soil": bf,
        "spam": {"weather": weather, "mulch_am": z, "mulch_extfac": z},
        "n_soil": nsoil,
        "hourly": hourly,
    }
    sw0 = soil.ll + 0.7 * (soil.dul - soil.ll)
    record = site_soil_record(site)
    if soilprop == "computed":
        record = soil_record(
            **{k: getattr(record, k) for k in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "cn", "swcon")},
            bd=a(_BD), oc=a(_OC),
        )  # fmt: skip
        params["soil_dyn"] = SoilDynParams.of_record(record, meinf=meinf)
    seasinit = NSoilSeasinit(
        ds=a(ds), dlayr=a(dl), bd=a(_BD), ll=a(site.ll), dul=a(site.dul),
        weather=SoilTempWeather(doy=a(doy[0]), srad=f.srad[0], tmax=f.tmax[0], tavg=hourly.tgroav[0]),
    )  # fmt: skip
    state = n_initial_state(
        bucket=BucketState.initial(sw0, soil_prop=record, dtype=dtype),
        soil_evap=SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, params["evap"].u),
        crop=CeresMaizeNState.initial(params["crop"], 1, nitrogen=True),
        rootwu=RootwuState.initial(1, nl, dtype),
        salb=params["albedo"].salb,
        storage0=jnp.sum(sw0 * soil.dlayr),
        soil_n="computed",
        params=params,
        seasinit=seasinit,
        soilprop=soilprop,
    )
    return params, forcing, state


def test_the_second_form_runs_three_days_under_the_write_check(monkeypatch) -> None:
    params, forcing, state = soil_inputs()
    _, model = _compiled_soil()
    monkeypatch.setenv(CHECK_ENV, "1")
    g = state
    for t in range(N_SOIL_DAYS):
        ft = jax.tree_util.tree_map(lambda x, t=t: x[t], forcing)
        for proc in model.processes:
            g = proc(g, params, ft)
    for path in ("iface.soil_n", "iface.soil_n_conc", "iface.soil_temp_dssat", "iface.som_n_flux"):
        node = g
        for k in path.split("."):
            node = node[k]
        assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(node)), path
    # the urea of day 2 entered the soil and the soil temperature moved
    assert float(np.sum(np.asarray(g["solutes"].urea))) + float(np.sum(np.asarray(g["solutes"].snh4))) > 0.0
    assert not np.array_equal(
        np.asarray(g["iface"]["soil_temp_dssat"].st), np.asarray(state["iface"]["soil_temp_dssat"].st)
    )


#: the functions of the nitrogen day that take ``soil_n`` (they must agree: one table, its processes,
#: state and outputs)
SOIL_N_FAMILY = (
    day_dssat486_n, nday.n_day_processes, nday.n_initial_state, nday.n_day_outputs,
    dssat_day_n.n_day_entries, dssat_day_n.n_allowed_lags, dssat_day_n.n_port_spec,
    dssat_day_n.n_port_owners, dssat_day_n.n_phased_writes, dssat_day_n.n_aj013_problems,
    dssat_day_n.n_day_problems,
)  # fmt: skip


def test_the_family_has_one_default_the_computed_form() -> None:
    import inspect

    defaults = {f.__name__: inspect.signature(f).parameters["soil_n"].default for f in SOIL_N_FAMILY}
    assert len(defaults) == 11 and set(defaults.values()) == {"computed"}, defaults


def _omitting_soil_n(tree: ast.AST) -> list[tuple[int, str]]:
    """``(line, name)`` of each call in ``tree`` of a function of :data:`SOIL_N_FAMILY` (by name or
    attribute) without ``soil_n=``; the maize day ``day_dssat486_n(..., nitrogen=False)`` excepted."""
    names = {f.__name__ for f in SOIL_N_FAMILY}
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        kw = {k.arg: k.value for k in node.keywords}
        if name not in names or "soil_n" in kw:
            continue
        off = kw.get("nitrogen")
        if name == "day_dssat486_n" and isinstance(off, ast.Constant) and off.value is False:
            continue
        out.append((node.lineno, name))
    return out


def test_every_call_of_the_family_names_its_form() -> None:
    """No result depends on the default and no mixed pairing is written by omission: every call of the
    eleven in ``src/``, ``tests/`` and ``scripts/`` names ``soil_n=``."""
    probe = ast.parse(
        "day_dssat486_n(SLOT)\nday_dssat486_n(SLOT, nitrogen=False)\nnday.n_day_outputs(SLOT, **kw)\n"
        "n_day_problems(soil_n='replay')\nn_port_spec('P7', soil_n='computed')\n"
    )
    assert _omitting_soil_n(probe) == [(1, "day_dssat486_n"), (3, "n_day_outputs")]
    root = Path(__file__).resolve().parents[2]
    bad = [
        f"{path.relative_to(root)}:{line} {name}"
        for d in ("src", "tests", "scripts")
        for path in sorted((root / d).rglob("*.py"))
        for line, name in _omitting_soil_n(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert bad == []


def test_initial_tfnity_at_zero_soil_temperature() -> None:
    """SoilNi SEASINIT runs before STEMP's (LAND.for:239 before 254): ``TFNITY`` from ``ST = 0``, while the
    morning PC3 is STEMP's initialisation; its ``KG2PPM`` is ``10 / (BD DLAYR)`` of the SEASINIT soil,
    carried in ``solutes``' state for the first RATE and equal to PN7's."""
    from agrijax.processes.solutes.init import SEASINIT_ST, solutes_initial

    params, _, state = soil_inputs()
    si = state["solutes"]
    dl = jnp.asarray(crop_case.DLAYR, jnp.float64)
    at0 = solutes_initial(params["solutes"], dl, bd=jnp.asarray(_BD), dtype=jnp.float64)
    assert SEASINIT_ST == 0.0
    assert np.asarray(si.tfnity).tobytes() == np.asarray(at0.tfnity).tobytes()
    assert float(np.max(np.abs(np.asarray(si.tfnity)))) == 0.0  # ST = 0 is below the nitrification minimum
    dt = si.kg2ppm.dtype  # float32 in the float32 tier: formed in that precision
    kg = np.asarray(10.0 / (jnp.asarray(_BD, dt) * jnp.asarray(crop_case.DLAYR, dt)))
    assert np.asarray(si.kg2ppm).tobytes() == kg.tobytes()
    assert np.asarray(state["iface"]["soil_n_conc"].kg2ppm).tobytes() == kg.tobytes()
    assert float(np.min(np.asarray(state["iface"]["soil_temp_dssat"].st))) > 0.0


def _view_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    _, forcing, state = soil_inputs()
    ft = jax.tree_util.tree_map(lambda x: x[1], forcing)
    return state, ft


#: the state paths of the forcing view and a perturbation of each (the computed state of the day)
#: the perturbed state of the day -> the field of the view that follows it (``es_lyr``: the ESR layer
#: evaporation PD1 of MESEV = S, whose upward sum SoilNi reads as UPFLOW)
_PERTURB = {"es": "es", "snow": "snow", "drn": "drn", "upflow": "upflow", "es_lyr": "upflow"}
#: the ports ``solutes.rate`` reads itself (P7, PC3, P6 ``lai``, PD2): not in the view
_PORT_READS = ("sw", "st", "xhlai", "msalb")


def _bump(state: dict[str, Any], field: str) -> dict[str, Any]:
    from agrijax.core.state import get_path, set_path

    path = {
        "sw": "soil_water.theta", "st": "iface.soil_temp_dssat.st", "es": "iface.evaporation.soil_evaporation",
        "msalb": "iface.soil_albedo.msalb", "snow": "soil_water.snow", "xhlai": f"iface.canopy.{SLOT}.lai",
        "drn": "soil_water.flux.drn", "upflow": "soil_water.flux.upflow",
        "es_lyr": "iface.evaporation.soil_evaporation_layers",
    }[field]  # fmt: skip
    return set_path(state, path, get_path(state, path) + 0.125)


@pytest.mark.parametrize("bump", _PORT_READS)
def test_solutes_rate_reads_the_day_through_its_ports(bump) -> None:
    """A perturbed P7, PC3, P6 ``lai`` or PD2 leaves the forcing view as it is and reaches the kernel's
    own port field (the binding of :data:`SOLUTES_PORTS`); the start-of-day ``SW`` and yesterday's ``ST``
    move the day's ``solutes.rate`` (the kernel's sensitivity to ``XHLAI`` and ``MSALB``, which enter
    only through the oxidation layer's algal activity, is ``test_solutes_ports.py``'s, on an
    unincorporated fertiliser)."""
    from agrijax.core.ports import Binding
    from agrijax.core.state import get_path

    params, forcing, state = soil_inputs()
    ft = jax.tree_util.tree_map(lambda x: x[1], forcing)
    moved_state = _bump(state, bump)
    base = solutes_day_forcing(state, ft, slot=SLOT)
    moved = solutes_day_forcing(moved_state, ft, slot=SLOT)
    for a_, b_ in zip(jax.tree_util.tree_leaves(base), jax.tree_util.tree_leaves(moved), strict=True):
        assert np.asarray(a_).tobytes() == np.asarray(b_).tobytes(), bump
    ports = {k: v.format(slot=SLOT) for k, v in nday.SOLUTES_PORTS.items()}
    binding = Binding(own="solutes", ports=tuple(ports.items()))
    field = {"sw": "sw", "st": "soil_temp.st", "xhlai": "canopy.lai", "msalb": "albedo.msalb"}[bump]
    v0, v1 = get_path(binding.gather(state), field), get_path(binding.gather(moved_state), field)
    np.testing.assert_array_equal(np.asarray(v1), np.asarray(v0) + 0.125)
    if bump in ("sw", "st"):
        proc = n_day_processes(SLOT, soil_n="computed")["solutes.rate"]
        g0, g1 = proc(state, params, ft), proc(moved_state, params, ft)
        changed = [
            w for w in proc.writes
            if any(
                np.asarray(x).tobytes() != np.asarray(y).tobytes()
                for x, y in zip(
                    jax.tree_util.tree_leaves(get_path(g0, w)), jax.tree_util.tree_leaves(get_path(g1, w)),
                    strict=True,
                )
            )
        ]  # fmt: skip
        assert changed, bump


@pytest.mark.parametrize("bump", sorted(_PERTURB))
def test_the_forcing_view_follows_the_computed_state(bump) -> None:
    state, ft = _view_inputs()
    field = _PERTURB[bump]
    base = solutes_day_forcing(state, ft, slot=SLOT)
    moved = solutes_day_forcing(_bump(state, bump), ft, slot=SLOT)
    assert not np.array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(moved, field))), bump
    others = [k for k in SOLUTES_FORCING_SOURCES if k not in (field, "additions")]
    for k in others:
        assert np.asarray(getattr(base, k)).tobytes() == np.asarray(getattr(moved, k)).tobytes(), (field, k)


def test_the_forcing_view_ignores_a_replayed_driver_table() -> None:
    """A replayed table of the soil drivers in the forcing (the soil-nitrogen season test drivers, ``SolutesForcing``) does not
    reach the view; only the labelled SOILPROP replay does."""
    state, ft = _view_inputs()
    base = solutes_day_forcing(state, ft, slot=SLOT)
    junk = jax.tree_util.tree_map(lambda x: jnp.full_like(x, 7), base)
    moved = solutes_day_forcing(state, {**ft, "solutes": junk}, slot=SLOT)
    for a_, b_ in zip(jax.tree_util.tree_leaves(base), jax.tree_util.tree_leaves(moved), strict=True):
        assert np.asarray(a_).tobytes() == np.asarray(b_).tobytes()
    soilprop = {**ft, "n_soil": ft["n_soil"].replace(bd=ft["n_soil"].bd * 1.01)}
    assert not np.array_equal(
        np.asarray(solutes_day_forcing(state, soilprop, slot=SLOT).bd), np.asarray(base.bd)
    )


def test_the_esr_upflow_is_the_upward_sum_of_its_layer_evaporation() -> None:
    """MESEV = S: UPFLOW(L) = UPFLOW(L+1) + ES_LYR(L) / 10 (SPAM/ESR_SoilEvap.for:175-179) of yesterday's
    ESR call (PD1 ``soil_evaporation_layers`` [cm d-1]) on top of WATBAL's (0 with MESEV = S)."""
    from agrijax.core.state import set_path

    state, ft = _view_inputs()
    nl = len(crop_case.DLAYR)
    es_lyr = jnp.asarray(np.linspace(0.05, 0.0, nl) * np.r_[np.ones(4), np.zeros(nl - 4)])
    state = set_path(state, "soil_water.flux.upflow", jnp.zeros(nl))
    state = set_path(state, "iface.evaporation.soil_evaporation_layers", es_lyr)
    v = solutes_day_forcing(state, ft, slot=SLOT)
    want = np.asarray([float(np.sum(np.asarray(es_lyr)[i:])) for i in range(nl)])
    np.testing.assert_allclose(np.asarray(v.upflow), want, rtol=1e-15, atol=0.0)


def test_es_is_ten_times_pd1() -> None:
    """``ES`` [mm d-1] of the view is ten times PD1's ``ES / 10`` [cm d-1] (SPAM's store is not a port;
    the round trip is within one float64 ulp of SPAM's own value, measured on the nitrogen-on set)."""
    state, ft = _view_inputs()
    from agrijax.core.state import set_path

    state = set_path(state, "iface.evaporation.soil_evaporation", jnp.asarray(0.123, jnp.float64))
    state = set_path(state, "surface.soil_evap.es", jnp.asarray(7.0, jnp.float64))
    v = solutes_day_forcing(state, ft, slot=SLOT)
    pd1 = jnp.asarray(0.123, jnp.float64)  # float32 in the float32 tier: ten times in that precision
    assert np.asarray(v.es).tobytes() == np.asarray(pd1 * 10.0).tobytes()
    # the INTEGR view reads no state
    w = solutes_day_forcing(_bump(state, "drn"), ft, slot=SLOT, phase="integr")
    assert np.asarray(w.kg2ppm_integr).tobytes() == np.asarray(ft["n_soil"].kg2ppm_integr).tobytes()
    assert float(np.max(np.abs(np.asarray(w.drn)))) == 0.0


def _stemp_st(state: dict[str, Any], params: dict[str, Any], ft: dict[str, Any]) -> np.ndarray:
    """``ST`` of one ``soil_heat.stemp`` call and the carried ``TDL`` (``DUL`` enters ``ST`` only through
    ``TDL`` with the water balance off, STEMP.for:217, 229-234)."""
    proc = n_day_processes(SLOT, soil_n="computed")["soil_heat.stemp"]
    g = proc(state, params, ft)
    return np.concatenate(
        [np.asarray(g["iface"]["soil_temp_dssat"].st), np.asarray(g["soil_heat"].tdl)[None]]
    )


@pytest.mark.parametrize("name", ["bd", "dul", "ll", "dlayr"])
def test_stemp_reads_the_days_soilprop_not_the_static_soil(name) -> None:
    params, forcing, state = soil_inputs()
    ft = jax.tree_util.tree_map(lambda x: x[1], forcing)
    base = _stemp_st(state, params, ft)
    if name == "bd":
        moved = {**ft, "n_soil": ft["n_soil"].replace(bd=ft["n_soil"].bd * 1.1)}
    else:
        soil = ft["soil"].soil
        moved = {**ft, "soil": ft["soil"].replace(soil=soil.replace(**{name: getattr(soil, name) * 1.1}))}
    assert not np.array_equal(_stemp_st(state, params, moved), base), name
    heat = params["soil_heat"]
    static = {**params, "soil_heat": heat.replace(**{name: getattr(heat, name) * 1.1})}
    assert _stemp_st(state, static, ft).tobytes() == base.tobytes(), name


def test_stemp_seasinit_weather_convention() -> None:
    """The SEASINIT day of STEMP: the start day's TMAX/TMIN with the next day's DAYL, DEC, SNUP, SNDN
    (weathr.for:250, 268, 303), the next day's DOY, and TAV / TAMP 20 / 5 degC for a header without them."""
    from agrijax.forcing.dssat_weather import daylength486

    w = dict(tmax=31.0, tmin=17.0, srad=21.0, par=-1.0, tdew=15.0, windsp=120.0)
    got = stemp_seasinit_weather(start_doy=120, next_doy=121, xlat=33.4, dtype=jnp.float64, **w)
    day = lambda x: jnp.asarray([x], jnp.float64)  # noqa: E731
    want = dssat_hourly_weather(
        hourly_geometry([120], 33.4, sun=daylength486([121], 33.4)), *(day(w[k]) for k in w)
    )
    same_day = dssat_hourly_weather(hourly_geometry([120], 33.4), *(day(w[k]) for k in w))
    assert float(got.tavg) == float(want.tgroav[0])
    assert float(got.tavg) != float(same_day.tgroav[0])
    assert (float(got.doy), float(got.tmax), float(got.srad)) == (121.0, 31.0, 21.0)
    assert stemp_tav_tamp(None, -99.0) == (20.0, 5.0)
    assert stemp_tav_tamp(23.5, 7.25) == (23.5, 7.25)


def test_the_soil_modules_are_unregistered_wrappers() -> None:
    procs = n_day_processes(SLOT, soil_n="computed")
    for name in ("solutes.rate", "solutes.integr", "soil_om.rate", "soil_heat.stemp"):
        assert procs[name].key is None, name
    assert procs["solutes.rate"].source.startswith("DSSAT-CSM v4.8.6.0 Soil/Inorganic_N/SOILNI.for RATE")


# ------------------------------------------------------------------ the pest switch (harness, fixtures)
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "n_day"


def _harness() -> Any:
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "integration" / "day_dssat486_n_harness.py"
    spec = importlib.util.spec_from_file_location("_n_day_harness", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # the harness's dataclasses resolve their module
    spec.loader.exec_module(mod)
    return mod


def test_the_pest_switch_on_the_fixtures() -> None:
    """ISWDIS = Y with pest damage in the T file is refused; without observations of a pest column (or
    with ISWDIS = N) the day runs (Plant/Generic-Pest/PEST.for:174-178)."""
    h = _harness()
    pst = _FIXTURES / "NTST9101.PST"
    assert h.pest_ids(pst) == ("PLAD", "PLMD", "NWPD")
    pests, plain = _FIXTURES / "NTST9101.MZT", _FIXTURES / "NTST9102.MZT"
    assert h.pest_refusal("N", pests, 1, 1991060, pst) is None
    why = h.pest_refusal("Y", pests, 1, 1991060, pst)
    assert why is not None and "PLAD" in why
    assert h.pest_refusal("Y", pests, 2, 1991060, pst) is None  # the pest column missing (-99)
    # observed on or before planting only: IPPROG skips DAPP = 0 (IPPROG.for:181-182)
    assert h.pest_refusal("Y", pests, 1, 1991085, pst) is None
    assert h.pest_refusal("Y", pests, 1, 1991080, pst) is None  # the last on the planting day: DAPP = 0
    assert h.pest_refusal("Y", pests, 1, 1991079, pst) is not None  # the day after planting: DAPP = 1
    assert h.pest_refusal("Y", plain, 1, 1991060, pst) is None
    assert h.pest_refusal("Y", None, 1, 1991060, pst) is None


# ------------------------------------------------------------------ the report stamp (harness)
def test_write_report_stamps_the_rows_file(tmp_path: Path, monkeypatch) -> None:
    """``write_report`` writes the rows unchanged and ``<name>.meta.json`` beside them: the tested head
    (the first commit of the staged commit graph, else ``git rev-parse HEAD``), the job, the UTC time,
    the row count and the sha256 of the rows file."""
    import hashlib
    import json

    h = _harness()
    graph = tmp_path / "git_graph"
    graph.write_text("abc123 def456 0789ab\ndef456 012345\n")
    monkeypatch.setattr(h, "GIT_GRAPH", graph)
    monkeypatch.setenv(h.JOB_ENV, "4242")
    rows = [{"run": "X_t01", "yield": 1.5}, {"run": "X_t02", "yield": 2.0}]
    p = h.write_report(rows, tmp_path, "report_test.json")
    assert p == tmp_path / h.REPORT_DIR / "report_test.json"
    assert p.read_text() == json.dumps(rows, indent=1, default=float)
    meta = json.loads((p.parent / "report_test.json.meta.json").read_text())
    assert set(meta) == {"report", "head", "job", "utc", "rows", "sha256"}
    assert (meta["report"], meta["head"], meta["job"], meta["rows"]) == (
        "report_test.json",
        "abc123",
        "4242",
        2,
    )
    assert meta["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert meta["utc"].endswith("Z") and len(meta["utc"]) == len("2026-01-01T00:00:00Z")
    # no staged graph: the head a git program reports, None without a git program or a repository; no
    # job (fake git programs, so the test needs neither git nor a checkout)
    monkeypatch.setattr(h, "GIT_GRAPH", tmp_path / "absent")
    monkeypatch.delenv(h.JOB_ENV)

    def head_with(git: str) -> object:
        monkeypatch.setattr(h, "GIT", git)
        out = h.write_report(rows, tmp_path, "report_test.json").parent / "report_test.json.meta.json"
        meta = json.loads(out.read_text())
        assert meta["job"] is None
        return meta["head"]

    assert head_with(str(tmp_path / "no_such_git")) is None
    if os.name == "posix":
        fake = tmp_path / "fake_git"
        fake.write_text("#!/bin/sh\necho 0123456789abcdef\n")
        fake.chmod(0o755)
        assert head_with(str(fake)) == "0123456789abcdef"
        fails = tmp_path / "failing_git"
        fails.write_text("#!/bin/sh\nexit 128\n")
        fails.chmod(0o755)
        assert head_with(str(fails)) is None


# ------------------------------------------------------------------ the static soil (harness)
def _soilprop_tables(days: np.ndarray, scale: float = 1.0) -> dict[str, dict[str, np.ndarray]]:
    """Synthetic nitrogen-on tables of the ``SOILPROP`` replay on ``days`` (the static soil times
    ``scale``)."""
    site, n = _site(), days.shape[0]
    tile = lambda v: np.tile(np.asarray(v, np.float64) * scale, (n, 1))  # noqa: E731
    return {
        "soil_drivers": {"date": days, "SP_BD": tile(_BD)},
        "soil_props_on": {"date": days, "KG2PPM": tile(10.0 / (_BD * site.dlayr)), "DS": tile(site.ds),
                          "DLAYR": tile(site.dlayr), "LL": tile(site.ll), "DUL": tile(site.dul)},
    }  # fmt: skip


def _same(a: Any, b: Any) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb)
    )


def test_the_static_soil_reads_no_replay_table() -> None:
    """``soilprop="static"``: the soil's ``BD`` and ``KG2PPM = 10 / (BD DLAYR)`` (REAL*4,
    SOILDYN.for:997) every day and the soil as the SEASINIT soil; a perturbed replay table changes
    nothing, while the replay reads it."""
    h = _harness()
    _, forcing, _ = soil_inputs()
    days = np.asarray(forcing["n_soil"].yrdoy, np.int64)
    nl = len(crop_case.DLAYR)
    site = _site()
    tables, moved = _soilprop_tables(days), _soilprop_tables(days, 1.1)
    static = h.soilprop_of("static", days, nl, site=site, bd=_BD, tables=tables)
    assert _same(static, h.soilprop_of("static", days, nl, site=site, bd=_BD, tables=moved))
    assert _same(static, h.soilprop_of("static", days, nl, site=site, bd=_BD))
    assert not _same(
        h.soilprop_of("replay", days, nl, tables=tables), h.soilprop_of("replay", days, nl, tables=moved)
    )
    dt = np.asarray(static.bd).dtype
    kg = (np.float32(10.0) / (_BD.astype(np.float32) * np.asarray(site.dlayr, np.float32))).astype(np.float64)
    assert np.asarray(h.static_kg2ppm(_BD, site.dlayr)).tobytes() == kg.tobytes()
    for t in (0, days.shape[0] - 1):
        assert np.asarray(static.kg2ppm_integr[t]).tobytes() == kg.astype(dt).tobytes()
        assert np.asarray(static.bd[t]).tobytes() == _BD.astype(dt).tobytes()
    for k in ("ds", "dlayr", "ll", "dul"):
        assert np.asarray(static.seasinit[k]).tobytes() == np.asarray(getattr(site, k), dt).tobytes(), k
    with pytest.raises(ValueError, match="soilprop"):
        h.soilprop_of("dynamic", days, nl, site=site, bd=_BD)


def _with_static_soil(forcing: dict[str, Any], sp: Any, site: Any) -> dict[str, Any]:
    """``forcing`` on the static soil ``site`` with the soil properties ``sp`` of :func:`soilprop_of`."""
    n = forcing["n_soil"].bd.shape[0]
    soil = forcing["soil"].soil
    tile = lambda v: jnp.broadcast_to(jnp.asarray(v, soil.dul.dtype), (n, *np.shape(v)))  # noqa: E731
    day = soil.replace(**{k: tile(getattr(site, k)) for k in ("dlayr", "ds", "ll", "dul", "sat")})
    return {**forcing, "soil": forcing["soil"].replace(soil=day),
            "n_soil": forcing["n_soil"].replace(bd=sp.bd, kg2ppm_integr=sp.kg2ppm_integr)}  # fmt: skip


def test_a_perturbed_static_soil_moves_st_and_the_solutes_soil() -> None:
    """On the synthetic season: a changed static soil (``BD`` and ``DUL`` of the soil file) changes the
    day's ``ST`` and the soil fields of the ``SolutesForcing`` view."""
    import dataclasses as dc

    h = _harness()
    params, forcing, state = soil_inputs()
    days = np.asarray(forcing["n_soil"].yrdoy, np.int64)
    nl = len(crop_case.DLAYR)
    site = _site()
    moved_site = dc.replace(site, dul=np.asarray(site.dul) * 1.05)
    base = _with_static_soil(forcing, h.soilprop_of("static", days, nl, site=site, bd=_BD), site)
    moved = _with_static_soil(
        forcing, h.soilprop_of("static", days, nl, site=moved_site, bd=_BD * 1.1), moved_site
    )
    ft = jax.tree_util.tree_map(lambda x: x[1], base)
    ft_m = jax.tree_util.tree_map(lambda x: x[1], moved)
    assert not np.array_equal(_stemp_st(state, params, ft), _stemp_st(state, params, ft_m))
    v, vm = solutes_day_forcing(state, ft, slot=SLOT), solutes_day_forcing(state, ft_m, slot=SLOT)
    for k in ("bd", "dul", "kg2ppm_integr"):
        assert not np.array_equal(np.asarray(getattr(v, k)), np.asarray(getattr(vm, k))), k
    for k in ("dlayr", "ll", "sat", "rain", "srad"):
        assert np.asarray(getattr(v, k)).tobytes() == np.asarray(getattr(vm, k)).tobytes(), k


# ------------------------------------------------------------------ a perturbed cultivar (harness)
_CUL = Path(__file__).resolve().parents[1] / "fixtures" / "dssat" / "MZCER048.CUL"
#: the perturbed rows (P1, P2, P5, G2, G3, PHINT) at the file's decimals; one more decimal is a rounding
#: tie, either way
PERTURBED = {
    "BRPI0202_t01": ("186.2", "0.475", "720.1", "871.5", "5.355", "39.00"),
    "FLSC8101_t02": ("152.0", "0.665", "902.5", "887.25", "8.82", "38.45"),
    "IBWA8301_t01": ("325.3", "0.231", "897.3", "794.4", "5.77", "38.45"),
    "IUAF9901_t01": ("247.0", "0.095", "760.0", "931.0", "5.985", "45.60"),
    "SIAZ9501_t03": ("266.0", "0.285", "749.55", "735.0", "6.35", "45.60"),
    "UFGA8201_t01": ("246.05", "1.133", "899.7", "970.5", "8.58", "40.85"),
    "SIAZ9601_t05": ("266.0", "0.285", "749.55", "735.0", "6.35", "45.60"),
}
_SIX = ("P1", "P2", "P5", "G2", "G3", "PHINT")


def _ties(text: str, decimals: int) -> set[float]:
    """The values ``text`` stands for at ``decimals``: itself, or both neighbours of a tie."""
    from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

    q = Decimal(1).scaleb(-decimals)
    return {float(Decimal(text).quantize(q, rounding=r)) for r in (ROUND_FLOOR, ROUND_CEILING)}


def test_the_seven_perturbed_cultivars() -> None:
    """The perturbation of the default tier's seven treatments on the published rows of
    ``MZCER048.CUL``: strictly inside the CERES bounds, every coefficient moved, the season coefficients
    down, G2 and G3 by the rule, equal to the table at the file's decimals, stable when written."""
    from agrijax.calib.ceres import CERES_SPECS
    from agrijax.io.dssat import read_cul
    from agrijax.io.dssat.cultivar_write import cul_precision, cul_written

    h = _harness()
    assert h.CUL_DECIMALS == cul_precision(_CUL)
    assert set(h.PERTURB_INGENO) == set(PERTURBED)
    cul = read_cul(_CUL)
    for key, ingeno in h.PERTURB_INGENO.items():
        row = {c: float(cul.loc[ingeno, c]) for c in _SIX}
        got = h.perturbed_cultivar(row, CERES_SPECS)
        assert cul_written(got, decimals=h.CUL_DECIMALS) == got, key
        for c, want in zip(_SIX, PERTURBED[key], strict=True):
            lo, hi = CERES_SPECS[c].lower, CERES_SPECS[c].upper
            assert lo < got[c] < hi and got[c] != row[c], (key, c, got[c])
            if c in h.SEASON_COEFFICIENTS:
                assert got[c] < row[c], (key, c)
            else:
                assert (got[c] > row[c]) == ((1.0 + h.PERTURB_REL) * row[c] < hi), (key, c)
            assert got[c] in _ties(want, h.CUL_DECIMALS[c]), (key, c, got[c], want)


def test_the_perturbation_falls_back_at_the_bounds() -> None:
    """A season coefficient whose move reaches the lower bound goes half way to it; a kernel coefficient
    whose move reaches the upper bound moves down instead."""
    from agrijax.calib.ceres import CERES_SPECS

    h = _harness()
    row = {"P1": 5.2, "P2": 0.5, "P5": 600.0, "G2": 980.0, "G3": 16.0, "PHINT": 39.0}
    got = h.perturbed_cultivar(row, CERES_SPECS)
    assert got == {"P1": 5.1, "P2": 0.475, "P5": 590.0, "G2": 931.0, "G3": 15.2, "PHINT": 38.5}
    at = {"P1": 100.0, "P2": 0.5, "P5": 700.0, "G2": 600.0, "G3": 10.0, "PHINT": 40.0}  # 0.95 c = 38 = lower
    assert h.perturbed_cultivar(at, CERES_SPECS)["PHINT"] == 39.0
    # moves that meet a bound only at the file's decimals: 0.95 * 40.004 = 38.0038 -> 38.00 (lower),
    # 1.05 * 942.83 = 989.97 -> 990.0 (upper)
    near = {**at, "G2": 942.83, "PHINT": 40.004}
    got = h.perturbed_cultivar(near, CERES_SPECS)
    assert (got["PHINT"], got["G2"]) == (39.0, 895.7), got


# ------------------------------------------------------------------ the frozen-baseline comparison (harness)
def test_the_baseline_comparison_names_every_difference() -> None:
    """``baseline_differences``: equal arrays pass; a NaN on either side, a changed finite mask, a value
    beyond 1e-12 and a gradient array that becomes zero each fail naming the leaf; ``equal_nan`` is never
    used."""
    h = _harness()
    want = {"a.x": np.linspace(1.0, 2.0, 6).reshape(2, 3), "a.n": np.arange(4), "g.p1": np.array(0.25)}
    same = {k: v.copy() for k, v in want.items()}
    assert h.baseline_differences(same, want) == []
    assert h.baseline_differences(same, want, gradients=True) == []
    near = {**same, "a.x": want["a.x"] * (1.0 + 1e-13)}
    assert h.baseline_differences(near, want) == []

    def one(got: dict[str, Any], w: dict[str, Any] = want, **kw: Any) -> list[str]:
        out = h.baseline_differences(got, w, **kw)
        assert len(out) == 1, out
        return out

    nan = want["a.x"].copy()
    nan[1, 2] = np.nan
    assert "a.x" in one({**same, "a.x": nan})[0] and "non-finite" in one({**same, "a.x": nan})[0]
    assert "non-finite" in one(same, {**want, "a.x": nan})[0]  # the snapshot side
    both = one({**same, "a.x": nan}, {**want, "a.x": nan})  # NaN on both sides: never equal_nan
    assert "a.x" in both[0]
    inf = want["a.x"].copy()
    inf[0, 0] = np.inf
    msg = one({**same, "a.x": inf}, {**want, "a.x": nan})[0]
    assert "a.x" in msg and "finite mask differs" in msg
    assert "max |d|" in one({**same, "a.x": want["a.x"] + 1e-9})[0]
    assert "only in the snapshot" in one({k: v for k, v in same.items() if k != "a.n"})[0]
    assert "not in the snapshot" in one({**same, "a.extra": np.zeros(2)})[0]
    assert "shape" in one({**same, "a.n": np.arange(5)})[0]
    # a gradient array that becomes zero inside the tolerance fails by the zero set, by name
    tiny = {**want, "g.p1": np.array(1e-14)}
    lost = one({**same, "g.p1": np.array(0.0)}, tiny, gradients=True)[0]
    assert "g.p1" in lost and "zero, the snapshot's nonzero" in lost
    assert h.baseline_differences({**same, "g.p1": np.array(0.0)}, tiny) == []  # the values alone pass
    gained = one({**same, "g.p1": np.array(1e-14)}, {**want, "g.p1": np.array(0.0)}, gradients=True)[0]
    assert "g.p1" in gained and "nonzero, the snapshot's zero" in gained

"""the replay cross-checks of the nitrogen day (both forms: the soil mineral nitrogen replayed or computed).

(1) **Assembly level.** The nitrogen day built with nitrogen off is the maize day: the same entries,
lags and contract table, the state class ``CeresMaizeState`` (no nitrogen leaf, no nitrogen port),
and one season is bit-identical on every leaf (``atol = rtol = 0``) on the maize free run's inputs
(the nitrogen-off tables of the two default free-run treatments, ``test_day_dssat486_free.py``) and on
three synthetic seasons; every nitrogen entry of the crop raises on a crop state without the nitrogen
leaf. No ``ISWNIT`` switch is ported into the nitrogen entries: DSSAT's nitrogen-off path is what the
faithful maize day computes. The identity holds by construction (with nitrogen off the day returns the
maize day's own :class:`~agrijax.core.day.Day` and processes); the season runs guard that construction
against a later change, not the crop: the crop entries the two share are guarded by the frozen CERES
baseline (``test_ceres_baseline.py``, its snapshot inputs), which this file does not rerun.

(2) **Computed = replayed.** The computed day's daily P10 (``NSTRES``, ``AGEFAC``, ``NDEF3``, ``NPOOL``)
and PN6, written by a replay entry in place of the P10 producer (``n_supply.<slot>.ceres_maize_nfacto``)
and read by the growth's ``nstress_replay`` variant, reproduce the crop bit for bit on the three
synthetic seasons and the seven default-tier treatments (``RNFAC`` pinned: the roots are the
``port_soil_n`` variant on the same soil nitrogen); a second run with the faithful roots
(``RNFAC = 1``) reports the share of the root nitrogen factor in the yield. The same on the second
form of the day (computed soil nitrogen, organic matter and soil temperature) on the default tier, with
the soil modules' states and ports bit for bit as well.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as h
import jax
import numpy as np
import pytest

from agrijax.core import run
from agrijax.core.ports import bind
from agrijax.core.state import leaf_paths
from agrijax.iface.contract import DSSAT_DAY_REF
from agrijax.models.day_dssat486 import day_dssat486, day_processes
from agrijax.models.day_dssat486_n import N_SLOT, day_dssat486_n, n_day_processes
from agrijax.models.entries import replay_entry
from agrijax.processes.crop.ceres_maize import CROP_PROCESSES, CeresMaizeState
from agrijax.processes.crop.ceres_maize.n_model import CROP_PORTS
from agrijax.processes.crop.ceres_maize.n_tissue import ceres_n_conc, ceres_n_floor, ceres_n_tissue
from agrijax.processes.crop.ceres_maize.n_uptake import ceres_n_uptake
from agrijax.sites.dssat_free_run import free_run_inputs, season_outputs

pytestmark = [
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the cross-checks run in float64"),
]

SLOT = N_SLOT
#: the maize free run's default treatments with nitrogen-off tables (test_day_dssat486_free.py)
MAIZE_FREE = (("UFGA8201", 1), ("IUAF9901", 1))
_NFACTO = f"n_supply.{SLOT}.ceres_maize_nfacto"


def _run(model: Any, params: Any, forcing: Any, state: Any) -> tuple[Any, Any]:
    return jax.jit(lambda p, f, s: run(model, p, f, s, return_final=True))(params, forcing, state)


def _differ(a: Any, b: Any) -> list[str]:
    """Leaves of ``a`` and ``b`` that differ in any bit (same structure required)."""
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    names = leaf_paths(a)
    return [
        n for n, x, y in zip(names, la, lb, strict=True) if np.asarray(x).tobytes() != np.asarray(y).tobytes()
    ]


# ------------------------------------------------------------------ (1) nitrogen off is the maize day
def test_nitrogen_off_assembly_is_the_maize_day() -> None:
    off, maize = day_dssat486_n(SLOT, nitrogen=False), day_dssat486(SLOT)
    assert off == maize and off.ref == DSSAT_DAY_REF
    assert off.lags == maize.lags and off.owners == maize.owners and off.phased_writes == maize.phased_writes
    procs = n_day_processes(SLOT, nitrogen=False, soil_n="replay")
    ref = day_processes(SLOT)
    assert list(procs) == list(ref)
    for k in ref:
        assert (procs[k].reads, procs[k].writes, procs[k].source) == (
            ref[k].reads,
            ref[k].writes,
            ref[k].source,
        )


def _off_models(mesev: str = "R") -> tuple[Any, Any]:
    maize = day_dssat486(SLOT).compile(
        day_processes(SLOT, mesev=mesev), outputs=season_outputs(), exact_lags=True
    )
    off = day_dssat486_n(SLOT, nitrogen=False).compile(
        n_day_processes(SLOT, mesev=mesev, nitrogen=False, soil_n="replay"),
        outputs=season_outputs(),
        exact_lags=True,
    )
    return maize, off


@pytest.mark.parametrize(("seed", "scale"), h.SYNTHETIC)
def test_nitrogen_off_synthetic_seasons_bit_identical(seed: int, scale: float) -> None:
    params, forcing, state = h.synthetic_inputs(seed, scale, nitrogen=False)
    assert type(state["crops"][SLOT]) is CeresMaizeState
    maize, off = _off_models()
    a, b = _run(maize, params, forcing, state), _run(off, params, forcing, state)
    assert _differ(a, b) == []


@pytest.mark.allow_skip(reason="needs dscsm048 v4.8.6.0 and the maize free-run tables")
@pytest.mark.parametrize(("exp", "trno"), MAIZE_FREE)
def test_nitrogen_off_free_run_bit_identical(exp: str, trno: int, data_dir: Path, tmp_path: Path) -> None:
    from agrijax.sites.dssat_free_run import missing_tables, run_reference

    if not h.DSCSM.is_file() or missing_tables(exp, trno, data_dir):
        pytest.skip("no dscsm048 or no nitrogen-off free-run tables")
    out = run_reference(h.MAIZE / f"{exp}.MZX", trno, tmp_path / exp)
    x = free_run_inputs(h.MAIZE / f"{exp}.MZX", trno, out, data_dir, source="tables")
    p = x.params()
    s = x.state(p)
    assert type(s["crops"][SLOT]) is CeresMaizeState
    maize, off = _off_models(x.mesev)
    f = x.forcing()
    assert _differ(_run(maize, p, f, s), _run(off, p, f, s)) == []


@pytest.mark.parametrize("proc", [ceres_n_conc, ceres_n_tissue, ceres_n_uptake, ceres_n_floor])
def test_every_nitrogen_entry_raises_without_the_nitrogen_leaf(proc) -> None:
    params, forcing, state = h.synthetic_inputs(7, 1.0)
    crop = state["crops"][SLOT].replace(n=None)
    state = {**state, "crops": {SLOT: crop}}
    entry = bind(
        proc,
        own=f"crops.{SLOT}",
        ports={k: v.format(slot=SLOT) for k, v in CROP_PORTS.items()},
        params="crop",
        forcing="crop",
    )
    ft = jax.tree_util.tree_map(lambda x: x[0], forcing)
    with pytest.raises(ValueError, match="nitrogen=True"):
        entry(state, params, ft)


# ------------------------------------------------------------------ (2) computed = replayed
def _whole_state(state: Any, params: Any, forcing_t: Any) -> Any:
    return state


def _computed_and_replayed(mesev: str, soil_n: str = "replay") -> tuple[Any, Any, Any]:
    """The computed nitrogen day (the form ``soil_n``), the same day with P10 / PN6 replayed, and with the
    faithful roots (``RNFAC = 1``) as well; outputs: the whole state."""
    day = day_dssat486_n(SLOT, soil_n=soil_n)
    computed = day.compile(
        n_day_processes(SLOT, mesev=mesev, soil_n=soil_n), outputs=_whole_state, exact_lags=True
    )
    replay = replay_entry(
        _NFACTO,
        {f"iface.crop_n.{SLOT}": "replay.crop_n", f"iface.crop_nfac.{SLOT}": "replay.crop_nfac"},
        stands_in_reads=computed.processes[computed.names.index(_NFACTO)].reads,
    )
    replayed = day.compile(
        n_day_processes(SLOT, mesev=mesev, soil_n=soil_n, replace={_NFACTO: replay}), outputs=_whole_state
    )
    faithful_roots = bind(
        CROP_PROCESSES[3],
        own=f"crops.{SLOT}",
        ports={k: v.format(slot=SLOT) for k, v in CROP_PORTS.items()},
        params="crop",
        forcing="crop",
        name=f"crops.{SLOT}.roots",
    )
    no_rnfac = day.compile(
        n_day_processes(
            SLOT,
            mesev=mesev,
            soil_n=soil_n,
            replace={_NFACTO: replay, f"crops.{SLOT}.roots": faithful_roots},
        ),
        outputs=_whole_state,
    )
    return computed, replayed, no_rnfac


def _soil_of(traj: Any) -> Any:
    """The soil modules' states and ports of a trajectory of the second form."""
    i = traj["iface"]
    return (
        traj["solutes"],
        traj["soil_om"],
        traj["soil_heat"],
        i["soil_n"],
        i["soil_n_conc"],
        i["som_n_flux"],
    )


def _crosscheck(params: Any, forcing: Any, state: Any, mesev: str, soil_n: str = "replay") -> dict[str, Any]:
    computed, replayed, no_rnfac = _computed_and_replayed(mesev, soil_n)
    run_c = jax.jit(lambda p, f, s: run(computed, p, f, s))
    traj = run_c(params, forcing, state)
    rf = {
        **forcing,
        "replay": {"crop_n": traj["iface"]["crop_n"][SLOT], "crop_nfac": traj["iface"]["crop_nfac"][SLOT]},
    }
    traj_r = jax.jit(lambda p, f, s: run(replayed, p, f, s))(params, rf, state)
    traj_1 = jax.jit(lambda p, f, s: run(no_rnfac, p, f, s))(params, rf, state)
    crop_c, crop_r = traj["crops"][SLOT], traj_r["crops"][SLOT]
    g_c = float(np.asarray(crop_c.growth.grnwt)[-1, 0] * np.asarray(crop_c.phen.ears)[-1, 0])
    g_1 = float(
        np.asarray(traj_1["crops"][SLOT].growth.grnwt)[-1, 0]
        * np.asarray(traj_1["crops"][SLOT].phen.ears)[-1, 0]
    )
    return {
        # the second form: the soil modules follow the replayed crop too (its uptake, its senescence)
        "differ": _differ(crop_c, crop_r)
        + (_differ(_soil_of(traj), _soil_of(traj_r)) if soil_n == "computed" else []),
        "stressed_days": int(np.sum(np.asarray(traj["iface"]["crop_n"][SLOT].nstres) < 1.0)),
        "rnfac_share": (g_1 - g_c) / g_c if g_c > 0 else 0.0,
    }


@pytest.mark.parametrize(("seed", "scale"), h.SYNTHETIC)
def test_computed_factors_replayed_give_the_same_crop_synthetic(seed: int, scale: float) -> None:
    params, forcing, state = h.synthetic_inputs(seed, scale)
    r = _crosscheck(params, forcing, state, "R")
    assert r["differ"] == []
    print(
        f"seed {seed} scale {scale}: {r['stressed_days']} stressed days, RNFAC share of the yield {r['rnfac_share']:.4%}"
    )


@pytest.mark.allow_skip(reason="needs dscsm048 v4.8.6.0 and the nitrogen-on tables of $AGRI_JAX_DATA/n")
def test_computed_factors_replayed_give_the_same_crop_default_tier(data_dir: Path, tmp_path: Path) -> None:
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.DEFAULT_SET)
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    outs = h.references(keys, tmp_path, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    report = {}
    for k in keys:
        nr = h.build(k, outs[k], data_dir)
        p = h.params_of(nr)
        r = _crosscheck(p, h.forcing_of(nr), h.state_of(nr, p), nr.x.mesev)
        assert r["differ"] == [], (k, r["differ"][:10])
        report[k] = {"stressed_days": r["stressed_days"], "rnfac_share": r["rnfac_share"]}
    print(report)


@pytest.mark.allow_skip(reason="needs dscsm048 v4.8.6.0 and the nitrogen-on tables of $AGRI_JAX_DATA/n")
def test_computed_factors_replayed_give_the_same_crop_and_soil_second_form(
    data_dir: Path, tmp_path: Path
) -> None:
    """(2) on the second form (computed soil nitrogen): the crop and the soil modules bit for bit on the
    seven default-tier treatments (:func:`day_dssat486_n_harness.build_soil`)."""
    if not (data_dir / h.SETS).is_file():
        pytest.skip(f"no nitrogen sets under {data_dir / h.SETS}")
    keys = h.set_keys(data_dir, h.DEFAULT_SET)
    miss = [m for k in keys for m in h.missing_inputs(data_dir, k)]
    if miss:
        pytest.skip(f"missing inputs: {miss[:5]}")
    outs = h.references(keys, tmp_path, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    report = {}
    for k in keys:
        r = h.build_soil(k, outs[k], data_dir)
        p = h.soil_params_of(r)
        c = _crosscheck(p, h.soil_forcing_of(r), h.soil_state_of(r, p), r.x.mesev, "computed")
        assert c["differ"] == [], (k, c["differ"][:10])
        report[k] = {"stressed_days": c["stressed_days"], "rnfac_share": c["rnfac_share"]}
    print(report)

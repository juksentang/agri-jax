"""Harness of the plant-nitrogen replay test (``test_ceres_n_replay_dssat.py``): the CERES-Maize crop module of the nitrogen day
(:mod:`agrijax.processes.crop.ceres_maize.n_model`) isolated from the soil, driven by nitrogen-on
drivers only, against ``dscsm048`` with nitrogen on.

The crop is bound as in the nitrogen day (:func:`~agrijax.processes.crop.ceres_maize.n_model.n_crop_entries`,
the computed P10 producer) with its water and snow ports replayed as ``test_ceres_dssat.py`` does
(``ceres_water_replay``, ``ceres_snow_replay``), and its soil nitrogen from the replay producer
(``solutes/forcing_replay@none:replay``, P19 and PN7) through the day's own adapter
(``crops.<slot>.n_remap_in``, P19 -> P20). The drivers, all of the nitrogen-on reference run:

* the weather of its ``Weather.OUT`` and the crop parameters of its ``DSSAT48.INP`` (the one-treatment
  run of :func:`day_dssat486_n_harness.reference`), with the crop's ``DLAYR``, ``LL``, ``DUL``, ``SAT``
  as REAL*4 values (:func:`~agrijax.models.day_dssat486.dssat_soil_values`, as in the nitrogen day's
  params): the water content below is REAL*4, so a layer dried to its lower limit has ``SW = LL``
  exactly, as in the reference. With the decimal ``LL`` such a layer sits 1.2e-10 above it (``LL =
  0.103``), so ``SMDFR`` of ``MZ_NUPTAK`` (MZ_NUPTAK.for:176) and the potential uptake ``TRNU`` are
  above zero, and the call takes the root senescence loss instead of returning at ``TRNU .EQ. 0``
  (:199); measured on SIAZ9601 t02, 1996267 (top layer at its lower limit, no other layer above it):
  ``STOVN`` 0.3 % low, ``NSTD`` 2.3 print units off for the rest of the season;
* ``EOP`` and ``TRWUP`` of the nitrogen-on SPAM RATE exit (``<key>_spam_n_on.npz``);
* the layer water content the crop reads at INTEGR (after the day's ``WATBAL`` INTEGR) at full REAL*4
  precision: the start-of-day ``SW`` of the next day's ``SoilNi`` RATE entry (``<key>_soil_drivers.npz``,
  the same value: nothing changes ``SW`` between the two), the printed ``SoilWat.OUT`` value on the
  season's last day (no next day);
* the soil mineral nitrogen after each day's ``SoilNi`` INTEGR (``<key>_soil_n.npz``).

Criteria (:func:`compare`): the M2 criteria of ``test_ceres_dssat.py`` (daily LAI and CWAD within one
print unit or 1 %, the grain weight within 0.5 % of ``HWAM``, the dates equal) and ``NSTD``, ``VN%D`` (``pcnveg``), ``NUPC``
(``WTNUP 10``), ``GNAD`` (``WTNSD 10``) within one print unit or 1 % on every day; reported per
treatment: the crop's static-soil deviation (the largest relative change of ``DLAYR``, ``LL``, ``DUL``,
``SAT`` of a rooted layer in the nitrogen-on ``SOILPROP``, which the crop does not read: it reads the static soil, as the maize day does).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import day_dssat486_n_harness as dh
import jax
import jax.numpy as jnp
import numpy as np

from agrijax.core import Day, Phase, compose, run
from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.iface.soil import SoilMineralN
from agrijax.io.dssat import read_out, read_plantgro, read_wth
from agrijax.models.day_dssat486 import dssat_soil_values
from agrijax.models.day_dssat486_n import N_SLOT, SOIL_N_PORTS, n_remap_in_entry
from agrijax.processes.crop.ceres_maize import plantgro_outputs
from agrijax.processes.crop.ceres_maize.n_model import n_crop_state
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams
from agrijax.processes.crop.ceres_maize.n_tissue import n_readouts
from agrijax.processes.n_supply.ceres_maize_nfacto import CeresNfactoParams, CeresNfactoState
from agrijax.processes.solutes.replay import SoilNReplayState
from agrijax.sites.dssat_inputs import ceres_forcing, ceres_params
from agrijax.testing.conformance._builtin.ceres_maize_n import CROP_N_STEPS, n_entries

#: acceptance of the crop alone: the season's grain weight within 0.5 % of HWAM (M2)
YIELD_REL = 0.005
SLOT = N_SLOT


def crop_day(slot: str = SLOT) -> Day:
    """The crop module on its own: soil nitrogen replay and the day's P20 adapter, water and snow
    replays, the crop's entries in the nitrogen day's order."""
    return Day(
        ref="none",
        phases=(
            Phase("soil", ("solutes.forcing_replay", f"crops.{slot}.n_remap_in")),
            Phase("management", (f"crops.{slot}.water_replay", f"crops.{slot}.snow_replay")),
            Phase("plant", tuple(e.format(slot=slot) for e in CROP_N_STEPS)),
        ),
    )


def crop_processes(slot: str = SLOT) -> dict[str, Any]:
    """The entries of :func:`crop_day`: the conformance assembly of the crop module
    (:func:`~agrijax.testing.conformance._builtin.ceres_maize_n.n_entries`) with the day's own P20
    adapter in place of the assembly's identity."""
    procs = dict(n_entries(slot))
    procs.pop(f"crops.{slot}.soil_n_identity")
    procs[f"crops.{slot}.n_remap_in"] = n_remap_in_entry(slot)
    assert {"soil_n_out", "soil_n_conc_out"} == set(SOIL_N_PORTS)
    return procs


def crop_outputs(slot: str = SLOT) -> Any:
    def outputs(state: Any, params: Any, forcing_t: Any) -> dict[str, Any]:
        crop = state["crops"][slot]
        out = dict(plantgro_outputs(crop, params["crop"], forcing_t))
        out.update(n_readouts(crop, params["crop"].n_coef()))
        out["nstres"] = state["iface"]["crop_n"][slot].nstres
        return out

    return outputs


@functools.lru_cache(maxsize=2)
def crop_model(slot: str = SLOT) -> Any:
    return crop_day(slot).compile(crop_processes(slot), outputs=crop_outputs(slot))


def initial(p: CeresMaizeNParams, slot: str = SLOT) -> dict[str, Any]:
    """The morning state of the crop module with its producers' empty states."""
    dt = p.soil.dlayr.dtype
    n_layer = int(p.soil.dlayr.shape[-1])
    g = n_crop_state(p, slot, 1, dt)
    g[f"n_supply.{slot}"] = CeresNfactoState()
    g["solutes"] = SoilNReplayState()
    g["iface.soil_n"] = SoilMineralN.zeros(n_layer, dt)
    return compose(g)


def drivers(key: str, out: Path, data_dir: Path) -> tuple[CeresMaizeNParams, dict[str, Any]]:
    """The crop's parameters and forcing of ``key`` from its reference run ``out`` (module docstring)."""
    _, trno = dh.split_key(key)
    inp = out / "DSSAT48.INP"
    geno = dh.dscsm_paths(dh.DSSAT_ENGINE)[1] / "Genotype"
    p0 = ceres_params(str(inp), str(geno / "MZCER048.ECO"), str(geno / "MZCER048.SPE"), iswwat=True)
    cs = p0.soil
    real4 = lambda x: jnp.asarray(dssat_soil_values(x))  # noqa: E731
    p0 = p0.replace(
        soil=cs.replace(dlayr=real4(cs.dlayr), ll=real4(cs.ll), dul=real4(cs.dul), sat=real4(cs.sat))
    )
    p = CeresMaizeNParams.of(p0)
    nl = int(p.soil.dlayr.shape[0])
    row = dh.summary_row(out, trno)
    text = inp.read_text(errors="replace").splitlines()
    wname = next(ln.split()[1] for ln in text if ln.startswith("WEATHERW"))
    lat = float(read_wth(dh.DSSAT_ENGINE / "example_data" / "Weather" / wname).attrs["site"]["LAT"])
    last = int(np.nanmax([row["MDAT"], row["HDAT"]]))
    spam = dh.load_table(data_dir, key, "spam_n_on")
    supply = (spam["date"], np.asarray(spam["EOP"], np.float64), np.asarray(spam["TRWUP"], np.float64))
    f = ceres_forcing(str(out), trno, int(row["SDAT"]), last, nl, lat, water=True, supply=supply)
    days = np.asarray(f.yrdoy, dtype=np.int64)
    sd = dh.load_table(data_dir, key, "soil_drivers")
    pos = {int(d): i for i, d in enumerate(sd["date"].tolist())}
    sw = np.asarray(f.sw, dtype=np.float64).copy()
    for i, d_next in enumerate(days[1:]):
        nxt = pos.get(int(d_next))
        if nxt is not None:
            sw[i] = np.asarray(sd["SW"], dtype=np.float64)[nxt, :nl]
    f = f.replace(sw=jnp.asarray(sw))
    soil_n = dh.soil_n_series(data_dir, key, days, nl)
    return p, {"crop": f, "soil_n": soil_n}


def static_soil_deviation(data_dir: Path, key: str, nl: int, rooted: np.ndarray) -> float:
    """The largest relative change, over the season, of ``DLAYR``, ``LL``, ``DUL``, ``SAT`` of a layer
    with roots in the nitrogen-on ``SOILPROP`` (the crop reads the season's first)."""
    sp = dh.load_table(data_dir, key, "soilprop_n_on")
    worst = 0.0
    for name in ("DLAYR", "LL", "DUL", "SAT"):
        v = np.asarray(sp[name], dtype=np.float64)[:, :nl]
        rel = np.abs(v - v[:1]) / np.maximum(np.abs(v[:1]), 1e-30)
        worst = max(worst, float(np.max(np.where(rooted[None, :], rel, 0.0))))
    return worst


def simulate(p: CeresMaizeNParams, f: dict[str, Any]) -> dict[str, np.ndarray]:
    params = {"crop": p, "nfacto": CeresNfactoParams()}
    out = jax.jit(lambda pp, ff, g: run(crop_model(), pp, ff, g))(params, f, initial(p))
    return {k: np.asarray(v) for k, v in out.items()}


def compare(
    key: str, out: Path, data_dir: Path, f: dict[str, Any], o: dict[str, np.ndarray]
) -> dict[str, Any]:
    """One treatment's the plant-nitrogen replay test row (``f``, ``o``: its forcing and outputs)."""
    _, trno = dh.split_key(key)
    row = dh.summary_row(out, trno)
    days = np.asarray(f["crop"].yrdoy, dtype=np.int64)
    n = days.shape[0]
    hwam = float(row["HWAM"])
    y = float(o["gwad"][n - 1, 0])
    pg = read_plantgro(out / "PlantGro.OUT")
    pn = read_out(out / "PlantN.OUT")
    rooted = np.asarray(o["rlv"]).max(axis=(0, 1)) > 0.0 if "rlv" in o else np.ones(1, bool)
    pu = dh.PRINT_UNIT
    res = {
        "run": key,
        "hwam": hwam,
        "yield": y,
        "yield_rel": abs(y - hwam) / hwam if hwam > 0 else None,
        "yield_ok": (abs(y - hwam) / hwam < YIELD_REL) if hwam > 0 else abs(y - hwam) < 1.0,
        "dates": dh.dates_of(o["istage"][:n, 0], days, row),
        "LAID": dh.within(o["lai"][:n, 0], dh.by_day(pg, "LAID", days), 0.01),
        "CWAD": dh.within(o["cwad"][:n, 0], dh.by_day(pg, "CWAD", days), 1.0),
        "NSTD": dh.within(1.0 - o["nstres"][:n, 0], dh.by_day(pg, "NSTD", days), pu["NSTD"]),
        "VN%D": dh.within(o["pcnveg"][:n, 0], dh.by_day(pn, "VN%D", days), pu["VN%D"]),
        "NUPC": dh.within(o["wtnup"][:n, 0] * KG_HA_PER_G_M2, dh.by_day(pn, "NUPC", days), pu["NUPC"]),
        "GNAD": dh.within(o["wtnsd"][:n, 0] * KG_HA_PER_G_M2, dh.by_day(pn, "GNAD", days), pu["GNAD"]),
        "static_soil_deviation": static_soil_deviation(
            data_dir, key, int(o["rlv"].shape[-1]) if "rlv" in o else 1, rooted
        ),
    }
    res["dates_ok"] = all(v["diff_days"] in (0, None) for v in res["dates"].values())
    return res


def evaluate(keys: list[str], data_dir: Path, work: Path, jobs: int) -> list[dict[str, Any]]:
    """Reference runs, the crop runs and their rows."""
    outs = dh.references(keys, work, jobs)
    rows = []
    for k in keys:
        p, f = drivers(k, outs[k], data_dir)
        rows.append(compare(k, outs[k], data_dir, f, simulate(p, f)))
    return rows

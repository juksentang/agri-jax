"""Harness of the nitrogen day's free runs (``test_day_dssat486_n_replayed_soil.py``): the DSSAT-CSM v4.8.6.0 day
with nitrogen on (:mod:`agrijax.models.day_dssat486_n`) against ``dscsm048`` with ``NITRO = Y`` on the
nitrogen-on set.

Inputs of one run (``<EXP>_t<NN>``):

* the reference run itself: the shipped ``dscsm048``, nitrogen on, a one-treatment batch made in the
  test (:func:`agrijax.sites.dssat_free_run.run_reference` with ``nitrogen=True``; its outputs equal the
  one-treatment runs ``$AGRI_JAX_DATA/n/ref_n_on_trt/<key>``), which gives
  CERES-Maize's parameters (``DSSAT48.INP``, ``.ECO``, ``.SPE``), the crop weather (``Weather.OUT``)
  and the printed reference (``PlantGro.OUT``, ``PlantN.OUT``, ``Summary.OUT``);
* the **whole nitrogen-on water-side forcing**: the soil, the soil water's inputs and the SPAM
  weather and residue record of the nitrogen-on run, from its WATBAL / SPAM tables
  (``$AGRI_JAX_DATA/n/n_on/validation/...``) through the maize free-run builder
  (:func:`agrijax.sites.dssat_free_run.free_run_inputs` with ``source="tables"``, unchanged): with
  nitrogen on the organic matter, hence ``SOILDYN``'s soil properties, differ from the nitrogen-off
  run's (a labelled replay, as the maize day's);
* the soil mineral nitrogen after each day's ``SoilNi`` INTEGR (``SNO3``, ``SNH4``, ``NO3``, ``NH4``,
  ``KG2PPM``) from the nitrogen-on tables ``n/dumps/tables/ceres_n486/<key>_soil_n.npz`` (REAL*4,
  promoted exactly): the replayed P19 and PN7 of the first form of the nitrogen day.

Nothing of the soil water, the evaporation, the transpiration, the uptake or the plant nitrogen
comes from the reference. Acceptance (:func:`compare`): the season's grain weight within 2 % of
``HWAM`` and the emergence, silking and maturity dates equal (the maize free-run criterion), the
daily ``NSTD`` (``PlantGro.OUT``, ``1 - NSTRES``), the seasonal ``NUCM`` (``Summary.OUT``, ``WTNUP 10``
at the end of the season) and the daily ``GNAD`` (``PlantN.OUT``, ``WTNSD 10``) within one print
unit or 1 %; LAI, CWAD, ``NUPC``, ``VN%D`` and ``CNAD`` are reported. The per-run table goes to
``<data-dir>/n/validation/n_day/<name>.json``, stamped by ``<name>.meta.json`` beside it (the tested
head, the cluster job, the time, the row count and the sha256 of the rows file, :func:`write_report`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from agrijax.core.runtime import run_sites
from agrijax.core.state import get_path
from agrijax.core.units import KG_HA_PER_G_M2
from agrijax.io.dssat import read_out, read_plantgro, read_summary
from agrijax.models.day_dssat486_n import (
    N_SLOT,
    day_dssat486_n,
    n_day_outputs,
    n_day_params,
    n_day_processes,
    n_initial_state,
)
from agrijax.port.data_layout import data_name
from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE, dscsm_paths
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNState
from agrijax.processes.solutes.replay import SoilNReplayForcing
from agrijax.sites.ceres_n_free_run import _integr_series
from agrijax.sites.dssat_free_run import (
    FreeRunInputs,
    free_run_inputs,
    run_reference,
    stack_trees,
    treatment_key,
)

#: the DSSAT-CSM v4.8.6.0 mirror (``AGRI_JAX_DSSAT``): the shipped binary, the experiments
DSSAT_ENGINE = Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser()
MAIZE = DSSAT_ENGINE / "example_data" / "Maize"
DSCSM, _ = dscsm_paths(DSSAT_ENGINE)
#: under ``$AGRI_JAX_DATA``: the nitrogen-on water tables (the free-run builder's layout), the daily
#: nitrogen tables, the treatment sets, the report directory
N_ON = Path("n") / "n_on"
TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
SETS = Path("n") / "sets" / "sets.json"
REPORT_DIR = Path("n") / "validation" / "n_day"
#: the nitrogen acceptance set and its default tier (``sets.json``)
N_SET = "maize_n"
DEFAULT_SET = "default_tier"
N_ON_COUNT = 43
N_DEFAULT = 7

#: acceptance: the season's grain weight within 2 % of HWAM (the maize free-run criterion)
YIELD_REL = 0.02
#: one print unit or 1 % (whichever is larger) for the nitrogen readouts
N_REL = 0.01
#: print units: NSTD (PlantGro.OUT, F7.3), NUCM (Summary.OUT, I), GNAD, CNAD (PlantN.OUT, F7.1),
#: NUPC (F7.1), VN%D (F7.2)
PRINT_UNIT = {"NSTD": 0.001, "NUCM": 1.0, "GNAD": 0.1, "CNAD": 0.1, "NUPC": 0.1, "VN%D": 0.01}
#: the emergence, silking and maturity stage codes of CERES-Maize and their Summary.OUT columns
DATES = (("emergence", 1, "EDAT"), ("silking", 4, "ADAT"), ("maturity", 10, "MDAT"))


def set_keys(data_dir: Path, name: str) -> list[str]:
    """The treatment keys of the set ``name`` of ``sets.json`` (the key as the data's layout names it)."""
    return list(json.loads((data_dir / SETS).read_text())[data_name(data_dir, name)])


def split_key(key: str) -> tuple[str, int]:
    """``"UFGA8201_t01"`` -> ``("UFGA8201", 1)``."""
    exp, t = key.split("_t")
    return exp, int(t)


def missing_inputs(data_dir: Path, key: str) -> list[str]:
    """What a run of ``key`` needs and does not find."""
    out = [str(p) for p in (DSCSM, MAIZE / f"{split_key(key)[0]}.MZX") if not p.is_file()]
    for t in ("soil_n",):
        p = data_dir / TABLES / f"{key}_{data_name(data_dir, t)}.npz"
        if not p.is_file():
            out.append(str(p))
    if not (data_dir / N_ON).is_dir():
        out.append(str(data_dir / N_ON))
    return out


def reference(key: str, work: Path) -> Path:
    """The nitrogen-on one-treatment reference run of ``key`` (shipped ``dscsm048``)."""
    exp, trno = split_key(key)
    return run_reference(MAIZE / f"{exp}.MZX", trno, work / key, nitrogen=True)


def references(keys: Sequence[str], work: Path, jobs: int) -> dict[str, Path]:
    """The reference runs of ``keys``, ``jobs`` at a time."""
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        return dict(zip(keys, ex.map(lambda k: reference(k, work), keys), strict=True))


def load_table(data_dir: Path, key: str, name: str) -> dict[str, np.ndarray]:
    """``{field: array, "date": dates}`` of the nitrogen table ``<key>_<name>.npz``."""
    z = np.load(data_dir / TABLES / f"{key}_{data_name(data_dir, name)}.npz", allow_pickle=False)
    out = {k[2:]: np.asarray(z[k]) for k in z.files if k.startswith("v.")}
    out["date"] = np.asarray(z["date"]).astype(np.int64)
    return out


def rows_of(dates: np.ndarray, days: np.ndarray, what: str) -> np.ndarray:
    """The row of each of ``days`` in ``dates`` (every day must have one)."""
    pos = {int(d): i for i, d in enumerate(dates.tolist())}
    missing = [int(d) for d in days if int(d) not in pos]
    if missing:
        raise ValueError(f"{what}: days without a table row: {missing[:5]}")
    return np.asarray([pos[int(d)] for d in days])


def soil_n_series(data_dir: Path, key: str, days: np.ndarray, nl: int) -> SoilNReplayForcing:
    """The replayed soil mineral nitrogen of ``days`` on the ``nl`` soil layers: each day's ``SoilNi``
    INTEGR exit (REAL*4 values promoted exactly to float64)."""
    t = load_table(data_dir, key, "soil_n")
    at = rows_of(t["date"], days, f"{key} soil_n")

    def lay(name: str) -> jax.Array:
        return jnp.asarray(np.asarray(t[name], dtype=np.float64)[at, :nl])

    return SoilNReplayForcing(
        sno3=lay("SNO3"), snh4=lay("SNH4"), no3_ppm=lay("NO3"), nh4_ppm=lay("NH4"), kg2ppm=lay("SP_KG2PPM")
    )


@dataclass
class NRun:
    """One treatment's free-run inputs: the water side (:class:`FreeRunInputs`), the replayed soil
    nitrogen and the reference run's output directory."""

    key: str
    x: FreeRunInputs
    soil_n: SoilNReplayForcing
    out: Path

    @property
    def days(self) -> np.ndarray:
        return self.x.days

    @property
    def n_days(self) -> int:
        return self.x.n_days


def build(key: str, out: Path, data_dir: Path) -> NRun:
    """The inputs of ``key`` from its reference run ``out`` and the nitrogen-on tables."""
    exp, trno = split_key(key)
    assert treatment_key(exp, trno) == key
    x = free_run_inputs(MAIZE / f"{exp}.MZX", trno, out, data_dir / N_ON, source="tables")
    return NRun(key=key, x=x, soil_n=soil_n_series(data_dir, key, x.days, x.nl), out=out)


def params_of(r: NRun) -> dict[str, Any]:
    """The nitrogen day's params (the maize free run's, with the DSSAT nitrogen coefficients)."""
    x = r.x
    return n_day_params(
        x.site,
        x.params_crop,
        ksevap=x.ksevap,
        ktrans=x.ksevap if x.ktrans is None else x.ktrans,
        c4=bool(x.c4),
    )


def _pad(a: jax.Array, n: int) -> jax.Array:
    idx = np.minimum(np.arange(n), a.shape[0] - 1)
    return jnp.asarray(np.asarray(a)[idx])


def forcing_of(r: NRun, n: int | None = None) -> dict[str, Any]:
    """The day's forcing over ``n`` days (default the season; padded as the maize free run)."""
    n = r.n_days if n is None else int(n)
    f = r.x.forcing(n)
    f["soil_n"] = jax.tree.map(lambda a: _pad(a, n), r.soil_n)
    return f


def state_of(r: NRun, params: dict[str, Any]) -> dict[str, Any]:
    """The morning state of the first day (the maize free run's soil, the crop with nitrogen on)."""
    soil = r.x.soil_state(params)
    return n_initial_state(
        crop=CeresMaizeNState.initial(params["crop"], 1, nitrogen=True), **soil, soil_n="replay"
    )


@functools.lru_cache(maxsize=4)
def n_model(mesev: str) -> Any:
    """The compiled nitrogen day with its daily outputs for the soil evaporation ``mesev``."""
    return day_dssat486_n(N_SLOT, soil_n="replay").compile(
        n_day_processes(N_SLOT, mesev=mesev, soil_n="replay"),
        outputs=n_day_outputs(N_SLOT, soil_n="replay"),
        exact_lags=True,
    )


def simulate(r: NRun, *, model: Any = None, params: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """The free run of ``r`` over its season (daily outputs ``[days, ...]``)."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "the DSSAT nitrogen day runs in float64: jax.config.update('jax_enable_x64', True)"
        )
    p = params_of(r) if params is None else params
    out = run_sites(
        n_model(r.x.mesev) if model is None else model,
        stack_trees([p]),
        stack_trees([forcing_of(r)]),
        stack_trees([state_of(r, p)]),
    )
    return {k: np.asarray(v)[0] for k, v in out.items()}


# ------------------------------------------------------------------------ comparisons
def _yrdoy_diff(a: int, b: int) -> int | None:
    if a < 0 or b < 0:
        return None if a == b else 9999
    da = date(a // 1000, 1, 1) + timedelta(days=a % 1000 - 1)
    db = date(b // 1000, 1, 1) + timedelta(days=b % 1000 - 1)
    return (da - db).days


def dates_of(istage: np.ndarray, days: np.ndarray, row: Any) -> dict[str, dict[str, Any]]:
    """The emergence, silking and maturity dates (first day of the stage code) against ``row``."""
    out = {}
    for name, code, col in DATES:
        hit = np.nonzero(istage == code)[0]
        ours = int(days[hit[0]]) if hit.size else -99
        ref = float(row[col])
        refi = int(ref) if ref > 0 else -99
        out[name] = {"ours": ours, "ref": refi, "diff_days": _yrdoy_diff(ours, refi)}
    return out


def by_day(df: pd.DataFrame, col: str, days: np.ndarray) -> np.ndarray:
    """``df[col]`` on each of ``days`` (NaN where the file prints no row)."""
    key = np.asarray(df["YEAR"], dtype=int) * 1000 + np.asarray(df["DOY"], dtype=int)
    m = dict(zip(key.tolist(), np.asarray(df[col], dtype=float).tolist(), strict=True))
    return np.asarray([m.get(int(d), np.nan) for d in days], dtype=float)


def within(ours: np.ndarray, ref: np.ndarray, unit: float, rel: float = N_REL) -> dict[str, Any]:
    """Daily agreement within one print unit or ``rel`` of the reference (the larger): the largest
    absolute error, in print units, and the days outside."""
    ok = np.isfinite(ref)
    d = np.abs(ours[ok] - ref[ok])
    tol = np.maximum(unit * (1.0 + 1e-6), rel * np.abs(ref[ok]))
    bad = np.nonzero(d > tol)[0]
    return {
        "n": int(ok.sum()),
        "max_abs": float(d.max()) if d.size else 0.0,
        "max_units": float(d.max() / unit) if d.size else 0.0,
        "n_out": int(bad.size),
        "ok": bool(bad.size == 0),
    }


def summary_row(out: Path, trno: int) -> Any:
    s = read_summary(out / "Summary.OUT")
    return s[s["TRNO"] == trno].iloc[0]


def compare(r: NRun | NSoilRun, o: dict[str, np.ndarray]) -> dict[str, Any]:
    """One run's row of the report from its outputs ``o`` (:func:`simulate`)."""
    n = r.n_days
    days = r.days
    _, trno = split_key(r.key)
    row = summary_row(r.out, trno)
    hwam = float(row["HWAM"])
    y = float(o["gwad"][n - 1, 0])
    pg = read_plantgro(r.out / "PlantGro.OUT")
    pn = read_out(r.out / "PlantN.OUT")
    nucm_ref = float(row["NUCM"])
    nucm = float(o["wtnup"][n - 1, 0]) * KG_HA_PER_G_M2
    nstd = 1.0 - o["nstres"][:n, 0]
    res: dict[str, Any] = {
        "run": r.key,
        "n_days": n,
        "n_layer": r.x.nl,
        "mesev": r.x.mesev,
        "soildyn_replay": bool(r.x.soildyn),
        "hwam": hwam,
        "yield": y,
        "yield_rel": abs(y - hwam) / hwam if hwam > 0 else None,
        "yield_ok": (abs(y - hwam) / hwam < YIELD_REL) if hwam > 0 else abs(y - hwam) < 1.0,
        "dates": dates_of(o["istage"][:n, 0], days, row),
        "NSTD": within(nstd, by_day(pg, "NSTD", days), PRINT_UNIT["NSTD"]),
        "NUCM": {
            "ours": nucm,
            "ref": nucm_ref,
            **within(np.asarray([nucm]), np.asarray([nucm_ref]), PRINT_UNIT["NUCM"]),
        },
        "GNAD": within(o["wtnsd"][:n, 0] * KG_HA_PER_G_M2, by_day(pn, "GNAD", days), PRINT_UNIT["GNAD"]),
        "CNAD": within(o["wtncan"][:n, 0] * KG_HA_PER_G_M2, by_day(pn, "CNAD", days), PRINT_UNIT["CNAD"]),
        "NUPC": within(o["wtnup"][:n, 0] * KG_HA_PER_G_M2, by_day(pn, "NUPC", days), PRINT_UNIT["NUPC"]),
        "VN%D": within(o["pcnveg"][:n, 0], by_day(pn, "VN%D", days), PRINT_UNIT["VN%D"]),
        "LAID": within(o["lai"][:n, 0], by_day(pg, "LAID", days), 0.01),
        "CWAD": within(o["cwad"][:n, 0], by_day(pg, "CWAD", days), 1.0),
        "cwam": {"ours": float(o["cwad"][n - 1, 0]), "ref": float(row["CWAM"])},
        "ledger_max_abs_residual_mm": float(np.max(np.abs(o["residual"][:n]))) * 10.0,
        "finite": bool(
            all(np.all(np.isfinite(o[k][:n])) for k in ("lai", "cwad", "gwad", "wtnup", "nstres", "soil_sw"))
        ),
    }
    res["dates_ok"] = all(v["diff_days"] in (0, None) for v in res["dates"].values())
    return res


def evaluate(keys: Sequence[str], data_dir: Path, work: Path, jobs: int) -> list[dict[str, Any]]:
    """Reference runs, the free runs and their rows."""
    outs = references(keys, work, jobs)
    rows = []
    for k in keys:
        r = build(k, outs[k], data_dir)
        rows.append(compare(r, simulate(r)))
    return rows


#: the repository of this harness and the commit graph the cluster runner stages beside a synced tree
#: (``git rev-list --parents HEAD``, the head first)
REPO = Path(__file__).resolve().parents[2]
GIT_GRAPH = REPO / ".remote" / "git_graph"
#: the cluster job a report was written in
JOB_ENV = "SLURM_JOB_ID"
#: the git program :func:`tested_head` asks (a tree without git, or without ``.git``, gives ``None``)
GIT = "git"


def tested_head() -> str | None:
    """The head of the tested tree: the first commit of :data:`GIT_GRAPH` (a synced cluster tree, which
    has no ``.git``), else ``git rev-parse HEAD`` of :data:`REPO`; ``None`` without either (no graph and no
    git program, or no repository)."""
    if GIT_GRAPH.is_file():
        first = GIT_GRAPH.read_text().split("\n", 1)[0].split()
        if first:
            return first[0]
    try:
        r = subprocess.run(
            [GIT, "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:  # no git program
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() or None


def write_report(rows: list[dict[str, Any]], data_dir: Path, name: str) -> Path:
    """The report ``<data-dir>/n/validation/n_day/<name>`` (the rows) and its stamp
    ``<name>.meta.json`` beside it: the tested head (:func:`tested_head`), the job
    (``$SLURM_JOB_ID``, ``None`` outside a job), the UTC time, the row count and the sha256 of the rows
    file as written."""
    d = data_dir / REPORT_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    text = json.dumps(rows, indent=1, default=float)
    p.write_text(text)
    meta = {
        "report": name,
        "head": tested_head(),
        "job": os.environ.get(JOB_ENV),
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": len(rows),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return p


# ------------------------------------------------------------------------ synthetic seasons
#: the synthetic seasons of the cross-checks: ``(weather seed, soil nitrogen scale)``; a small scale
#: starves the crop of nitrogen
SYNTHETIC: tuple[tuple[int, float], ...] = ((7, 1.0), (11, 0.2), (13, 0.05))
SYNTHETIC_DAYS = 120


def synthetic_inputs(seed: int, scale: float, *, nitrogen: bool = True) -> tuple[Any, Any, Any]:
    """``(params, forcing, state)`` of a synthetic season of the conformance crop on a free soil (rain
    from ``seed``), with a replayed soil mineral nitrogen of ``scale`` times the conformance
    concentrations; ``nitrogen=False``: the maize day's inputs (no ``soil_n`` forcing, the nitrogen-off
    crop state)."""
    from agrijax.models.day_dssat486 import DssatSite, day_params, initial_state, site_soil_record
    from agrijax.processes.crop.ceres_maize import CeresMaizeState
    from agrijax.processes.pet.spam_dssat import SpamWeather
    from agrijax.processes.soil_water.bucket import BucketForcing, BucketState, MulchForcing
    from agrijax.processes.soil_water.bucket_evap import SoilEvapState
    from agrijax.processes.water_supply import RootwuState
    from agrijax.testing.conformance._builtin import crop as crop_case
    from agrijax.testing.conformance._builtin.ceres_maize_n import soil_n_forcing

    dtype = jnp.float64
    n = SYNTHETIC_DAYS
    dl = np.asarray(crop_case.DLAYR)
    site = DssatSite(
        dlayr=dl, ds=np.cumsum(dl), ll=np.asarray(crop_case.LL), dul=np.asarray(crop_case.DUL),
        sat=np.asarray(crop_case.SAT), swcn=np.zeros(dl.size), cn=72.0, swcon=0.5, salb=0.13, u=6.0,
    )  # fmt: skip
    crop_p = crop_case.params(dtype, crop_case.START + 5)
    kw: dict[str, Any] = {"ksevap": 0.6854839, "ktrans": 0.6854839}
    params = n_day_params(site, crop_p, **kw) if nitrogen else day_params(site, crop_p, **kw)
    f = crop_case.weather(seed, dtype, n)
    rng = np.random.default_rng(seed)
    rain = np.where(rng.uniform(size=n) < 0.25, rng.uniform(2.0, 30.0, n), 0.0)

    def a(x: Any) -> jax.Array:
        return jnp.asarray(np.asarray(x, dtype=float), dtype)

    z = a(np.zeros(n))
    mulch = MulchForcing(
        mass=a(np.full(n, 1500.0)), cover=a(np.full(n, 0.35)), new_mass=z, watfac=a(np.full(n, 3.8))
    )
    tavg = (np.asarray(f.tmax) + np.asarray(f.tmin)) / 2.0
    weather = SpamWeather(
        tavg=a(tavg), wind_run=a(np.full(n, 150.0)), co2=f.co2, srad=f.srad, tmax=f.tmax, tmin=f.tmin
    )
    nan = lambda x: jnp.full_like(x, jnp.nan)  # noqa: E731
    forcing: dict[str, Any] = {
        "crop": f.replace(sw=nan(f.sw), eop=nan(f.eop), trwup=nan(f.trwup)),
        "soil": BucketForcing(rain=a(rain), tmax=f.tmax, irrigation=z, mulch=mulch),
        "spam": {"weather": weather, "mulch_am": a(np.full(n, 30.0)), "mulch_extfac": a(np.full(n, 0.86))},
    }
    soil = params["soil"].soil
    sw0 = soil.ll + 0.7 * (soil.dul - soil.ll)
    common = {
        "bucket": BucketState.initial(sw0, soil_prop=site_soil_record(site), dtype=dtype),
        "soil_evap": SoilEvapState.initial(sw0, soil.dlayr, soil.ds, soil.dul, soil.ll, params["evap"].u),
        "rootwu": RootwuState.initial(1, int(sw0.shape[-1]), dtype),
        "salb": params["albedo"].salb,
        "storage0": jnp.sum(sw0 * soil.dlayr),
    }
    if not nitrogen:
        return params, forcing, initial_state(crop=CeresMaizeState.initial(params["crop"], 1), **common)
    forcing["soil_n"] = soil_n_forcing(np.random.default_rng(seed + 1), dtype, n, scale)
    crop = CeresMaizeNState.initial(params["crop"], 1, nitrogen=True)
    return params, forcing, n_initial_state(crop=crop, **common, soil_n="replay")


# ======================================================================== the second form (computed soil N)
#: the soil-layer count of the DSSAT tables and records (``NL``, Utilities/ModuleDefs.for:49)
NL = 20
#: the bound of the day's soil temperature against the reference's (one print unit of SoilTemp.OUT, the
#: bound of the printed-output test of the STEMP port, tests/integration/test_stemp_dssat.py (d))
ST_BOUND = 0.1


def _days_back(yrdoy: int, n: int = 1) -> int:
    d = date(yrdoy // 1000, 1, 1) + timedelta(days=yrdoy % 1000 - 1 - n)
    return d.year * 1000 + d.timetuple().tm_yday


def _layers_of(rec: Any, nl: int) -> Any:
    """``rec`` (an N input record padded to ``NL`` layers) on the ``nl`` layers of the day: every field
    whose last dim is ``n_layer`` (``n_layer+1``) cut to ``nl`` (``nl + 1``), in float64 (the records
    hold REAL*4 values, promoted exactly)."""
    import dataclasses as _dc

    out = {}
    for f in _dc.fields(rec):
        v = getattr(rec, f.name)
        if v is None:
            out[f.name] = v
            continue
        dims = tuple(f.metadata.get("dims", ()) or ())
        a = jnp.asarray(v)
        if dims and dims[-1] == "n_layer":
            a = a[..., :nl]
        elif dims and dims[-1] == "n_layer+1":
            a = a[..., : nl + 1]
        out[f.name] = a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a
    return type(rec)(**out)


def weather_header(out: Path) -> tuple[Path, dict[str, Any]]:
    """The weather file the reference run read (``WEATHERW`` of its ``DSSAT48.INP``, in the engine's
    ``example_data/Weather``) and its header (``LAT``, ``TAV``, ``AMP``, ``REFHT``, ``WNDHT``)."""
    from agrijax.io.dssat import read_wth

    text = (out / "DSSAT48.INP").read_text(errors="replace").splitlines()
    name = next(ln.split()[1] for ln in text if ln.startswith("WEATHERW"))
    path = DSSAT_ENGINE / "example_data" / "Weather" / name
    return path, dict(read_wth(path, dssat_spans=True).attrs["site"])


def weather_day(path: Path, yrdoy: int) -> dict[str, float]:
    """The weather of day ``yrdoy`` in ``path`` (``SRAD``, ``TMAX``, ``TMIN``, ``PAR``, ``TDEW``, ``WIND``;
    a missing column is ``-99``; a day before the file's first record reads the first record)."""
    from agrijax.io.dssat import read_wth

    df = read_wth(path, dssat_spans=True, century=(yrdoy // 1000) // 100)
    codes = np.asarray([int(d.strftime("%Y%j")) for d in df["date"]])
    # a day the file does not hold: the reader takes the next record (Weather/IPWTH_alt.for, the
    # DailyWeatherCheck of the start day), as the hourly-weather tests do
    after = np.nonzero(codes >= yrdoy)[0]
    if not after.size:
        raise ValueError(f"{path.name}: no weather record on or after {yrdoy}")
    row = df.iloc[int(after[0])]

    def col(*names: str) -> float:
        for n in names:
            if n in row.index and np.isfinite(float(row[n])):
                return float(np.float32(row[n]))
        return -99.0

    return {
        "srad": col("srad"), "tmax": col("tmax"), "tmin": col("tmin"), "par": col("par"),
        "tdew": col("tdew", "dewp"), "wind": col("wind"),
    }  # fmt: skip


def _filex_option(x: Any, trno: int, block: str, name: str, default: str) -> str:
    """The first letter of the simulation option ``block`` / ``name`` of treatment ``trno`` (the FileX
    reader's tree; ``default`` for a blank or a treatment without a simulation-control level)."""
    from agrijax.io.dssat.native_management import treatment_levels

    sm = int(treatment_levels(x, trno).get("SM", 0) or 0)
    lev = (x.get("SIMULATION CONTROLS", {}) or {}).get(sm, {}) or {}
    return str((lev.get(block, {}) or {}).get(name, default) or default).strip().upper()[:1] or default


def pest_ids(pest_file: Path) -> tuple[str, ...]:
    """The pest identifiers ``PID`` of a pest coefficient file (``*.PST``, the 5 characters after the
    pest number; Plant/Generic-Pest/IPPARM.for)."""
    out = []
    for ln in pest_file.read_text(errors="replace").splitlines():
        if len(ln) > 8 and ln[:2].strip().isdigit() and not ln.startswith(("*", "!", "@")):
            out.append(ln[3:8].strip())
    return tuple(p for p in out if p)


def pest_refusal(iswdis: str, filet: Path | None, trno: int, yrplt: int, pest_file: Path) -> str | None:
    """Whether the nitrogen day can run a treatment with the pest switch ``iswdis`` (``DISES`` of the
    FileX): ``None`` it runs, else the reason it is refused. ``PEST`` reads the pest damage of the T file
    only with ``ISWDIS = Y`` (Plant/Generic-Pest/PEST.for:174-178, ``IPPROG``): a column whose header is a
    pest identifier of the crop's pest file with a value >= 0 on a day after planting is a damage the
    nitrogen day does not port (``IPPROG`` skips a row with ``DAPP = MAX(0, TIMDIF(YRPLT, YRPST)) = 0``,
    a day on or before planting: Plant/Generic-Pest/IPPROG.for:181-182, ``GOTO 500``); without such
    observations ``PEST`` changes nothing and the day runs."""
    from agrijax.io.dssat.observed import read_filet

    if iswdis != "Y" or filet is None or not filet.is_file():
        return None
    ids = set(pest_ids(pest_file))
    t = read_filet(filet).table
    keep = (t["TRNO"].to_numpy() == trno) & t["variable"].isin(sorted(ids)).to_numpy()
    obs = t[keep & (t["YRDOY"].to_numpy() > yrplt) & (t["value"].to_numpy() >= 0.0)]
    if obs.empty:
        return None
    names = sorted(set(obs["variable"]))
    return f"ISWDIS = Y with pest damage observed in {filet.name} (treatment {trno}: {names}); PEST is not ported"


def pest_refusal_of(filex: Path, trno: int, yrplt: int, pest_file: Path) -> str | None:
    """:func:`pest_refusal` for treatment ``trno`` of ``filex`` (its ``DISES`` and its T file)."""
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.observed import find_observed_files

    x = read_filex(filex)
    _, ft = find_observed_files(filex)
    return pest_refusal(_filex_option(x, trno, "OPTIONS", "DISES", "N"), ft, trno, yrplt, pest_file)


def n_on_filex(data_dir: Path, exp: str) -> Path:
    """The nitrogen-on FileX of experiment ``exp`` (``$AGRI_JAX_DATA/n/exp/n_on``, the one the reference
    runs read), else the engine's."""
    p = data_dir / "n" / "exp" / "n_on" / exp / f"{exp}.MZX"
    return p if p.is_file() else MAIZE / f"{exp}.MZX"


@dataclass
class NSoilRun:
    """One treatment's inputs of the second form: the water side (:class:`FreeRunInputs`), the soil
    modules' params, forcing and SEASINIT inputs, the replay tables of the soil drivers (for the
    comparisons only) and the reference run's output directory."""

    key: str
    x: FreeRunInputs
    out: Path
    soil_params: dict[str, Any]
    n_soil: Any
    hourly: Any
    seasinit: Any
    tables: dict[str, dict[str, np.ndarray]]
    #: the record PS1 at each day's INTEGR exit and ``BD``, ``KG2PPM``, ``OC`` of the first record
    soil_series: dict[str, np.ndarray] | None = None
    soil_first: dict[str, np.ndarray] | None = None
    #: ``soilprop="computed"``: ``COARSE`` and ``MEINF`` of the ``SOILDYN`` baseline (else ``None``)
    soildyn_base: dict[str, Any] | None = None

    @property
    def soilprop_form(self) -> str:
        """The day's ``soilprop``: ``"computed"`` (``SOILDYN`` in the day) or ``"series"``."""
        return "computed" if self.soildyn_base else "series"

    @property
    def days(self) -> np.ndarray:
        return self.x.days

    @property
    def n_days(self) -> int:
        return self.x.n_days


def native_water(key: str, out: Path, data_dir: Path) -> FreeRunInputs:
    """The water side of ``key`` from the public files (:func:`free_run_inputs` with
    ``source="native"``: the soil, the initial water, the weather and the management of the FileX, the
    ``.SOL`` and the standard data) with the labelled nitrogen-on ``SOILPROP`` replay of the soil
    forcing: the day's ``SOILPROP`` that ``SOILDYN`` leaves when nitrogen is on (it moves with the
    organic matter) from the nitrogen-on tables, as in the first form; the native inputs hold the
    static soil only. Raises when the native days are not the tables' days."""
    import dataclasses

    exp, trno = split_key(key)
    nat = free_run_inputs(MAIZE / f"{exp}.MZX", trno, out, source="native")
    tab = free_run_inputs(MAIZE / f"{exp}.MZX", trno, out, data_dir / N_ON, source="tables")
    if not np.array_equal(nat.days, tab.days):
        raise ValueError(f"{key}: the native days {nat.days[:2]}... are not the tables' {tab.days[:2]}...")
    if not tab.soildyn:
        return nat
    soil = {k: v for k, v in tab.series.items() if k.startswith(("soil_", "sd_"))}
    notes = {**nat.notes, "soildyn_replay": True, "soilprop_replay": "nitrogen-on SOILDYN tables"}
    return dataclasses.replace(nat, soildyn=True, series={**nat.series, **soil}, notes=notes)


#: the soil properties of the second form (:func:`build_soil`): the labelled nitrogen-on ``SOILPROP``
#: replay, the soil file's static soil (a measurement), or ``SOILDYN`` computed in the day
SOILPROPS = ("replay", "static", "computed")


class SoilProp(NamedTuple):
    """The soil properties the soil modules read beside the day soil of the water side: ``BD`` at the
    phase ``soil`` and ``KG2PPM`` at ``soil_integr`` (``[days, layers]``), and the SEASINIT soil
    (``ds``, ``dlayr``, ``bd``, ``ll``, ``dul``)."""

    bd: jax.Array
    kg2ppm_integr: jax.Array
    seasinit: dict[str, jax.Array]
    series: dict[str, np.ndarray] | None = None
    first: dict[str, np.ndarray] | None = None


def static_kg2ppm(bd: Any, dlayr: Any) -> np.ndarray:
    """``KG2PPM = 10 / (BD DLAYR)`` of a soil in ``REAL*4`` (``SOILDYN.for:997``; the coefficient
    ``kg2ppm_num`` of :data:`~agrijax.processes.solutes.coefficients.SOILNI_COEFFICIENTS`), promoted to
    float64."""
    from agrijax.processes.solutes.coefficients import SOILNI_COEFFICIENTS

    f = np.float32
    b, d = np.asarray(bd, np.float64).astype(f), np.asarray(dlayr, np.float64).astype(f)
    return (f(SOILNI_COEFFICIENTS.kg2ppm_num) / (b * d)).astype(np.float64)


def soilprop_of(
    soilprop: str,
    days: np.ndarray,
    nl: int,
    *,
    tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    site: Any = None,
    bd: Any = None,
    key: str = "",
    oc: Any = None,
) -> SoilProp:
    """The :class:`SoilProp` of ``days`` on ``nl`` layers. ``"replay"``: the nitrogen-on ``SOILPROP``
    replay from ``tables`` (``BD`` of the soil-driver table, ``KG2PPM`` of the ``SOILPROP`` table on
    each day; the SEASINIT soil from the ``SOILPROP`` table's row of the first day and the soil drivers'
    ``BD``). ``"static"``: the soil file's ``site`` (``ds``, ``dlayr``, ``ll``, ``dul``) and ``bd`` on
    every day, ``KG2PPM = 10 / (BD DLAYR)`` (:func:`static_kg2ppm`, ``SOILDYN.for:997``) at SEASINIT and
    every INTEGR; ``tables`` is not read. ``series``: the record PS1 at each day's INTEGR exit (every
    field the ``SOILPROP`` table holds; ``BD``, ``KG2PPM``, ``OC`` of the static soil every day);
    ``first``: ``BD``, ``KG2PPM``, ``OC`` of the season's first record (the soil drivers of the first
    day; ``oc``, the soil's ``OC``, 0 when not given)."""
    n = int(np.asarray(days).shape[0])
    oc = np.zeros(nl) if oc is None else np.asarray(oc, np.float64)[..., :nl]
    if soilprop == "replay":
        if tables is None:
            raise ValueError(f"{key}: the SOILPROP replay needs the nitrogen-on tables")
        sd, sp = tables["soil_drivers"], tables["soil_props_on"]
        at = rows_of(sd["date"], days, f"{key} soil_drivers")
        at_sp = rows_of(sp["date"], days, f"{key} soil_props_on")
        lay = lambda t, k, i: jnp.asarray(np.asarray(t[k], np.float64)[i, ..., :nl])  # noqa: E731
        i0 = int(at_sp[0])
        row0 = lambda k: jnp.asarray(np.asarray(sp[k], np.float64)[i0, :nl])  # noqa: E731
        seasinit = {
            "ds": row0("DS"), "dlayr": row0("DLAYR"),
            "bd": jnp.asarray(np.asarray(sd["SP_BD"], np.float64)[int(at[0]), :nl]), "ll": row0("LL"),
            "dul": row0("DUL"),
        }  # fmt: skip
        tab = lambda t, k, i: np.asarray(t[k], np.float64)[i, ..., :nl]  # noqa: E731
        series = _integr_series(sp, sd, at_sp, at, nl, oc)  # the builder's reading of the tables
        i0d = int(at[0])
        first = {k: tab(sd, f"SP_{k.upper()}", i0d) for k in ("bd", "kg2ppm") if f"SP_{k.upper()}" in sd}
        first["oc"] = oc  # no SP_KG2PPM: formed from BD and DLAYR by the record
        return SoilProp(
            bd=lay(sd, "SP_BD", at), kg2ppm_integr=lay(sp, "KG2PPM", at_sp), seasinit=seasinit, series=series,
            first=first,
        )  # fmt: skip
    if soilprop not in ("static", "computed"):
        raise ValueError(f"soilprop={soilprop!r}: one of {SOILPROPS}")
    if site is None or bd is None:
        raise ValueError(f"{key}: the static soil needs the soil (site) and its BD")
    f64 = lambda v: np.asarray(v, np.float64)[..., :nl]  # noqa: E731
    b = f64(bd)
    tile = lambda v: jnp.asarray(np.broadcast_to(v, (n, nl)).copy())  # noqa: E731
    seasinit = {k: jnp.asarray(f64(getattr(site, k))) for k in ("ds", "dlayr", "ll", "dul")}
    seasinit["bd"] = jnp.asarray(b)
    k2 = static_kg2ppm(b, f64(site.dlayr))
    first = {"bd": b, "kg2ppm": k2, "oc": oc}
    series = {k: np.broadcast_to(v, (n, nl)).copy() for k, v in first.items()}
    return SoilProp(bd=tile(b), kg2ppm_integr=tile(k2), seasinit=seasinit, series=series, first=first)


def build_soil(
    key: str, out: Path, data_dir: Path, *, source: str = "tables", soilprop: str = "replay"
) -> NSoilRun:
    """The second form's inputs of ``key``: the water side as :func:`build` (``source="tables"``) or
    from the public files with the nitrogen-on ``SOILPROP`` replay (``source="native"``,
    :func:`native_water`); with ``soilprop="static"`` (``source="native"`` only) the soil file's static
    soil instead (:func:`soilprop_of`: ``BD``, ``DLAYR``, ``LL``, ``DUL``, ``SAT`` of the soil file every
    day, ``KG2PPM`` of that soil, ``STEMP`` on it), the day axis that of
    :func:`~agrijax.sites.dssat_free_run.free_run_inputs` with ``source="native"`` on ``out``, and no
    table of the nitrogen-on reference read (:attr:`NSoilRun.tables` empty); the season's soil-nitrogen
    and organic-matter inputs from the FileX, the soil file and ``FERCH048.SDA`` / ``RESCH048.SDA``
    (``soil_n_inputs``, ``soil_om_inputs``, the link); the labelled nitrogen-on ``SOILPROP`` replay that
    the soil forcing does not carry (``BD`` at the phase ``soil`` from the soil-driver table, ``KG2PPM``
    at ``soil_integr`` from the ``SOILPROP`` table; the phase-``soil`` ``KG2PPM`` is ``solutes``' carried
    state) and the SEASINIT ``SOILPROP`` (row 0 of the ``SOILPROP`` table, ``BD`` of the soil drivers),
    as the soil harnesses read them; the hourly weather
    of ``HMET`` on the day's ``TMAX``/``TMIN``/``SRAD`` (``TGROAV`` is all ``STEMP`` reads; the PAR, dew
    point and wind of the record are not read in this day) and ``STEMP``'s SEASINIT day
    (:func:`~agrijax.models.day_dssat486_n_adapters.stemp_seasinit_weather` on the weather file's day
    before the first simulated day). Refuses a treatment with observed pest damage
    (:func:`pest_refusal_of`)."""
    from agrijax.forcing.dssat_hourly import dssat_hourly_weather, hourly_geometry
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.models.day_dssat486_n_adapters import (
        NSoilForcing,
        NSoilSeasinit,
        stemp_seasinit_weather,
        stemp_tav_tamp,
    )
    from agrijax.processes.soil_heat.stemp import SoilTempParams
    from agrijax.processes.soil_om.state import SoilOmParams
    from agrijax.processes.solutes.state import SolutesParams
    from agrijax.sites.soil_n_inputs import soil_n_inputs
    from agrijax.sites.soil_om_inputs import soil_om_inputs

    exp, trno = split_key(key)
    if soilprop not in SOILPROPS:
        raise ValueError(f"soilprop={soilprop!r}: one of {SOILPROPS}")
    static = soilprop in ("static", "computed")
    if static and source != "native":
        raise ValueError(f"{key}: soilprop={soilprop!r} is built from the public files (source='native')")
    if static:
        x = free_run_inputs(MAIZE / f"{exp}.MZX", trno, out, source="native")
        if x.soildyn:
            raise ValueError(f"{key}: the native inputs carry a SOILPROP replay")
    elif source == "native":
        x = native_water(key, out, data_dir)
    elif source == "tables":
        x = free_run_inputs(MAIZE / f"{exp}.MZX", trno, out, data_dir / N_ON, source="tables")
    else:
        raise ValueError(f"source={source!r}: 'tables' or 'native'")
    fx = n_on_filex(data_dir, exp)
    days = x.days
    nl = x.nl
    pst = DSSAT_ENGINE / "source" / "Data" / "Pest" / "MZCER048.PST"
    yrplt = int(np.asarray(x.params_crop.yrplt).reshape(-1)[0])
    why = pest_refusal_of(fx, trno, yrplt, pst) if pst.is_file() else None
    if why:
        raise NotImplementedError(f"{key}: {why}")
    xf = read_filex(fx)
    fl = xf["FIELDS"][int(treatment_levels(xf, trno)["FL"])]
    prof = find_soil_profile(str(fl["ID_SOIL"]).strip(), [MAIZE, DSSAT_ENGINE / "example_data" / "Soil"])
    soil = native_soil(prof, switches(xf, trno).mesol)
    std = DSSAT_ENGINE / "source" / "Data" / "StandardData"
    dl = [int(d) for d in days]
    n_ini, n_add = soil_n_inputs(
        fx, trno, prof, soil, days=dl, fertilizer_file=std / "FERCH048.SDA", dtype=jnp.float32
    )
    om_ini, om_add = soil_om_inputs(
        fx, trno, prof, soil, days=dl, crop="MZ", residue_file=std / "RESCH048.SDA", fertilizer_file=std / "FERCH048.SDA",
        dtype=jnp.float32,
    )  # fmt: skip
    n_ini, n_add, om_ini, om_add = (_layers_of(r, nl) for r in (n_ini, n_add, om_ini, om_add))
    if static:
        tables: dict[str, dict[str, np.ndarray]] = {}
        props = soilprop_of("static", days, nl, site=x.site, bd=om_ini.bd, key=key, oc=om_ini.oc)
    else:
        tables = {"soil_drivers": load_table(data_dir, key, "soil_drivers"),
                  "soil_props_on": load_table(data_dir, key, "soil_props_on")}  # fmt: skip
        props = soilprop_of("replay", days, nl, tables=tables, key=key, oc=om_ini.oc)
    doy = days % 1000
    n_soil = NSoilForcing(
        yrdoy=jnp.asarray(days, jnp.int32), doy=jnp.asarray(doy, jnp.float64), bd=props.bd,
        kg2ppm_integr=props.kg2ppm_integr, additions=n_add, om_additions=om_add,
    )  # fmt: skip
    wpath, site = weather_header(out)
    xlat = float(site.get("LAT", 0.0))
    tav, tamp = stemp_tav_tamp(site.get("TAV"), site.get("AMP"))
    refht = site.get("REFHT")
    windht = site.get("WNDHT")
    s = x.series
    geom = hourly_geometry(doy, xlat, refht, windht)
    f64 = lambda v: jnp.asarray(np.asarray(v, np.float64))  # noqa: E731
    tmin = f64(s["tmin_w"])
    hourly = dssat_hourly_weather(
        geom, f64(s["tmax_w"]), tmin, f64(s["srad"]), jnp.full_like(tmin, -1.0), tmin, f64(s["wind_run"])
    )
    start = _days_back(int(days[0]))
    w0 = weather_day(wpath, start)
    wx0 = stemp_seasinit_weather(
        start_doy=start % 1000, next_doy=int(doy[0]), xlat=xlat, tmax=w0["tmax"], tmin=w0["tmin"],
        srad=w0["srad"], par=w0["par"], tdew=w0["tdew"] if w0["tdew"] > -90.0 else w0["tmin"],
        windsp=w0["wind"] if w0["wind"] > 0.0 else 86.4, refht=refht, windht=windht, dtype=jnp.float64,
    )  # fmt: skip
    seasinit = NSoilSeasinit(**props.seasinit, weather=wx0)
    metmp = _filex_option(xf, trno, "METHODS", "METMP", "D")
    if metmp not in ("D", "R", "E"):
        metmp = "D"  # InputModule/IPSIM.for:701: any other code is D
    if metmp != "D":
        raise NotImplementedError(f"{key}: METMP {metmp} (the nitrogen day runs STEMP with METMP = D)")
    st = x.site
    heat = SoilTempParams(
        ds=f64(st.ds), dlayr=f64(st.dlayr), bd=jnp.asarray(seasinit.bd), ll=f64(st.ll), dul=f64(st.dul),
        xlat=jnp.asarray(xlat, jnp.float64), tav=jnp.asarray(tav, jnp.float64), tamp=jnp.asarray(tamp, jnp.float64),
        water=True, method="D",
    )  # fmt: skip
    soil_params = {
        "solutes": SolutesParams(initial=n_ini),
        "soil_om": SoilOmParams(initial=om_ini, n_initial=n_ini),
        "soil_heat": heat,
    }
    base = None
    if soilprop == "computed":  # the SOILDYN baseline: COARSE of the layers, MEINF of the treatment
        from agrijax.io.dssat.native_n import soil_n_properties, sol_n_columns
        from agrijax.io.dssat.texture import soildyn_sand, texture_class

        q = soil_n_properties(sol_n_columns(prof), soil)
        assert q.nl == nl, (key, q.nl, nl)
        coarse = np.asarray(texture_class(q.clay, soildyn_sand(q.clay, q.silt), q.silt).coarse, bool)
        base = {"coarse": coarse, "meinf": switches(xf, trno).infil}
    return NSoilRun(
        key, x, out, soil_params, n_soil, hourly, seasinit, tables, props.series, props.first, base
    )


def first_record(r: NSoilRun) -> Any:
    """The season's first record PS1 of ``r``: the water side's with ``BD``, ``KG2PPM``, ``OC`` of the
    first record (:attr:`NSoilRun.soil_first`)."""
    from agrijax.processes.soil_dyn import soil_record

    rec = r.x.soil_record()
    if r.soil_first is None:
        return rec
    keep = {k: getattr(rec, k) for k in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "cn", "swcon")}
    return soil_record(**keep, **{k: jnp.asarray(v) for k, v in r.soil_first.items()})


def soil_dyn_params_of(r: NSoilRun) -> Any:
    """The ``SOILDYN`` baseline of ``r`` (``soilprop="computed"``): the first record, ``COARSE``,
    ``MEINF``, the record stored as ``REAL*4``."""
    from agrijax.processes.soil_dyn import SoilDynParams

    assert r.soildyn_base is not None, r.key
    return SoilDynParams.of_record(
        first_record(r), coarse=r.soildyn_base["coarse"], meinf=r.soildyn_base["meinf"], real4=True
    )


def soil_params_of(r: NSoilRun) -> dict[str, Any]:
    """The second form's params: the maize free run's, the DSSAT nitrogen coefficients, the soil modules'."""
    x = r.x
    sd = soil_dyn_params_of(r) if r.soildyn_base else None
    return n_day_params(
        x.site, x.params_crop, ksevap=x.ksevap, ktrans=x.ksevap if x.ktrans is None else x.ktrans, c4=bool(x.c4),
        soil_dyn=sd, **r.soil_params,
    )  # fmt: skip


def soil_forcing_of(r: NSoilRun, n: int | None = None) -> dict[str, Any]:
    """The second form's forcing over ``n`` days (the maize free run's, ``n_soil`` and ``hourly``)."""
    n = r.n_days if n is None else int(n)
    f = r.x.forcing(n)
    if r.soil_series is not None:  # the record from the nitrogen-on tables
        f["soil_dyn"] = f["soil_dyn"].replace(
            **{k: _pad(jnp.asarray(v), n) for k, v in r.soil_series.items()}
        )
    f["n_soil"] = jax.tree.map(lambda a: _pad(a, n), r.n_soil)
    f["hourly"] = jax.tree.map(lambda a: _pad(a, n), r.hourly)
    return f


def soil_state_of(r: NSoilRun, params: dict[str, Any]) -> dict[str, Any]:
    """The morning state of the first day: the water side's, the crop with nitrogen on and the soil
    modules' season initialisation."""
    from agrijax.processes.soil_dyn import soil_record

    soil = r.x.soil_state(params)
    if r.soil_first is not None:  # the first record's BD, KG2PPM, OC
        rec = soil["bucket"].soil_prop
        keep = {k: getattr(rec, k) for k in ("dlayr", "ds", "ll", "dul", "sat", "swcn", "cn", "swcon")}
        first = {k: jnp.asarray(v) for k, v in r.soil_first.items()}
        soil["bucket"] = soil["bucket"].replace(soil_prop=soil_record(**keep, **first))
    return n_initial_state(
        crop=CeresMaizeNState.initial(params["crop"], 1, nitrogen=True), **soil, soil_n="computed", params=params,
        seasinit=r.seasinit, soilprop=r.soilprop_form,
    )  # fmt: skip


@functools.lru_cache(maxsize=8)
def soil_model(mesev: str, soilprop: str = "series") -> Any:
    """The compiled second form with its daily outputs for the soil evaporation ``mesev`` and the soil
    properties ``soilprop`` (the slot's series, or ``SOILDYN`` computed)."""
    return day_dssat486_n(N_SLOT, soil_n="computed", soilprop=soilprop).compile(
        n_day_processes(N_SLOT, mesev=mesev, soil_n="computed", soilprop=soilprop),
        outputs=n_day_outputs(N_SLOT, soil_n="computed", soilprop=soilprop),
        exact_lags=True,
    )


#: the state path of the season's nitrogen ledger (beside the day's own state; not an entry of the day)
N_LEDGER = "n_ledger"
_C = f"crops.{N_SLOT}"


def _plant_n(s: Any) -> Any:
    """The crop's tissue nitrogen ``(STOVN + ROOTN + GRAINN) PLTPOP`` [kg N ha-1]."""
    crop = get_path(s, _C)
    n = crop.n
    return jnp.sum((n.stovn + n.rootn + n.grainn) * crop.growth.pltpop) * KG_HA_PER_G_M2


def _uptake(s: Any, path: str) -> Any:
    u = get_path(s, path)
    return jnp.sum(u.no3) + jnp.sum(u.nh4)


def _pools(s: Any) -> dict[str, Any]:
    """The ledger's pools of the global state at the end of a day [kg N ha-1]: the inorganic nitrogen,
    the organic (humus, litter, surface litter), the crop's tissue, the root senescence of the day (taken
    in by the next day's ``SoilOrg`` RATE) and minus the day's uptake (taken out of the soil by the next
    day's ``SoilNi`` RATE)."""
    ni, om = get_path(s, "solutes"), get_path(s, "soil_om")
    return {
        "inorganic": jnp.sum(ni.sno3) + jnp.sum(ni.snh4) + jnp.sum(ni.urea),
        "organic": om.tsome + om.tlite + om.mulchn,
        "plant": _plant_n(s),
        "senesced_pending": jnp.sum(get_path(s, f"iface.crop_residue.{N_SLOT}").root_n),
        "uptake_pending": -_uptake(s, f"iface.root_n_uptake.{N_SLOT}"),
    }


def _seed_n(s: Any, p: Any, f: Any) -> Any:
    """The crop's initial tissue nitrogen (``ROOTN = RANC RTWT``, ``STOVN = STOVWT TANC`` at the start of
    growth, MZ_GROSUB.for:992-996): on the day the plant's nitrogen first becomes positive, that day's
    tissue nitrogen less its uptake and plus its root senescence."""
    prev = get_path(s, N_LEDGER).pools["plant"]
    now = _plant_n(s)
    day = (
        now
        - _uptake(s, f"iface.n_uptake.{N_SLOT}")
        + jnp.sum(get_path(s, f"iface.crop_residue.{N_SLOT}").root_n)
    )
    return jnp.where((prev <= 0.0) & (now > 0.0), day, 0.0)


#: the forcing key under which the harness hands the ledger the day's gain of the ``STOVN`` floor
STOVER_FLOOR = "n_ledger_stover_floor"


def _fert(s: Any, p: Any, f: Any) -> Any:
    a = f["n_soil"].additions
    return jnp.where(a.fert_day, jnp.sum(a.add_no3 + a.add_nh4 + a.add_urea), 0.0)


def _residue(s: Any, p: Any, f: Any) -> Any:
    a = f["n_soil"].om_additions
    return jnp.where(a.res_day, jnp.sum(a.res_n), 0.0)


def _dust(s: Any, p: Any, f: Any) -> Any:
    """Nitrified nitrogen of the layers at or below 1e-6 kg ha-1, given to nothing (SOILNI.for:719-728)."""
    ni = get_path(s, "solutes")
    return jnp.sum(jnp.where(ni.nitrif <= 1e-6, ni.nitrif, 0.0))


def n_ledger() -> Any:
    """The season's nitrogen ledger of the second form (:func:`agrijax.core.ledger_n.nitrogen_ledger`,
    read after the day's last entry): storage :func:`_pools`; inflows the fertiliser, the applied
    organic matter, the crop's initial tissue nitrogen, the crop's ``STOVN`` floor (its gain handed in
    the forcing under :data:`STOVER_FLOOR` by :func:`simulate_soil`) and the zero floors of
    ``NCHECK_inorg``, ``NCHECK_organic`` and the oxidation layer; outflows the leaching, the denitrification, the NO, the
    nitrification's N2O and lost nitrogen, the ammonia and the immobilisation demand left unmet below
    the profile."""
    from agrijax.core.ledger_n import nitrogen_ledger

    return nitrogen_ledger(
        pools={k: (lambda s, p, f, k=k: _pools(s)[k]) for k in LEDGER_POOLS},
        inflows={
            "fertiliser": _fert,
            "residue": _residue,
            "seed": _seed_n,
            # STOVN = MAX(0, STOVN) after MZ_NUPTAK (MZ_GROSUB.for:1792): when MZ_NUPTAK moves more
            # nitrogen from the stover to the roots than the stover holds, the floor creates nitrogen
            # (measured: IUAF9901 t04, 1999276, 64.6 kg ha-1)
            "stover_floor": lambda s, p, f: f[STOVER_FLOOR],
            "floors": lambda s, p, f: (
                get_path(s, "solutes").ncheck_gain + get_path(s, "solutes").ox_gain + get_path(s, "soil_om").ncheck_gain
            ),
        },
        outflows={
            "leaching": "solutes.tleachd",
            "denitrification": lambda s, p, f: jnp.sum(get_path(s, "solutes").denitrif),
            "no": "solutes.tnofluxd",
            "n2o_nitrification": lambda s, p, f: jnp.sum(get_path(s, "solutes").n2o_nitrif),
            "nitrification_lost": _dust,
            "ammonia": "solutes.amloss",
            "unmet_immobilisation": "solutes.nnom_residual",
        },
        reads=("solutes", "soil_om", _C, f"iface.crop_residue.{N_SLOT}", f"iface.root_n_uptake.{N_SLOT}",
               f"iface.n_uptake.{N_SLOT}"),
        at=N_LEDGER,
        name="ledger.close_n",
    )  # fmt: skip


LEDGER_POOLS = ("inorganic", "organic", "plant", "senesced_pending", "uptake_pending")


def ledger_initial(s0: Any) -> Any:
    """The ledger at the morning of the first day (pools of the initial state)."""
    from agrijax.core.ledger_n import NitrogenLedger

    return NitrogenLedger.init(
        _pools(s0),
        inflows=["fertiliser", "residue", "seed", "stover_floor", "floors"],
        outflows=["leaching", "denitrification", "no", "n2o_nitrification", "nitrification_lost", "ammonia",
                  "unmet_immobilisation"],
    )  # fmt: skip


class RateEntry(NamedTuple):
    """What ``solutes.rate`` reads at its entry each day (time axis first): its forcing view
    (:class:`~agrijax.processes.solutes.state.SolutesForcing`) and the values it reads through its ports
    and its own state: ``sw`` (P7), ``st`` (PC3), ``xhlai`` (P6 ``lai`` of the one crop), ``msalb``
    (PD2) and the carried ``kg2ppm``."""

    forcing: Any
    sw: Any
    st: Any
    xhlai: Any
    msalb: Any
    kg2ppm: Any


def rate_entry_value(e: RateEntry, name: str) -> Any:
    """The entry value ``name`` of ``solutes.rate``: a port or carried read of :class:`RateEntry`, else
    the field of its forcing view."""
    return getattr(e, name) if name in RateEntry._fields else getattr(e.forcing, name)


def simulate_soil(
    r: NSoilRun, params: dict[str, Any] | None = None, *, es_view: str = "entry"
) -> tuple[dict[str, Any], RateEntry]:
    """The season of the second form: ``(daily outputs, rate entries)``, the outputs as
    :func:`simulate` gives them (the state records ``solutes``, ``soil_om`` as trees with the time axis
    first) and :class:`RateEntry` of each day: the
    :class:`~agrijax.processes.solutes.state.SolutesForcing` that ``solutes.rate`` built and the port
    and carried values it read (the day's processes in order, taken at ``solutes.rate``'s entry: a scan
    of the model's own processes, as the runtime runs them); the outputs also hold ``spam_es_mm``, SPAM's own
    ``ES`` [mm d-1] at that entry (yesterday's, behind PD1's cm value), and the season's nitrogen
    ledger (:func:`n_ledger`, closed after the day's last entry): ``ledger_residual`` (the day's
    ``dS - (in - out)``), ``ledger_pools``, ``ledger_in``, ``ledger_out`` (cumulative).

    ``es_view``: ``"entry"`` runs the model's own ``solutes.rate``; ``"pd1"`` and ``"spam"`` run
    ``SoilNi`` RATE on the view here, with the view's ``10 PD1`` (equal to ``"entry"`` bit for bit: the
    substitution's check) or with SPAM's mm value (the ES round trip's effect on ``OXLAYER``, measured by
    the computed-soil free run test; not the model's wiring)."""
    from agrijax.core.ports import bind
    from agrijax.core.state import set_path
    from agrijax.models.day_dssat486_n import SOLUTES_PORTS, _ports
    from agrijax.models.day_dssat486_n_adapters import solutes_day_forcing
    from agrijax.processes.solutes.model import soilni_rate

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "the DSSAT nitrogen day runs in float64: jax.config.update('jax_enable_x64', True)"
        )
    if es_view not in ("entry", "pd1", "spam"):
        raise ValueError(f"es_view {es_view!r}: entry, pd1 or spam")
    p = soil_params_of(r) if params is None else params
    model = soil_model(r.x.mesev, r.soilprop_form)
    procs = model.processes
    i = model.names.index("solutes.rate")
    outputs = n_day_outputs(N_SLOT, soil_n="computed", soilprop=r.soilprop_form)
    computed_sp = r.soilprop_form == "computed"

    ledger = n_ledger()

    floor = model.names.index(f"crops.{N_SLOT}.n_floor")
    rate = bind(
        soilni_rate, own="solutes", ports=_ports(SOLUTES_PORTS, N_SLOT), params="solutes",
        forcing="solutes", name="solutes.rate",
    )  # fmt: skip

    def body(s: Any, ft: Any) -> tuple[Any, Any]:
        for proc in procs[:i]:
            s = proc(s, p, ft)
        view = solutes_day_forcing(
            s, ft, slot=N_SLOT, soil=get_path(s, "iface.soil_prop") if computed_sp else None
        )
        entry = RateEntry(
            forcing=view, sw=get_path(s, "soil_water.theta"), st=get_path(s, "iface.soil_temp_dssat.st"),
            xhlai=get_path(s, f"iface.canopy.{N_SLOT}.lai")[..., 0], msalb=get_path(s, "iface.soil_albedo.msalb"),
            kg2ppm=s["solutes"].kg2ppm,
        )  # fmt: skip
        es_mm = s["surface"]["soil_evap"].es  # SPAM's ES [mm d-1] behind PD1 (the ES round trip)
        if es_view != "entry":  # SoilNi RATE on the view (10 PD1 or SPAM's mm ES), its writes copied back
            new = rate(s, p, {**ft, "solutes": view if es_view == "pd1" else view.replace(es=es_mm)})
            for w in rate.writes:
                s = set_path(s, w, get_path(new, w))
        for proc in procs[i + int(es_view != "entry") : floor]:
            s = proc(s, p, ft)
        before = _plant_n(s)
        s = procs[floor](s, p, ft)
        gain = _plant_n(s) - before  # STOVN = MAX(0, STOVN): the nitrogen the floor adds
        for proc in procs[floor + 1 :]:
            s = proc(s, p, ft)
        s = ledger(s, p, {**ft, STOVER_FLOOR: gain})
        led = s[N_LEDGER]
        g = get_path(s, _C).growth  # the early-maturity rule's CARBO, CMAT, EMAT (MZ_GROSUB.for:1492-1507)
        extra = {"spam_es_mm": es_mm, "ledger_residual": led.residual, "ledger_pools": led.pools,
                 "ledger_in": led.total_in(), "ledger_out": led.total_out(), "carbo": g.carbo, "cmat": g.cmat,
                 "emat": g.emat}  # fmt: skip
        return s, ({**outputs(s, p, ft), **extra}, entry)

    f = soil_forcing_of(r)
    s0 = soil_state_of(r, p)
    s0 = {**s0, N_LEDGER: ledger_initial(s0)}
    _, (out, views) = jax.jit(lambda s, f: jax.lax.scan(body, s, f))(s0, f)
    return jax.tree.map(np.asarray, out), jax.tree.map(np.asarray, views)


# ======================================================================== a cultivar other than the published one
#: the relative move of each cultivar coefficient of :func:`perturbed_cultivar`
PERTURB_REL = 0.05
#: the coefficients that set the season, moved down only: P1 and P5 are thermal-time lengths, P2 only
#: adds delay, and a smaller PHINT shortens the vegetative phase (``P3 = SUMDTT + 5.5 PHINT`` after
#: ``TLNO``, Plant/CERES-Maize/MZ_PHENOL.for:734-735)
SEASON_COEFFICIENTS = ("P1", "P2", "P5", "PHINT")
#: the coefficients outside the phenology, moved up (down where up meets the upper bound)
KERNEL_COEFFICIENTS = ("G2", "G3")
#: the decimals of the six coefficients as CERES-Maize reads them: ``dscsm048`` writes the cultivar row it
#: read from the ``.CUL`` file into ``DSSAT48.INP`` as ``F6.1, F6.3, 2F6.1, 2F6.2``
#: (InputModule/optempy2k.for:670-671, 827) and ``MZ_PHENOL`` reads the coefficients from there
#: (Plant/CERES-Maize/MZ_PHENOL.for:212-221); the decimals of the ``MINIMA`` row of ``MZCER048.CUL``
#: (:func:`agrijax.io.dssat.cultivar_write.cul_precision`)
CUL_DECIMALS = {"P1": 1, "P2": 3, "P5": 1, "G2": 1, "G3": 2, "PHINT": 2}
#: the FileX cultivar (``INGENO``) of each default-tier treatment
PERTURB_INGENO = {
    "BRPI0202_t01": "IB0171",
    "FLSC8101_t02": "IB0012",
    "IBWA8301_t01": "IB0063",
    "IUAF9901_t01": "IB1052",
    "SIAZ9501_t03": "ZA0002",
    "UFGA8201_t01": "IB0035",
    "SIAZ9601_t05": "ZA0002",
}
#: the id of the perturbed row written into the run's copy of ``MZCER048.CUL``
PERTURB_ID = "AJ9001"


def perturbed_cultivar(
    row: Mapping[str, float], specs: Mapping[str, Any], *, decimals: Mapping[str, int] = CUL_DECIMALS
) -> dict[str, float]:
    """The cultivar ``row`` (``P1``, ``P2``, ``P5``, ``G2``, ``G3``, ``PHINT``) moved by
    :data:`PERTURB_REL` inside the bounds ``(lower, upper)`` of ``specs``
    (:data:`agrijax.calib.ceres.CERES_SPECS`): :data:`SEASON_COEFFICIENTS` down, ``(1 - rel) c``, and
    half way to the lower bound, ``(c + lower) / 2``, where that is on or below it (never up);
    :data:`KERNEL_COEFFICIENTS` up, ``(1 + rel) c``, and down, ``(1 - rel) c``, where up is on or above
    the upper bound. Each moved value is rounded to its ``decimals`` (:data:`CUL_DECIMALS`, the precision
    CERES-Maize reads the row with) and returned as a written row holds it
    (:func:`~agrijax.io.dssat.cultivar_write.cul_written`, which keeps up to five characters, so without
    the rounding a value such as ``5.772`` would be written while ``MZ_PHENOL`` reads ``5.77``): the
    values both ``dscsm048`` and the day read. The bounds are tested on the rounded values, and every
    returned value is strictly inside them (``ValueError`` otherwise)."""
    from agrijax.io.dssat.cultivar_write import cul_written

    def rounded(k: str, v: float) -> float:
        return float(f"{v:.{decimals[k]}f}")

    moved: dict[str, float] = {}
    for k in (*SEASON_COEFFICIENTS, *KERNEL_COEFFICIENTS):
        c, lo, hi = float(row[k]), float(specs[k].lower), float(specs[k].upper)
        if k in SEASON_COEFFICIENTS:
            v = rounded(k, (1.0 - PERTURB_REL) * c)
            moved[k] = rounded(k, (c + lo) / 2.0) if v <= lo else v
        else:
            v = rounded(k, (1.0 + PERTURB_REL) * c)
            moved[k] = rounded(k, (1.0 - PERTURB_REL) * c) if v >= hi else v
    out = cul_written(moved, decimals=decimals)
    bad = {k: v for k, v in out.items() if not float(specs[k].lower) < v < float(specs[k].upper)}
    if bad:
        raise ValueError(f"perturbed coefficients on or outside the bounds at the file's decimals: {bad}")
    return out


# ======================================================================== the frozen-baseline comparison
#: the values and gradients against the snapshot (float64)
BASELINE_ATOL = BASELINE_RTOL = 1e-12


def baseline_differences(
    got: Mapping[str, np.ndarray], want: Mapping[str, np.ndarray], *, gradients: bool = False, what: str = ""
) -> list[str]:
    """The differences of the arrays ``got`` from the snapshot's ``want``, one line each naming the leaf:
    a leaf on one side only, a shape, the finite mask (compared exactly; a NaN or an infinity on either
    side), then the values at ``atol = rtol =`` :data:`BASELINE_ATOL` (``equal_nan`` never); for
    ``gradients`` also the set of identically zero arrays (a leaf that loses or gains its dependence)."""
    out = [f"{what} {k}: only in the snapshot" for k in sorted(set(want) - set(got))]
    out += [f"{what} {k}: not in the snapshot" for k in sorted(set(got) - set(want))]
    for k in sorted(set(got) & set(want)):
        g, w = np.asarray(got[k]), np.asarray(want[k])
        if g.shape != w.shape:
            out.append(f"{what} {k}: shape {g.shape}, the snapshot's {w.shape}")
            continue
        fg, fw = np.isfinite(g), np.isfinite(w)
        if not (fg.all() and fw.all()):
            out.append(
                f"{what} {k}: non-finite ({int((~fg).sum())} computed, {int((~fw).sum())} in the snapshot); "
                f"finite mask {'equal' if np.array_equal(fg, fw) else 'differs'}"
            )
            continue
        if not np.allclose(g, w, atol=BASELINE_ATOL, rtol=BASELINE_RTOL):
            d = np.abs(g.astype(np.float64) - w.astype(np.float64))
            out.append(f"{what} {k}: max |d| {float(d.max()):.3e}")
        if gradients and bool(np.any(g)) != bool(np.any(w)):
            out.append(f"{what} {k}: {'zero' if not np.any(g) else 'nonzero'}, the snapshot's "
                       f"{'zero' if not np.any(w) else 'nonzero'}")  # fmt: skip
    return out

"""``SOILDYN`` over whole seasons against the DSSAT-CSM v4.8.6.0 reference: the soil-dynamics slot
chained from the reference's organic matter (data on the cluster).

The 57 maize treatments of the nitrogen sets (``maize_n`` 43 and ``maize_n_extra`` 14), whose tables hold the ``SOILDYN``
INTEGR exit of every day and the ``SomLit``, ``SomLit_init``, ``FIRST`` of every RATE entry
(``n/dumps/tables/ceres_n486/<run>_soil_props_on.npz``), and the carbon of the organic matter
module's INTEGR exit (``<run>_soil_drivers.npz``, ``OM_SOMLITC``). The 57 runs are run together
(the leading axis is the run), day after day, ``soil_dyn/som_rate`` then ``soil_dyn/integr``, the
state carried from day to day as in a season, in float32, the processes run operation by operation.

* (b) Nitrogen on: every day and every real layer, ``BD, DLAYR, DS, DUL, LL, SAT, KG2PPM``,
  ``SWCN``, ``CN`` and ``SWCON`` bit for bit; ``OC`` from the second day (its carbon is the
  ``OM_SOMLITC`` of the day before; the first day's is the organic matter module's SEASINIT value,
  which only the case files hold). The set of (day, layer) cells in the ``dSOM >= 0.01`` branch is
  the reference rule's on the dumped ``REAL*4`` values, and the port reproduces the counts of the
  reference tables: 37 of the 57 runs and 3 260 days change (``BD, DLAYR, DS, DUL, LL`` or ``KG2PPM`` of a
  real layer differs from the run's first row), none with ``SAT`` changing. Whether a cell reaches a
  ``BD`` limit is printed.
* (c) The 57 twins with nitrogen off (``<run>_soilprop_n_off.npz``): every field but ``OC`` stays at
  its first-day value, in the table and in the port (``OC`` is not compared: no table holds the
  carbon of those runs, and nothing reads ``OC`` with nitrogen off).

Limits of the tables, stated here: ``COARSE`` is not in them, so it comes from
:func:`agrijax.io.dssat.texture.texture_class` on the run's soil file (``SOILDYN``'s texture defaults
and ``SAND`` first), and this is a test of both (it is checked against the dumped ``COARSE`` of the
runs that have a case file); the baseline ``*_INIT`` is the run's first row (the INTEGR exit of the
first day, on which ``dSOM = 0``, so every layer is at the baseline); ``POROS`` is not in them and
is compared by the day-by-day test of the case files only. ``MEINF`` is ``R`` in the sets.

Data: ``$AGRI_JAX_DATA/n`` and the engine mirror ``AGRI_JAX_DSSAT``; skipped without them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.io.dssat import read_filex
from agrijax.io.dssat.native_management import switches, treatment_levels
from agrijax.io.dssat.native_n import soil_n_properties, sol_n_columns
from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
from agrijax.io.dssat.texture import soildyn_sand, texture_class
from agrijax.port.data_layout import public_keys
from agrijax.processes.soil_dyn import (
    SOILDYN_COEFFICIENTS,
    SoilDynParams,
    SomMass,
    initial,
    soildyn_integr,
    soildyn_som_rate,
    som_block,
)

pytestmark = pytest.mark.allow_skip(reason="the nitrogen reference tables are kept outside the repository")

F = np.float32
TABLES = Path("dumps/tables/ceres_n486")
CASES = TABLES / "cases" / "SOILDYN"
#: the record fields of the table compared every day (OC from the second day)
LAYER_FIELDS = ("BD", "DLAYR", "DS", "DUL", "LL", "SAT", "KG2PPM", "SWCN")
#: the fields whose change makes a day "changing" (a real layer differs from the run's first row)
CHANGE_FIELDS = ("BD", "DLAYR", "DS", "DUL", "LL", "KG2PPM")
#: the reference tables: runs and days whose soil changes with nitrogen on (none with SAT changing)
CHANGING_RUNS, CHANGING_DAYS = 37, 3260


@pytest.fixture(scope="module")
def nd(data_dir: Path) -> Path:
    d = data_dir / "n"
    if not (d / "sets" / "sets.json").is_file() or not (d / TABLES).is_dir():
        pytest.skip(f"no nitrogen reference tables under {d}")
    return d


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def runs(nd: Path) -> list[str]:
    sets = public_keys(nd.parent, json.loads((nd / "sets" / "sets.json").read_text()))
    keys = [*sets["maize_n"], *sets["maize_n_extra"]]
    assert len(keys) == 57
    return keys


def _table(nd: Path, key: str, name: str) -> dict[str, np.ndarray]:
    z = np.load(nd / TABLES / f"{key}_{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def _coarse(nd: Path, eng: Path, key: str, nl: int) -> np.ndarray:
    """``COARSE`` of the run's layers: the soil file read as the native reader does, ``SOILDYN``'s
    texture defaults, ``SAND = AMAX1(100 - CLAY - SILT, 0)`` and ``TEXTURECLASS``."""
    exp, t = key.split("_t")
    trno = int(t)
    x = read_filex(nd / "exp" / "n_on" / exp / f"{exp}.MZX")
    fl = x["FIELDS"][int(treatment_levels(x, trno)["FL"])]
    prof = find_soil_profile(
        str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
    )
    soil = native_soil(prof, switches(x, trno).mesol)
    q = soil_n_properties(sol_n_columns(prof), soil)
    assert q.nl == nl, (key, q.nl, nl)
    return np.asarray(texture_class(q.clay, soildyn_sand(q.clay, q.silt), q.silt).coarse)


class _Season:
    """The 57 runs on one axis: tables padded to the longest season (the last row repeated)."""

    def __init__(self, nd: Path, eng: Path, keys: list[str], which: str) -> None:
        self.keys = keys
        tabs = [_table(nd, k, f"soilprop_{which}") for k in keys]
        self.days = np.asarray([t["date"].size for t in tabs])
        n = int(self.days.max())
        nlay = tabs[0]["v.BD"].shape[1]
        self.nl = np.asarray([int(t["v.NLAYR"][0]) for t in tabs])
        self.act = np.arange(nlay)[None, :] < self.nl[:, None]
        pad = lambda a: np.concatenate([a, np.repeat(a[-1:], n - a.shape[0], 0)])  # noqa: E731
        self.v = {f: np.stack([pad(t[f"v.{f}"]) for t in tabs]) for f in (*LAYER_FIELDS, "OC", "CN", "SWCON")}
        self.somlit = np.stack([pad(t["v.RATE_SOMLIT"]) for t in tabs])
        # SomLit_init: the first RATE call sets it to that call's SomLit (:1026-1028; its entry value on
        # that call is not yet set), so dSOM = 0 on the first day and the first row is the baseline
        self.somlit_init = np.stack([t["v.RATE_SOMLIT"][0] for t in tabs])
        for t, k in zip(tabs, keys, strict=True):
            assert bool(t["v.RATE_FIRST"][0]) and t["v.HAS_RATE"].all() and (t["n_calls"] == 1).all(), k
            assert not t["v.RATE_FIRST"][1:].any(), k
            nl = int(t["v.NLAYR"][0])
            assert np.array_equal(
                t["v.RATE_SOMLIT_INIT"][1:, :nl],
                np.repeat(t["v.RATE_SOMLIT"][:1, :nl], t["date"].size - 1, 0),
            ), k
        self.valid = np.arange(n)[None, :] < self.days[:, None]
        self.n = n
        self.dates = [t["date"] for t in tabs]
        self.coarse = np.zeros_like(self.act)
        for i, k in enumerate(keys):
            self.coarse[i, : self.nl[i]] = _coarse(nd, eng, k, int(self.nl[i]))

    def params(self) -> SoilDynParams:
        L = lambda f: jnp.asarray(np.where(self.act, self.v[f][:, 0], F(0.0)), jnp.float32)  # noqa: E731
        return SoilDynParams(
            dlayr_init=L("DLAYR"), ds_init=L("DS"), ll_init=L("LL"), dul_init=L("DUL"), sat_init=L("SAT"),
            swcn_init=L("SWCN"), bd_init=L("BD"), oc_init=L("OC"), cn_init=jnp.asarray(self.v["CN"][:, 0]),
            swcon=jnp.asarray(self.v["SWCON"][:, 0]), coarse=jnp.asarray(self.coarse), meinf="R",
        )  # fmt: skip

    def run(self, somlitc: np.ndarray | None) -> dict[str, Any]:
        """The port over the season: the record of every day ``[run, day, layer]``, the branch and
        limit cells of the block."""
        p = self.params()
        s = initial(p, jnp.asarray(np.where(self.act, self.somlit_init, F(0.0)), jnp.float32))
        out: dict[str, list[np.ndarray]] = {f: [] for f in (*LAYER_FIELDS, "OC", "CN", "SWCON")}
        changed, limited = [], []
        zero_c = np.zeros((len(self.keys), self.act.shape[1] + 1), F)
        for d in range(self.n):
            somlit = jnp.asarray(np.where(self.act, self.somlit[:, d], F(0.0)), jnp.float32)
            c = zero_c if somlitc is None or d == 0 else somlitc[:, d - 1]
            s = s.replace(
                som_mass=SomMass(somlit=somlit), som_flux=s.som_flux.replace(somlitc=jnp.asarray(c))
            )
            blk = som_block(
                somlit=somlit, somlit_init=s.somlit_init, bd_som=s.bd_som, som_pct_init=s.som_pct_init,
                bd_calc_init=s.bd_calc_init, bd_init=p.bd_init, dlayr_init=p.dlayr_init, dul_init=p.dul_init,
                ll_init=p.ll_init, coarse=p.coarse, c=SOILDYN_COEFFICIENTS,
            )  # fmt: skip
            s = soildyn_som_rate(s, p, None)
            assert np.array_equal(np.asarray(s.bd_som), np.asarray(blk.bd_som))
            changed.append(np.asarray(blk.changed))
            limited.append(np.asarray(blk.limited))
            s = soildyn_integr(s, p, None)
            for f in out:
                out[f].append(np.asarray(getattr(s.soil_prop, f.lower())))
        res = {f: np.stack(v, axis=1) for f, v in out.items()}
        res["changed"] = np.stack(changed, axis=1)
        res["limited"] = np.stack(limited, axis=1)
        return res


def _changing(
    rec: dict[str, np.ndarray], act: np.ndarray, valid: np.ndarray, fields: tuple[str, ...]
) -> np.ndarray:
    """``[run, day]``: a real layer of one of ``fields`` differs from the run's first row."""
    diff = np.zeros(valid.shape, bool)
    for f in fields:
        x = rec[f]
        diff |= np.any((x != x[:, :1]) & act[:, None, :], axis=2)
    return diff & valid


def _compare(
    season: _Season, ours: dict[str, np.ndarray], fields: tuple[str, ...], from_day: dict[str, int]
) -> list[str]:
    bad = []
    for f in fields:
        x, y = ours[f], season.v[f]
        if x.ndim == 2:  # a profile scalar
            ne = (x != y) & season.valid
        else:
            ne = np.any((x != y) & season.act[:, None, :], axis=2) & season.valid
        ne[:, : from_day.get(f, 0)] = False
        for i in np.flatnonzero(ne.any(axis=1)):
            d = int(np.flatnonzero(ne[i])[0])
            bad.append(f"{season.keys[i]} {f}: {int(ne[i].sum())} days, first {int(season.dates[i][d])}")
    return bad


@pytest.fixture(scope="module")
def season_on(nd: Path, eng: Path, runs: list[str]) -> _Season:
    return _Season(nd, eng, runs, "n_on")


def test_season_with_nitrogen_on(nd: Path, season_on: _Season) -> None:
    s = season_on
    drv = [_table(nd, k, "soil_drivers") for k in s.keys]
    for t, dates, k in zip(drv, s.dates, s.keys, strict=True):
        assert np.array_equal(t["date"], dates) and t["v.HAS_OM"].all(), k
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], s.n - a.shape[0], 0)])  # noqa: E731
    somlitc = np.stack([pad(t["v.OM_SOMLITC"]) for t in drv]).astype(F)
    ours = s.run(somlitc)
    bad = _compare(s, ours, (*LAYER_FIELDS, "OC", "CN", "SWCON"), {"OC": 1})
    # the branch cells against the reference rule on the dumped REAL*4 values (SOILDYN.for:1075-1077)
    dsom = (s.somlit - s.somlit_init[:, None, :]).astype(F)
    want = ~(dsom < F(0.01)) & s.act[:, None, :] & s.valid[:, :, None]
    got = ours["changed"] & s.valid[:, :, None]
    assert np.array_equal(got, want), int((got != want).sum())
    # the changing runs and days, from the port and from the table
    port = _changing(ours, s.act, s.valid, CHANGE_FIELDS)
    table = _changing(s.v, s.act, s.valid, CHANGE_FIELDS)
    sat_port = _changing(ours, s.act, s.valid, ("SAT",))
    print(
        f"branch cells {int(want.sum())} in {int(want.any(axis=(1, 2)).sum())} runs; changing runs "
        f"{int(port.any(axis=1).sum())} (table {int(table.any(axis=1).sum())}), days {int(port.sum())} "
        f"(table {int(table.sum())}); SAT changing in {int(sat_port.any(axis=1).sum())} runs; cells at a BD "
        f"limit {int((ours['limited'] & s.valid[:, :, None]).sum())}"
    )
    assert not bad, bad[:20]
    assert np.array_equal(port, table)
    assert (int(port.any(axis=1).sum()), int(port.sum())) == (CHANGING_RUNS, CHANGING_DAYS)
    assert not sat_port.any()


def test_coarse_of_the_soil_files_equals_the_case_files(nd: Path, season_on: _Season) -> None:
    """The texture rule on the soil file against the dumped ``COARSE`` of the runs with a case file."""
    seen = 0
    for i, k in enumerate(season_on.keys):
        p = nd / CASES / f"{k}.npz"
        if not p.is_file():
            continue
        z = np.load(p, allow_pickle=False)
        nl = int(season_on.nl[i])
        row = int(np.flatnonzero(z["in.DYNAMIC"] == 3)[0])
        assert np.array_equal(season_on.coarse[i, :nl], z["in.SOILPROP%COARSE"][row][:nl]), k
        seen += 1
    assert seen == 11


def test_season_with_nitrogen_off(nd: Path, eng: Path, runs: list[str]) -> None:
    s = _Season(nd, eng, runs, "n_off")
    fields = (*LAYER_FIELDS, "CN", "SWCON")
    # the table: every field but OC at its first-day value
    for f in fields:
        x = s.v[f]
        ne = (
            (x != x[:, :1]) & s.valid
            if x.ndim == 2
            else np.any((x != x[:, :1]) & s.act[:, None, :], axis=2) & s.valid
        )
        assert not ne.any(), (f, [s.keys[i] for i in np.flatnonzero(ne.any(axis=1))])
    ours = s.run(None)
    bad = _compare(s, ours, fields, {})
    assert not bad, bad[:20]
    print(f"nitrogen off: {len(runs)} runs, {int(s.valid.sum())} days, no field but OC changes")

"""The CERES soil organic matter (``agrijax.processes.soil_om``) isolated over whole seasons of the
nitrogen-on set against DSSAT-CSM v4.8.6.0.

On all 43 treatments of the nitrogen-on set (``sets/sets.json`` ``maize_n``) ``soil_om`` runs the season
(``soilorg_init`` on the season inputs of the producers ``soil_om_inputs`` and ``soil_n_inputs``, then
``soilorg_rate`` and ``soilorg_integr`` every day) driven by the replay tables
(``dumps/tables/ceres_n486/<key>_{soil_drivers,plant_drivers,soil_n,soil_props_on}.npz``; each input with
its table, field and phase in :data:`soil_om_harness.DRIVER_TABLE`):

* on the dumped treatments the drivers equal the entry values of every dumped ``SoilOrg``
  RATE call bit for bit, and the daily ``MNR``, ``IMM`` (``SoilNi`` RATE entry of the day) and
  ``SSOMC``, ``LITC``, ``SomLitC`` (``SoilOrg`` INTEGR exit) equal the ``soil_drivers`` fields to the
  rounding of a season of REAL*4 steps (:data:`CHAIN_REL`, two ulp of the scale);
* on all 43 every printed column of ``ref_n_on_trt/<key>/SoilOrg.OUT`` (the SEASINIT row and the daily
  rows; ``SCDD``/``SNDD`` with the reference's ``INTERPOLATE`` to 20 cm, Utilities/UTILS.for) within
  1 % or one print unit, whichever is larger;
* the seasonal terms of ``SoilNoBal.OUT`` (``SoilNoPoBal`` at SEASEND, the last in-season day) within one
  print unit (:data:`TERM_UNIT`, 0.01 kg N ha-1, ``F10.2``), the balance row within :func:`balance_tol`
  of the printed totals (half its ``F10.3`` unit plus 8 ``REAL*4`` units of the larger total); the
  harvest residue of this season (``HARVRES`` at SEASEND)
  is a separate term of the soil nitrogen balance (S/SoilUtilities/SoilNBalSum.for:98), not ported,
  and the previous season's is 0 (single seasons).

Skips (``allow_skip``) without the reference data or the engine mirror ``AGRI_JAX_DSSAT`` (cluster).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from soil_om_harness import DUMPED, driver_mismatches, om_season, run_om

from agrijax.port.data_layout import public_keys
from agrijax.processes.soil_om.balance import organic_n_balance

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen reference data (cluster)")

F32 = np.float32
#: relative tolerance of a season chain of REAL*4 steps against the reference's own chain
CHAIN_REL = 1e-5
#: one print unit of the terms of SoilNoBal.OUT (F10.2, S/SoilUtilities/SoilNoPoBal.for:380-406)
TERM_UNIT = 0.01
#: half the print unit of its balance row (F10.3, SoilNoPoBal.for:409)
BALANCE_HALF_UNIT = 0.0005
#: REAL*4 units of the larger total the balance row may differ by (balance_tol)
BALANCE_ULPS = 8


def balance_tol(tallei: float, talle: float) -> float:
    """The criterion of the balance row of ``SoilNoBal.OUT`` [kg N ha-1]: ``BalanceN = TALLE - TALLEI``
    (S/SoilUtilities/SoilNoPoBal.for:329), printed ``F10.3`` (:409), is the difference of two totals
    (``Total N balance``, :328, printed ``F10.2``) of about the same size, each the sum of pools that a
    season of ``REAL*4`` updates carries: half the print unit plus 8 ``REAL*4`` units of the larger
    total (``tallei``, ``talle``: the printed totals).

    Measured on a cluster CPU node (both tests print it): the largest ``|ours - printed| / balance_tol``
    is 0.111 over the 43 nitrogen-on treatments, the three worst SIAZ9601 t07, t05, t04 (ours +-4.88e-4,
    one REAL*4 unit of the totals, printed 0.000; TALLEI = TALLE 6992.31, 7004.56, 7000.04 kg N ha-1,
    criterion 4.41e-3), and 0.105 over the 6 incorporated-residue runs of ``test_om_place_dssat.py``
    (SIAZ9601 t02 with RE107: 4.65e-4, TALLEI = TALLE 7061.05; IUAF9901 t01 with RE107: 9.4e-5,
    18259.77; SIAZ9601 t02 with RE001: 2.3e-5, 7010.38 / 7010.37)."""
    return BALANCE_HALF_UNIT + BALANCE_ULPS * float(np.spacing(F32(max(abs(tallei), abs(talle)))))


def balance_ratios(rows: list[tuple[str, float, float, float, float]]) -> str:
    """``rows`` of ``(run, ours, printed, TALLEI, TALLE)``: the largest ``|ours - printed| / balance_tol``
    and the three worst runs with their printed totals."""
    r = sorted(
        ((abs(o - p) / balance_tol(ti, tf), k, o, p, ti, tf) for k, o, p, ti, tf in rows), reverse=True
    )
    worst = "; ".join(
        f"{k} {x:.3f} ({o:.6f} vs {p:.3f}, |d| {abs(o - p):.2e}, criterion {balance_tol(ti, tf):.2e}, "
        f"TALLEI {ti:.2f}, TALLE {tf:.2f})"
        for x, k, o, p, ti, tf in r[:3]
    )
    return (
        f"balance row: max |ours - printed| / balance_tol = {r[0][0]:.3f} over {len(r)} runs; worst: {worst}"
    )


#: the depth of SoilOrg.OUT's SCDD/SNDD (IPSOIL's DSNC, S/SoilUtilities/IPSOIL.for)
DSNC = 20.0


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


@pytest.fixture(scope="module")
def n_on_keys(data_dir: Path) -> list[str]:
    p = data_dir / "n" / "sets" / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    keys = list(public_keys(data_dir, json.loads(p.read_text()))["maize_n"])
    assert len(keys) == 43
    return keys


_RUNS: dict[str, Any] = {}


def _run(data_dir: Path, eng: Path, key: str) -> Any:
    if key not in _RUNS:
        season = om_season(data_dir, eng, key)
        assert season is not None, f"{key}: replay tables or FileX missing"
        _RUNS[key] = (season, *run_om(season))
    return _RUNS[key]


def _interpolate(v: np.ndarray, depth: float, ds: np.ndarray) -> float:
    """``INTERPOLATE`` of the reference (Utilities/UTILS.for), as written (the layer depths ``DS`` serve as
    the thickness of each step)."""
    x = np.asarray(ds, F32)
    if depth <= x[0]:
        return float(v[0])
    tot = F32(0.0)
    val = F32(0.0)
    for i in range(10):
        if tot + x[i] <= depth:
            tot = F32(tot + x[i])
            val = F32(val + F32(v[i]) * x[i])
            if abs(tot - depth) < 0.0005:
                return float(val / tot)
        else:
            diff = F32(depth - tot)
            tot = F32(depth)
            val = F32(val + F32(v[i]) * diff)
            return float(val / tot)
    return float("nan")


def _read_out(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    names: list[str] = []
    rows: list[list[str]] = []
    for ln in path.read_text(encoding="latin-1").splitlines():
        if ln.startswith("@"):
            names = ln[1:].split()
            continue
        if names and ln.strip() and ln.split()[0].isdigit():
            rows.append(ln.split())
    vals = {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(names)}
    unit = {
        k: np.array([10.0 ** -len(r[i].split(".")[1]) if "." in r[i] else 1.0 for r in rows])
        for i, k in enumerate(names)
    }
    dates = (vals["YEAR"] * 1000 + vals["DOY"]).astype(np.int64)
    return dates, vals, unit


def _within(got: float, want: float, unit: float) -> bool:
    return abs(got - want) <= max(unit, 0.01 * abs(want)) + 1e-9


def _columns(s: Any, cum_wt: float, cum_n: float, ds: np.ndarray, nl: int) -> dict[str, float]:
    c0 = float(s.som_flux.somlitc[0])
    return {
        "OMAC": cum_wt, "SCDD": _interpolate(np.asarray(s.ssomc)[:nl], DSNC, ds),
        "SOCD": c0 + float(s.tsomc) + float(s.tlitc), "SC0D": c0, "SCTD": float(s.tsomc) + float(s.tlitc),
        "SOMCT": float(s.tsomc), "LCTD": float(s.tlitc), "ONAC": cum_n,
        "SNDD": _interpolate(np.asarray(s.ssome)[:nl], DSNC, ds),
        "SOND": float(s.mulchn) + float(s.tsome) + float(s.tlite), "SN0D": float(s.mulchn),
        "SNTD": float(s.tsome) + float(s.tlite), "SOMNT": float(s.tsome), "LNTD": float(s.tlite),
    }  # fmt: skip


def _at(tree: Any, i: int) -> Any:
    import jax

    return jax.tree_util.tree_map(lambda x: x[i], tree)


def test_drivers_equal_the_dumped_entries(data_dir: Path, eng: Path) -> None:
    bad = {}
    n = 0
    for key in DUMPED:
        m = driver_mismatches(data_dir, eng, key)
        n += 1
        if m:
            bad[key] = m
    assert n, "no dumped treatment"
    assert not bad, f"drivers differing from the dumped SoilOrg RATE entries (calls): {bad}"


def test_daily_om_on_dn(data_dir: Path, eng: Path) -> None:
    bad: list[str] = []
    worst: dict[str, float] = {}
    for key in DUMPED:
        season, _, rates, integ = _run(data_dir, eng, key)
        nl = season.nlayr
        ref = season.ref
        net = np.max(
            np.abs(ref["MNR"][:, : nl + 1, 0]) + np.abs(ref["IMM"][:, : nl + 1, 0]), axis=-1, keepdims=True
        )
        for name, got, want in (
            ("MNR", np.asarray(rates.som_flux.mnr)[:, : nl + 1], np.asarray(ref["MNR"])[:, : nl + 1, 0]),
            ("IMM", np.asarray(rates.som_flux.imm)[:, : nl + 1], np.asarray(ref["IMM"])[:, : nl + 1, 0]),
            ("SSOMC", np.asarray(integ.som_flux.ssomc)[:, : nl + 1], np.asarray(ref["OM_SSOMC"])[:, : nl + 1]),
            ("LITC", np.asarray(integ.som_flux.litc)[:, : nl + 1], np.asarray(ref["OM_LITC"])[:, : nl + 1]),
            ("SOMLITC", np.asarray(integ.som_flux.somlitc)[:, : nl + 1], np.asarray(ref["OM_SOMLITC"])[:, : nl + 1]),
            ("MULCHMASS", np.asarray(integ.mulchmass), np.asarray(ref["OM_MULCHMASS"])),
        ):  # fmt: skip
            g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
            scale = np.max(np.abs(w), axis=-1, keepdims=True) if w.ndim > 1 else np.abs(w)
            if name in ("MNR", "IMM"):
                scale = net
            # relative to the day's scale of the variable (the largest layer; for MNR and IMM that of
            # the day's net release, both sides): each is the difference of the litter and humus terms
            # of its layer, which cancel
            tol = CHAIN_REL * np.maximum(np.abs(w), scale) + 2.0 * np.spacing(
                np.maximum(scale, 1e-30).astype(F32)
            ).astype(np.float64)
            d = np.abs(g - w)
            worst[name] = max(worst.get(name, 0.0), float(np.max(d / np.maximum(np.abs(w), 1e-30))))
            if not (d <= tol).all():
                i = int(np.argmax(np.any((d > tol).reshape(d.shape[0], -1), axis=1)))
                bad.append(f"{key} {name}: first on {int(season.dates[i])}, max diff {float(np.max(d)):.3e}")
    print(
        "largest relative differences on the dumped treatments: "
        + ", ".join(f"{k} {v:.2e}" for k, v in worst.items())
    )
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])


def test_soilorg_out_on_the_nitrogen_on_set(data_dir: Path, eng: Path, n_on_keys: list[str]) -> None:
    bad: list[str] = []
    n_rows = 0
    for key in n_on_keys:
        path = data_dir / "n" / "ref_n_on_trt" / key / "SoilOrg.OUT"
        assert path.is_file(), path
        season, s0, _, integ = _run(data_dir, eng, key)
        nl = season.nlayr
        dates, vals, unit = _read_out(path)
        pos = {int(d): i for i, d in enumerate(season.dates)}
        cw = np.asarray(season.forcing.additions.cum_res_wt)
        cn = np.asarray(season.forcing.additions.cum_res_n)
        ds = np.asarray(season.ds0)
        for r, d in enumerate(dates):
            if vals["DAS"][r] == 0:
                s, cwt, cnt, dsd = s0, 0.0, 0.0, ds
            else:
                i = pos.get(int(d))
                if i is None:
                    continue
                s, cwt, cnt, dsd = _at(integ, i), float(cw[i]), float(cn[i]), season.ref["DS"][i]
            n_rows += 1
            for col, v in _columns(s, cwt, cnt, dsd, nl).items():
                if col in vals and not _within(v, float(vals[col][r]), float(unit[col][r])):
                    bad.append(f"{key} {int(d)} {col}: {v:.4f} vs {float(vals[col][r])}")
    print(f"SoilOrg.OUT: {n_rows} rows of {len(n_on_keys)} treatments")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:60])


def _read_nobal(path: Path) -> dict[str, tuple[float | None, float | None]]:
    import re

    out: dict[str, tuple[float | None, float | None]] = {}
    for ln in path.read_text(encoding="latin-1").splitlines():
        if not ln.startswith("!"):
            continue
        nums = list(re.finditer(r"(?<![\w./])-?\d+\.\d+(?![\w./])", ln))
        if not nums:
            continue
        label = ln[1 : nums[0].start()].strip()
        if not label:
            continue
        ini = fin = None
        for m in nums:
            if m.end() < 60:
                ini = float(m.group())
            else:
                fin = float(m.group())
        out[label] = (ini, fin)
    return out


def test_soilnobal_on_the_nitrogen_on_set(data_dir: Path, eng: Path, n_on_keys: list[str]) -> None:
    bad: list[str] = []
    balance: list[tuple[str, float, float, float, float]] = []
    for key in n_on_keys:
        path = data_dir / "n" / "ref_n_on_trt" / key / "SoilNoBal.OUT"
        assert path.is_file(), path
        season, _, _, integ = _run(data_dir, eng, key)
        last = _at(integ, season.dates.size - 1)
        cum_n = float(np.asarray(season.forcing.additions.cum_res_n)[-1])
        bal = organic_n_balance(last, cum_res_n=cum_n, last_senesced_n=season.last_senesced_n)
        printed = _read_nobal(path)
        senesced = float(bal.senesced_n) + season.last_senesced_n
        rows = {
            "Soil Humus N": (bal.humus_n_initial, bal.humus_n_final),
            "Soil Litter N": (bal.litter_n_initial, bal.litter_n_final),
            "N in Surface Residue": (bal.surface_n_initial, bal.surface_n_final),
            "N in Harvest Residues from Previous Crop": (bal.harvest_residue_n, None),
            "N from Organic Applications": (bal.applied_n, None),
            "N from senesced plant matter": (senesced, None),
            "N immobilized": (bal.immobilised_n, None),
            "N mineralized": (None, bal.mineralised_n),
            "Total N balance": (float(bal.total_initial) + season.last_senesced_n, bal.total_final),
            "Balance": (None, float(bal.balance) - season.last_senesced_n),
        }
        for label, (gi, gf) in rows.items():
            assert label in printed, f"{key}: no row {label!r} in {path}"
            pi, pf = printed[label]
            for g, p, side in ((gi, pi, "initial"), (gf, pf, "final")):
                if g is None and p is None:
                    continue
                if g is None or p is None:
                    v = p if p is not None else g
                    if label == "Balance" and side == "final" and g is not None:
                        pass
                    else:
                        bad.append(f"{key} {label} {side}: missing ({g}, {v})")
                        continue
                if label == "Balance":
                    ti, tf = printed["Total N balance"]
                    assert ti is not None and tf is not None, (key, ti, tf)
                    unit = balance_tol(ti, tf)
                    balance.append((key, float(g), float(p), ti, tf))
                else:
                    unit = TERM_UNIT
                if abs(float(g) - float(p)) > unit + 1e-9:
                    bad.append(f"{key} {label} {side}: {float(g):.4f} vs {p} (criterion {unit:.4f})")
    print(balance_ratios(balance))
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:60])

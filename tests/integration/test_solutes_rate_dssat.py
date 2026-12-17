"""``SoilNi`` RATE (``agrijax.processes.solutes``) against DSSAT-CSM v4.8.6.0, call by call.

On every dumped ``SoilNi`` RATE call of the dumped treatments (the dumps of the instrumented engine,
``<data-dir>/n/dumps/tables/ceres_n486/cases/<ROUTINE>/<EXP>_t<NN>.npz``), the entry ``solutes.rate``
fed the dumped entry values (pools, the season accumulators, ``SWEF``, ``TFNITY``, today's ``MNR``,
``IMM``, yesterday's ``SSOMC``, ``LITC``, the uptake ``UNO3``/``UNH4``, ``SW``, ``ST``, ``DRN``,
``UPFLOW``, the weather, the phase-``soil`` ``SOILPROP``, the fertiliser additions, ``IUON``/``IUOF``;
the oxidation layer's ``OXLAYR``, ``BD1``, ``TOTAML``, ``OC(1)``; ``Denit_Ceres``'s
``DLAG``/``NDAYS_WET``, ``nox_pulse``'s buffers and ``OXLAYER``'s ``ALGACT``, ``OXNI``, ``OXPH`` from
their own bundles) gives the dumped exit values of the hydrolysis, mineralisation, nitrification,
denitrification, NO, leaching, the oxidation layer (``TOTAML``, ``OXLAYR % DLTOX*``), the
pseudo-integration and the season accumulators (``CN2ODENIT``, ``CN2`` against the same day's
``Denit_Ceres`` exit) to REAL*4 (:data:`F32_REL`, one ulp of the variable's scale); and per
routine: ``Denit_Ceres``, ``DayCent_diffusivity`` (exit ``dD0``), ``nox_pulse``.

* the derived ``POROS`` (``1 - BD / 2.65``, ``SAT`` below ``DUL``) equals the dumped ``SOILPROP %
  POROS`` of every dumped RATE call bit for bit, the days with ``dSOM >= 0.01`` of SIAZ9501 t03,
  SIAZ9601 t02/t07, IUAF9901 t01 and FLSC8101 t02 named and required;
* the ``N2Oemit`` probes before and after the call show ``SNO3``/``SNH4`` unchanged (it is not
  ported);
* the ``DUL > SAT`` report: the days and layers of every treatment of the N-on set in the soil-property replay table
  where ``SOILDYN``'s protection ``SAT = DUL + 0.01`` can have fired with ``1 - BD / 2.65 < DUL``
  (there the derivation would read the post-fix ``SAT``); none is expected, one fails the test
  (then ``POROS`` is replayed on that treatment).

The days where the oxidation layer is active (``UNINCO``, BRPI0202 t01 and UFGA8201 t01/t04/t06
after their first surface application) are compared too, and counted. The port runs eagerly in float32, the reference's precision: under ``jit`` XLA's CPU
fusion contracts ``a * b + c`` into a fused multiply-add, which moves a REAL*4 result by up to a few
ulp where terms cancel (measured: 1.9e-6 on a ``DLTSNH4`` of 0.1 from terms of 5), and in float64
the REAL*4 rounding of the reference's own intermediates (``-6572 / TK + 21.4`` before ``EXP``) is
not reproduced (up to 36 ulp in ``NITRIF``). Measured with the eager float32 run: every compared
value within one ulp of its scale except the NO terms (:data:`NO_F32_REL`).

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from solutes_season_harness import DUMPED, N_ON_SET, RATE, call_dump, rate_inputs

from agrijax.port.data_layout import data_name, data_path, public_keys
from agrijax.processes.solutes.denit import denit_ceres
from agrijax.processes.solutes.diffusiv import daycent_diffusivity, porosity
from agrijax.processes.solutes.model import soilni_rate
from agrijax.processes.solutes.nitrify import nox_pulse

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

#: REAL*4 rounding of the reference: relative, and one ulp of the variable's scale
F32_REL = 2e-6
#: the NO of the nitrification and denitrification: NO_N2O_ratio = 0.5 (8 + 18 atan(.) / pi)
#: cancels where the arctangent term is near -8, which amplifies a one-ulp difference of the
#: arctangent (XLA's against the reference's libm) up to ~30 times (measured 2.7e-6 on IUAF9901 t01)
NO_F32_REL = 1e-5
F32 = np.float32
N_SETS = Path("n") / "sets"
TABLES = Path("n") / "dumps" / "tables" / "ceres_n486"
#: the treatments whose dSOM >= 0.01 days must be among the compared days
DSOM_REQUIRED = ("SIAZ9501_t03", "SIAZ9601_t02", "SIAZ9601_t07", "IUAF9901_t01", "FLSC8101_t02")
#: exit values compared, port field -> dumped name (the pools and the RATE results)
RATE_VARS: dict[str, str] = {
    "sno3": "SNO3", "snh4": "SNH4", "dltsno3": "DLTSNO3", "dltsnh4": "DLTSNH4", "dlturea": "DLTUREA",
    "tfnity": "TFNITY", "nitrif": "NITRIF", "n2o_nitrif": "N2ONITRIF", "noflux": "NOFLUX",
    "n2o_denit": "N2ODENIT", "wtnup": "WTNUP", "cumsumfert": "CUMSUMFERT", "no3_plant": "NO3_PLANT",
    "nh4_plant": "NH4_PLANT", "tleachd": "TLEACHD", "cleach": "CLEACH", "nnom_residual": "NNOM",
    "tnitrify": "TNITRIFY", "tnofluxd": "TNOFLUXD", "cnox": "CNOX",
}  # fmt: skip
#: the oxidation layer's results of the RATE call: port field -> dumped name
OX_VARS: dict[str, str] = {
    "totaml": "TOTAML", "dltoxu": "OXLAYR%DLTOXU", "dltoxh4": "OXLAYR%DLTOXH4", "dltoxn3": "OXLAYR%DLTOXN3",
}  # fmt: skip
#: the results the oxidation layer's hours change on an UNINCO day (the top layer's rates and pools)
_OX_POOLS = {"sno3", "snh4", "dltsno3", "dltsnh4", "dlturea", "totaml", "dltoxu", "dltoxh4", "dltoxn3"}
#: REAL*4 of the oxidation layer's hours (as tests/integration/test_solutes_oxlayer_dssat.py)
OX_ULPS = 8
HK_REL = 4 * float(np.spacing(np.float32(158.559)))
#: the season accumulators kept by ``Denit_Ceres`` (its exit values of the same day's call)
DENIT_ACCUMULATORS: dict[str, str] = {"cn2odenit": "CN2ODENIT", "cn2": "CN2"}
_NO = {"noflux", "tnofluxd"}
#: the pool of a rate: its scale includes the pool (the rate is a sum of terms up to the pool's size)
_POOL = {"DLTSNO3": "SNO3", "DLTSNH4": "SNH4", "DLTUREA": "UREA"}


def _ok(
    got: Any, want: Any, scale: float, rel: float = F32_REL, extra: float = 0.0, ulps: int = 1
) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= rel * np.abs(w) + ulps * float(np.spacing(F32(max(scale, 1e-30)))) + extra


def _keys(data_dir: Path) -> list[str]:
    keys = [k for k in DUMPED if call_dump(data_dir, "SOILNI", k) is not None]
    if not keys:
        pytest.skip(f"no SoilNi dumps under {data_dir / TABLES / 'cases'}")
    return keys


def _dsom_days(data_dir: Path) -> dict[str, tuple[int, int]]:
    p = data_path(data_dir, "n/sets/uninco_days.json")
    if not p.is_file():
        pytest.skip(f"no {p}")
    d = json.loads(p.read_text())["dsom"]
    days = {k: (int(v["first_day"]), int(v["days"])) for k, v in d.items() if v.get("first_day")}
    absent = [k for k in DSOM_REQUIRED if k not in days]
    assert not absent, f"{p}: no dSOM >= 0.01 day named for the required {absent}"
    return days


def test_soilni_rate_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n_calls, n_values, uninco = 0, 0, {}
    worst_no = 0.0
    dsom = _dsom_days(data_dir)
    covered: dict[str, int] = {}
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILNI", key)
        de = call_dump(data_dir, "DENIT_CERES", key)
        nx = call_dump(data_dir, "NOX_PULSE", key)
        ox = call_dump(data_dir, "OXLAYER", key)
        assert s is not None and de is not None and nx is not None and ox is not None, key
        first = dsom.get(key, (10**9, 0))[0]
        for j in s.calls(RATE):
            j = int(j)
            ox_day = bool(s["in.FERTDATA%UNINCO"][j])
            if ox_day:
                uninco[key] = uninco.get(key, 0) + 1
            nl = int(s["in.SOILPROP%NLAYR"][j])
            out = soilni_rate.fn(*rate_inputs(s, j, de, nx, ox))
            n_calls += 1
            if int(s.date[j]) >= first:
                covered[key] = covered.get(key, 0) + 1
            for field, name in (RATE_VARS | OX_VARS).items():
                w = np.asarray(s[f"out.{name}"][j])
                g = np.asarray(getattr(out, field))
                if w.ndim:
                    w, g = w[:nl], g[:nl]
                scale = float(np.max(np.abs(w))) if w.size else 0.0
                if name in _POOL:
                    scale = max(scale, float(np.max(np.abs(np.asarray(s[f"in.{_POOL[name]}"][j])[:nl]))))
                rel = NO_F32_REL if field in _NO else F32_REL
                if ox_day and field in _OX_POOLS:
                    # the oxidation layer's hours (test_solutes_oxlayer_dssat.py: OX_ULPS, HK_REL)
                    ok = _ok(g, w, scale, rel, extra=HK_REL * float(np.abs(out.amloss)), ulps=OX_ULPS)
                else:
                    ok = _ok(g, w, scale, rel)
                n_values += int(ok.size)
                if field in _NO and w.size:
                    worst_no = max(worst_no, float(np.max(np.abs(g - w) / np.maximum(np.abs(w), 1e-30))))
                if not ok.all():
                    bad.append(f"{key} {int(s.date[j])} {name}: max diff {float(np.max(np.abs(g - w))):.3e}")
            jd = de.at(int(s.date[j]), RATE)
            assert jd is not None, (key, int(s.date[j]))
            for field, name in DENIT_ACCUMULATORS.items():
                w = np.asarray(de[f"out.{name}"][jd])
                g = np.asarray(getattr(out, field))
                n_values += 1
                if not _ok(g, w, float(np.abs(w))).all():
                    bad.append(f"{key} {int(s.date[j])} {name}: {float(g):.6e} vs {float(w):.6e}")
    print(f"SoilNi RATE: {n_calls} calls, {n_values} values; UNINCO days: {uninco}")
    print(f"NO terms: largest relative difference {worst_no:.2e}; dSOM days compared: {covered}")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])
    assert sum(uninco.values()) > 100, f"too few UNINCO days compared: {uninco}"
    missing = [k for k in DSOM_REQUIRED if covered.get(k, 0) == 0]
    assert not missing, f"no dSOM >= 0.01 day compared for {missing}"


def test_derived_porosity(data_dir: Path) -> None:
    bad: list[str] = []
    dsom = _dsom_days(data_dir)
    n, covered = 0, {}
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILNI", key)
        dd = call_dump(data_dir, "DAYCENT_DIFFUSIVITY", key)
        assert s is not None and dd is not None
        first = dsom.get(key, (10**9, 0))[0]
        for j in s.calls(RATE):
            j = int(j)
            nl = int(s["in.SOILPROP%NLAYR"][j])
            sp = lambda k: jnp.asarray(np.asarray(s[f"in.SOILPROP%{k}"][j], F32)[:nl])  # noqa: B023, E731
            got = np.asarray(porosity(sp("BD"), sp("DUL"), sp("SAT")))
            jd = dd.at(int(s.date[j]), RATE)
            for name, want in (("SoilNi", s["in.SOILPROP%POROS"][j]), ("diffusivity", None)):
                w = np.asarray(want if want is not None else dd["in.SOILPROP%POROS"][jd])[:nl]
                if not np.array_equal(got, w):
                    bad.append(f"{key} {int(s.date[j])} ({name} entry): {np.flatnonzero(got != w).tolist()}")
            n += 1
            if int(s.date[j]) >= first:
                covered[key] = covered.get(key, 0) + 1
    print(f"POROS derived on {n} RATE days; dSOM days: {covered}")
    assert not bad, "\n".join(bad[:40])
    assert all(covered.get(k, 0) > 0 for k in DSOM_REQUIRED), covered


def test_daycent_diffusivity_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    for key in _keys(data_dir):
        dd = call_dump(data_dir, "DAYCENT_DIFFUSIVITY", key)
        assert dd is not None
        for j in range(dd.date.size):
            nl = int(dd["in.SOILPROP%NLAYR"][j])
            sp = lambda k: jnp.asarray(np.asarray(dd[f"in.SOILPROP%{k}"][j], F32)[:nl])  # noqa: B023, E731
            sw = jnp.asarray(np.asarray(dd["in.SW"][j], F32)[:nl])
            got = daycent_diffusivity(
                sw, sp("DUL"), porosity(sp("BD"), sp("DUL"), sp("SAT")), jnp.ones(nl, bool)
            )
            w = np.asarray(dd["out.DD0"][j])[:nl]
            n += 1
            if not _ok(got, w, float(np.max(np.abs(w)))).all():
                bad.append(f"{key} {int(dd.date[j])}: {np.asarray(got) - w}")
    print(f"DayCent_diffusivity: {n} calls")
    assert n and not bad, "\n".join(bad[:20])


def test_denit_ceres_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    for key in _keys(data_dir):
        d = call_dump(data_dir, "DENIT_CERES", key)
        assert d is not None
        for j in d.calls(RATE):
            j = int(j)
            nl = int(d["in.NLAYR"][j])
            a = lambda k: jnp.asarray(np.asarray(d[f"in.{k}"][j], F32)[:nl])  # noqa: B023, E731
            i = lambda k: jnp.asarray(np.asarray(d[f"in.{k}"][j])[:nl].astype(np.int32))  # noqa: B023, E731
            c0 = lambda k: jnp.asarray(np.asarray(d[f"in.{k}"][j], F32)[1 : nl + 1])  # noqa: B023, E731
            out = denit_ceres(
                no3=a("NO3"), sw=a("SW"), dul=a("DUL"), sat=a("SAT"), st=a("ST"), ssomc=c0("SSOMC"),
                litc=c0("LITC"), kg2ppm=a("KG2PPM"), sno3=a("SNO3"), dltsno3=a("DLTSNO3"),
                wfps=jnp.asarray(np.asarray(d["in.N2O_DATA%WFPS"][j], F32)[:nl]), dlag=i("DLAG"),
                ndays_wet=i("NDAYS_WET"), active=jnp.ones(nl, bool),
            )  # fmt: skip
            n += 1
            for field, name in (("dltsno3", "DLTSNO3"), ("denitrif", "DENITRIF"), ("n2o_denit", "N2ODENIT"),
                                ("n2_flux", "N2FLUX"), ("dlag", "DLAG"), ("ndays_wet", "NDAYS_WET")):  # fmt: skip
                w = np.asarray(d[f"out.{name}"][j])[:nl]
                g = np.asarray(getattr(out, field))
                scale = max(float(np.max(np.abs(w))), float(np.max(np.abs(np.asarray(d["in.SNO3"][j])[:nl]))))
                if not _ok(g, w, scale).all():
                    bad.append(f"{key} {int(d.date[j])} {name}: {g - w}")
    print(f"Denit_Ceres: {n} RATE calls")
    assert n and not bad, "\n".join(bad[:20])


def test_nox_pulse_dumps(data_dir: Path) -> None:
    from solutes_season_harness import nox_rotated

    bad: list[str] = []
    n = 0
    for key in _keys(data_dir):
        x = call_dump(data_dir, "NOX_PULSE", key)
        assert x is not None
        for j in x.calls(RATE):
            j = int(j)
            ppt, pl, pm, ph, pflag = nox_rotated(x, j, "in")
            out = nox_pulse(ppt, pl, pm, ph, pflag, rain=jnp.asarray(F32(x["in.RAIN"][j])),
                            snow=jnp.asarray(F32(x["in.SNOW"][j])))  # fmt: skip
            want = nox_rotated(x, j, "out")
            n += 1
            got = (out.ppt, out.pulse_l, out.pulse_m, out.pulse_h, out.pflag)
            # the pulse multipliers are exp() of the reference's REAL*4 arguments: XLA's exp and the
            # reference's libm differ by one ulp at times (measured on SIAZ9501 t03, SIAZ9601 t02/t07)
            same = all(
                bool(_ok(g, w, float(np.max(np.abs(np.asarray(w))))).all())
                for g, w in zip(got, want, strict=True)
            )
            if not same or not _ok(out.nox_puls, x["out.NOX_PULS"][j], 1.0).all():
                bad.append(f"{key} {int(x.date[j])}: {float(out.nox_puls)} vs {float(x['out.NOX_PULS'][j])}")
    print(f"nox_pulse: {n} RATE calls")
    assert n and not bad, "\n".join(bad[:20])


def test_n2oemit_leaves_the_pools(data_dir: Path) -> None:
    n = 0
    for key in _keys(data_dir):
        for probe in ("AJP_N2O_PRE", "AJP_N2O_POST"):
            p = data_dir / TABLES / "probes" / probe / f"{key}.npz"
            if not p.is_file():
                pytest.skip(f"no {p}")
            z = np.load(p)
            for v in ("SNO3", "SNH4"):
                assert np.array_equal(z[f"in.{v}"], z[f"out.{v}"]), f"{key} {probe} {v}"
            n += int(z["date"].size)
    assert n


def _an(data_dir: Path) -> list[str]:
    p = data_dir / N_SETS / "sets.json"
    if not p.is_file():
        pytest.skip(f"no {p}")
    return list(public_keys(data_dir, json.loads(p.read_text()))[N_ON_SET])


def test_dul_above_sat_report(data_dir: Path) -> None:
    hits: list[str] = []
    n = 0
    for key in _an(data_dir):
        p = data_dir / TABLES / f"{key}_{data_name(data_dir, 'soil_props_on')}.npz"
        if not p.is_file():
            pytest.skip(f"no {p}")
        z = np.load(p)
        bd, dul, sat = (np.asarray(z[f"v.{k}"], F32) for k in ("BD", "DUL", "SAT"))
        nl = np.asarray(z["v.NLAYR"])
        act = np.arange(bd.shape[1])[None, :] < nl[:, None]
        fired = act & (sat == (dul + F32(0.01))) & ((F32(1.0) - bd / F32(2.65)) < dul)
        n += 1
        for d, layer in zip(*np.nonzero(fired), strict=True):
            hits.append(f"{key} {int(z['date'][d])} layer {int(layer) + 1}")
    print(f"DUL > SAT report on {n} N-on treatments: {len(hits)} day-layers")
    assert not hits, "POROS must be replayed (a reference-data follow-up) on:\n" + "\n".join(hits[:40])

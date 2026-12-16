"""``SoilOrg`` (``agrijax.processes.soil_om``) against DSSAT-CSM v4.8.6.0, call by call.

On the dumped treatments (the call dumps of the instrumented engine,
``<data-dir>/n/dumps/tables/ceres_n486/cases/<ROUTINE>/<EXP>_t<NN>.npz``; BRPI0202 t01 carries an
initial residue):

* ``SoilOrg_init``: fed the residue, the soil and the ``IPSOIL`` chemistry of its call, the exit
  ``FOM``, ``FON``, ``FPOOL``, ``SSOMC``, ``SSOME``, ``CNRAT`` and the mulch; the soil's organic
  nitrogen ``TotOrgN`` formed from ``TOTN`` and the initial ``NO3``/``NH4`` equals ``SOILPROP %
  TotOrgN`` of the call;
* the SEASINIT call of ``SoilOrg`` (``SoilOrg_init`` and the pass through the integration block,
  ``SoilOrg.for:757-865``): the exit pools, ``SomLit``, ``LITC``, ``SomLitC`` (PN5 of the first day),
  the profile totals, ``SWEF`` and the mulch;
* every RATE call fed its entry values: the day's rates, ``MNR`` and ``IMM`` (PN5), the day's totals
  and the senescence accumulators;
* every INTEGR call fed its entry values: the pools, ``SomLit``, ``LITC``, ``SomLitC``, ``SSOMC`` of
  PN5, the profile totals and the mulch;
* on every call: no tillage (``TILLVALS % NTIL = 0``), no flood, the mulch empty (``MULCHMASS = 0``)
  except where an initial surface residue put it there (none on the acceptance set: refused), and
  ``MethaneDynamics`` without methane (its emission, storage and leaching 0; the CO2 it reports is a
  carbon output, not read by the organic matter).

All to REAL*4 (:data:`F32_REL`, one ulp of the variable's scale); the port runs eagerly in float32,
the reference's precision. Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from soil_om_harness import DUMPED, INTEGR, RATE, SEASINIT, call_dump, init_inputs, integr_inputs, rate_inputs

from agrijax.processes.soil_om.init import soilorg_init, soilorg_init_layers, totorgn
from agrijax.processes.soil_om.integrate import soilorg_integr
from agrijax.processes.soil_om.model import soilorg_rate

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

#: REAL*4 rounding of the reference: relative, and one ulp of the variable's scale
F32_REL = 2e-6
F32 = np.float32
#: the methane terms that stay 0 without a flood (MethaneDynamics; Soil/GHG/Methane.for)
CH4_ZERO = ("CH4EMISSION", "CH4STORED", "CH4LEACHING", "CUMCH4EMISSION", "CUMCH4LEACHING")


def _ok(got: Any, want: Any, scale: float, rel: float = F32_REL) -> np.ndarray:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return np.abs(g - w) <= rel * np.abs(w) + 2.0 * float(np.spacing(F32(max(scale, 1e-30))))


def _cmp(bad: list[str], tag: str, got: Any, want: Any, scale: float | None = None) -> int:
    g, w = np.asarray(got), np.asarray(want)
    sc = float(np.max(np.abs(w))) if scale is None and w.size else (scale or 0.0)
    ok = _ok(g, w, sc)
    if not ok.all():
        d = np.abs(np.asarray(g, np.float64) - np.asarray(w, np.float64))
        bad.append(f"{tag}: max diff {float(np.max(d)):.3e} (scale {sc:.3e})")
    return int(ok.size)


def _keys(data_dir: Path, routine: str = "SOILORG") -> list[str]:
    keys = [k for k in DUMPED if call_dump(data_dir, routine, k) is not None]
    if not keys:
        pytest.skip(f"no {routine} dumps under {data_dir}")
    return keys


def _guards(bad: list[str], key: str, s: Any, j: int) -> None:
    d = int(s.date[j])
    if int(s["in.TILLVALS%NTIL"][j]) != 0:
        bad.append(f"{key} {d}: tillage (TILLVALS % NTIL > 0) on the acceptance set")
    if float(s["in.FLOOD"][j]) != 0.0:
        bad.append(f"{key} {d}: flood on the acceptance set")
    for side in ("in", "out"):
        if float(s[f"{side}.MULCH%MULCHMASS"][j]) != 0.0:
            bad.append(f"{key} {d}: MULCHMASS {float(s[f'{side}.MULCH%MULCHMASS'][j])} at the {side}")
    for k in CH4_ZERO:
        name = f"out.CH4_DATA%{k}"
        if s.has(name) and float(s[name][j]) != 0.0:
            bad.append(f"{key} {d}: {k} = {float(s[name][j])}")


def test_soilorg_init_exit(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    with_residue = []
    for key in _keys(data_dir, "SOILORG_INIT"):
        o = call_dump(data_dir, "SOILORG_INIT", key)
        ni = call_dump(data_dir, "SOILNI_INIT", key)
        so = call_dump(data_dir, "SOILORG", key)
        assert o is not None and ni is not None and so is not None, key
        inp = init_inputs(o, ni, so)
        nl = int(o["in.SOILPROP%NLAYR"][0])
        p = inp.params.initial
        ini = soilorg_init_layers(inp.params, inp.forcing.dlayr, inp.forcing.ds)
        if float(o["out.ICRES"][0]) > 0.0 or float(o["out.ICRT"][0]) > 0.0:
            with_residue.append(key)
        org = totorgn(p.totn, inp.params.n_initial.no3_init, inp.params.n_initial.nh4_init, p.bd,
                      inp.forcing.dlayr, inp.forcing.dlayr > 0)  # fmt: skip
        n += _cmp(bad, f"{key} TotOrgN", np.asarray(org)[:nl], o["in.SOILPROP%TOTORGN"][0, :nl])
        for name, got, want in (
            ("FOM", ini.fom, o["out.FOM"][0]), ("FON", ini.fon, o["out.FON"][0]),
            ("FPOOL", ini.fpool, o["out.FPOOL"][0]), ("SSOMC", ini.ssomc, o["out.SSOMC"][0, 1:]),
            ("SSOME", ini.ssome, o["out.SSOME"][0, 1:, 0]), ("CNRAT", ini.cnrat, o["out.CNRAT"][0]),
            ("MULCHMASS", ini.mulchmass, o["out.MULCH%MULCHMASS"][0]),
            ("MULCHN", ini.mulchn, o["out.MULCH%MULCHN"][0]),
        ):  # fmt: skip
            g, w = np.asarray(got), np.asarray(want)
            if w.ndim:
                g, w = g[:nl], w[:nl]
            n += _cmp(bad, f"{key} SoilOrg_init {name}", g, w)
    print(f"SoilOrg_init: {n} values; with an initial residue: {with_residue}")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])
    assert "BRPI0202_t01" in with_residue or "BRPI0202_t01" not in _keys(data_dir, "SOILORG_INIT")


def test_soilorg_seasinit_exit(data_dir: Path) -> None:
    bad: list[str] = []
    n = 0
    for key in _keys(data_dir, "SOILORG_INIT"):
        o = call_dump(data_dir, "SOILORG_INIT", key)
        ni = call_dump(data_dir, "SOILNI_INIT", key)
        s = call_dump(data_dir, "SOILORG", key)
        assert o is not None and ni is not None and s is not None, key
        inp = init_inputs(o, ni, s)
        out = soilorg_init.fn(*inp)
        j = int(s.calls(SEASINIT)[0])
        nl = int(s["in.SOILPROP%NLAYR"][j])
        _guards(bad, key, s, j)
        w = lambda k, s=s, j=j: s[f"out.{k}"][j]  # noqa: E731
        for name, got, want in (
            ("FPOOL", out.fpool[:nl], w("FPOOL")[:nl]), ("FON", out.fon[:nl], w("FON")[:nl]),
            ("SSOMC", out.ssomc[:nl], w("SSOMC")[1 : nl + 1]), ("SSOME", out.ssome[:nl], w("SSOME")[1 : nl + 1, 0]),
            ("SOMLIT", out.somlit[:nl], w("SOMLIT")[:nl]),
            ("PN5 SSOMC", out.som_flux.ssomc[: nl + 1], w("SSOMC")[: nl + 1]),
            ("PN5 LITC", out.som_flux.litc[: nl + 1], w("LITC")[: nl + 1]),
            ("PN5 SOMLITC", out.som_flux.somlitc[: nl + 1], w("SOMLITC")[: nl + 1]),
            ("TLITC", out.tlitc, w("TLITC")), ("TSOMC", out.tsomc, w("TSOMC")),
            ("TLITE", out.tlite, w("TLITE")[0]), ("TSOME", out.tsome, w("TSOME")[0]),
            ("SWEF", out.swef, w("SWEF")), ("MULCHMASS", out.mulchmass, w("MULCH%MULCHMASS")),
            ("MULCHN", out.mulchn, w("MULCH%MULCHN")),
            ("CUMSENWT", out.cumsenwt, w("CUMSENWT")), ("CUMSENN", out.cumsenn, w("CUMSENN")),
        ):  # fmt: skip
            n += _cmp(bad, f"{key} SEASINIT {name}", got, want)
        for name in ("MNR", "IMM"):
            if np.any(np.asarray(w(name))[: nl + 1, 0] != 0.0):
                bad.append(f"{key} SEASINIT {name} not 0")
    print(f"SoilOrg SEASINIT: {n} values")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])


#: RATE exit values compared, port field -> (dumped name, slice of the dumped array)
def _rate_pairs(out: Any, w: Any, nl: int) -> list[tuple[str, Any, Any, float | None]]:
    pool = float(np.max(np.abs(np.asarray(w("FPOOL"))[:nl]))) if nl else 0.0
    fon = float(np.max(np.abs(np.asarray(w("FON"))[:nl]))) if nl else 0.0
    hum = float(np.max(np.abs(np.asarray(w("SSOMC"))[1 : nl + 1]))) if nl else 0.0
    hume = float(np.max(np.abs(np.asarray(w("SSOME"))[1 : nl + 1, 0]))) if nl else 0.0
    terms = float(
        np.sum(np.abs(np.asarray(w("DLTHUME"))[1 : nl + 1, 0])) + np.sum(np.abs(np.asarray(w("DLTFON"))[:nl]))
    )
    return [
        ("DLTFPOOL", out.dltfpool[:nl], w("DLTFPOOL")[:nl], None),
        ("DLTFON", out.dltfon[:nl], w("DLTFON")[:nl], None),
        ("DLTHUMC", out.dlthumc[:nl], w("DLTHUMC")[1 : nl + 1], None),
        ("DLTHUME", out.dlthume[:nl], w("DLTHUME")[1 : nl + 1, 0], None),
        ("DLTSRF", out.dltsrf, w("DLTSRF"), None),
        ("DLTSRFN", out.dltsrfn, w("DLTSRFN"), None),
        ("MNR", out.som_flux.mnr[: nl + 1], w("MNR")[: nl + 1, 0], None),
        ("IMM", out.som_flux.imm[: nl + 1], w("IMM")[: nl + 1, 0], None),
        # the day's totals sum the layers' DLTNI1/DLTNI2 (SoilOrg.for:640-694), each the difference of
        # terms of the scale of DLTHUME/DLTFON: their scale is the layers' terms summed
        ("TOMINFOM", out.tominfom, w("TOMINFOM"), terms),
        ("TOMINSOM", out.tominsom, w("TOMINSOM"), terms),
        ("TNIMBSOM", out.tnimbsom, w("TNIMBSOM"), terms),
        ("CUMSENWT", out.cumsenwt, w("CUMSENWT"), None),
        ("CUMSENN", out.cumsenn, w("CUMSENN"), None),
        # the scale of a rate that can cancel: its pool (a rate is a difference of terms of that size)
        ("DLTFPOOL/pool", out.dltfpool[:nl], w("DLTFPOOL")[:nl], pool * 1e-6),
        ("DLTFON/pool", out.dltfon[:nl], w("DLTFON")[:nl], fon * 1e-6),
        ("DLTHUMC/pool", out.dlthumc[:nl], w("DLTHUMC")[1 : nl + 1], hum * 1e-6),
        ("DLTHUME/pool", out.dlthume[:nl], w("DLTHUME")[1 : nl + 1, 0], hume * 1e-6),
    ]


def test_soilorg_rate_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n_calls = n_values = 0
    residue_days: dict[str, int] = {}
    worst: dict[str, float] = {}
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILORG", key)
        assert s is not None
        for j in s.calls(RATE):
            j = int(j)
            _guards(bad, key, s, j)
            nl = int(s["in.SOILPROP%NLAYR"][j])
            out = soilorg_rate.fn(*rate_inputs(s, j))
            n_calls += 1
            if float(np.sum(s["in.SENESCE%RESWT"][j])) > 0.0:
                residue_days[key] = residue_days.get(key, 0) + 1
            w = lambda k, s=s, j=j: s[f"out.{k}"][j]  # noqa: E731
            for name, got, want, scale in _rate_pairs(out, w, nl):
                if name.endswith("/pool"):
                    continue
                g, wt = np.asarray(got, np.float64), np.asarray(want, np.float64)
                d = float(np.max(np.abs(g - wt))) if g.size else 0.0
                worst[name] = max(worst.get(name, 0.0), d)
                n_values += _cmp(bad, f"{key} {int(s.date[j])} RATE {name}", got, want, scale)
    print(f"SoilOrg RATE: {n_calls} calls, {n_values} values; days with senesced matter: {residue_days}")
    print("largest absolute differences: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])
    assert residue_days, "no RATE call with senesced matter compared"


def test_soilorg_integr_dumps(data_dir: Path) -> None:
    bad: list[str] = []
    n_calls = n_values = 0
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILORG", key)
        assert s is not None
        for j in s.calls(INTEGR):
            j = int(j)
            _guards(bad, key, s, j)
            nl = int(s["in.SOILPROP%NLAYR"][j])
            out = soilorg_integr.fn(*integr_inputs(s, j))
            n_calls += 1
            w = lambda k, s=s, j=j: s[f"out.{k}"][j]  # noqa: E731
            for name, got, want in (
                ("FPOOL", out.fpool[:nl], w("FPOOL")[:nl]), ("FON", out.fon[:nl], w("FON")[:nl]),
                ("SSOMC", out.ssomc[:nl], w("SSOMC")[1 : nl + 1]),
                ("SSOME", out.ssome[:nl], w("SSOME")[1 : nl + 1, 0]),
                ("SOMLIT", out.somlit[:nl], w("SOMLIT")[:nl]),
                ("PN5 SSOMC", out.som_flux.ssomc[: nl + 1], w("SSOMC")[: nl + 1]),
                ("PN5 LITC", out.som_flux.litc[: nl + 1], w("LITC")[: nl + 1]),
                ("PN5 SOMLITC", out.som_flux.somlitc[: nl + 1], w("SOMLITC")[: nl + 1]),
                ("TLITC", out.tlitc, w("TLITC")), ("TSOMC", out.tsomc, w("TSOMC")),
                ("TLITE", out.tlite, w("TLITE")[0]), ("TSOME", out.tsome, w("TSOME")[0]),
                ("MULCHMASS", out.mulchmass, w("MULCH%MULCHMASS")), ("MULCHN", out.mulchn, w("MULCH%MULCHN")),
            ):  # fmt: skip
                n_values += _cmp(bad, f"{key} {int(s.date[j])} INTEGR {name}", got, want)
    print(f"SoilOrg INTEGR: {n_calls} calls, {n_values} values")
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:40])


def test_soilorg_carried_between_calls(data_dir: Path) -> None:
    """The ``SAVE``d pools a call reads are the exits of the call before (``SoilOrg.for:76``): the RATE
    entry of day d equals the INTEGR exit of day d-1, so the per-call comparison is a season chain."""
    bad: list[str] = []
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILORG", key)
        assert s is not None
        prev: int | None = None
        for j in range(s.date.size):
            dyn = int(s.dynamic[j])
            if dyn == RATE and prev is not None:
                for k in ("FPOOL", "FON", "SSOMC", "SSOME", "CUMSENWT", "CUMSENN", "SWEF"):
                    if not np.array_equal(s[f"in.{k}"][j], s[f"out.{k}"][prev]):
                        bad.append(f"{key} {int(s.date[j])} {k}")
            if dyn in (SEASINIT, INTEGR):
                prev = j
    assert not bad, "\n".join(bad[:40])


def test_soilorg_rate_reads_yesterdays_mineral_n(data_dir: Path) -> None:
    """The immobilisation limit reads ``NO3``/``NH4`` and ``KG2PPM`` as the call receives them (``SNO3
    = NO3 / KG2PPM``, ``SoilOrg.for:540-543``); ``SoilOrg`` RATE runs before ``SoilNi`` RATE (S/SOIL.for:
    155, 164), so they are yesterday's ``SoilNi`` INTEGR exit: equal to the ``SoilNi`` INTEGR exit of the
    day before on every RATE call after the first."""
    bad: list[str] = []
    n = 0
    for key in _keys(data_dir):
        s = call_dump(data_dir, "SOILORG", key)
        ni = call_dump(data_dir, "SOILNI", key)
        assert s is not None and ni is not None
        last: int | None = None
        for j in range(s.date.size):
            if int(s.dynamic[j]) != RATE:
                continue
            d = int(s.date[j])
            if last is not None:
                ji = ni.at(last, INTEGR)
                if ji is not None:
                    for k in ("NO3", "NH4"):
                        if not np.array_equal(np.asarray(s[f"in.{k}"][j]), np.asarray(ni[f"out.{k}"][ji])):
                            bad.append(f"{key} {d} {k}")
                    n += 1
            last = d
    print(f"yesterday's mineral N checked on {n} RATE calls")
    assert n > 0
    assert not bad, "\n".join(bad[:40])


def test_gradients_finite_on_a_dumped_call(data_dir: Path) -> None:
    import jax

    key = _keys(data_dir)[0]
    s = call_dump(data_dir, "SOILORG", key)
    assert s is not None
    j = int(s.calls(RATE)[len(s.calls(RATE)) // 2])
    st, par, fo = rate_inputs(s, j)

    def f(dmod: Any) -> Any:
        p = par.replace(initial=par.initial.replace(dmod=dmod))
        return jnp.sum(soilorg_rate.fn(st, p, fo).som_flux.mnr)

    g = jax.grad(f)(jnp.asarray(par.initial.dmod, jnp.float32))
    assert np.isfinite(np.asarray(g)).all()

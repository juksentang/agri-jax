"""The oxidation layer (``OXLAYER``, ``EQUIL2``, ``AMTHERM``; ``agrijax.processes.solutes.oxlayer``,
``.equil2``) against DSSAT-CSM v4.8.6.0, call by call, on the call dumps of the instrumented engine
(``<data-dir>/n/dumps/tables/ceres_n486/cases/{OXLAYER,EQUIL2}/<EXP>_t<NN>.npz``).

* every ``OXLAYER`` call of the dumped treatments at its own phase: SEASINIT (with ``FLOOD_CHEM``'s
  SEASINIT before it: ``BD1 = BD(1)``, ``OXLAYR % ALGACT``), RATE (fed the entry arguments and the
  entry ``SAVE`` frame after the copy-in of ``OXLAYER.for:83-113``) and INTEGR (fed the entry
  ``OXLAYR`` only): all 92 saved locals, the ``OXLAYR`` record, ``DLTUREA(1)``, ``DLTSNO3(1)``,
  ``DLTSNH4(1)``, ``TOTAML`` and ``ALI`` at exit to REAL*4 (float32, compiled once; :data:`OX_REL` and
  one ulp of the variable's scale, of its own magnitude for the indices and pH of :data:`INDICES`,
  :data:`OX_ULPS` ulp for the pools; the cancellation of Henry's
  constant, :data:`HK_REL`, for the ammonia chain and the share of the day's loss), the copies of the arguments among the saved locals equal to their
  arguments; at entry ``BD1`` = ``SP_BD(1)`` of the first day of ``soil_drivers``, ``OXLAYR %
  OXMIN3/4`` = 0, and the SEASINIT ``OC(1)`` = ``SoilNInitial.oc[0]`` of
  :func:`~agrijax.sites.soil_n_inputs.soil_n_inputs` (needs ``AGRI_JAX_DSSAT``);
* every ``EQUIL2`` call of BRPI0202 t01 and UFGA8201 t01/t04/t06, replayed in a permuted order from
  its entry arguments alone, gives the dumped exit amounts, ``IBP`` and the saved locals it writes
  (no carry without flood water, although the dumped entry frames hold the previous call's values);
* the phase of the RATE inputs: fed today's post-``WATBAL`` ``SW(1)`` (the next day's
  ``soil_drivers`` RATE-entry row) instead of the start-of-day one, the RATE call leaves REAL*4 on
  the named ``UNINCO`` days (:data:`SW_PHASE_DAYS`); ``ST`` enters only through ``STI`` in
  ``ELAG = AMIN1(OXNI,FPI,ALI,STI,SWI)`` with ``ALGACT`` clamped (``OXLAYER.for:191-213``): the days
  on which ``STI`` binds with ``ALGACT`` unclamped are measured and named (:data:`STI_DAYS`), and
  fed today's ``ST`` the call leaves REAL*4 there; the entry ``ST(1)`` of every RATE call is the
  RATE-entry row of the day (yesterday's ``STEMP``), not the next day's row;
* ``NSWITCH`` is 1 on every call (the switch 8 is not ported), ``FLOOD`` 0.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from solutes_season_harness import DUMPED, INTEGR, RATE, SEASINIT, TABLES, CallDump, call_dump

from agrijax.processes.solutes.equil2 import equil2
from agrijax.processes.solutes.oxlayer import (
    OXLAYER_RATE_LOCALS,
    OxCarry,
    oxlayer_integr,
    oxlayer_rate,
    oxlayer_seasinit,
)

pytestmark = pytest.mark.allow_skip(reason="needs the DSSAT nitrogen dumps (cluster)")

F32 = np.float32
#: REAL*4 of the hour loop: relative, plus :data:`OX_ULPS` ulp of the variable's scale (the pools
#: of the top and the oxidised layer: twelve hours of additions and exchanges)
OX_REL = 2e-6
OX_ULPS = 8
#: Henry's constant ``ALOGHK = 158.559 - 8621.06/TK - 25.6767*ALOG(TK) + 0.035388*TK``
#: (``OXLAYER.for:345``) cancels terms of up to 160 to about -6: one ulp of the terms (1.5e-5) is an
#: absolute error of ``ALOGHK`` and a relative one of ``HK``, so a one-ulp difference of ``ALOG``
#: (XLA's against the reference's libm) moves ``HK``, ``OXH3P`` and the ammonia loss by up to
#: :data:`HK_REL` relative and the pools by that share of the day's loss
HK_REL = 4 * float(np.spacing(np.float32(158.559)))
#: the ammonia chain (relative ``HK_REL``) and the quantities that carry the day's loss (``HK_REL``
#: of the day's ``AMLOSS``)
AMMONIA = frozenset({"HK", "OXH3P", "OXH3M", "AMLOS1", "GLOS1"})
CARRY_LOSS = ("TMP", "DLT", "OXLAYR%DLT", "OXH", "OXN", "HOXRNT", "OXRNTRF", "AMLOSS", "TOTAML", "OXLAYR%OX")
#: the dimensionless indices, factors, pH and water contents among the saved locals: REAL*4 of their
#: own magnitude (:data:`OX_REL` and one ulp of the value), not of the pools' scale
INDICES = frozenset({
    "HTMFAC", "OXNI", "TEMPFU", "PHSHIFT", "OXPH1", "OXPH", "PHOXUHY", "TFACTOR", "PHFACT", "OXALI", "STI",
    "SWI", "ELAG", "ALGACT", "UALGCT", "AK", "XL", "XL2", "MF", "SWF", "WFP", "WF2",
})  # fmt: skip
#: the treatments with an oxidation layer (a surface application, UNINCO)
UNINCO_KEYS = ("BRPI0202_t01", "UFGA8201_t01", "UFGA8201_t04", "UFGA8201_t06")
#: the saved locals of OXLAYER that copy an argument at every call (OXLAYER.for:76-113): name ->
#: the argument (``None``: the OXLAYR record field of the same name)
COPIES: dict[str, str | None] = {
    "DYNAMIC": "CONTROL%DYNAMIC", "RNMODE": "CONTROL%RNMODE", "RUN": "CONTROL%RUN", "YRDOY": "CONTROL%YRDOY",
    "YRDRY": "FLOODWAT%YRDRY", "DLAYR": "SOILPROP%DLAYR", "DUL": "SOILPROP%DUL", "KG2PPM": "SOILPROP%KG2PPM",
    "LL": "SOILPROP%LL", "OC": "SOILPROP%OC", "PH": "SOILPROP%PH", "MSALB": "SOILPROP%MSALB",
    "SAT": "SOILPROP%SAT", "ADDOXH4": "FERTDATA%ADDOXH4", "ADDOXN3": "FERTDATA%ADDOXN3",
    "ADDOXU": "FERTDATA%ADDOXU", "FERTYPE": "FERTDATA%FERTYPE", "UNINCO": "FERTDATA%UNINCO",
    "OXLT": None, "OXH4": None, "OXN3": None, "OXU": None, "OXMIN3": None, "OXMIN4": None,
}  # fmt: skip
#: the saved locals that copy the top layer of an argument (OXLAYER.for:84, 94)
COPIES_TOP = {"SURCEC": "SOILPROP%CEC", "SW1": "SW"}
#: the OXLAYR fields and their OxCarry fields
OXLAYR = {
    "OXU": "oxu", "OXH4": "oxh4", "OXN3": "oxn3", "DLTOXU": "dltoxu", "DLTOXH4": "dltoxh4",
    "DLTOXN3": "dltoxn3", "OXLT": "oxlt", "OXMIN3": "oxmin3", "OXMIN4": "oxmin4", "IBP": "ibp",
    "DAILYCALC": "daily_calc", "ALGACT": "oxlayr_algact",
}  # fmt: skip
#: the UNINCO days on which the RATE call fed today's post-WATBAL SW(1) leaves REAL*4 (named; measured
#: on the dumps: most UNINCO days of the four treatments)
SW_PHASE_DAYS: dict[str, tuple[int, ...]] = {
    "BRPI0202_t01": (2002072, 2002095, 2002140), "UFGA8201_t01": (1982097, 1982120, 1982150),
    "UFGA8201_t04": (1982074, 1982100, 1982150), "UFGA8201_t06": (1982074, 1982100),
}  # fmt: skip
#: the UNINCO days on which STI binds ELAG with ALGACT unclamped (measured on the dumps: BRPI0202 t01
#: 2002145-2002158 and 2002178-2002184, UFGA8201 t01 1982098-1982106, t04 and t06 1982088-1982093 and
#: 1982099-1982106), named; fed today's ST(1) the call leaves REAL*4 there
STI_DAYS: dict[str, tuple[int, ...]] = {
    "BRPI0202_t01": (2002145, 2002146, 2002178), "UFGA8201_t01": (1982098, 1982102),
    "UFGA8201_t04": (1982088, 1982099, 1982104), "UFGA8201_t06": (1982088, 1982099, 1982104),
}  # fmt: skip


def _ok(got: Any, want: Any, scale: float, rel: float = OX_REL, extra: float = 0.0, ulps: int = 1) -> bool:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    tol = rel * np.abs(w) + ulps * float(np.spacing(F32(max(scale, 1e-30)))) + extra
    return bool(np.all(np.abs(g - w) <= tol))


def _keys(data_dir: Path, routine: str = "OXLAYER", keys: tuple[str, ...] = DUMPED) -> list[str]:
    found = [k for k in keys if call_dump(data_dir, routine, k) is not None]
    if not found:
        pytest.skip(f"no {routine} dumps under {data_dir}")
    return found


def _f(x: Any) -> Any:
    return jnp.asarray(np.asarray(x, F32))


def _carry(o: CallDump, j: int) -> OxCarry:
    """The carried state at the entry of call ``j``: the OXLAYR record, the saved ALGACT, OXNI, OXPH,
    the arguments TOTAML and BD1."""
    r = {v: o[f"in.OXLAYR%{k}"][j] for k, v in OXLAYR.items()}
    r.update(algact=o["in.ALGACT"][j], oxni=o["in.OXNI"][j], oxph=o["in.OXPH"][j], totaml=o["in.TOTAML"][j],
             bd1=o["in.BD1"][j])  # fmt: skip
    return OxCarry(
        *(
            jnp.asarray(int(r[n]), jnp.int32)
            if n == "ibp"
            else jnp.asarray(bool(r[n]))
            if n == "daily_calc"
            else _f(r[n])
            for n in OxCarry._fields
        )
    )


def _day(o: CallDump, j: int, *, sw1: Any = None, st1: Any = None) -> dict[str, Any]:
    """The arguments of the RATE call ``j`` (``sw1``/``st1``: replace the entry ``SW(1)``/``ST(1)``)."""
    i = lambda k: o[f"in.{k}"][j]  # noqa: E731
    sp = lambda k: o[f"in.SOILPROP%{k}"][j][0]  # noqa: E731
    return dict(
        uninco=jnp.asarray(bool(i("FERTDATA%UNINCO"))), yrdoy=jnp.asarray(int(i("CONTROL%YRDOY")), jnp.int32),
        lfd10=jnp.asarray(int(i("LFD10")), jnp.int32), urea1=_f(i("UREA")[0]), sno31=_f(i("SNO3")[0]),
        snh41=_f(i("SNH4")[0]), dlturea1=_f(i("DLTUREA")[0]), dltsno31=_f(i("DLTSNO3")[0]),
        dltsnh41=_f(i("DLTSNH4")[0]), add_oxu=_f(i("FERTDATA%ADDOXU")), add_oxh4=_f(i("FERTDATA%ADDOXH4")),
        add_oxn3=_f(i("FERTDATA%ADDOXN3")), fertype=jnp.asarray(int(i("FERTDATA%FERTYPE")), jnp.int32),
        sw1=_f(i("SW")[0] if sw1 is None else sw1), sat1=_f(sp("SAT")), dul1=_f(sp("DUL")), ll1=_f(sp("LL")),
        dlayr1=_f(sp("DLAYR")), ph1=_f(sp("PH")), oc1=_f(sp("OC")), surcec=_f(sp("CEC")),
        st1=_f(i("ST")[0] if st1 is None else st1), es=_f(i("ES")), srad=_f(i("SRAD")), tmax=_f(i("TMAX")),
        tmin=_f(i("TMIN")), xhlai=_f(i("XHLAI")), msalb=_f(i("SOILPROP%MSALB")),
    )  # fmt: skip


def _frame(o: CallDump, j: int) -> dict[str, Any]:
    """The saved locals at the entry of call ``j`` after the copy-in of OXLAYER.for:83-113."""
    fr = {n: o[f"in.{n}"][j] for n in OXLAYER_RATE_LOCALS if o.has(f"in.{n}")}
    for k in ("DAILYCALC", "DLTOXU", "DLTOXH4", "DLTOXN3", "IBP"):
        fr[k] = o[f"in.OXLAYR%{k}"][j]
    return {
        k: jnp.asarray(np.asarray(v).astype(np.int32 if np.asarray(v).dtype.kind in "iub" else F32))
        for k, v in fr.items()
    }


@functools.cache
def _rate_fn():
    import jax

    return jax.jit(lambda carry, frame, day: oxlayer_rate(carry, frame=frame, **day))


def _rate(o: CallDump, j: int, **kw: Any):
    """The RATE call ``j`` (compiled once: one program for every call of the dumps)."""
    return _rate_fn()(_carry(o, j), _frame(o, j), _day(o, j, **kw))


def _rate_out(out: Any) -> dict[str, Any]:
    """The port's RATE results under their dumped names."""
    c = out.carry
    res = {f"OXLAYR%{k}": getattr(c, v) for k, v in OXLAYR.items()}
    res.update(DLTUREA1=out.dlturea1, DLTSNO31=out.dltsno31, DLTSNH41=out.dltsnh41, TOTAML=c.totaml)
    res.update({n: out.locals[n] for n in OXLAYER_RATE_LOCALS})
    return res


def _want(o: CallDump, j: int, name: str) -> Any:
    if name in ("DLTUREA1", "DLTSNO31", "DLTSNH41"):
        return np.asarray(o[f"out.{name[:-1]}"][j])[0]
    return np.asarray(o[f"out.{name}"][j])


def _scale(o: CallDump, j: int) -> float:
    return max(float(np.abs(np.asarray(o[f"in.{k}"][j])[0])) for k in ("UREA", "SNO3", "SNH4")) + float(
        np.abs(o["in.OXLAYR%OXU"][j]) + np.abs(o["in.OXLAYR%OXH4"][j]) + np.abs(o["in.OXLAYR%OXN3"][j])
    )


def _mismatches(o: CallDump, j: int, res: dict[str, Any]) -> list[str]:
    bad = []
    scale = _scale(o, j)
    loss = HK_REL * abs(float(o["out.AMLOSS"][j]))
    for name, g in res.items():
        w = _want(o, j, name)
        mag = float(np.max(np.abs(np.asarray(w, np.float64))))
        s = 0.0 if name in ("K", "I") else mag if name in INDICES else max(scale, mag)
        if np.asarray(w).dtype.kind in "iub":
            if not np.array_equal(np.asarray(g).astype(np.int64), np.asarray(w).astype(np.int64)):
                bad.append(f"{name}: {np.asarray(g)} vs {w}")
            continue
        if name == "ALOGHK":
            ok = _ok(g, w, 0.0, extra=HK_REL)
        elif name in AMMONIA:
            ok = _ok(g, w, abs(float(w)), rel=HK_REL)
        elif name.startswith(CARRY_LOSS) or name in ("DLTUREA1", "DLTSNO31", "DLTSNH41"):
            ok = _ok(g, w, s, extra=loss, ulps=OX_ULPS)
        else:
            ok = _ok(g, w, s)
        if not ok:
            bad.append(f"{name}: {float(np.asarray(g)):.9g} vs {float(w):.9g}")
    return bad


def test_saved_locals_partition(data_dir: Path) -> None:
    """The 92 saved locals are the computed ones, the copies of arguments and FPI."""
    import json

    key = _keys(data_dir)[0]
    o = call_dump(data_dir, "OXLAYER", key)
    assert o is not None
    fields = json.loads(str(o["meta.fields"]))
    saved = {k for k, v in fields.items() if v["kind"] == "save_all"}
    assert len(saved) == 92, len(saved)
    computed = set(OXLAYER_RATE_LOCALS) - {"TOTAML"}  # TOTAML is an argument of OXLAYER
    parts = computed | set(COPIES) | set(COPIES_TOP) | {"FPI"}
    assert saved == parts, sorted(saved ^ parts)


def test_oxlayer_calls(data_dir: Path) -> None:
    bad: list[str] = []
    n = {SEASINIT: 0, RATE: 0, INTEGR: 0}
    n_uninco = 0
    for key in _keys(data_dir):
        o = call_dump(data_dir, "OXLAYER", key)
        sd = np.load(data_dir / TABLES / f"{key}_soil_drivers.npz")
        bd_day1 = F32(np.asarray(sd["v.SP_BD"])[0, 0])
        assert o is not None
        assert np.all(np.asarray(o["in.NSWITCH"]) == 1), f"{key}: NSWITCH != 1"
        assert np.all(np.asarray(o["in.FLOODWAT%FLOOD"]) == 0.0), f"{key}: flood water"
        for j in range(o.date.size):
            d = int(o.date[j])
            dyn = int(o.dynamic[j])
            tag = f"{key} {d} {dyn}"
            if not (o["in.OXLAYR%OXMIN3"][j] == 0.0 and o["in.OXLAYR%OXMIN4"][j] == 0.0):
                bad.append(f"{tag}: entry OXMIN3/4 not 0")
            # the copies of the arguments
            for name, arg in COPIES.items():
                want = o[f"out.OXLAYR%{name}"][j] if arg is None else o[f"in.{arg}"][j]
                if not np.array_equal(np.asarray(o[f"out.{name}"][j]), np.asarray(want)):
                    bad.append(f"{tag}: copy {name}")
            for name, arg in COPIES_TOP.items():
                if F32(o[f"out.{name}"][j]) != F32(np.asarray(o[f"in.{arg}"][j])[0]):
                    bad.append(f"{tag}: copy {name}")
            if o["out.FPI"][j] != F32(0.5) and dyn != SEASINIT:
                bad.append(f"{tag}: FPI {o['out.FPI'][j]}")
            if dyn == SEASINIT:
                n[SEASINIT] += 1
                sp = lambda k: o[f"in.SOILPROP%{k}"][j][0]  # noqa: B023, E731
                if F32(o["in.BD1"][j]) != F32(sp("BD")) or F32(o["in.BD1"][j]) != bd_day1:
                    bad.append(
                        f"{tag}: SEASINIT BD1 {o['in.BD1'][j]} vs BD(1) {sp('BD')}, SP_BD day 1 {bd_day1}"
                    )
                got = oxlayer_seasinit(
                    bd1=_f(o["in.BD1"][j]), oc1=_f(sp("OC")), ph1=_f(sp("PH")), urea1=_f(o["in.UREA"][j][0]),
                    sno31=_f(o["in.SNO3"][j][0]), snh41=_f(o["in.SNH4"][j][0]), kg2ppm1=_f(sp("KG2PPM")),
                )  # fmt: skip
                res = {f"OXLAYR%{k}": getattr(got, v) for k, v in OXLAYR.items()}
                res.update(OXLT=got.oxlt, OXNI=got.oxni, TOTAML=got.totaml, DAILYCALC=got.daily_calc,
                           OXPH=got.oxph, ALGACT=got.algact)  # fmt: skip
                bad += [f"{tag}: {m}" for m in _mismatches(o, j, res)]
            elif dyn == RATE:
                n[RATE] += 1
                n_uninco += bool(o["in.FERTDATA%UNINCO"][j])
                if F32(o["in.BD1"][j]) != bd_day1:
                    bad.append(f"{tag}: entry BD1 {o['in.BD1'][j]} vs SP_BD(1) of day 1 {bd_day1}")
                out = _rate(o, j)
                res = _rate_out(out)
                if bool(o["in.FERTDATA%UNINCO"][j]):
                    res["ALI"] = out.ali
                bad += [f"{tag}: {m}" for m in _mismatches(o, j, res)]
            elif dyn == INTEGR:
                n[INTEGR] += 1
                c = oxlayer_integr(_carry(o, j))
                res = {f"OXLAYR%{k}": getattr(c, v) for k, v in OXLAYR.items()}
                res.update(OXU=c.oxu, OXH4=c.oxh4, OXN3=c.oxn3, DLTOXU=c.dltoxu, DLTOXH4=c.dltoxh4,
                           DLTOXN3=c.dltoxn3, TOTAML=c.totaml)  # fmt: skip
                bad += [f"{tag}: {m}" for m in _mismatches(o, j, res)]
    print(f"OXLAYER calls: {n}, UNINCO RATE calls {n_uninco}")
    assert n[RATE] and n[INTEGR] and n[SEASINIT] and n_uninco > 100, (n, n_uninco)
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:60])


@functools.cache
def _equil2_fn(isi: int):
    import jax

    return jax.jit(lambda **kw: equil2(isi=isi, **kw))


def test_equil2_calls_permuted(data_dir: Path) -> None:
    bad: list[str] = []
    n = n_frame = 0
    rng = np.random.default_rng(0)
    for key in _keys(data_dir, "EQUIL2", UNINCO_KEYS):
        e = call_dump(data_dir, "EQUIL2", key)
        assert e is not None
        assert np.all(np.asarray(e["in.FLOOD"]) == 0.0)
        for j in rng.permutation(e.date.size):
            j = int(j)
            i = lambda k: e[f"in.{k}"][j]  # noqa: B023, E731
            out = _equil2_fn(int(i("ISI")))(
                bd1=_f(i("BD1")), surcec=_f(i("SURCEC")), dlayr1=_f(i("DLAYR")[0]), ihday=_f(i("IHDAY")),
                oxlt=_f(i("OXLT")), oxmin3=_f(i("OXMIN3")), oxmin4=_f(i("OXMIN4")), sw1=_f(i("SW1")),
                ibp=jnp.asarray(int(i("IBP")), jnp.int32), oxspec=_f(i("OXSPEC")), sspec=_f(i("SSPEC")),
            )  # fmt: skip
            n += 1
            n_frame += bool(np.any([e[f"in.{k}"][j] != 0.0 for k in ("DIFFN", "SOILC", "OXC")]))
            scale = float(abs(i("SSPEC")) + abs(i("OXSPEC")))
            for name, g in (("OXSPEC", out.oxspec), ("SSPEC", out.sspec), *out.locals.items()):
                w = e[f"out.{name}"][j]
                if not _ok(g, w, max(scale, float(abs(w)))):
                    bad.append(f"{key} call {j} ISI={int(i('ISI'))} {name}: {float(g):.9g} vs {float(w):.9g}")
            if int(out.ibp) != int(e["out.IBP"][j]):
                bad.append(f"{key} call {j}: IBP")
    print(f"EQUIL2: {n} calls replayed in a permuted order; {n_frame} with a non-zero entry frame")
    assert n and n_frame > n // 2, (n, n_frame)
    assert not bad, f"{len(bad)} mismatches:\n" + "\n".join(bad[:60])


def _rows(data_dir: Path, key: str) -> dict[str, np.ndarray]:
    z = np.load(data_dir / TABLES / f"{key}_soil_drivers.npz")
    return {"date": np.asarray(z["date"]), "SW": np.asarray(z["v.SW"], F32), "ST": np.asarray(z["v.ST"], F32)}


def _leaves(o: CallDump, j: int, out: Any) -> bool:
    """True when the RATE result differs from the dumped exit beyond REAL*4."""
    res = _rate_out(out)
    keep = ("DLTUREA1", "DLTSNO31", "DLTSNH41", "OXLAYR%DLTOXU", "OXLAYR%DLTOXH4", "OXLAYR%DLTOXN3", "TOTAML",
            "ALGACT", "OXPH", "OXNI")  # fmt: skip
    return bool(_mismatches(o, j, {k: res[k] for k in keep}))


def test_phase_of_the_rate_inputs(data_dir: Path) -> None:
    sw_fail: dict[str, list[int]] = {}
    st_fail: dict[str, list[int]] = {}
    sti: dict[str, list[int]] = {}
    bad: list[str] = []
    for key in _keys(data_dir, "OXLAYER", UNINCO_KEYS):
        o = call_dump(data_dir, "OXLAYER", key)
        assert o is not None
        t = _rows(data_dir, key)
        row = {int(d): i for i, d in enumerate(t["date"])}
        for j in o.calls(RATE):
            j = int(j)
            d = int(o.date[j])
            i = row[d]
            if F32(o["in.ST"][j][0]) != t["ST"][i, 0]:
                bad.append(f"{key} {d}: entry ST(1) is not the RATE-entry row of the day")
            if not bool(o["in.FERTDATA%UNINCO"][j]) or i + 1 >= t["date"].size:
                continue
            algact = float(o["out.ALGACT"][j])
            if (
                float(o["out.ELAG"][j]) == float(o["out.STI"][j])
                and 0.05 < algact < 1.0
                and not (float(o["in.XHLAI"][j]) > 1.5 and algact == float(o["out.ALI"][j]))
            ):
                sti.setdefault(key, []).append(d)
            if t["SW"][i + 1, 0] != F32(o["in.SW"][j][0]) and _leaves(
                o, j, _rate(o, j, sw1=t["SW"][i + 1, 0])
            ):
                sw_fail.setdefault(key, []).append(d)
            if t["ST"][i + 1, 0] != F32(o["in.ST"][j][0]) and _leaves(
                o, j, _rate(o, j, st1=t["ST"][i + 1, 0])
            ):
                st_fail.setdefault(key, []).append(d)
    print(f"SW(1) of the next row leaves REAL*4 on: {sw_fail}")
    print(f"STI binds (ALGACT unclamped) on: {sti}")
    print(f"ST(1) of the next row leaves REAL*4 on: {st_fail}")
    assert not bad, "\n".join(bad[:20])
    assert SW_PHASE_DAYS and STI_DAYS, "the phase days are not named (measure them: the printout above)"
    for key, days in SW_PHASE_DAYS.items():
        assert set(days) <= set(sw_fail.get(key, ())), (key, sorted(set(days) - set(sw_fail.get(key, ()))))
    for key, days in STI_DAYS.items():
        assert set(days) <= set(sti.get(key, ())), (
            key,
            "STI does not bind",
            sorted(set(days) - set(sti.get(key, ()))),
        )
        assert set(days) <= set(st_fail.get(key, ())), (
            key,
            "ST",
            sorted(set(days) - set(st_fail.get(key, ()))),
        )


@pytest.fixture(scope="module")
def eng() -> Path:
    e = os.environ.get("AGRI_JAX_DSSAT")
    if not e or not (Path(e) / "example_data" / "Maize").is_dir():
        pytest.skip("AGRI_JAX_DSSAT (the DSSAT-CSM v4.8.6.0 mirror) not set")
    return Path(e)


def test_seasinit_oc_is_the_record(data_dir: Path, eng: Path) -> None:
    """The entry ``OC(1)`` of the SEASINIT call equals ``SoilNInitial.oc[0]`` of the producer."""
    from agrijax.io.dssat import read_filex
    from agrijax.io.dssat.native_management import switches, treatment_levels
    from agrijax.io.dssat.native_soil import find_soil_profile, native_soil
    from agrijax.sites.soil_n_inputs import soil_n_inputs

    fert = next(
        p
        for p in (
            eng / "source" / "Data" / "StandardData" / "FERCH048.SDA",
            eng / "bin" / "StandardData" / "FERCH048.SDA",
        )
        if p.is_file()
    )
    n = 0
    for key in _keys(data_dir):
        o = call_dump(data_dir, "OXLAYER", key)
        assert o is not None
        exp, t = key.split("_t")
        fx = data_dir / "n" / "exp" / "n_on" / exp / f"{exp}.MZX"
        if not fx.is_file():
            pytest.skip(f"no {fx}")
        x = read_filex(fx)
        fl = x["FIELDS"][int(treatment_levels(x, int(t))["FL"])]
        prof = find_soil_profile(
            str(fl["ID_SOIL"]).strip(), [eng / "example_data" / "Maize", eng / "example_data" / "Soil"]
        )
        soil = native_soil(prof, switches(x, int(t)).mesol)
        days = [int(d) for d in np.load(data_dir / TABLES / f"{key}_soil_drivers.npz")["date"]]
        ini, _ = soil_n_inputs(fx, int(t), prof, soil, days=days, fertilizer_file=fert, dtype=np.float32)
        assert ini.oc is not None
        (j0,) = o.calls(SEASINIT)[:1]
        assert F32(o["in.SOILPROP%OC"][int(j0)][0]) == F32(np.asarray(ini.oc)[0]), key
        n += 1
    assert n

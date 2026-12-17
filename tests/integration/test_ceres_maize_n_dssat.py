"""The CERES-Maize plant nitrogen kernels against per-call dumps of the instrumented DSSAT-CSM
v4.8.6.0 (matched build) on the nitrogen dump set.

Every call of every day of the eleven treatments of the dump set (UFGA8201 t01/t04/t06, IBWA8301 t01/t03,
IUAF9901 t01, SIAZ9501 t03, SIAZ9601 t02/t07, BRPI0202 t01, FLSC8101 t02), from the dump cases
``$AGRI_JAX_DATA/n/dumps/routines/<EXP>_t<NN>/<ROUTINE>/*.npz`` (:mod:`agrijax.port.dumps` format:
``in.<NAME>``, ``out.<NAME>``, ``meta.*``):

* ``MZ_NFACTO``: ``NFAC``, ``AGEFAC``, ``NDEF3``, ``NSTRES`` from the entry ``TANC``, ``TCNP``, ``TMNC``;
* ``MZ_NUPTAK``: every exit variable (``UNO3``, ``UNH4``, ``STOVN``, ``ROOTN``, ``TANC``, ``RANC``,
  ``TRNU``, ``SENESCE%ResE`` -> P18 ``root_n``, ``SENESCE%ResWt`` -> ``root_dm``) from the entry
  values, which carry yesterday's ``RLV`` and the pre-growth ``RTWT``/``STOVWT``; the emergence day
  and every root-growth day (``GRORT > 0``) are named and must pass; the phase tests require that
  **today's** ``RLV`` (the same day's ``MZ_ROOTGR`` exit) fails on a named set of at least 20 days
  per treatment (emergence to silking, ``RLV`` change above 1 % in a layer with uptake above
  0.01 kg N/ha) and that the post-growth ``RTWT``/``STOVWT`` fail on the root-growth days;
* the uptake's demand arguments as the model forms them (:func:`test_mz_nuptak_demand_arguments`):
  ``PDWI``, ``PGRORT`` from :func:`growth_demand` of the ``n_conc`` ``PCARB``
  (:func:`potential_assimilation` from the pre-growth ``LAI``) and today's ``GRORT``/``CARBO``, and
  ``PTF`` from :func:`tops_fraction_of` of yesterday's weights, against the ``MZ_NUPTAK`` entry on
  every call; the post-growth ``LAI`` and today's weights must fail on named day sets;
* ``MZ_GROSUB`` (``extra=`` STOVN ROOTN GRAINN TANC RANC VANC VMNC TCNP TMNC NPOOL NSINK GROGRN ICSDUR,
  at entry and exit): ``TCNP``, ``TMNC`` from ``XSTAGE``, ``NPOOL`` from :func:`n_pool` on every
  stage-5 day with ``NSINK != 0``, and the grain-number cap day (the pass that resets ``ICSDUR`` to 1
  in stage 5, ``YRDOY = STGDOY(4)``) has ``GROGRN != 0`` and ``NSINK != 0``, so DSSAT forms
  ``NPOOL`` from that morning's tissue nitrogen there; and every INTEGR call of the nitrogen module
  from the call's entry
  (:func:`test_mz_grosub_n_blocks_every_call`): PN4 of ``n_conc`` (stage-4 reset, emergence
  nitrogen, ``TCNP``/``TMNC``) against the ``MZ_NFACTO`` entry ``TANC``/``TCNP``/``TMNC``, the P10
  producer (``ceres_maize_nfacto``, its call gate and kept records) against the ``MZ_NFACTO`` exit
  ``NFAC``/``NDEF3`` and the ``MZ_GROSUB`` exit ``NSTRES``/``AGEFAC``/``NPOOL``, the grain block of
  ``n_tissue`` against the ``MZ_NUPTAK`` entry ``STOVN``/``ROOTN``/``TANC``/``RANC`` and the exit
  ``GRAINN``/``VANC``/``NSINK``, the uptake and the ``STOVN`` floor of ``n_floor`` against the
  exit; the emergence day, ``STGDOY(4)`` and every grain-nitrogen day are named;
* the same chain carrying its **own** state from the seasonal initialisation through the season
  (:func:`test_n_module_chained_season`, tolerance :data:`CHAIN_REL`);
* ``MZ_ROOTGR``: ``RNFAC`` of the deepest rooted layer, and ``RTDEP``/``RLV`` of the
  ``port_soil_n`` root growth (:func:`roots_soil_n_kernel`) from every INTEGR entry, with the day's
  ``LL`` and the extractable water ``ESW`` of the seasonal initialisation (the SEASINIT call's
  ``DUL - LL``, MZ_ROOTS.for:85, which must equal the dumped ``ESW``; ``SOILDYN`` changes ``DUL`` and
  ``LL`` during the season on IUAF9901, SIAZ9501, SIAZ9601 and FLSC8101), the emergence day and
  every root-growth day named; ``MZ_KUPTAK``: ``KSTRES = 1``.

Dumped values these tests read beyond the ``extra=`` lists: the ``MZ_GROSUB`` arguments ``YRDOY``,
``STGDOY``, ``ISTAGE``, ``MDATE``, ``PLTPOP``, ``XSTAGE``, ``TMAX``, ``TMIN``, ``STOVWT``, ``RTWT``
(entry), ``TURFAC``, ``NSTRES``, ``AGEFAC`` (entry and exit); the ``MZ_NFACTO`` arguments; the
``MZ_NUPTAK`` arguments incl. ``PDWI``, ``PGRORT``, ``PTF``, ``RCNP``, ``TRNU``; every ``MZ_ROOTGR``
argument (``CUMDTT``, ``DTT``, ``DUL``, ``ESW``, ``SDEPTH``, ``RLWR``, ``PORMIN``, ``SWFAC`` ...). The
row spacing, the species and the cultivar ``RUE`` come from the experiment's public files
(:func:`_crop_params`).

Precision and tolerance: the kernels run in REAL*4 (:data:`REAL4`: dumped inputs and coefficients in
float32), so the cancellations of the Fortran (``TCNP - TANC`` in the demand, ``SNO3 - XMIN``) start
from the same rounded operands. Results equal the dump within the REAL*4 rounding, ``F32_REL = 2e-6``,
with an absolute floor of one ulp of the variable's scale (as ``tests/integration/test_rootwu_dssat.py``),
the scale being that of the operands where the value is their difference (``RNFAC = 1 - ...``: 1); in
the chained season (:data:`CHAIN_REL`) the layer uptakes take the day's total uptake as their scale,
and the uptake an absolute floor of the error the chain carries into ``STOVN`` and ``ROOTN``. The
readouts take the leaf and stem weights from the exit (they are not arguments of the routine,
:func:`_exit_readouts`). No day is exempt.

Skips (``allow_skip``) where the dumps are not present; with ``AGRI_JAX_NO_SKIP=1`` a missing dump
fails.
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.core.units import KG_HA_PER_G_M2, M2_PER_CM2, M_PER_CM
from agrijax.iface.crop import CropNIn, CropSoilNIn
from agrijax.iface.nitrogen import CropNFactor, CropTissueN, SoilNConc
from agrijax.io.dssat import read_filex
from agrijax.port import dumps
from agrijax.port.data_layout import data_path, public_keys
from agrijax.port.run_fortran import DEFAULT_DSSAT_ENGINE, dscsm_paths
from agrijax.processes.crop.ceres_maize.coefficients import DSSAT_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.constants import ISTAGE_EFG, PAIR_MEAN_WEIGHT
from agrijax.processes.crop.ceres_maize.n_coefficients import DSSAT_N_COEFFICIENTS, CeresNCoefficients
from agrijax.processes.crop.ceres_maize.n_state import CeresMaizeNParams, CeresNState
from agrijax.processes.crop.ceres_maize.n_tissue import (
    grain_n_active,
    grain_n_kernel,
    grosub_stage,
    n_conc_kernel,
    potential_assimilation,
    readout_values,
    state_update_day,
    stovn_floor,
    tops_fraction_of,
)
from agrijax.processes.crop.ceres_maize.n_uptake import (
    NUptake,
    growth_demand,
    n_uptake_kernel,
    season_uptake,
    soil_n_ppm,
)
from agrijax.processes.crop.ceres_maize.nfacto import (
    CeresNfactoState,
    ceres_maize_nfacto,
    n_factors,
    n_pool,
)
from agrijax.processes.crop.ceres_maize.nfacto_coefficients import DSSAT_NFACTO_COEFFICIENTS
from agrijax.processes.crop.ceres_maize.roots_n import root_n_factor, roots_soil_n_kernel
from agrijax.processes.crop.ceres_maize.state import CeresSoil
from agrijax.processes.solutes.replay import SoilNReplayForcing, SoilNReplayState, soil_n_replay
from agrijax.sites.dssat_free_run import native_inp
from agrijax.sites.dssat_inputs import ceres_params_from

pytestmark = [
    pytest.mark.allow_skip(
        reason="the nitrogen dumps are kept outside the repository (produced on the cluster)"
    ),
    pytest.mark.skipif(
        not jax.config.jax_enable_x64,
        reason="the integration tier runs with jax_enable_x64 (the kernels here run in REAL*4 explicitly)",
    ),
]

DUMP_SET = (
    "UFGA8201_t01", "UFGA8201_t04", "UFGA8201_t06", "IBWA8301_t01", "IBWA8301_t03", "IUAF9901_t01",
    "SIAZ9501_t03", "SIAZ9601_t02", "SIAZ9601_t07", "BRPI0202_t01", "FLSC8101_t02",
)  # fmt: skip
#: REAL*4 rounding of the Fortran (as tests/integration/test_rootwu_dssat.py)
F32_REL = 2e-6
F32_EPS = float(np.finfo(np.float32).eps)
#: the DSSAT-CSM v4.8.6.0 mirror: the experiments and the genotype files the crop parameters come from
DSSAT_ENGINE = Path(os.environ.get("AGRI_JAX_DSSAT", str(DEFAULT_DSSAT_ENGINE))).expanduser()
MAIZE = DSSAT_ENGINE / "example_data" / "Maize"
_, ENGINE_DATA = dscsm_paths(DSSAT_ENGINE)
GENOTYPE = ENGINE_DATA / "Genotype"
INTEGR = 4  # Utilities/ModuleDefs.for:74
SEASINIT = 2
MIN_PHASE_DAYS = 20
#: the MZ_NUPTAK calls per treatment whose PDWI or PGRORT needs the EXP ulp of :func:`_pcarb_bound`
#: (one in each of UFGA8201 t01/t04/t06, none elsewhere)
MAX_EXP_DAYS = 1
#: the chained season (:func:`test_n_module_chained_season`) carries its own nitrogen state, so the
#: REAL*4 roundings of the Fortran accumulate over the season (about 150 days, a few operations per
#: day and variable: 150 x 6 x 6e-8 = 5e-5); the one-call tests keep F32_REL
CHAIN_REL = 1e-4
#: NaN for the CeresSoil fields MZ_NUPTAK has no argument for (DUL, SLPF): a read would show as NaN
UNREAD = float("nan")
#: the kernels run in single precision, as the Fortran (REAL*4): the dumped inputs are REAL*4 and
#: every operation rounds as DSSAT's does, so a cancellation in the reference (``TCNP - TANC``,
#: ``SNO3 - XMIN``) is reproduced instead of compared against a float64 value
REAL4 = np.float32
N_COEF = DSSAT_N_COEFFICIENTS.as_arrays(REAL4)
NFACTO_COEF = DSSAT_NFACTO_COEFFICIENTS.as_arrays(REAL4)
CROP_COEF = DSSAT_COEFFICIENTS.as_arrays(REAL4)


#: the nitrogen-on set (``n/sets/sets.json``)
N_ON_COUNT = 43


def _root(data_dir: Path) -> Path:
    root = data_path(data_dir, "n/dumps/routines")
    if not root.is_dir():
        pytest.skip(f"nitrogen dumps not found under {root}")
    return root


def _cases(root: Path, trt: str, routine: str) -> list[dumps.DumpCase]:
    d = root / trt
    if not (d / routine).is_dir():
        pytest.fail(
            f"{trt}: no {routine} dumps under {d} (the dumps must cover every treatment of the dump set)"
        )
    return [dumps.load_case(p) for p in dumps.list_cases(d, routine)]


def _close(
    got: Any,
    ref: Any,
    what: str,
    rtol: float = F32_REL,
    scale: float | None = None,
    atol: float | None = None,
) -> None:
    """``got`` = ``ref`` within ``rtol`` and an absolute floor of one REAL*4 ulp of ``scale`` (times
    ``rtol / F32_REL``); ``scale`` is the variable's own magnitude unless the value is the difference
    of larger operands (then their magnitude)."""
    ref = np.asarray(ref, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    if atol is None:
        atol = _ulp_floor(ref, rtol) if scale is None else scale * F32_EPS * rtol / F32_REL
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol, err_msg=what)


def _ulp_floor(ref: Any, rtol: float = F32_REL) -> float:
    """The absolute floor of :func:`_close` with the variable's own scale."""
    return max(float(np.max(np.abs(np.asarray(ref, dtype=np.float64)))), 1e-30) * F32_EPS * rtol / F32_REL


def _f(case: dumps.DumpCase, side: str, name: str) -> np.ndarray:
    """A dumped value: REAL*4 for the floating ones (exact), integers as dumped."""
    src = case.entry if side == "in" else case.exit
    v = np.asarray(src[name])
    return v.astype(REAL4) if np.issubdtype(v.dtype, np.floating) else v


@pytest.fixture(scope="module")
def dump_root(data_dir: Path) -> Path:
    return _root(data_dir)


# ---------------------------------------------------------------------------------- MZ_NFACTO
@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_nfacto_every_call(dump_root: Path, trt: str) -> None:
    n = 0
    for case in _cases(dump_root, trt, "MZ_NFACTO"):
        dyn = int(case.entry["DYNAMIC"])
        if dyn != INTEGR:
            for k in ("NFAC", "AGEFAC", "NDEF3", "NSTRES"):
                assert float(case.exit[k]) == 1.0, (trt, case.date, k)
            continue
        got = n_factors(
            jnp.asarray(_f(case, "in", "TANC")),
            jnp.asarray(_f(case, "in", "TCNP")),
            jnp.asarray(_f(case, "in", "TMNC")),
            NFACTO_COEF,
        )
        for k in ("NFAC", "AGEFAC", "NDEF3", "NSTRES"):
            _close(getattr(got, k.lower()), _f(case, "out", k), f"{trt} {case.date} {k}")
        n += 1
    assert n > 60, f"{trt}: only {n} INTEGR calls of MZ_NFACTO"


# ---------------------------------------------------------------------------------- MZ_NUPTAK
def _one(v: Any) -> jax.Array:
    return jnp.asarray(np.asarray(v, dtype=REAL4)).reshape(1)


def _coef(rcnp: float) -> CeresNCoefficients:
    """The DSSAT nitrogen coefficients with the dumped ``RCNP`` (the species file of the run)."""
    return N_COEF.replace(species=N_COEF.species.replace(rcnp=jnp.asarray(rcnp, REAL4)))


def _uptake(
    case: dumps.DumpCase,
    n: CeresNState,
    t: CropTissueN,
    rlv: np.ndarray | None = None,
    demand: tuple[jax.Array, jax.Array, jax.Array] | None = None,
):
    """``MZ_NUPTAK`` from the tissue nitrogen ``n``, PN4 ``t`` and the call's other arguments
    (yesterday's ``RLV`` unless ``rlv`` is given; the dumped ``PDWI``, ``PGRORT``, ``PTF`` unless
    ``demand`` gives them)."""
    nl = int(case.entry["NLAYR"])
    x = lambda k: jnp.asarray(_f(case, "in", k))  # noqa: E731
    lay = lambda k: jnp.asarray(_f(case, "in", k)[:nl])  # noqa: E731
    one = lambda k: x(k).reshape(1)  # noqa: E731
    conc = SoilNConc(no3_ppm=lay("NO3"), nh4_ppm=lay("NH4"), kg2ppm=lay("KG2PPM"))
    sat = lay("SAT")
    soil = CeresSoil(
        dlayr=lay("DLAYR"), ll=lay("LL"), dul=jnp.full_like(sat, UNREAD), sat=sat, shf=lay("SHF"),
        slpf=jnp.asarray(UNREAD),
    )  # fmt: skip
    r = lay("RLV") if rlv is None else jnp.asarray(rlv[:nl])
    c = _coef(float(_f(case, "in", "RCNP")))
    pdwi, pgrort, ptf = (one("PDWI"), one("PGRORT"), one("PTF")) if demand is None else demand
    return nl, n_uptake_kernel(
        n, t, conc, r[None, :], lay("SW"), soil, one("XSTAGE"), one("PLTPOP"), pdwi, pgrort, ptf, c
    )  # fmt: skip


def _reaches_uptake(g: dumps.DumpCase, prm: CeresMaizeNParams) -> bool:
    """Whether the ``MZ_GROSUB`` INTEGR call reaches ``MZ_NUPTAK`` (:1771): :func:`state_update_day`
    of the call's :func:`grosub_stage` and ``PLTPOP`` (stages 1-5 beyond the maturity-day return,
    :1014-1016; stage 5 only with ``PLTPOP > 0.01``, :1432-1434)."""
    gs = grosub_stage(*(jnp.asarray([int(_f(g, "in", k))]) for k in ("ISTAGE", "MDATE", "YRDOY")))
    t = CropTissueN.zeros(1, REAL4).replace(grosub_stage=gs)
    return bool(state_update_day(t, _one(_f(g, "in", "PLTPOP")), prm)[0])


def _nuptak_inputs(case: dumps.DumpCase, rlv: np.ndarray | None = None, rtwt=None, stovwt=None):
    one = lambda k: _one(_f(case, "in", k))  # noqa: E731
    n = CeresNState(
        stovn=one("STOVN"), rootn=one("ROOTN"), grainn=jnp.zeros(1, REAL4), tanc=one("TANC"), ranc=one("RANC"),
        vanc=jnp.zeros(1, REAL4), vmnc=jnp.zeros(1, REAL4), tcnp=one("TCNP"), tmnc=jnp.zeros(1, REAL4), pcarb=jnp.zeros(1, REAL4),
        ptf=one("PTF"), wtnup=jnp.zeros(1, REAL4),
    )  # fmt: skip
    t = CropTissueN.zeros(1, REAL4).replace(
        rtwt=one("RTWT") if rtwt is None else _one(rtwt),
        stovwt=one("STOVWT") if stovwt is None else _one(stovwt),
        tcnp=one("TCNP"),
    )
    return _uptake(case, n, t, rlv)


def _nuptak_fails(case: dumps.DumpCase, **kw) -> bool:
    nl, k = _nuptak_inputs(case, **kw)
    try:
        _nuptak_check(case, nl, k, "")
    except AssertionError:
        return True
    return False


def _nuptak_check(
    case: dumps.DumpCase,
    nl: int,
    k: NUptake,
    where: str,
    rtol: float = F32_REL,
    pool_atol: float | None = None,
) -> None:
    """The exit of ``MZ_NUPTAK``; ``pool_atol`` [g N plant-1] the absolute error the inputs carry into
    the uptake, added to the one-ulp floors of ``TRNU`` and (times ``PLTPOP 10``) of the layer uptakes;
    None: the floors alone."""
    extra = 0.0 if pool_atol is None else pool_atol
    layer_extra = extra * float(_f(case, "in", "PLTPOP")) * KG_HA_PER_G_M2
    for name, got in (("UNO3", k.uno3), ("UNH4", k.unh4)):
        ref = _f(case, "out", name)[:nl]
        atol = _ulp_floor(ref, rtol) + layer_extra
        _close(np.asarray(got)[0], ref, f"{where} {name}", rtol, atol=atol)
    for name, got in (
        ("STOVN", k.stovn), ("ROOTN", k.rootn), ("TANC", k.tanc), ("RANC", k.ranc), ("TRNU", k.trnu),
    ):  # fmt: skip
        ref = _f(case, "out", name)
        atol = _ulp_floor(ref, rtol) + extra if name == "TRNU" else None
        _close(np.asarray(got)[0], ref, f"{where} {name}", rtol, atol=atol)
    sen = np.asarray(k.senesce)[0]
    res_e = _f(case, "out", "SENESCE%RESE")
    res_w = _f(case, "out", "SENESCE%RESWT")
    # ResE(0:NL, NELEM): layer L of the soil is index L (index 0 is the surface); element 1 = N
    e_layers = res_e[1 : nl + 1, 0] if res_e.ndim == 2 else res_e[1 : nl + 1]
    _close(np.where(sen, np.asarray(k.res_n)[0], 0.0), np.where(sen, e_layers, 0.0), f"{where} ResE", rtol)
    _close(
        np.where(sen, np.asarray(k.res_dm)[0], 0.0),
        np.where(sen, res_w[1 : nl + 1], 0.0),
        f"{where} ResWt",
        rtol,
    )


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_nuptak_every_call_and_named_days(dump_root: Path, trt: str) -> None:
    calls = _cases(dump_root, trt, "MZ_NUPTAK")
    grosub = {c.date: c for c in _cases(dump_root, trt, "MZ_GROSUB") if int(c.entry["DYNAMIC"]) == INTEGR}
    checked: set[int] = set()
    for case in calls:
        if int(case.entry.get("YRDOY", case.date)) < 0:
            continue
        if case.date not in grosub:  # the SEASINIT call (all zero)
            continue
        nl, k = _nuptak_inputs(case)
        _nuptak_check(case, nl, k, f"{trt} {case.date}")
        checked.add(case.date)
    assert len(checked) > 60, f"{trt}: only {len(checked)} MZ_NUPTAK calls checked"
    # the emergence day and every root-growth day are among the checked days
    em = [d for d, g in grosub.items() if int(g.entry["YRDOY"]) == int(np.asarray(g.entry["STGDOY"])[8])]
    assert em and em[0] in checked, f"{trt}: emergence day not checked"
    prm = _crop_params(trt)
    growth_days = [d for d, g in grosub.items() if float(g.exit["GRORT"]) > 0.0 and _reaches_uptake(g, prm)]
    assert growth_days and set(growth_days) <= checked


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_nuptak_phases(dump_root: Path, trt: str) -> None:
    """Today's RLV (MZ_ROOTGR exit of the same day) must fail on the named day set (at least
    MIN_PHASE_DAYS days), and the post-growth RTWT/STOVWT must fail on the root-growth days."""
    calls = {c.date: c for c in _cases(dump_root, trt, "MZ_NUPTAK")}
    roots = {c.date: c for c in _cases(dump_root, trt, "MZ_ROOTGR") if int(c.entry["DYNAMIC"]) == INTEGR}
    grosub = {c.date: c for c in _cases(dump_root, trt, "MZ_GROSUB") if int(c.entry["DYNAMIC"]) == INTEGR}
    named: list[int] = []
    for d, case in sorted(calls.items()):
        g, r = grosub.get(d), roots.get(d)
        if g is None or r is None:
            continue
        silk = int(np.asarray(g.entry["STGDOY"])[2])
        if d > silk:
            continue
        nl = int(case.entry["NLAYR"])
        before, after = _f(case, "in", "RLV")[:nl], _f(r, "out", "RLV")[:nl]
        up = _f(case, "out", "UNO3")[:nl] + _f(case, "out", "UNH4")[:nl]
        rel = np.abs(after - before) / np.maximum(np.abs(before), 1e-30)
        if np.any((rel > 0.01) & (up > 0.01)):
            named.append(d)
    assert len(named) >= MIN_PHASE_DAYS, (
        f"{trt}: named set has {len(named)} < {MIN_PHASE_DAYS} days (test error)"
    )
    passed_wrong = [d for d in named if not _nuptak_fails(calls[d], rlv=_f(roots[d], "out", "RLV"))]
    assert passed_wrong == [], f"{trt}: today's RLV passes on {passed_wrong}"
    growth_days = [d for d, g in grosub.items() if float(g.exit["GRORT"]) > 0.0 and d in calls]
    post_ok = [
        d for d in growth_days
        if not _nuptak_fails(calls[d], rtwt=_f(grosub[d], "out", "RTWT"), stovwt=_f(grosub[d], "out", "STOVWT"))
    ]  # fmt: skip
    assert post_ok == [], f"{trt}: post-growth RTWT/STOVWT pass on {post_ok}"


# ---------------------------------------------------------------------------------- MZ_GROSUB
@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_grosub_tcnp_tmnc_npool(dump_root: Path, trt: str) -> None:
    sp, gc = N_COEF.species, N_COEF.grosub
    _, nfacto, _, c = _treatment(dump_root, trt)
    rcnp = c.species.rcnp  # MZ_GROSUB has neither an RCNP nor an NFAC argument: MZ_NUPTAK's, MZ_NFACTO's
    n_cap = 0
    for g in _cases(dump_root, trt, "MZ_GROSUB"):
        if int(g.entry["DYNAMIC"]) != INTEGR or int(g.entry["MDATE"]) == int(g.entry["YRDOY"]):
            continue
        x = _f(g, "out", "XSTAGE")
        _close(
            np.exp(sp.ctcnp1 - sp.ctcnp2 * x) / gc.tcnp_percent, _f(g, "out", "TCNP"), f"{trt} {g.date} TCNP"
        )
        if float(x) < gc.tmnc_xstage:
            _close((gc.tmnc_base - gc.tmnc_slope * x) / gc.tmnc_percent, _f(g, "out", "TMNC"), f"{trt} TMNC")
        if float(g.exit["NSINK"]) != 0.0 and int(g.entry["ISTAGE"]) == ISTAGE_EFG:
            t = CropTissueN.zeros(1, REAL4).replace(
                tanc=jnp.asarray(_f(g, "in", "TANC")).reshape(1),
                stovn=jnp.asarray(_f(g, "in", "STOVN")).reshape(1),
                rootn=jnp.asarray(_f(g, "in", "ROOTN")).reshape(1),
                ranc=jnp.asarray(_f(g, "in", "RANC")).reshape(1),
                stovwt=jnp.asarray(_f(g, "in", "STOVWT")).reshape(1),
                rtwt=jnp.asarray(_f(g, "in", "RTWT")).reshape(1),
                vmnc=jnp.asarray(_f(g, "out", "VMNC")).reshape(1),
                rmnc=jnp.asarray(gc.rmnc_frac * rcnp).reshape(1),
            )
            _, npool = n_pool(t, jnp.asarray(_f(nfacto[g.date], "out", "NFAC")).reshape(1), NFACTO_COEF)
            _close(np.asarray(npool)[0], _f(g, "out", "NPOOL"), f"{trt} {g.date} NPOOL")
            n_cap += 1
    assert n_cap >= 1, f"{trt}: no NPOOL day"
    # the grain-number cap reads NPOOL where the pass has ICSDUR = 1 in stage 5 (MZ_GROSUB.for:1556):
    # the STGDOY(4) day, whose stage-date block resets ICSDUR to 1 (:924-935) before the increment at
    # :1975 (exit ICSDUR = 2); there GROGRN and NSINK are not 0, so DSSAT forms NPOOL that morning as
    # the producer does (which writes it on every call day); every other stage-5 pass has ICSDUR > 1
    cap_days = []
    for g in _cases(dump_root, trt, "MZ_GROSUB"):
        if int(g.entry["DYNAMIC"]) != INTEGR or int(g.entry["ISTAGE"]) != ISTAGE_EFG:
            continue
        if int(g.entry["MDATE"]) == int(g.entry["YRDOY"]):
            continue
        at_efg = int(g.entry["YRDOY"]) == int(np.asarray(g.entry["STGDOY"])[3])
        w = f"{trt} {g.date}"
        if at_efg:
            assert int(g.exit["ICSDUR"]) == 2, f"{w}: exit ICSDUR {int(g.exit['ICSDUR'])} on STGDOY(4)"
            assert float(g.exit["GROGRN"]) != 0.0 and float(g.exit["NSINK"]) != 0.0, f"{w}: cap day"
            cap_days.append(g.date)
        else:
            assert int(g.exit["ICSDUR"]) > 2, f"{w}: ICSDUR = 1 in a stage-5 pass off STGDOY(4)"
    assert len(cap_days) == 1, f"{trt}: grain-number cap days {cap_days}"


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_rootgr_rnfac_and_kstres(dump_root: Path, trt: str) -> None:
    for r in _cases(dump_root, trt, "MZ_ROOTGR"):
        if int(r.entry["DYNAMIC"]) != INTEGR or float(r.entry["GRORT"]) <= 1e-4:
            continue
        nl = int(r.entry["NLAYR"])
        cum = np.cumsum(_f(r, "in", "DLAYR")[:nl])
        rtdep = float(_f(r, "in", "RTDEP"))
        l1 = int(np.searchsorted(cum, rtdep, side="left"))  # the DO WHILE stops at the first CUMDEP >= RTDEP
        l1 = min(l1, nl - 1)
        got = root_n_factor(_f(r, "in", "NO3")[l1], _f(r, "in", "NH4")[l1], N_COEF.roots)
        # RNFAC = 1 - 1.17 EXP(-0.15 (NO3 + NH4)): the difference of operands of magnitude 1
        _close(got, _f(r, "out", "RNFAC"), f"{trt} {r.date} RNFAC", scale=1.0)
    for k in _cases(dump_root, trt, "MZ_KUPTAK"):
        assert float(k.exit["KSTRES"]) == 1.0, (trt, k.date)


# ------------------------------------------------- the nitrogen blocks of MZ_GROSUB, call by call
#: the tissue nitrogen fields of the MZ_GROSUB dump (``extra=``) and of :class:`CeresNState`
N_FIELDS = ("STOVN", "ROOTN", "GRAINN", "TANC", "RANC", "VANC", "VMNC", "TCNP", "TMNC")


def _integr(cases: list[dumps.DumpCase]) -> dict[int, dumps.DumpCase]:
    return {c.date: c for c in cases if int(c.entry.get("DYNAMIC", INTEGR)) == INTEGR}


def _entry_n(g: dumps.DumpCase) -> CeresNState:
    """The tissue nitrogen at the ``MZ_GROSUB`` entry (yesterday's values)."""
    z = jnp.zeros(1, REAL4)
    vals = {k.lower(): _one(_f(g, "in", k)) for k in N_FIELDS}
    return CeresNState(**vals, pcarb=z, ptf=z, wtnup=_one(_f(g, "in", "WTNUP")))


def _entry_records(g: dumps.DumpCase) -> tuple[CropNIn, CropNFactor]:
    """The P10 and PN6 records before the call: ``NSTRES``, ``AGEFAC`` and ``NPOOL`` of yesterday
    (``MZ_GROSUB`` arguments / ``SAVE``); ``NDEF3`` and the PN6 intermediates are not dumped at the
    entry and are compared on the call days only."""
    p10 = CropNIn.initial(1, REAL4).replace(
        nstres=_one(_f(g, "in", "NSTRES")),
        agefac=_one(_f(g, "in", "AGEFAC")),
        npool=_one(_f(g, "in", "NPOOL")),
    )
    return p10, CropNFactor.initial(1, REAL4)


class _Day:
    """One ``MZ_GROSUB`` INTEGR call of the nitrogen module from a given morning state: the morning
    block (:func:`n_conc_kernel`), the P10 producer (:func:`ceres_maize_nfacto`), the grain block
    (:func:`grain_n_kernel`), ``MZ_NUPTAK`` (:func:`n_uptake_kernel`) and the floor
    (:func:`stovn_floor`). Everything else (weights, ``XSTAGE``, ``GROGRN``, ``TURFAC``, weather,
    soil, ``RLV``) is the dump's; the call gates are the processes' own (:func:`grosub_stage`,
    :func:`grain_n_active`, :func:`state_update_day` on the PN4 built here; MZ_GROSUB.for:1014, 1039,
    1432-1434, 1527, 1593-1595, 1771). Without ``dumped_uptake`` the uptake's ``PDWI``, ``PGRORT``,
    ``PTF`` are the model's (:func:`_own_demand`)."""

    def __init__(
        self,
        g: dumps.DumpCase,
        up: dumps.DumpCase | None,
        n: CeresNState,
        p10: CropNIn,
        pn6: CropNFactor,
        c: CeresNCoefficients,
        prm: CeresMaizeNParams,
        dumped_uptake: bool = False,
    ) -> None:
        yrdoy = int(_f(g, "in", "YRDOY"))
        stg = np.asarray(g.entry["STGDOY"]).astype(np.int64)
        istage = int(_f(g, "in", "ISTAGE"))
        mdate = int(_f(g, "in", "MDATE"))
        pltpop = _one(_f(g, "in", "PLTPOP"))
        gstage = grosub_stage(jnp.asarray([istage]), jnp.asarray([mdate]), jnp.asarray([yrdoy]))
        self.runs = bool(gstage[0] > 0)
        self.at_em = yrdoy == int(stg[8])
        self.called_n = self.runs  # MZ_NFACTO on every pass beyond the maturity-day return, :1039
        # pre-growth weights: the MZ_NUPTAK entry (= the emergence weights on the emergence day)
        wsrc = up if up is not None else g
        self.stovwt, self.rtwt = _one(_f(wsrc, "in", "STOVWT")), _one(_f(wsrc, "in", "RTWT"))
        self.m = n_conc_kernel(
            n,
            at_efg=jnp.asarray([yrdoy == int(stg[3])]),
            at_em=jnp.asarray([self.at_em]),
            runs=gstage > 0,
            xstage=_one(_f(g, "in", "XSTAGE")),
            stovwt=self.stovwt,
            rtwt=self.rtwt,
            cn=c,
        )
        m = self.m
        self.pn4 = CropTissueN(
            tanc=m.tanc, tcnp=m.tcnp, tmnc=m.tmnc, rmnc=m.rmnc, stovwt=self.stovwt, rtwt=self.rtwt,
            stovn=m.stovn, rootn=m.rootn, ranc=m.ranc, vmnc=m.vmnc, xstage=_one(_f(g, "in", "XSTAGE")),
            grosub_stage=gstage,
        )  # fmt: skip
        self.active = bool(grain_n_active(self.pn4, pltpop, prm)[0])  # the grain block, :1432-1434, :1527
        self.reach = bool(state_update_day(self.pn4, pltpop, prm)[0])  # MZ_NUPTAK and :1792
        prod = ceres_maize_nfacto(CeresNfactoState(tissue_n_in=self.pn4, n_out=p10, nfac_out=pn6), None, None)
        self.p10, self.pn6 = prod.n_out, prod.nfac_out
        n_m = CeresNState(
            stovn=m.stovn, rootn=m.rootn, grainn=m.grainn, tanc=m.tanc, ranc=m.ranc, vanc=m.vanc,
            vmnc=m.vmnc, tcnp=m.tcnp, tmnc=m.tmnc, pcarb=n.pcarb, ptf=n.ptf, wtnup=n.wtnup,
        )  # fmt: skip
        tempm = (_f(g, "in", "TMAX") + _f(g, "in", "TMIN")) * PAIR_MEAN_WEIGHT
        gk = grain_n_kernel(
            n_m, self.pn4, self.pn6, self.p10.npool, _one(_f(g, "out", "GROGRN")), _one(_f(g, "out", "TURFAC")),
            _one(tempm), jnp.asarray([self.active]), c.grosub,
        )  # fmt: skip
        self.grain, self.nsink = gk.n, gk.nsink
        self.k: NUptake | None = None
        self.nl = 0
        self.n_end = self.grain
        if self.reach and up is not None:
            t = self.pn4
            # dumped_uptake: MZ_NUPTAK from its dumped entry (which the grain block must equal, checked
            # in _check_day), so the call's REAL*4 cancellations (TCNP - TANC) start from DSSAT's inputs
            if dumped_uptake:
                self.nl, self.k = _nuptak_inputs(up)
            else:
                self.nl, self.k = _uptake(up, self.grain, t, demand=_own_demand(g, prm))
            k = self.k
            self.n_end = self.grain.replace(
                stovn=stovn_floor(k.stovn, jnp.asarray([True])), rootn=k.rootn, tanc=k.tanc, ranc=k.ranc,
                wtnup=season_uptake(self.grain.wtnup, k.trnu, _one(_f(up, "in", "PLTPOP")), jnp.asarray([True])),
            )  # fmt: skip


def _check_day(trt: str, g: dumps.DumpCase, nf: dumps.DumpCase | None, up: dumps.DumpCase | None, d: _Day,
               rtol: float) -> None:  # fmt: skip
    w = f"{trt} {g.date}"
    m = d.m
    if d.called_n:
        assert nf is not None, f"{w}: MZ_NFACTO not dumped on a call day"
        for k, v in (("TANC", m.tanc), ("TCNP", m.tcnp), ("TMNC", m.tmnc)):  # PN4 = the MZ_NFACTO entry
            _close(np.asarray(v)[0], _f(nf, "in", k), f"{w} MZ_NFACTO entry {k}", rtol)
        _close(np.asarray(d.pn6.nfac)[0], _f(nf, "out", "NFAC"), f"{w} NFAC", rtol)
        _close(np.asarray(d.p10.ndef3)[0], _f(nf, "out", "NDEF3"), f"{w} NDEF3", rtol)
    # P10 kept on the maturity-day return, written on the call days (GROSUB arguments NSTRES, AGEFAC)
    _close(np.asarray(d.p10.nstres)[0], _f(g, "out", "NSTRES"), f"{w} NSTRES", rtol)
    _close(np.asarray(d.p10.agefac)[0], _f(g, "out", "AGEFAC"), f"{w} AGEFAC", rtol)
    for k, v in (("TCNP", m.tcnp), ("TMNC", m.tmnc), ("VMNC", m.vmnc)):
        _close(np.asarray(v)[0], _f(g, "out", k), f"{w} {k}", rtol)
    # the grain block: GRAINN, VANC at the exit (MZ_NUPTAK changes neither), NSINK on its days
    _close(np.asarray(d.grain.grainn)[0], _f(g, "out", "GRAINN"), f"{w} GRAINN", rtol)
    _close(np.asarray(d.grain.vanc)[0], _f(g, "out", "VANC"), f"{w} VANC", rtol)
    if d.active:
        _close(np.asarray(d.nsink)[0], _f(g, "out", "NSINK"), f"{w} NSINK", rtol)
        if float(_f(g, "out", "NSINK")) != 0.0:
            _close(np.asarray(d.p10.npool)[0], _f(g, "out", "NPOOL"), f"{w} NPOOL", rtol)
    # both directions of the gate: a dumped MZ_NUPTAK call on exactly the model's update days
    assert d.reach == (up is not None), f"{w}: model update day {d.reach}, MZ_NUPTAK dumped {up is not None}"
    if d.reach:
        assert up is not None
        # after the grain block (and the no-op pest terms) = the MZ_NUPTAK entry
        for k in ("STOVN", "ROOTN", "TANC", "RANC"):
            _close(
                np.asarray(getattr(d.grain, k.lower()))[0], _f(up, "in", k), f"{w} MZ_NUPTAK entry {k}", rtol
            )
        assert d.k is not None
        # carried over a season, the demand is a capacity minus the carried pools (TNDEM = STOVWT TCNP
        # - STOVN, RNDEM likewise, MZ_NUPTAK.for:151-152): the absolute error the chain may carry into
        # STOVN and ROOTN at the call's entry (the bound of the entry check above, fixed by the dumped
        # values) passes into the uptake, and is its extra floor
        carried = sum(
            rtol * abs(float(_f(up, "in", k))) + _ulp_floor(_f(up, "in", k), rtol) for k in ("STOVN", "ROOTN")
        )
        _nuptak_check(up, d.nl, d.k, w, rtol, carried if rtol > F32_REL else None)
    # the exit: STOVN after the floor (:1792), ROOTN / TANC / RANC of MZ_NUPTAK, WTNUP (:1897)
    for k in ("STOVN", "ROOTN", "TANC", "RANC", "WTNUP"):
        _close(np.asarray(getattr(d.n_end, k.lower()))[0], _f(g, "out", k), f"{w} exit {k}", rtol)


def _treatment(dump_root: Path, trt: str):
    grosub = _integr(_cases(dump_root, trt, "MZ_GROSUB"))
    nfacto = _integr(_cases(dump_root, trt, "MZ_NFACTO"))
    nuptak = {c.date: c for c in _cases(dump_root, trt, "MZ_NUPTAK") if c.date in grosub}
    rcnp = float(_f(next(iter(nuptak.values())), "in", "RCNP"))
    return grosub, nfacto, nuptak, _coef(rcnp)


def _real4(x: Any) -> Any:
    return jnp.asarray(x, REAL4) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x


@functools.cache
def _crop_params(trt: str) -> CeresMaizeNParams:
    """The crop parameters of the treatment as the model reads them from the public files (the
    experiment's FileX, its ``.SOL`` profile and ``MZCER048.CUL/.ECO/.SPE`` of the engine,
    :func:`native_inp`, :func:`ceres_params_from`), every float leaf in REAL*4, with the nitrogen
    coefficients :data:`N_COEF`."""
    exp, trno = trt.split("_t")
    filex = MAIZE / f"{exp}.MZX"
    if not filex.is_file():
        pytest.fail(f"{trt}: no {filex} (AGRI_JAX_DSSAT, the DSSAT-CSM v4.8.6.0 mirror)")
    soil_dirs = [d for d in (MAIZE, MAIZE.parent / "Soil", ENGINE_DATA / "Soil") if d.is_dir()]
    inp = native_inp(read_filex(filex), int(trno), soil_dirs, GENOTYPE / "MZCER048.CUL")
    p = ceres_params_from(inp, str(GENOTYPE / "MZCER048.ECO"), str(GENOTYPE / "MZCER048.SPE"))
    return CeresMaizeNParams.of(jax.tree_util.tree_map(_real4, p), N_COEF)


def _weights(g: dumps.DumpCase, side: str) -> tuple[jax.Array, ...]:
    """``(LFWT, STMWT, EARWT, RTWT)`` [g plant-1] from the ``MZ_GROSUB`` dump: ``LFWT = WTLF / PLTPOP``
    (:1817), ``STMWT = STOVWT - LFWT`` (:1802), ``EARWT = TOPWT / PLTPOP - STOVWT`` (``TOPWT =
    BIOMAS``, :1800, 1816), in REAL*4."""
    f32 = REAL4
    pltpop, wtlf, stovwt, topwt = (f32(_f(g, side, k)) for k in ("PLTPOP", "WTLF", "STOVWT", "TOPWT"))
    lfwt = f32(wtlf / pltpop) if pltpop > 0.0 else f32(0.0)
    tops = f32(topwt / pltpop) if pltpop > 0.0 else f32(0.0)
    stmwt, earwt = max(f32(stovwt - lfwt), f32(0.0)), max(f32(tops - stovwt), f32(0.0))
    return tuple(_one(v) for v in (lfwt, stmwt, earwt, _f(g, side, "RTWT")))


def _ptf_bound(g: dumps.DumpCase, side: str) -> float:
    """Derivation bound of :func:`_weights` on ``PTF``: the REAL*4 roundings of ``WTLF``, ``STOVWT``,
    ``TOPWT`` and the two divisions give the tops weight an absolute error of at most
    ``4 eps (STOVWT + TOPWT / PLTPOP)``."""
    pltpop, stovwt, topwt = (float(_f(g, side, k)) for k in ("PLTPOP", "STOVWT", "TOPWT"))
    tops = topwt / pltpop if pltpop > 0.0 else 0.0
    return 4.0 * F32_EPS * (stovwt + tops) / tops if tops > 0.0 else 0.0


def _own_demand(
    g: dumps.DumpCase, prm: CeresMaizeNParams, lai_side: str = "in", weight_side: str = "in"
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(PDWI, PGRORT, PTF)`` of the day as the model forms them: ``PCARB`` of ``n_conc``
    (:func:`potential_assimilation`) from the pre-growth ``LAI`` (the ``MZ_GROSUB`` entry ``XLAI``,
    :1818 of yesterday; on the emergence day ``PLTPOP PLAE 1e-4``, :989), :func:`growth_demand` with
    today's ``GRORT``, ``CARBO`` (the exit), and :func:`tops_fraction_of` of yesterday's weights (the
    entry). ``lai_side`` / ``weight_side`` = ``"out"`` take the post-growth values (phase tests)."""
    x = lambda k, side="in": _one(_f(g, side, k))  # noqa: E731
    pltpop = x("PLTPOP")
    lai = _lai(g, prm, lai_side)
    pcarb = potential_assimilation(
        x("SRAD"), x("CO2"), lai, pltpop, prm.rowspc, prm.cultivar.rue, prm.species, prm
    )
    pdwi, pgrort = growth_demand(pcarb, x("GRORT", "out"), x("CARBO", "out"))
    return pdwi, pgrort, tops_fraction_of(*_weights(g, weight_side))


def _lai(g: dumps.DumpCase, prm: CeresMaizeNParams, side: str = "in") -> jax.Array:
    """The ``LAI`` ``PCARB`` reads (:func:`_own_demand`)."""
    pltpop = _one(_f(g, "in", "PLTPOP"))
    at_em = int(_f(g, "in", "YRDOY")) == int(np.asarray(g.entry["STGDOY"])[8])
    return pltpop * prm.species.plae * M2_PER_CM2 if at_em and side == "in" else _one(_f(g, side, "XLAI"))


def _pcarb_bound(g: dumps.DumpCase, prm: CeresMaizeNParams) -> float:
    """The relative error of ``PCARB`` from the cancellation ``1 - EXP(-LIFAC LAI)`` (:1124-1127): the
    REAL*4 ``EXP`` of DSSAT and of XLA may differ by one ulp (as in ``RNFAC``), an absolute error of one
    REAL*4 ulp of ``EXP(-LIFAC LAI)`` on a difference that is small while the canopy is small. Measured
    on the dump set: the one day that needs it in each of UFGA8201 t01/t04/t06 (``LAI`` 0.0099,
    ``PGRORT``) implies 0.99 ulp; :data:`MAX_EXP_DAYS` bounds the days that use it."""
    c = prm.coef().grosub
    pltpop, rowspc = float(_f(g, "in", "PLTPOP")), float(np.asarray(prm.rowspc))
    lifac = float(c.lifac_max) - float(c.lifac_slope) * ((rowspc * M_PER_CM) ** 2 * pltpop) ** float(
        c.lifac_exp
    )
    e = math.exp(-lifac * float(np.asarray(_lai(g, prm))[0]))
    return float(np.spacing(REAL4(e))) / (1.0 - e) if e < 1.0 else 0.0


def _demand_fails(
    up: dumps.DumpCase, got: tuple[jax.Array, jax.Array, jax.Array], ptf_bound: float, pcarb_bound: float
) -> list[str]:
    bad = []
    for name, v in zip(("PDWI", "PGRORT", "PTF"), got, strict=True):
        rtol = F32_REL + (ptf_bound if name == "PTF" else pcarb_bound)
        try:
            _close(np.asarray(v)[0], _f(up, "in", name), name, rtol)
        except AssertionError:
            bad.append(name)
    return bad


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_nuptak_demand_arguments(dump_root: Path, trt: str) -> None:
    """The model's ``PDWI``, ``PGRORT`` and ``PTF`` (:func:`_own_demand`) equal the ``MZ_NUPTAK`` entry
    on every call (the cultivar ``RUE`` of the params equals the dumped one); the post-growth ``LAI``
    must fail on the days it changes by more than 1 % (at least :data:`MIN_PHASE_DAYS`), and today's
    weights must fail ``PTF`` on the days it changes by more than 1e-4. At most :data:`MAX_EXP_DAYS`
    calls need the ``EXP`` ulp of :func:`_pcarb_bound`."""
    grosub, _, nuptak, _ = _treatment(dump_root, trt)
    prm = _crop_params(trt)
    calls = 0
    lai_days: list[int] = []
    ptf_days: list[int] = []
    exp_days: list[int] = []
    bad: list[str] = []
    for date, up in sorted(nuptak.items()):
        g = grosub[date]
        _close(np.asarray(prm.cultivar.rue), _f(g, "in", "RUE"), f"{trt} RUE")
        got = _own_demand(g, prm)
        miss = _demand_fails(up, got, _ptf_bound(g, "in"), _pcarb_bound(g, prm))
        if set(_demand_fails(up, got, _ptf_bound(g, "in"), 0.0)) - set(miss):
            exp_days.append(date)
        if miss:
            bad.append(f"{date} {miss}: " + ", ".join(
                f"{k} {float(np.asarray(v)[0])!r} vs {float(_f(up, 'in', k))!r}"
                for k, v in zip(("PDWI", "PGRORT", "PTF"), got, strict=True)
            ))  # fmt: skip
        calls += 1
        lai_in, lai_out = float(_f(g, "in", "XLAI")), float(_f(g, "out", "XLAI"))
        if lai_in > 0.0 and abs(lai_out - lai_in) > 0.01 * lai_in and float(_f(up, "in", "PDWI")) > 0.0:
            lai_days.append(date)
        if abs(float(_f(g, "out", "PTF")) - float(_f(g, "in", "PTF"))) > 1e-4:
            ptf_days.append(date)
    assert not bad, f"{trt}: " + "; ".join(bad[:10])
    assert calls > 60, f"{trt}: only {calls} MZ_NUPTAK calls"
    assert len(exp_days) <= MAX_EXP_DAYS, f"{trt}: the EXP ulp of PCARB needed on {exp_days}"
    assert len(lai_days) >= MIN_PHASE_DAYS, f"{trt}: {len(lai_days)} LAI phase days (test error)"
    assert ptf_days, f"{trt}: no PTF phase day (test error)"
    lai_ok = [
        d for d in lai_days
        if "PDWI" not in _demand_fails(
            nuptak[d], _own_demand(grosub[d], prm, "out"), 0.0, _pcarb_bound(grosub[d], prm)
        )
    ]  # fmt: skip
    assert lai_ok == [], f"{trt}: the post-growth LAI passes PDWI on {lai_ok}"
    ptf_ok = [
        d for d in ptf_days
        if "PTF" not in _demand_fails(
            nuptak[d], _own_demand(grosub[d], prm, weight_side="out"), _ptf_bound(grosub[d], "out"), 0.0
        )
    ]  # fmt: skip
    assert ptf_ok == [], f"{trt}: today's weights pass PTF on {ptf_ok}"


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_grosub_n_blocks_every_call(dump_root: Path, trt: str) -> None:
    """Every ``MZ_GROSUB`` INTEGR call from its entry: PN4 (``n_conc``: stage-4 reset, emergence
    nitrogen, ``TCNP``/``TMNC``/``RMNC``) equals the ``MZ_NFACTO`` entry; the producer's P10/PN6
    the ``MZ_NFACTO`` exit and the kept ``NSTRES``/``AGEFAC``; the grain block (``n_tissue``) the
    ``MZ_NUPTAK`` entry and the exit ``GRAINN``, ``VANC``, ``NSINK``, ``NPOOL``; the uptake and the
    ``STOVN`` floor (``n_floor``) the exit. The emergence day, the ``STGDOY(4)`` day and every grain
    nitrogen day are named and must be among the checked calls."""
    grosub, nfacto, nuptak, c = _treatment(dump_root, trt)
    prm = _crop_params(trt)
    checked: set[int] = set()
    for date, g in sorted(grosub.items()):
        p10, pn6 = _entry_records(g)
        d = _Day(g, nuptak.get(date), _entry_n(g), p10, pn6, c, prm, dumped_uptake=True)
        _check_day(trt, g, nfacto.get(date), nuptak.get(date), d, F32_REL)
        checked.add(date)
    stg = np.asarray(grosub[max(grosub)].exit["STGDOY"]).astype(np.int64)  # the season's stage dates
    named = {
        "emergence": [d for d, g in grosub.items() if int(_f(g, "in", "YRDOY")) == int(stg[8])],
        "STGDOY(4)": [d for d, g in grosub.items() if int(_f(g, "in", "YRDOY")) == int(stg[3])],
        "grain nitrogen": [
            d for d, g in grosub.items() if int(_f(g, "in", "ISTAGE")) == ISTAGE_EFG and float(_f(g, "out", "NSINK")) != 0.0
        ],
    }  # fmt: skip
    for what, days in named.items():
        assert days, f"{trt}: no {what} day in the dump"
        assert set(days) <= checked, f"{trt}: {what} days not checked: {sorted(set(days) - checked)}"


@pytest.mark.parametrize("trt", DUMP_SET)
def test_n_module_chained_season(dump_root: Path, trt: str) -> None:
    """The nitrogen module carries its own state through the season: from the seasonal
    initialisation (:meth:`CeresNState.initial`, which must equal the first ``MZ_GROSUB`` entry) each
    call starts from the previous call's end state and its P10/PN6 records, and every call's
    results equal the dump within :data:`CHAIN_REL` (REAL*4 accumulation over the season)."""
    grosub, nfacto, nuptak, c = _treatment(dump_root, trt)
    prm = _crop_params(trt)
    dates = sorted(grosub)
    n = CeresNState.initial(1, REAL4, c)
    first = grosub[dates[0]]
    for k in (*N_FIELDS, "WTNUP"):
        _close(np.asarray(getattr(n, k.lower()))[0], _f(first, "in", k), f"{trt} SEASINIT {k}")
    p10, pn6 = CropNIn.initial(1, REAL4), CropNFactor.initial(1, REAL4)
    for date in dates:
        g = grosub[date]
        d = _Day(g, nuptak.get(date), n, p10, pn6, c, prm)
        _check_day(trt, g, nfacto.get(date), nuptak.get(date), d, CHAIN_REL)
        n, p10, pn6 = d.n_end, d.p10, d.pn6
    assert len(dates) > 60, f"{trt}: only {len(dates)} MZ_GROSUB calls"


# ---------------------------------------------------------------------------------- MZ_ROOTGR
def _seasonal_esw(cases: list[dumps.DumpCase], nl: int) -> np.ndarray:
    """``ESW = DUL - LL`` of the ``MZ_ROOTGR`` SEASINIT call (MZ_ROOTS.for:85), in REAL*4."""
    seas = [c for c in cases if int(c.entry["DYNAMIC"]) == SEASINIT]
    assert len(seas) == 1, f"{len(seas)} SEASINIT calls of MZ_ROOTGR"
    return (_f(seas[0], "in", "DUL") - _f(seas[0], "in", "LL"))[:nl]


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_rootgr_rlv_every_call(dump_root: Path, trt: str) -> None:
    """``port_soil_n`` root growth (:func:`roots_soil_n_kernel`, the body of
    ``ceres_roots_soil_n``) from each ``MZ_ROOTGR`` INTEGR entry gives the exit ``RTDEP`` and ``RLV``;
    ``SWDF`` takes the day's ``LL`` and the seasonal ``ESW`` (equal to the dumped ``ESW`` bit for bit);
    the emergence day and every root-growth day (``GRORT > 0``) are named and must be checked."""
    cases = _cases(dump_root, trt, "MZ_ROOTGR")
    roots = _integr(cases)
    esw0 = _seasonal_esw(cases, int(next(iter(roots.values())).entry["NLAYR"]))
    checked: set[int] = set()
    failed: list[str] = []
    for date, r in sorted(roots.items()):
        nl = int(r.entry["NLAYR"])
        assert _f(r, "in", "ESW")[:nl].tobytes() == esw0[:nl].tobytes(), f"{trt} {date}: ESW"

        def lay(k: str, r: dumps.DumpCase = r, nl: int = nl) -> jax.Array:
            return jnp.asarray(_f(r, "in", k)[:nl])

        soil = CeresSoil(
            dlayr=lay("DLAYR"), ll=lay("LL"), dul=lay("DUL"), sat=lay("SAT"), shf=lay("SHF"),
            slpf=jnp.asarray(UNREAD),  # MZ_ROOTGR has no SLPF argument
        )  # fmt: skip
        stg = np.asarray(r.entry["STGDOY"]).astype(np.int64)
        rtdep, rlv = roots_soil_n_kernel(
            lay("RLV")[None, :], _one(_f(r, "in", "RTDEP")), jnp.asarray([int(_f(r, "in", "ISTAGE"))]),
            jnp.asarray([int(_f(r, "in", "YRDOY")) == int(stg[8])]), _one(_f(r, "in", "DTT")),
            _one(_f(r, "in", "CUMDTT")), _one(_f(r, "in", "GRORT")), _one(_f(r, "in", "PLTPOP")), lay("SW"),
            _one(_f(r, "in", "SWFAC")), lay("NO3"), lay("NH4"), soil, float(_f(r, "in", "SDEPTH")),
            float(_f(r, "in", "RLWR")), float(_f(r, "in", "PORMIN")), CROP_COEF.roots,
            N_COEF.roots, jnp.asarray(esw0[:nl]),
        )  # fmt: skip
        try:
            _close(np.asarray(rtdep)[0], _f(r, "out", "RTDEP"), f"{trt} {date} RTDEP")
            _close(np.asarray(rlv)[0], _f(r, "out", "RLV")[:nl], f"{trt} {date} RLV")
        except AssertionError:
            got, ref = np.asarray(rlv)[0], _f(r, "out", "RLV")[:nl]
            failed.append(f"{date}: layers {np.nonzero(np.abs(got - ref) > 1e-6)[0].tolist()} {got} vs {ref}")
            continue
        checked.add(date)
    assert not failed, f"{trt}: " + "; ".join(failed)
    em = [d for d, r in roots.items() if int(_f(r, "in", "YRDOY")) == int(np.asarray(r.entry["STGDOY"])[8])]
    growth = [d for d, r in roots.items() if float(_f(r, "in", "GRORT")) > 0.0]
    assert em and set(em) <= checked, f"{trt}: emergence day not checked"
    assert growth and set(growth) <= checked, f"{trt}: root-growth days not checked"


# ------------------------------------------------------- readouts (MZ_GROSUB.for:1817, 1897-1951)
#: the output arguments of MZ_GROSUB the readouts are compared with (INTEGR exit)
READOUTS = ("WTNUP", "WTNLF", "WTNST", "WTNVEG", "PCNL", "PCNGRN", "PCNVEG", "PCNST", "PCNRT")
#: print units of the PlantN.OUT columns NUPC (F6.1 of WTNUP*10) and VN%D (F6.2 of PCNVEG),
#: MZ_OPNIT.for:133-138
PRINT_UNIT = {"NUPC": 0.1, "VN%D": 0.01}


def _exit_readouts(g: dumps.DumpCase) -> tuple[dict[str, jax.Array], float]:
    """:func:`readout_values` from the ``MZ_GROSUB`` exit of one call, and the derivation bound of
    ``WTNST``: the leaf and stem weights are not arguments of the routine, so ``LFWT = WTLF / PLTPOP``
    (:1817) and ``STMWT = STOVWT - LFWT`` (``STOVWT = LFWT + STMWT``, :1802) are formed from the
    exit; the REAL*4 rounding of ``WTLF`` and ``STOVWT`` gives ``STMWT`` an absolute error of at most
    ``2 eps (STOVWT + LFWT)``, which only ``WTNST`` (proportional to ``STMWT``) carries."""
    x = lambda k: float(_f(g, "out", k))  # noqa: E731
    pltpop, wtlf, stovwt = x("PLTPOP"), x("WTLF"), x("STOVWT")
    lfwt = wtlf / pltpop if pltpop > 0.0 else 0.0
    stmwt = max(stovwt - lfwt, 0.0)
    z = jnp.zeros(1, REAL4)
    n = CeresNState(
        stovn=_one(x("STOVN")), rootn=_one(x("ROOTN")), grainn=_one(x("GRAINN")), tanc=z, ranc=z, vanc=z,
        vmnc=z, tcnp=z, tmnc=z, pcarb=z, ptf=z, wtnup=_one(x("WTNUP")),
    )  # fmt: skip
    r = readout_values(
        n, _one(lfwt), _one(stmwt), _one(x("GRNWT")), _one(x("RTWT")), _one(pltpop), _one(x("EARS")),
        N_COEF.grosub,
    )  # fmt: skip
    bound = 2.0 * F32_EPS * (stovwt + lfwt) / stmwt if stmwt > 0.0 else 0.0
    return r, bound


@pytest.mark.parametrize("trt", DUMP_SET)
def test_mz_grosub_readouts_every_day(dump_root: Path, trt: str) -> None:
    """The plant nitrogen readouts (:func:`readout_values`, the body of :func:`n_readouts`) from each
    ``MZ_GROSUB`` INTEGR exit equal the routine's output arguments ``WTNLF``, ``WTNST``, ``WTNVEG``,
    ``PCNL``, ``PCNGRN``, ``PCNVEG``, ``PCNST``, ``PCNRT`` on every day to REAL*4 (``WTNST`` within
    :data:`F32_REL` plus the derivation bound of :func:`_exit_readouts`); the arguments are asserted
    present first."""
    grosub = _integr(_cases(dump_root, trt, "MZ_GROSUB"))
    first = next(iter(grosub.values()))
    missing = [k for k in READOUTS if k not in first.exit or k not in first.entry]
    assert not missing, f"{trt}: readouts missing from the MZ_GROSUB dump: {missing}"
    days = 0
    for date, g in sorted(grosub.items()):
        r, bound = _exit_readouts(g)
        for k in READOUTS[1:]:
            rtol = F32_REL + bound if k == "WTNST" else F32_REL
            _close(np.asarray(r[k.lower()])[0], _f(g, "out", k), f"{trt} {date} {k}", rtol)
        days += 1
    assert days > 60, f"{trt}: only {days} MZ_GROSUB calls"


def _wtnup_running_sum(dump_root: Path, trt: str) -> dict[int, np.float32]:
    """``WTNUP`` after each ``MZ_GROSUB`` INTEGR call as the REAL*4 running sum of the dumped
    ``MZ_NUPTAK`` exit ``TRNU`` times its ``PLTPOP`` (MZ_GROSUB.for:1897), checked bit for bit against
    the dumped entry and exit ``WTNUP`` of every call."""
    grosub = _integr(_cases(dump_root, trt, "MZ_GROSUB"))
    nuptak = {c.date: c for c in _cases(dump_root, trt, "MZ_NUPTAK") if c.date in grosub}
    f32 = np.float32
    w = f32(0.0)
    out: dict[int, np.float32] = {}
    for date, g in sorted(grosub.items()):
        assert f32(_f(g, "in", "WTNUP")).tobytes() == w.tobytes(), f"{trt} {date} WTNUP entry"
        up = nuptak.get(date)
        if up is not None:
            w = f32(w + f32(f32(_f(up, "out", "TRNU")) * f32(_f(up, "in", "PLTPOP"))))
        assert f32(_f(g, "out", "WTNUP")).tobytes() == w.tobytes(), (
            f"{trt} {date} WTNUP {float(_f(g, 'out', 'WTNUP'))} != {float(w)}"
        )
        out[date] = w
    return out


@pytest.mark.parametrize("trt", DUMP_SET)
def test_wtnup_is_the_real4_running_sum(dump_root: Path, trt: str) -> None:
    sums = _wtnup_running_sum(dump_root, trt)
    assert float(max(sums.values())) > 0.0 and len(sums) > 60


@pytest.mark.parametrize("trt", DUMP_SET)
def test_plantn_nupc_vnd_within_one_print_unit(dump_root: Path, data_dir: Path, trt: str) -> None:
    """Print-level cross-check: ``NUPC`` (``WTNUP``·10) and ``VN%D`` (``PCNVEG``) of the shipped
    one-treatment run's ``PlantN.OUT`` equal the readouts formed from the dumps (the running sum of
    :func:`_wtnup_running_sum`, :func:`readout_values` of the exit) within one print unit."""
    from agrijax.io.dssat.outputs import read_out

    path = data_dir / "n" / "ref_n_on_trt" / trt / "PlantN.OUT"
    if not path.is_file():
        pytest.fail(f"{trt}: no {path}")
    df = read_out(path)
    rows = {
        int(float(y)) * 1000 + int(float(d)): r
        for y, d, r in zip(df["YEAR"], df["DOY"], df.to_dict("records"), strict=True)
    }
    sums = _wtnup_running_sum(dump_root, trt)
    grosub = _integr(_cases(dump_root, trt, "MZ_GROSUB"))
    bad: list[str] = []
    n = 0
    for date, g in sorted(grosub.items()):
        row = rows.get(date)
        if row is None:
            continue
        r, _ = _exit_readouts(g)
        mine = {"NUPC": float(sums[date]) * KG_HA_PER_G_M2, "VN%D": float(np.asarray(r["pcnveg"])[0])}
        for col, unit in PRINT_UNIT.items():
            if abs(mine[col] - float(row[col])) > unit * (1.0 + 1e-6):
                bad.append(f"{date} {col} {mine[col]:.4f} vs {row[col]}")
        n += 1
    assert n > 60, f"{trt}: only {n} PlantN.OUT days matched"
    assert not bad, bad[:10]


# ---------------------------------------- the soil nitrogen tables: what the crop reads (P20, PN7)
def _tables(data_dir: Path) -> tuple[Path, list[str]]:
    root = data_dir / "n" / "dumps" / "tables" / "ceres_n486"
    sets = data_dir / "n" / "sets" / "sets.json"
    if not (root.is_dir() and sets.is_file()):
        pytest.skip(f"soil nitrogen tables not found under {root}")
    keys = public_keys(data_dir, json.loads(sets.read_text()))["maize_n"]
    assert len(keys) == N_ON_COUNT
    return root, keys


def _soil_n(root: Path, key: str) -> dict[str, np.ndarray]:
    t = np.load(root / f"{key}_soil_n.npz")
    return {
        k: np.asarray(t[f"v.{k}"]).astype(np.float32) for k in ("SNO3", "SNH4", "NO3", "NH4", "SP_KG2PPM")
    }


def test_soil_n_ppm_is_the_real4_product_on_every_nitrogen_on_day(data_dir: Path) -> None:
    """The P20 reads: the concentrations SoilNi INTEGR leaves (``NO3``, ``NH4``) are
    :func:`soil_n_ppm` of its amounts and ``KG2PPM`` in float32, bit for bit, on every day and layer of
    every nitrogen-on treatment (SOILNI.for:926-927)."""
    root, keys = _tables(data_dir)
    bad: dict[str, int] = {}
    days = 0
    for k in keys:
        t = _soil_n(root, k)
        c = soil_n_ppm(
            CropSoilNIn(no3=jnp.asarray(t["SNO3"]), nh4=jnp.asarray(t["SNH4"])), jnp.asarray(t["SP_KG2PPM"])
        )
        for name, got in (("NO3", c.no3_ppm), ("NH4", c.nh4_ppm)):
            g = np.asarray(got)
            assert g.dtype == np.float32
            n_bad = int(np.sum(g.view(np.uint32) != t[name].view(np.uint32)))
            if n_bad:
                bad[f"{k}:{name}"] = n_bad
        days += t["SNO3"].shape[0]
    assert not bad, bad
    print(f"NO3/NH4 = float32(SNO3 KG2PPM) bit for bit: {days} days of {len(keys)} treatments")


def test_replay_producer_writes_the_tables(data_dir: Path) -> None:
    """The soil nitrogen replay (``solutes/forcing_replay@none:replay``) writes P19 and PN7 equal to the
    soil nitrogen tables bit for bit (float32 records) on every day of every nitrogen-on treatment."""
    root, keys = _tables(data_dir)
    for k in keys:
        t = _soil_n(root, k)
        f = SoilNReplayForcing(
            sno3=jnp.asarray(t["SNO3"]), snh4=jnp.asarray(t["SNH4"]), no3_ppm=jnp.asarray(t["NO3"]),
            nh4_ppm=jnp.asarray(t["NH4"]), kg2ppm=jnp.asarray(t["SP_KG2PPM"]),
        )  # fmt: skip
        s0 = SoilNReplayState.initial(t["SNO3"].shape[1], jnp.float32)
        out = jax.vmap(lambda ft, s0=s0: soil_n_replay(s0, None, ft))(f)
        for got, ref in (
            (out.soil_n_out.no3, t["SNO3"]), (out.soil_n_out.nh4, t["SNH4"]),
            (out.soil_n_conc_out.no3_ppm, t["NO3"]), (out.soil_n_conc_out.nh4_ppm, t["NH4"]),
            (out.soil_n_conc_out.kg2ppm, t["SP_KG2PPM"]),
        ):  # fmt: skip
            assert np.asarray(got).tobytes() == ref.tobytes(), k

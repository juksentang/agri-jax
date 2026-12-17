"""``SOILDYN`` RATE and INTEGR of the soil-dynamics slot against the per-call dumps of the DSSAT-CSM
v4.8.6.0 reference, day by day (data on the cluster).

The 17 case files of the instrumented reference that dump every ``SOILDYN`` call (``SomLit``,
``SomLitC``, ``FIRST``, ``SomLit_init``, ``DYNAMIC`` and the whole ``SOILPROP`` at entry and exit):
the 6 of the applied-residue runs (``n/runs_residue/dumps/cases/SOILDYN``) and the 11 of the nitrogen dump set
(``n/dumps/tables/ceres_n486/cases/SOILDYN``). One test per file; inside it every day is a test of
its own (no state carried from one day to the next): ``soil_dyn/som_rate`` then ``soil_dyn/integr``
on that day's dumped inputs, compared at the INTEGR exit (``BD, DLAYR, DS, DUL, LL, SAT, KG2PPM, OC,
POROS`` of the real layers), bit for bit in float32 (``REAL*4``), the processes run operation by
operation (eagerly: no fused multiply-add). Inputs of the day:

* ``SomLit`` at the RATE entry (PS2), ``SomLitC`` at the INTEGR entry (PN5);
* yesterday's ``BD_SOM`` (statement 4, ``SOILDYN.for:1105``): the ``SOILPROP % BD`` of the RATE
  entry (without tillage INTEGR sets ``BD = BD_SOM``, :1356, and no protection touches ``BD``); the
  routine's own ``BD``, ``DLAYR``, ``SAT`` of before the update: the ``SOILPROP`` of the INTEGR entry;
* the baseline ``*_INIT``: the ``SOILPROP`` of the run's first RATE call (``FIRST``, after SEASINIT);
  ``SOM_PCT_init`` and ``BD_calc_init`` rebuilt by :func:`agrijax.processes.soil_dyn.initial` from
  the dumped ``SomLit_init``, so they are tested through the days that follow;
* ``COARSE``: the dumped ``SOILPROP % COARSE``; ``MEINF`` ``R`` (the default of the sets).

The number of (day, layer) cells in the ``dSOM >= 0.01`` branch is printed per file, the port's
equal to the reference rule's on the dumped ``REAL*4`` values; the 17 files together must have some.

Skips (``allow_skip``) without the reference data (cluster only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from agrijax.port.data_layout import data_path
from agrijax.processes.soil_dyn import (
    SOILDYN_COEFFICIENTS,
    SoilDynParams,
    SomMass,
    initial,
    soildyn_integr,
    soildyn_som_rate,
    som_block,
)

pytestmark = pytest.mark.allow_skip(reason="the SOILDYN dumps are kept outside the repository (cluster)")

F = np.float32
#: the two directories of case files under the data dir
CASE_DIRS = ("n/runs_residue/dumps/cases/SOILDYN", "n/dumps/tables/ceres_n486/cases/SOILDYN")
#: DYNAMIC of the reference (ModuleDefs.for)
RATE, INTEGR = 3, 4
#: the record fields compared at the INTEGR exit
FIELDS = ("BD", "DLAYR", "DS", "DUL", "LL", "SAT", "KG2PPM", "OC", "POROS")


def _files(root: Path) -> list[Path]:
    return sorted(p for d in CASE_DIRS for p in data_path(root, d).glob("*.npz"))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case_file" not in metafunc.fixturenames:
        return
    root = Path(str(metafunc.config.getoption("--data-dir"))).expanduser()
    paths = _files(root)
    params = [pytest.param(p, id=f"{p.parent.parent.parent.name}-{p.stem}") for p in paths]
    if not params:
        params = [
            pytest.param(
                None, id="no-soildyn-cases", marks=pytest.mark.skip(reason=f"no SOILDYN cases under {root}")
            )
        ]
    metafunc.parametrize("case_file", params)


def _load(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _rows(z: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """The RATE and INTEGR rows of each day (same date, INTEGR after RATE) and the first RATE row."""
    dyn = z["in.DYNAMIC"]
    rate = np.flatnonzero(dyn == RATE)
    integr = np.flatnonzero(dyn == INTEGR)
    assert rate.size == integr.size > 0
    assert np.array_equal(z["date"][rate], z["date"][integr]) and np.all(integr > rate)
    first = int(rate[0])
    assert bool(z["in.FIRST"][first]) and not np.any(z["in.FIRST"][rate[1:]])
    return rate, integr, first


def _sp(z: dict[str, np.ndarray], io: str, name: str, rows: Any) -> np.ndarray:
    return np.asarray(z[f"{io}.SOILPROP%{name}"][rows])


def case_params(z: dict[str, np.ndarray], first: int) -> tuple[SoilDynParams, np.ndarray]:
    """The baseline of the run (the record of its first RATE call) as float32 parameters, padded
    layers 0, and the real-layer mask."""
    nl = int(z["in.SOILPROP%NLAYR"][first])
    act = np.arange(z["in.SOILPROP%BD"].shape[1]) < nl
    L = lambda name: jnp.asarray(np.where(act, _sp(z, "in", name, first), F(0.0)), jnp.float32)  # noqa: E731
    p = SoilDynParams(
        dlayr_init=L("DLAYR"), ds_init=L("DS"), ll_init=L("LL"), dul_init=L("DUL"), sat_init=L("SAT"),
        swcn_init=L("SWCN"), bd_init=L("BD"), oc_init=L("OC"),
        cn_init=jnp.asarray(_sp(z, "in", "CN", first), jnp.float32),
        swcon=jnp.asarray(_sp(z, "in", "SWCON", first), jnp.float32),
        coarse=jnp.asarray(_sp(z, "in", "COARSE", first) & act), meinf="R",
    )  # fmt: skip
    return p, act


def reference_branch(z: dict[str, np.ndarray], rate: np.ndarray, act: np.ndarray) -> np.ndarray:
    """The reference's ``dSOM >= 0.01`` cells: ``SomLit - SomLit_init`` in ``REAL*4`` (:1075, :1077),
    ``SomLit_init`` as the first call leaves it (its entry value there is not yet set)."""
    first = int(rate[0])
    dsom = (z["in.SOMLIT"][rate] - z["out.SOMLIT_INIT"][first][None, :]).astype(F)
    return ~(dsom < F(0.01)) & act[None, :]


def test_soildyn_days_against_the_dumps(case_file: Path) -> None:
    z = _load(case_file)
    rate, integr, first = _rows(z)
    p, act = case_params(z, first)
    nl = int(act.sum())
    somlit_init = np.asarray(z["out.SOMLIT_INIT"][first])
    assert np.array_equal(somlit_init[:nl], z["in.SOMLIT"][first][:nl])  # SomLit_init = SomLit (:1028)
    s0 = initial(p, jnp.asarray(somlit_init, jnp.float32))
    a = lambda x: jnp.asarray(np.asarray(x), jnp.float32)  # noqa: E731
    n = rate.size
    # every day at once: the leading axis is the day, no state carried between days
    s = s0.replace(
        bd_som=a(_sp(z, "in", "BD", rate)),
        dlayr_som=a(np.zeros((n, act.size))), dul_som=a(np.zeros((n, act.size))), ll_som=a(np.zeros((n, act.size))),
        somlit_init=jnp.broadcast_to(s0.somlit_init, (n, act.size)),
        som_pct_init=jnp.broadcast_to(s0.som_pct_init, (n, act.size)),
        bd_calc_init=jnp.broadcast_to(s0.bd_calc_init, (n, act.size)),
        bd=a(_sp(z, "in", "BD", integr)), dlayr=a(_sp(z, "in", "DLAYR", integr)), sat=a(_sp(z, "in", "SAT", integr)),
        som_mass=SomMass(somlit=a(np.where(act, z["in.SOMLIT"][rate], F(0.0)))),
        som_flux=s0.som_flux.replace(somlitc=a(z["in.SOMLITC"][integr])),
    )  # fmt: skip
    s = soildyn_integr(soildyn_som_rate(s, p, None), p, None)
    bad: list[str] = []
    for name in FIELDS:
        ours = np.asarray(getattr(s.soil_prop, name.lower()))[:, :nl]
        ref = _sp(z, "out", name, integr)[:, :nl]
        days = np.flatnonzero(np.any(ours != ref, axis=1))
        if days.size:
            d = int(days[0])
            bad.append(
                f"{name}: {days.size} of {n} days, first {int(z['date'][integr][d])} {ours[d]} != {ref[d]}"
            )
    # the branch cells: the kernel's diagnostics against the reference rule
    blk = som_block(
        somlit=s.som_mass.somlit, somlit_init=s.somlit_init, bd_som=a(_sp(z, "in", "BD", rate)),
        som_pct_init=s.som_pct_init, bd_calc_init=s.bd_calc_init, bd_init=p.bd_init, dlayr_init=p.dlayr_init,
        dul_init=p.dul_init, ll_init=p.ll_init, coarse=p.coarse, c=SOILDYN_COEFFICIENTS,
    )  # fmt: skip
    changed = np.asarray(blk.changed)
    want = reference_branch(z, rate, act)
    print(
        f"{case_file.stem}: {n} days, {int(want.sum())} (day, layer) cells in the dSOM >= 0.01 branch, "
        f"{int(np.asarray(blk.limited).sum())} at a BD limit"
    )
    if not np.array_equal(changed, want):
        bad.append(f"the branch cells differ from the reference rule in {int((changed != want).sum())} cells")
    assert not bad, bad


def test_the_case_files_enter_the_branch(data_dir: Path) -> None:
    """The 17 files together have cells in the ``dSOM >= 0.01`` branch (statements 3-9 are tested)."""
    paths = _files(data_dir)
    if not paths:
        pytest.skip(f"no SOILDYN cases under {data_dir}")
    assert len(paths) == 17, [p.name for p in paths]
    total = 0
    for path in paths:
        z = _load(path)
        rate, _, first = _rows(z)
        _, act = case_params(z, first)
        k = int(reference_branch(z, rate, act).sum())
        print(f"{path.stem}: {k} cells")
        total += k
    print(f"total: {total} (day, layer) cells in the dSOM >= 0.01 branch")
    assert total > 0

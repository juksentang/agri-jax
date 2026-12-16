"""The calibration adapter protocol (no data): the module a crop record names as its ``calibration``
provides ``DEFAULT``, ``DERIVATIVE_FREE``, ``space(names=None)`` and ``gradient_plan(report,
treatments=None, *, allow_gradient=())``, and the facade and the fit read the crop's parameter space,
gradient plan and derivative-free set through them (no table of adapters in the facade).

Checked on every record of :data:`agrijax.crops.CROPS`; for maize the four names are the CERES-Maize
adapter's existing objects: ``space()`` is ``calib.dssat_day.default_space()`` spec for spec,
``gradient_plan`` is ``ceres_gradient_plan`` on a fixed report, ``DERIVATIVE_FREE`` is
``facade_grad.EXPERIMENTAL``.
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest

from agrijax.calib.space import ParamSpace
from agrijax.calib.trust import GradientPlan
from agrijax.crops import CROPS, MAIZE

ADAPTERS = sorted({c.calibration for c in CROPS.values()})


def _adapter(name: str):
    return importlib.import_module(name)


def _report(params, outputs, bad=()):
    """A trust report: every (parameter, output) pair smooth at level 3, the pairs ``bad`` jumpy."""
    return {
        "outputs": list(outputs),
        "params": {
            p: {
                "outputs": {
                    o: {"class": "jumpy", "level": 1, "n_jumps": 2}
                    if (p, o) in bad
                    else {"class": "smooth", "level": 3, "n_jumps": 0}
                    for o in outputs
                }
            }
            for p in params
        },
    }


@pytest.mark.parametrize("name", ADAPTERS)
def test_adapter_provides_the_protocol(name):
    a = _adapter(name)
    for attr in ("DEFAULT", "DERIVATIVE_FREE"):
        v = getattr(a, attr)
        assert isinstance(v, tuple) and all(isinstance(n, str) for n in v), (name, attr)
    assert a.DEFAULT and len(set(a.DEFAULT)) == len(a.DEFAULT)
    sig = inspect.signature(a.space)
    assert list(sig.parameters) == ["names"] and sig.parameters["names"].default is None
    sig = inspect.signature(a.gradient_plan)
    ps = sig.parameters
    assert list(ps) == ["report", "treatments", "allow_gradient"], name
    assert ps["treatments"].default is None
    assert (
        ps["allow_gradient"].kind is inspect.Parameter.KEYWORD_ONLY
        and tuple(ps["allow_gradient"].default) == ()
    )
    sp = a.space()
    assert isinstance(sp, ParamSpace) and sp.names == tuple(a.DEFAULT)
    assert a.space(a.DEFAULT[:2]).names == tuple(a.DEFAULT[:2])
    # the plan: derivative-free names stay derivative-free unless allowed, the others follow the report
    rep = _report(a.DEFAULT, ["t1/HWAM", "t2/HWAM"])
    plan = a.gradient_plan(rep)
    assert isinstance(plan, GradientPlan)
    for p in a.DEFAULT:
        assert plan.method[p] == ("derivative_free" if p in a.DERIVATIVE_FREE else "gradient"), (name, p)
    if a.DERIVATIVE_FREE:
        free = a.DERIVATIVE_FREE[0]
        assert a.gradient_plan(rep, allow_gradient=[free]).method[free] == "gradient"


@pytest.mark.parametrize("code", sorted(CROPS))
def test_every_record_names_an_adapter_module(code):
    rec = CROPS[code]
    assert rec.adapter is importlib.import_module(rec.calibration)
    assert rec.derivative_free == tuple(rec.adapter.DERIVATIVE_FREE)
    assert set(rec.adapter.DEFAULT) <= set(rec.cultivar) | set(rec.adapter.space(rec.adapter.DEFAULT).names)


def test_maize_adapter_is_the_ceres_one():
    from agrijax import facade_grad
    from agrijax.calib import ceres
    from agrijax.calib.dssat_day import CUL_ORDER, default_space

    a = MAIZE.adapter
    assert a is ceres
    assert a.DEFAULT is CUL_ORDER is MAIZE.cultivar
    assert a.DERIVATIVE_FREE is ceres.CERES_DERIVATIVE_FREE
    assert a.DERIVATIVE_FREE == facade_grad.EXPERIMENTAL == MAIZE.derivative_free
    sp, ref = a.space(), default_space()
    assert sp.names == ref.names and len(sp.specs) == len(ref.specs)
    for s, r in zip(sp.specs, ref.specs, strict=True):
        assert s == r and s is ceres.CERES_SPECS[s.name]
    np.testing.assert_array_equal(sp.lower, ref.lower)
    np.testing.assert_array_equal(sp.upper, ref.upper)
    assert a.space(["G2", "RUE"]).names == ceres.ceres_space(["G2", "RUE"]).names


@pytest.mark.parametrize(
    ("treatments", "allow"),
    [(None, ()), ({"t1": ["t1/HWAM", "t1/CWAM"], "t2": ["t2/HWAM", "t2/CWAM"]}, ()), (None, ("P5",))],
)
def test_maize_gradient_plan_is_ceres_gradient_plan(treatments, allow):
    from agrijax.calib import ceres

    outs = ["t1/HWAM", "t1/CWAM", "t2/HWAM", "t2/CWAM"]
    rep = _report(MAIZE.cultivar, outs, bad={("G2", "t2/CWAM"), ("P5", "t1/HWAM")})
    got = MAIZE.adapter.gradient_plan(rep, treatments, allow_gradient=allow)
    want = ceres.ceres_gradient_plan(rep, treatments, allow_gradient=allow)
    assert (got.params, got.treatments, got.method, got.reasons) == (
        want.params,
        want.treatments,
        want.method,
        want.reasons,
    )
    np.testing.assert_array_equal(got.use_ad, want.use_ad)


#: the twin fits of the code before the adapter protocol (``theta_written`` and the written-coefficient
#: loss as float hex, method -> (theta, loss)), measured with the arguments of
#: :func:`test_maize_fit_through_the_adapter_is_bit_identical`: the default fit and the fit through
#: the adapter must both reproduce them bit for bit
BASE_FITS: dict[str, tuple[tuple[str, ...], str]] = {
    "cma": (
        (
            "0x1.cf66666666666p+7",
            "0x1.0000000000000p+0",
            "0x1.d8ccccccccccdp+9",
            "0x1.d98cccccccccdp+9",
            "0x1.d353f7ced9168p+2",
            "0x1.bf47ae147ae14p+5",
        ),
        "0x1.b55b44df5df36p-6",
    ),
    "staged": (
        (
            "0x1.004cccccccccdp+8",
            "0x1.0000000000000p+0",
            "0x1.d733333333333p+9",
            "0x1.aea6666666666p+9",
            "0x1.146a7ef9db22dp+3",
            "0x1.51eb851eb851fp+5",
        ),
        "0x1.56dd8fc0119bap-8",
    ),
    "adam": (
        (
            "0x1.1800000000000p+8",
            "0x1.0000000000000p+0",
            "0x1.c200000000000p+9",
            "0x1.caa6666666666p+9",
            "0x1.11810624dd2f2p+3",
            "0x1.7000000000000p+5",
        ),
        "0x1.200c442bfb7c3p+3",
    ),
}


def _same_fit(a, b) -> None:
    for f in ("theta_written", "theta_unrounded", "published"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    assert (a.free, a.fixed, a.loss, a.sensitivity, a.fit, a.predictions, a.targets, a.scales) == (
        b.free,
        b.fixed,
        b.loss,
        b.sensitivity,
        b.fit,
        b.predictions,
        b.targets,
        b.scales,
    )
    assert a.per_start == b.per_start and a.warnings == b.warnings and a.improved == b.improved


@pytest.mark.allow_skip(reason="calibrate is float64-only (CI float32 pass)")
@pytest.mark.skipif(not __import__("jax").config.jax_enable_x64, reason="calibrate runs in float64 only")
@pytest.mark.parametrize(("method", "budget"), [("cma", 120), ("staged", 120), ("adam", 40)])
def test_maize_fit_through_the_adapter_is_bit_identical(method, budget):
    """``fit_cultivar(..., space=adapter.space(), plan=adapter.gradient_plan,
    derivative_free=adapter.DERIVATIVE_FREE)`` with the maize record's adapter is the default fit,
    value for value, and both are the fit of the code before the adapter protocol
    (:data:`BASE_FITS`; the twin problem of ``test_calib_workflow``)."""
    import warnings

    from agrijax.calib.fit import fit_cultivar

    from .test_calib_workflow import make_problem

    a = MAIZE.adapter
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = fit_cultivar(make_problem(), range(3), method=method, starts=2, seed=0, budget=budget)
        through = fit_cultivar(
            make_problem(),
            range(3),
            method=method,
            starts=2,
            seed=0,
            budget=budget,
            space=a.space(),
            plan=a.gradient_plan,
            derivative_free=a.DERIVATIVE_FREE,
        )
    _same_fit(default, through)
    theta, loss = BASE_FITS[method]
    assert [float(x).hex() for x in default.theta_written] == list(theta)
    assert float(default.loss["written"]).hex() == loss
    if method == "adam":
        assert default.trust["plan"] == through.trust["plan"]


def test_staged_fit_takes_its_stage_groups_from_the_adapter():
    """A staged fit on a two-coefficient space that is not maize's (``EMFL`` derivative-free, ``SDWT``
    not; no ``G2`` / ``G3``): stage 1 fits the adapter's ``DERIVATIVE_FREE``, stage 2 the rest of the
    space, and the trust record names that set (the twin problem with ``P1`` and ``G2`` renamed, the
    other four coefficients at the truth)."""
    import warnings

    from agrijax.calib.fit import CultivarProblem, fit_cultivar
    from agrijax.calib.space import ParamSpec

    from .test_calib_workflow import TRUTH, make_problem

    twin = make_problem()
    cols = (0, 3)  # the twin's P1 and G2 columns

    def full(theta):
        th = np.repeat(TRUTH[None], len(theta), axis=0)
        th[:, cols] = theta
        return th

    sp = ParamSpace(
        [
            ParamSpec("cultivar.emfl", 5.0, 450.0, "degC d", label="EMFL"),
            ParamSpec("cultivar.sdwt", 248.0, 990.0, "-", label="SDWT"),
        ]
    )
    stub = CultivarProblem(
        simulate=lambda theta, tid: twin.simulate(full(np.asarray(theta)), tid),
        treatments=twin.treatments,
        observed=twin.observed,
        published=twin.published[list(cols)].copy(),
        written=lambda theta: np.round(np.asarray(theta, dtype=float), 1),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit_cultivar(
            stub, range(3), method="staged", starts=2, seed=0, budget=60, space=sp, derivative_free=("EMFL",)
        )
    st = r.calls["stages"]
    assert st["stage1"]["params"] == ["EMFL"] and st["stage2"]["params"] == ["SDWT"]
    assert st["stage3"]["params"] == ["EMFL", "SDWT"]
    assert r.trust["derivative_free_by_default"] == ["EMFL"] and r.trust["note"].startswith("EMFL: ")
    assert not any("G2 / G3" in w for w in r.warnings)
    assert r.loss["written"] < r.loss["published"]

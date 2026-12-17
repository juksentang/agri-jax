"""The facade with nitrogen on (``nitrogen="ceres"`` of ``exp.run``, ``exp.scenarios``, ``exp.run_batch``;
:mod:`agrijax.facade_nitrogen`) on the synthetic set ``tests/fixtures/dssat/n_calib`` (no data, no DSSAT
run):

* the season is the builder's free run on the public files (``ceres_n_free_run_inputs`` with ``out=None``,
  the computed soil and :data:`~agrijax.dssat.PAD_DAYS` days of extension) simulated directly, bit for
  bit, and its daily and end-of-season nitrogen values are those outputs on the end of the crop; with
  ``soil="static"`` the static soil's build, bit for bit;
* the builder's extension: over the season's days the extended build equals the unextended one leaf by
  leaf, the extension days are real (weather and hourly weather of their own days, not the last day
  held), the readout's last real day follows the water side, and the nitrogen day over the extended
  forcing equals the season of the unextended build on its days;
* the warning once per treatment and soil: a treatment outside the measured set named as such, the static
  soil with its measured spread (the two treatments beyond 2 %), none for a measured treatment's own
  season on the computed soil; the batch (``run_batch``) at the published
  cultivar gives the season's dates and yield; a cultivar change runs;
* the refusals (an unknown value or soil, float32, the soil evaporation swap, gradients and sensitivities);
* the exports carry the nitrogen columns (pandas, CSV, xarray) and the DSSAT-format writer is unchanged;
* ``nitrogen="off"`` is the default of every entry point.

The nitrogen day runs in float64 only (the CI float32 pass skips the module).
"""

from __future__ import annotations

import dataclasses
import inspect
import shutil
import warnings
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import agrijax.dssat as ajd
from agrijax import facade_export as fx
from agrijax import facade_nitrogen as fn
from agrijax.crops import MAIZE
from agrijax.sites import ceres_n_free_run as cnf

pytestmark = [
    pytest.mark.skipif(not jax.config.jax_enable_x64, reason="the nitrogen day runs in float64 only"),
    pytest.mark.allow_skip(reason="the nitrogen day is float64-only (CI float32 pass)"),
]

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dssat"
NCAL = FIX / "n_calib"
EXP = "NCAL9001"


def engine_tree(root: Path) -> tuple[Path, Path]:
    """A DSSAT root with the committed genotype files, the synthetic standard data and weather, and the
    experiment directory with the FileX and its soil file: ``(engine, filex)`` (as
    ``test_ceres_n_free_run.engine_tree``, and the soil file in ``example_data/Soil`` too)."""
    eng = root / "eng"
    gen = eng / "source" / "Data" / "Genotype"
    std = eng / "source" / "Data" / "StandardData"
    wth = eng / "example_data" / "Weather"
    for d in (gen, std, wth):
        d.mkdir(parents=True)
    for f in ("MZCER048.CUL", "MZCER048.ECO", "MZCER048.SPE"):
        shutil.copy2(FIX / f, gen / f)
    shutil.copy2(NCAL / "FERCH_NCAL.SDA", std / "FERCH048.SDA")
    shutil.copy2(NCAL / "RESCH_NCAL.SDA", std / "RESCH048.SDA")
    (std / "CO2048.WDA").write_text(
        "*CO2\n@  CO2BAS\n   330.0\n@  YEAR DOY  CO2\n  1989   1  353.0\n  1990   1  354.0\n  1991   1  355.0\n"
    )
    shutil.copy2(NCAL / f"{EXP}.WTH", wth / f"{EXP}.WTH")
    exp = root / "exp"
    exp.mkdir()
    shutil.copy2(NCAL / f"{EXP}.MZX", exp / f"{EXP}.MZX")
    shutil.copy2(NCAL / "NCAL.SOL", exp / "SOIL.SOL")
    # the soil also where the facade's scenarios look for it (their shifted FileX is staged elsewhere)
    (eng / "example_data" / "Soil").mkdir()
    shutil.copy2(NCAL / "NCAL.SOL", eng / "example_data" / "Soil" / "NC.SOL")
    return eng, exp / f"{EXP}.MZX"


def leaves(tree: Any) -> dict[str, np.ndarray]:
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(v) for p, v in flat}


#: the nitrogen day over the extended forcing against the unextended season on its days (the scan is
#: causal; the programs differ in length only, as ``test_ceres_n_free_run.SEASON_RTOL``)
SEASON_RTOL = 1e-12
#: the batched program (vmapped ``NDaySimulator``) against the single season's yield
BATCH_RTOL = 1e-9


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return engine_tree(tmp_path_factory.mktemp("nitrogen_engine"))


@pytest.fixture(scope="module")
def exp(tree: tuple[Path, Path]) -> Any:
    eng, fxp = tree
    return ajd.experiment(fxp, data_root=eng)


@pytest.fixture(scope="module")
def first_run(exp: Any) -> tuple[Any, list[Any]]:
    """The first nitrogen run of the experiment and the warnings it raised."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        s = exp.run(1, nitrogen="ceres")
    return s, [w for w in got if issubclass(w.category, fn.NitrogenSoilWarning)]


@pytest.fixture(scope="module")
def season(first_run: tuple[Any, list[Any]]) -> Any:
    return first_run[0]


def test_the_season_is_the_builders_free_run_bit_for_bit(tree: tuple[Path, Path], season: Any) -> None:
    eng, fxp = tree
    r = cnf.ceres_n_free_run_inputs(
        fxp, 1, None, None, engine=eng, soilprop="computed", extend_days=ajd.PAD_DAYS
    )
    assert r.out is None and r.notes["soilprop"] == "computed" and not r.tables
    assert season.nitrogen == "ceres" and season.inputs.n_ext == r.n_ext > 0
    assert "soil_prop" in season.outputs
    for k, v in leaves(r.forcing(r.n_days + ajd.PAD_DAYS)).items():
        np.testing.assert_array_equal(leaves(season.inputs.forcing(r.n_days + ajd.PAD_DAYS))[k], v, err_msg=k)
    o = r.simulate(None, pad_days=ajd.PAD_DAYS)
    lo, ls = leaves(o), leaves(season.outputs)
    assert set(lo) == set(ls)
    for k, v in lo.items():
        assert v.dtype == ls[k].dtype and v.tobytes() == ls[k].tobytes(), k
    d = season.daily
    n = len(d)
    assert season.end == "matured" and n >= 2
    np.testing.assert_array_equal(d["gwad"].to_numpy(), np.asarray(o["gwad"])[:n, 0])
    ref = fn.daily(o, n)
    for k in fn.DAILY_N:
        np.testing.assert_array_equal(d[k].to_numpy(), ref[k], err_msg=k)
        assert np.all(np.isfinite(ref[k])), k
    assert season.summary["HWAM"] == float(np.asarray(o["gwad"])[n - 1, 0])
    for k, col in (("NUCM", "nupc"), ("NIAM", "niad"), ("NLCM", "nlcc")):
        assert season.summary[k] == float(d[col].iloc[-1]), k
    assert season.summary["GNAM"] == float(np.asarray(o["gnup"])[n - 1, 0])  # GNUP, per ear
    assert d["nupc"].iloc[-1] > 0.0 and d["gnad"].iloc[-1] > 0.0 and np.all(np.diff(d["nupc"]) >= 0.0)
    assert "nitrogen ceres" in repr(season) and "NUCM" in repr(season)


def test_the_extension_is_real_days_and_leaves_the_season_alone(tree: tuple[Path, Path]) -> None:
    eng, fxp = tree
    r0 = cnf.ceres_n_free_run_inputs(fxp, 1, None, None, engine=eng, soilprop="static")
    r = cnf.ceres_n_free_run_inputs(fxp, 1, None, None, engine=eng, soilprop="static", extend_days=40)
    n = r0.n_days
    assert r.n_days == n and r0.n_ext == 0 and r.n_ext == 40
    assert r.last_real_day(10) == n - 1 + 10 and r.last_real_day(100) == n - 1 + 40
    assert r0.last_real_day(100) == n - 1
    a, b = leaves(r0.forcing(n)), leaves(r.forcing(n))
    assert set(a) == set(b)
    for k, v in a.items():
        np.testing.assert_array_equal(b[k], v, err_msg=k)
    f = leaves(r.forcing(n + 50))
    # the extension's days are its own: the hourly weather moves after the season (not the last day held)
    hourly = [k for k in f if k.startswith("['hourly']") and np.issubdtype(f[k].dtype, np.floating)]
    assert hourly and any(not np.all(f[k][n : n + 40] == f[k][n - 1]) for k in hourly)
    assert all(np.all(f[k][n + 40 :] == f[k][n + 39]) for k in hourly)  # then held
    assert np.array_equal(f["['n_soil'].yrdoy"][n : n + 40], np.asarray(r.x.extension_crop.yrdoy))
    with pytest.raises(ValueError, match="static soil"):
        cnf.ceres_n_free_run_inputs(fxp, 1, None, None, engine=eng, soilprop="replay", extend_days=10)
    short = leaves(r0.simulate())
    long = leaves(r.simulate(pad_days=50))
    for k, v in short.items():
        if np.issubdtype(v.dtype, np.floating):
            np.testing.assert_allclose(long[k][:n], v, rtol=SEASON_RTOL, atol=0.0, err_msg=k)
        else:
            np.testing.assert_array_equal(long[k][:n], v, err_msg=k)


def test_the_soil_series_on_the_extension_days_is_the_static_soil(tree: tuple[Path, Path]) -> None:
    """The slot's daily soil series (``soil_dyn``, with ``BD``, ``KG2PPM``, ``OC`` of the builder's
    ``soil_series``) is built on the real days of the extension too and holds the static soil there, the
    same rows as ``n_soil``'s ``BD`` and ``KG2PPM``; padding after the extension holds the last real day
    (``ceres_n_free_run`` module docstring)."""
    eng, fxp = tree
    r = cnf.ceres_n_free_run_inputs(fxp, 1, None, None, engine=eng, soilprop="static", extend_days=40)
    n, m = r.n_days, r.n_ext
    assert m == 40 and all(np.asarray(v).shape[0] == n + m for v in r.soil_series.values())
    f = r.forcing(n + m + 10)
    sd, ns = f["soil_dyn"], f["n_soil"]
    np.testing.assert_array_equal(np.asarray(sd.bd), np.asarray(ns.bd))
    np.testing.assert_array_equal(np.asarray(sd.kg2ppm), np.asarray(ns.kg2ppm_integr))
    for k in ("bd", "kg2ppm", "oc", "dlayr", "ll", "dul", "sat"):
        a = np.asarray(getattr(sd, k))
        assert a.shape[0] == n + m + 10, k
        np.testing.assert_array_equal(a, np.broadcast_to(a[0], a.shape), err_msg=k)  # static every day
        np.testing.assert_array_equal(a[:n], np.asarray(getattr(r.forcing(n)["soil_dyn"], k)), err_msg=k)


def test_the_warning_once_per_treatment_and_soil(exp: Any, first_run: tuple[Any, list[Any]]) -> None:
    got = first_run[1]
    assert len(got) == 1
    text = str(got[0].message)
    m = fn.MEASURED["computed"]
    assert "NCAL9001_t01: not among the treatments" in text and f"{m['within_0p1pct']} within 0.1 %" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error", fn.NitrogenSoilWarning)
        exp.inputs(1, nitrogen="ceres")  # the second time: no warning
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        exp.inputs(1, nitrogen="ceres", soil="static")
    (st,) = [w for w in w2 if issubclass(w.category, fn.NitrogenSoilWarning)]
    ms = fn.MEASURED["static"]
    t = str(st.message)
    assert "soil='static'" in t and "SOILDYN" in t and f"{ms['within_2pct']} yields within 2 %" in t
    assert "FLSC8101 t02" in t and "not among the measured treatments" in t
    assert fn.warning_text("UFGA8201_t01") is None  # a measured treatment's own season: no warning
    assert "is one of them" in str(fn.warning_text("SIAZ9501_t03", "static"))
    assert "not among" not in str(fn.warning_text("UFGA8201_t01", "static"))
    assert "not among the runs" in str(fn.warning_text("UFGA8201_t01", shifted=True))


def test_the_static_soil_is_the_static_build(tree: tuple[Path, Path], exp: Any) -> None:
    """``soil="static"``: the season of the static soil's build (the labelled deviation), bit for bit."""
    eng, fxp = tree
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fn.NitrogenSoilWarning)
        s = exp.run(1, nitrogen="ceres", soil="static")
    r = cnf.ceres_n_free_run_inputs(
        fxp, 1, None, None, engine=eng, soilprop="static", extend_days=ajd.PAD_DAYS
    )
    assert s.inputs.notes["soilprop"] == "static" and "soil_prop" not in s.outputs
    o = r.simulate(None, pad_days=ajd.PAD_DAYS)
    lo, ls = leaves(o), leaves(s.outputs)
    assert set(lo) == set(ls)
    for k, v in lo.items():
        assert v.tobytes() == ls[k].tobytes(), k


def test_a_cultivar_and_the_batch(exp: Any, season: Any) -> None:
    g2 = season.cultivar["G2"]
    s = exp.run(1, cultivar={"G2": 1.2 * g2}, nitrogen="ceres")
    assert s.nitrogen == "ceres" and s.cultivar["G2"] == 1.2 * g2 and np.isfinite(s.summary["HWAM"])
    assert s.summary["HWAM"] != season.summary["HWAM"]
    b = exp.run_batch(1, None, nitrogen="ceres")
    row = b.table.iloc[0]
    assert row["end"] == season.end
    assert row["MDAT"] == season.summary["MDAT"] and row["ADAT"] == season.summary["ADAT"]
    np.testing.assert_allclose(row["HWAM"], season.summary["HWAM"], rtol=BATCH_RTOL)
    scen = exp.scenarios(1, nitrogen="ceres")
    assert scen.nitrogen == "ceres" and "HWAM" not in scen.table.columns
    with pytest.raises(NotImplementedError, match="not validated"):
        scen.sensitivity()
    with pytest.raises(NotImplementedError, match="not validated"):
        scen.weather_sensitivity()


def test_the_refusals(exp: Any) -> None:
    with pytest.raises(ValueError, match="one of"):
        exp.run(1, nitrogen="on")
    for call in (exp.run, exp.inputs, exp.scenarios, exp.run_batch):
        with pytest.raises(ValueError, match="soil='dynamic': one of"):
            call(1, nitrogen="ceres", soil="dynamic")
    with pytest.raises(NotImplementedError, match="float64"):
        exp.run(1, nitrogen="ceres", precision="float32")
    with pytest.raises(NotImplementedError, match="soil_evaporation"):
        exp.run(1, nitrogen="ceres", soil_evaporation="salus")
    with pytest.raises(NotImplementedError, match="soil_evaporation"):
        exp.scenarios(1, nitrogen="ceres", soil_evaporation="salus")
    with pytest.raises(NotImplementedError, match="not validated"):
        exp.gradient(1, nitrogen="ceres")
    with pytest.raises(NotImplementedError, match="not validated"):
        exp.weather_sensitivity(1, nitrogen="ceres")
    other = dataclasses.replace(MAIZE, nitrogen=("off",))
    with pytest.raises(ValueError, match="not available"):
        fn.check("ceres", other)


def test_the_reference_takes_the_spelling_of_every_call(exp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """``reference(nitrogen=)`` takes ``"off"`` / ``"ceres"`` (``NITRO = N`` / ``Y``) and refuses anything
    else, a bool included, before running DSSAT."""
    seen: list[bool] = []

    class _Stop(Exception):
        pass

    def run_ref(trno: int, tag: str, **kw: Any) -> Any:
        seen.append(kw["nitrogen"])
        raise _Stop

    monkeypatch.setattr(exp, "_run_ref", run_ref)
    for value, nitro in (("off", False), ("ceres", True)):
        with pytest.raises(_Stop):
            exp.reference(1, nitrogen=value)
        assert seen[-1] is nitro, value
    n = len(seen)
    for bad in ("no", True, False, "CERES"):
        with pytest.raises(ValueError, match="one of"):
            exp.reference(1, nitrogen=bad)
    assert len(seen) == n  # nothing ran
    assert inspect.signature(ajd.Experiment.reference).parameters["nitrogen"].default == "off"
    assert ajd.Reference.__dataclass_fields__["nitrogen"].default == "off"


def _measured_as_ncal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count the synthetic treatment 1 among the measured runs, its committed FileX as the measured
    content (the warnings' logic on a measured treatment without the engine's files)."""
    import hashlib

    from agrijax.calib.workflow import _normalised

    monkeypatch.setattr(fn, "MEASURED_RUNS", fn.MEASURED_RUNS | {f"{EXP}_t01"})
    digest = hashlib.sha256(_normalised(NCAL / f"{EXP}.MZX")).hexdigest()
    monkeypatch.setattr(fn, "MEASURED_FILES", {**fn.MEASURED_FILES, EXP: digest})


def _n_warnings(call: Any) -> list[str]:
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in got if issubclass(w.category, fn.NitrogenSoilWarning)]


def test_a_measured_experiment_is_measured_by_content(
    tree: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured file in another directory runs without the warning; a copy with one changed number
    warns that it differs from the measured experiment."""
    _measured_as_ncal(monkeypatch)
    eng, fxp = tree
    assert fn.measured_file(fxp)
    same = tmp_path / "same"
    shutil.copytree(fxp.parent, same)
    assert (
        _n_warnings(lambda: ajd.experiment(same / fxp.name, data_root=eng).inputs(1, nitrogen="ceres")) == []
    )
    mod = tmp_path / "mod"
    shutil.copytree(fxp.parent, mod)
    text = (mod / fxp.name).read_text()
    (mod / fxp.name).write_text(text.replace("CALIBRATION TEST", "CALIBRATION COPY", 1))
    assert not fn.measured_file(mod / fxp.name)
    got = _n_warnings(lambda: ajd.experiment(mod / fxp.name, data_root=eng).inputs(1, nitrogen="ceres"))
    assert len(got) == 1 and "differs from the measured DSSAT example" in got[0], got


def test_shifted_scenarios_of_a_measured_treatment_warn(exp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The treatment's own season is measured, its scenarios on another sowing date are not: the
    scenarios with a shift warn, the unshifted ones do not."""
    _measured_as_ncal(monkeypatch)
    assert fn.warning_text(f"{EXP}_t01") is None
    assert _n_warnings(lambda: exp.scenarios(1, nitrogen="ceres")) == []
    got = _n_warnings(lambda: exp.scenarios(1, sowing_shift=[0, 7], nitrogen="ceres"))
    assert len(got) == 1 and "other weather years or sowing dates" in got[0], got


def test_scenarios_check_the_weather_of_the_scenarios_year(exp: Any) -> None:
    """The weather a scenario needs is checked on its own start day: the fixture holds 1990-060 to
    1990-334 in ``NCAL9001.WTH`` (station ``NCAL``), so 1991 and a shift past day 334 are refused before
    anything is built, naming the scenario."""
    with pytest.raises(ValueError, match=r"\(1991, 0\).*NCAL9101\.WTH"):
        exp.scenarios(1, years=[1990, 1991])
    with pytest.raises(ValueError, match=r"\(1990, 300\)"):
        exp.scenarios(1, sowing_shift=[0, 300])


def test_the_exports_carry_the_nitrogen_columns(season: Any, tmp_path: Path) -> None:
    df = season.to_frame()
    assert set(fn.DAILY_N) <= set(df.columns)
    files = season.write_csv(tmp_path)
    daily, summary = fx.read_csv(files["daily"]), fx.read_csv(files["summary"])
    assert {"NSTD", "NUPC", "CNAD", "GNAD", "NIAD", "NLCC"} <= set(daily.columns)
    assert set(fn.SUMMARY_N) <= set(summary.columns)
    np.testing.assert_allclose(daily["NUPC"].to_numpy(), df["nupc"].to_numpy(), rtol=0, atol=0)
    ds = season.to_xarray()
    assert ds["nupc"].attrs["dssat_file"] == "PlantN.OUT" and ds["niad"].attrs["dssat_name"] == "NIAD"
    assert float(ds["NUCM"].values[0]) == season.summary["NUCM"]
    out = season.write_dssat_out(tmp_path / "out")
    head = [ln for ln in Path(out["PlantGro.OUT"]).read_text().splitlines() if ln.startswith("@")]
    assert head and "NSTD" not in head[0].split()


def test_gnam_is_the_grain_nitrogen_per_ear() -> None:
    """``GNAM`` is DSSAT's ``GNUP = GRAINN EARS 10`` (MZ_OPHARV.for:481), not the daily ``GNAD``
    (``WTNSD = GRAINN PLTPOP``): they differ where plants are barren; the other end values are the
    daily series on the end of the crop."""
    series = {k: np.arange(4.0) + i for i, k in enumerate(("nupc", "cnad", "gnad", "niad", "nlcc"))}
    o = {"gnup": np.array([[0.0], [1.0], [2.5], [9.0]])}
    got = fn.summary(o, series, 2)
    assert got == {"NUCM": 2.0, "CNAM": 3.0, "GNAM": 2.5, "NIAM": 5.0, "NLCM": 6.0}
    assert tuple(got) == fn.SUMMARY_N


def test_nitrogen_off_is_the_default_everywhere() -> None:
    for fn_ in (
        ajd.Experiment.run,
        ajd.Experiment.inputs,
        ajd.Experiment.scenarios,
        ajd.Experiment.run_batch,
        ajd.Experiment.gradient,
        ajd.Experiment.weather_sensitivity,
    ):
        assert inspect.signature(fn_).parameters["nitrogen"].default == "off", fn_.__name__
    for fn_ in (
        ajd.Experiment.run,
        ajd.Experiment.inputs,
        ajd.Experiment.scenarios,
        ajd.Experiment.run_batch,
    ):
        assert inspect.signature(fn_).parameters["soil"].default == "computed", fn_.__name__
    assert ajd.Scenarios.__dataclass_fields__["soil"].default == "computed"
    assert ajd.Season.__dataclass_fields__["nitrogen"].default == "off"
    assert MAIZE.nitrogen == fn.NITROGEN
    from agrijax.calib.workflow import NITROGEN

    assert fn.NITROGEN == NITROGEN
